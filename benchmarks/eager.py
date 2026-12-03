"""Logits gate and eager process for the preliminary depth-0 tg128 cell."""

import argparse
import ctypes
import datetime as dt
import importlib.metadata
import json
import math
import time
from pathlib import Path
from statistics import mean, stdev

import torch

from benchmarks.tg128 import CELL
from qwenference.graph import GraphDecoder
from qwenference.model import load

PARITY = {
    "reference": "Transformers 5.25.0 Qwen3_5ForCausalLM, eager FP32, TF32 disabled",
    "reference_repo": "Qwen/Qwen3.5-0.8B",
    "reference_revision": "2fc06364715b967f1860aea9cf38778875588b17",
    "token_ids": [
        17,
        381,
        279,
        1207,
        315,
        1550,
        4688,
        11,
        220,
        17,
        15,
        17,
        21,
        13,
        198,
        510,
        1359,
        3005,
        264,
        2478,
        1511,
        30,
        25,
        1546,
        1023,
        575,
        892,
        2731,
        304,
        279,
        4368,
        13,
    ],
    "metric": "max_absolute_logit_error",
    # Max over every vocabulary logit after every token. Allow for F16 KV
    # storage in eager versus FP32 reference KV and the GGUF conversion.
    "tolerance": 0.125,
}


def fp32_math():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


@torch.inference_mode()
def _reference_logits(tokens, device):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    shard = "model.safetensors-00001-of-00001.safetensors"
    directory = Path(
        snapshot_download(
            PARITY["reference_repo"],
            revision=PARITY["reference_revision"],
            allow_patterns=["config.json", shard],
        )
    )
    config = Qwen3_5TextConfig(
        **json.loads((directory / "config.json").read_text())["text_config"]
    )
    config._attn_implementation = "eager"
    reference = Qwen3_5ForCausalLM(config).float().eval()
    prefix = "model.language_model."
    with safe_open(directory / shard, framework="pt") as model:
        tensor_names = model.keys()
        weights = {
            "model." + name.removeprefix(prefix): model.get_tensor(name)
            for name in tensor_names
            if name.startswith(prefix)
        }
        result = reference.load_state_dict(weights, strict=False)
    if result.missing_keys != ["lm_head.weight"] or result.unexpected_keys:
        raise ValueError(f"Unexpected reference weights: {result}")
    reference.tie_weights()
    reference.to(device)
    inputs = torch.tensor([tokens], device=device)
    return reference(inputs, use_cache=False).logits[0]


@torch.inference_mode()
def check_logits(
    path,
    device,
    *,
    native_head=False,
    native_projections=False,
    graph=False,
    fused_norms=False,
):
    fp32_math()
    tokens = PARITY["token_ids"]
    expected = _reference_logits(tokens, device)
    eager = load(
        path,
        device,
        native_head=native_head,
        native_projections=native_projections,
        fused_norms=fused_norms,
    )
    graph_checks = {}
    if graph:
        uncaptured = GraphDecoder(eager, len(tokens), capture=False)
        expected_replay = torch.stack([uncaptured.decode(token) for token in tokens])
        decoder = GraphDecoder(eager, len(tokens))
        actual = torch.stack([decoder.decode(token).clone() for token in tokens])
        decoder.reset()
        reset_error = (
            (decoder.decode(tokens[0]) - expected_replay[0]).abs().max().item()
        )
        graph_error = (actual - expected_replay).abs().max().item()
        graph_checks = {
            "graph_reference": "Same CUDA operations without graph capture",
            "graph_max_absolute_error": graph_error
            if math.isfinite(graph_error)
            else None,
            "graph_reset_max_absolute_error": reset_error
            if math.isfinite(reset_error)
            else None,
            "graph_tolerance": 1e-3,
            "graph_passed": graph_error <= 1e-3 and reset_error <= 1e-3,
        }
    else:
        state = eager.new_state(len(tokens))
        actual = torch.stack([eager.decode(token, state) for token in tokens])
    errors = (actual - expected).abs()
    finite = bool(errors.isfinite().all())
    max_error = errors.max().item() if finite else None
    return {
        **PARITY,
        "device": str(device),
        "native_head": native_head,
        "native_projections": native_projections,
        "graph": graph,
        "fused_norms": fused_norms,
        **graph_checks,
        "max_absolute_logit_error": max_error,
        "mean_absolute_logit_error": errors.mean().item() if finite else None,
        "top1_agreement": (
            (actual.argmax(-1) == expected.argmax(-1)).float().mean().item()
            if finite
            else None
        ),
        "passed": max_error is not None
        and max_error <= PARITY["tolerance"]
        and graph_checks.get("graph_passed", True),
    }


def eager_row(
    path,
    revision,
    *,
    native_head=False,
    native_projections=False,
    graph=False,
    fused_norms=False,
):
    fp32_math()
    device = torch.device("cuda")
    model = load(
        path,
        device,
        native_head=native_head,
        native_projections=native_projections,
        fused_norms=fused_norms,
    )
    captured = GraphDecoder(model, CELL["n_gen"]) if graph else None
    state = captured.state if captured is not None else model.new_state(CELL["n_gen"])
    vocabulary = model.embedding.shape[0]

    # This cell's GGUF has add_bos_token=false. llama-bench uses the default
    # glibc rand sequence and advances it even after the final token.
    libc = ctypes.CDLL(None)
    libc.srand(1)
    random_token = libc.rand

    def decode(count):
        token = random_token() % vocabulary
        for _ in range(count):
            if captured is not None:
                captured.decode(token)
            else:
                model.decode(token, state)
            torch.cuda.synchronize(device)
            token = random_token() % vocabulary

    decode(1)
    samples = []
    for _ in range(CELL["repetitions"]):
        if captured is not None:
            captured.reset()
        else:
            state.reset()
        torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        decode(CELL["n_gen"])
        samples.append(time.perf_counter_ns() - start)
    rates = [CELL["n_gen"] * 1e9 / elapsed for elapsed in samples]
    cpu_info = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    return [
        {
            "build_commit": revision,
            "build_number": None,
            "cpu_info": cpu_info,
            "backends": "PyTorch CUDA",
            "native_head": native_head,
            "native_projections": native_projections,
            "cuda_graph": graph,
            "fused_norms": fused_norms,
            "gpu_info": torch.cuda.get_device_name(device),
            "model_filename": str(path),
            "model_type": CELL["checkpoint"] + " BF16",
            "model_size": path.stat().st_size,
            "model_n_params": model.n_params,
            "n_batch": 1,
            "n_ubatch": 1,
            "n_threads": torch.get_num_threads(),
            # llama-bench fields without a PyTorch counterpart use JSON null.
            "cpu_mask": None,
            "cpu_strict": None,
            "poll": None,
            "type_k": "f16",
            "type_v": "f16",
            "n_gpu_layers": len(model.layers),
            "n_cpu_moe": 0,
            "split_mode": "none",
            "main_gpu": device.index or 0,
            "no_kv_offload": False,
            "flash_attn": 0,
            "devices": torch.cuda.get_device_name(device),
            "tensor_split": None,
            "tensor_buft_overrides": None,
            "load_mode": "mmap",
            "lazy_mode": None,
            "embeddings": False,
            "no_op_offload": None,
            "no_host": None,
            "repack": False,
            "fit_target": None,
            "fit_min_ctx": None,
            "n_prompt": CELL["n_prompt"],
            "n_gen": CELL["n_gen"],
            "n_depth": CELL["n_depth"],
            "test_time": dt.datetime.now(dt.UTC).isoformat(),
            "avg_ns": round(mean(samples)),
            "stddev_ns": round(stdev(samples)),
            "avg_ts": mean(rates),
            "stddev_ts": stdev(rates),
            "samples_ns": samples,
            "samples_ts": rates,
            "torch": torch.__version__,
            "triton": importlib.metadata.version("triton"),
            "cuda": torch.version.cuda,
            "warmup_tokens": 1,
            "decode_dtype": "f32",
            "weight_dtype": (
                "bf16/f32 stored, all BF16 projections widen in registers"
                if native_projections
                else "bf16/f32 stored, native head widens in registers"
                if native_head
                else "bf16/f32 stored, widened to f32 for each matmul"
            ),
            "kv_dtype": "f16",
            "recurrent_state_dtype": "f32",
            "tf32": False,
            "sampling": False,
            "synchronize_each_token": True,
        }
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("parity", "measure"))
    parser.add_argument("model", type=Path)
    parser.add_argument("revision")
    kernels = parser.add_mutually_exclusive_group()
    kernels.add_argument("--native-head", action="store_true")
    kernels.add_argument("--native-projections", action="store_true")
    kernels.add_argument("--graph", action="store_true")
    kernels.add_argument("--fused-graph", action="store_true")
    args = parser.parse_args()
    options = {
        "native_head": args.native_head,
        "native_projections": args.native_projections or args.graph or args.fused_graph,
        "graph": args.graph or args.fused_graph,
        "fused_norms": args.fused_graph,
    }

    if args.mode == "parity":
        result = check_logits(args.model, "cuda", **options)
    else:
        result = eager_row(args.model, args.revision, **options)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

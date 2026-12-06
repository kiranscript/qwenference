"""Verify dense BF16 generation and same-file logits on one Colab GPU."""

import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import NamedTuple

SCRIPT = "benchmarks/bf16_generation.py"
LLAMA_COMMIT = "111f429748689473e3c7250278cb1e45e2b44892"


class Checkpoint(NamedTuple):
    name: str
    publisher: str
    gguf_revision: str
    sha256: str
    tokenizer_revision: str

    @property
    def gguf_repo(self) -> str:
        return f"{self.publisher}/{self.name}-GGUF"

    @property
    def tokenizer_repo(self) -> str:
        return f"Qwen/{self.name}"


CHECKPOINTS = {
    "0.8B": Checkpoint(
        "Qwen3.5-0.8B",
        "ggml-org",
        "1c0b5292de5ccd62235595d1557c0d70d46c3d9d",
        "1ca0d083937afb71f6d8b21b509e99ffa03d16a9d94ac949dbdd75240357d4de",
        "2fc06364715b967f1860aea9cf38778875588b17",
    ),
    "2B": Checkpoint(
        "Qwen3.5-2B",
        "unsloth",
        "f6d5376be1edb4d416d56da11e5397a961aca8ae",
        "dc11be2ca4519954a3e4b013ef59497b5522209987d67891851113eda89619f1",
        "15852e8c16360a2fea060d615a32b45270f8a8fc",
    ),
    "4B": Checkpoint(
        "Qwen3.5-4B",
        "ggml-org",
        "8d43d974efc48399cb58957ad49c8b26bf5a109c",
        "23ac53ca9a982b6e5f400a8d0efc97cf70734192e47ecd4babd8e7e0a53ed579",
        "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    ),
    "9B": Checkpoint(
        "Qwen3.5-9B",
        "unsloth",
        "3885219b6810b007914f3a7950a8d1b469d598a5",
        "daebe40eeea7057c1cdf35ac56d13f507d8bf12171bbb7a6b6b0d3f05439159a",
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    ),
    "27B": Checkpoint(
        "Qwen3.8-27B",
        "ggml-org",
        "04022f64f79dd60cc01a1916a0021683f6bf5a06",
        "71835b3fc3f4f9cfddb8357919586137802ebf8551451b4487ae34cb8cbf467b",
        "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    ),
}
PROMPTS = (
    ("The capital of France is", " Paris, which is the largest city in France."),
    ("A solar eclipse occurs when the Moon", " passes between Earth and the Sun."),
    (
        "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
        " fibonacci(n - 1) + fibonacci(n - 2)",
    ),
)
# Provisional acceptance bounds. llama.cpp can round BF16 matmul inputs.
LLAMA_ATOL, LLAMA_TOP1 = 0.5, 0.95
GRAPH_ATOL = 1e-3
ARTIFACT = "QWENFERENCE_ARTIFACT "


def emit(path, value):
    print(
        ARTIFACT + json.dumps({"name": path, "value": value}, allow_nan=False),
        flush=True,
    )


def output(command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def run_logged(command, log, **kwargs):
    with log.open("a") as file:
        file.write(f"$ {shlex.join(command)}\n")
        file.flush()
        subprocess.run(
            command, stdout=file, stderr=subprocess.STDOUT, check=True, **kwargs
        )


def measure(command, log, **kwargs):
    with tempfile.TemporaryFile() as samples:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "--loop-ms=100",
            ],
            stdout=samples,
        )
        try:
            run_logged(command, log, **kwargs)
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        return max(int(line) for line in samples if line.strip().isdigit())


def build_llama(work, project, capability):
    source, build, binary = (
        work / name for name in ("llama.cpp", "build", "llama-logits")
    )
    source.mkdir()
    log = work / "llama-build.log"
    try:
        run_logged(["git", "init", "-q"], log, cwd=source)
        run_logged(
            [
                "git",
                "fetch",
                "-q",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp.git",
                LLAMA_COMMIT,
            ],
            log,
            cwd=source,
        )
        run_logged(["git", "checkout", "-q", "--detach", "FETCH_HEAD"], log, cwd=source)
        if output(["git", "rev-parse", "HEAD"], cwd=source) != LLAMA_COMMIT:
            raise RuntimeError("llama.cpp checkout differs from pin")
        run_logged(
            [
                "cmake",
                "-S",
                str(source),
                "-B",
                str(build),
                "-G",
                "Ninja",
                f"-DCMAKE_MAKE_PROGRAM={project / '.venv/bin/ninja'}",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DGGML_CUDA=ON",
                f"-DCMAKE_CUDA_ARCHITECTURES={capability.replace('.', '')}-real",
                "-DLLAMA_BUILD_COMMON=OFF",
                "-DGGML_CUDA_FA_QUANTS=f16-f16",
            ],
            log,
        )
        run_logged(
            [
                "cmake",
                "--build",
                str(build),
                "--target",
                "llama",
                "--parallel",
                str(min(8, len(os.sched_getaffinity(0)))),
            ],
            log,
        )
        lib = build / "bin"
        run_logged(
            [
                "c++",
                "-std=c++17",
                str(project / "benchmarks/llama_logits.cpp"),
                "-I",
                str(source / "include"),
                "-I",
                str(source / "ggml/include"),
                "-L",
                str(lib),
                f"-Wl,-rpath,{lib}",
                "-lllama",
                "-o",
                str(binary),
            ],
            log,
        )
    finally:
        emit(log.name, log.read_text()[-16000:])
    return binary


def logit_metrics(actual, expected, atol, min_top1):
    import numpy as np

    error = np.abs(actual - expected)
    finite = bool(np.isfinite(error).all())
    maxima = error.max(axis=1).tolist() if finite else []
    top1 = (actual.argmax(axis=1) == expected.argmax(axis=1)).tolist() if finite else []
    agreement = sum(top1) / len(top1) if finite else None
    return {
        "absolute_tolerance": atol,
        "minimum_top1_agreement": min_top1,
        "max_absolute_error": max(maxima) if finite else None,
        "max_absolute_error_by_position": maxima,
        "mean_absolute_error": float(error.mean()) if finite else None,
        "mean_absolute_error_by_position": error.mean(axis=1).tolist()
        if finite
        else [],
        "top1_match_by_position": top1,
        "top1_agreement": agreement,
        "passed": finite and max(maxima) <= atol and agreement >= min_top1,
    }


def decode(size, directory, model_path, device):
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    from qwenference import Model

    checkpoint = CHECKPOINTS[size]
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint.tokenizer_repo, revision=checkpoint.tokenizer_revision
    )
    if tokenizer is None:
        raise ValueError(f"Could not load tokenizer {checkpoint.tokenizer_repo}")
    sequences = []
    tokens: list[list[int]] = []
    for prompt, continuation in PROMPTS:
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        continuation_ids = tokenizer.encode(continuation, add_special_tokens=False)
        tokens.append(prompt_ids + continuation_ids)
        sequences.append(
            {
                "prompt": prompt,
                "continuation": continuation,
                "prompt_ids": prompt_ids,
                "continuation_ids": continuation_ids,
            }
        )
    (directory / "tokens.txt").write_text(
        "".join(" ".join(map(str, row)) + "\n" for row in tokens)
    )
    torch.set_float32_matmul_precision("highest")
    native = device == "cuda"
    model = Model(model_path, device, native=native)
    kh, vh, *_ = model.dims
    untied = model.embedding is not model.lm_head
    if size == "27B" and (kh, vh, untied) != (16, 48, True):
        raise ValueError("Expected 16 K heads, 48 V heads, and a separate output head")

    def decode_sequences():
        rows = []
        for ids in tokens:
            model.reset()
            # Graph replay reuses the device logits buffer.
            rows.extend(model.decode(token).cpu().numpy() for token in ids)
        return np.stack(rows)

    capacity = max(map(len, tokens))
    model.prepare(capacity, graph=native, capture=False)
    uncaptured = decode_sequences()
    report = {
        "device": device,
        "sequences": sequences,
        "linear_attention": {"key_heads": kh, "value_heads": vh},
        "separate_output_head": untied,
    }
    actual = uncaptured
    if native:
        model.prepare(capacity, graph=True)
        actual = decode_sequences()
        reset = decode_sequences()
        report.update(
            {
                "graph_vs_uncaptured": logit_metrics(
                    actual, uncaptured, GRAPH_ATOL, 1.0
                ),
                "reset_graph_vs_uncaptured": logit_metrics(
                    reset, uncaptured, GRAPH_ATOL, 1.0
                ),
                "qwenference_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "qwenference_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
        )
    np.save(directory / "qwenference.npy", actual)
    (directory / "decode.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def compare(directory):
    import numpy as np

    report = json.loads((directory / "decode.json").read_text())
    actual = np.load(directory / "qwenference.npy")
    expected = np.fromfile(directory / "llama.f32", dtype="<f4").reshape(actual.shape)
    same_file = logit_metrics(actual, expected, LLAMA_ATOL, LLAMA_TOP1)
    report["qwenference_vs_llama_cpp"] = same_file
    report["passed"] = same_file["passed"] and all(
        report[key]["passed"]
        for key in ("graph_vs_uncaptured", "reset_graph_vs_uncaptured")
        if key in report
    )
    (directory / "parity.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def remote(work, revision, bundle, requested_gpu, sizes):
    project = work / "project"
    with tarfile.open(
        fileobj=io.BytesIO(base64.b64decode(bundle)), mode="r:gz"
    ) as archive:
        archive.extractall(project, filter="data")
    query = "name,memory.total,uuid,driver_version,compute_cap"
    gpu = output(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    )
    if "\n" in gpu or requested_gpu not in gpu.split(",")[0]:
        raise ValueError(f"Expected one {requested_gpu}, got {gpu}")
    name, memory, uuid, driver, capability = gpu.split(", ")
    if "27B" in sizes and (
        requested_gpu != "H100" or not 79000 <= int(memory) <= 83000
    ):
        raise ValueError(f"Expected one 80 GB H100 for 27B, got {gpu}")
    emit(
        "session.json",
        {
            "started_utc": dt.datetime.now(dt.UTC).isoformat(),
            "qwenference_commit": revision,
            "llama_cpp_commit": LLAMA_COMMIT,
            "speculation": False,
            "gpu": {
                "name": name,
                "total_mib": int(memory),
                "uuid": uuid,
                "driver": driver,
                "compute_capability": capability,
            },
            "colab_image": os.environ.get("COLAB_RELEASE_TAG"),
            "nvcc": output(["nvcc", "--version"]),
            "checkpoints": sizes,
        },
    )
    install_log = work / "install.log"
    print("Installing locked dependencies", flush=True)
    try:
        run_logged([sys.executable, "-m", "pip", "install", "uv==0.12.3"], install_log)
        run_logged(
            [
                sys.executable,
                "-m",
                "uv",
                "sync",
                "--locked",
                "--no-default-groups",
                "--group",
                "cuda",
                "--group",
                "parity",
            ],
            install_log,
            cwd=project,
        )
    finally:
        emit(install_log.name, install_log.read_text()[-12000:])

    venv_bin = project / ".venv/bin"
    # PyTorch's extension loader resolves Ninja through PATH.
    os.environ["PATH"] = f"{venv_bin}{os.pathsep}{os.environ['PATH']}"
    python = str(venv_bin / "python")
    runner = [python, "-m", "benchmarks.bf16_generation"]
    binary = None
    build_failure = None
    passed = set()
    for size in sizes:
        directory = work / size
        directory.mkdir()
        checkpoint = CHECKPOINTS[size]
        model = directory / f"{checkpoint.name}-BF16.gguf"
        url = f"https://huggingface.co/{checkpoint.gguf_repo}/resolve/{checkpoint.gguf_revision}/{model.name}"
        download_log = directory / "download.log"
        transcript = directory / "transcript.log"
        decode_log = directory / "decode.log"
        llama_log = directory / "llama-logits.log"
        stage = "download and verify GGUF"
        print(f"{size}: {stage}", flush=True)
        try:
            run_logged(
                ["curl", "-fLsS", "--retry", "3", "-o", str(model), url], download_log
            )
            with model.open("rb") as data:
                digest = hashlib.file_digest(data, "sha256").hexdigest()
            if digest != checkpoint.sha256:
                raise ValueError(f"BF16 SHA-256 mismatch: {digest}")
            emit(
                f"{size}/checkpoint.json",
                {
                    "gguf": {
                        "repo": checkpoint.gguf_repo,
                        "revision": checkpoint.gguf_revision,
                        "file": model.name,
                        "sha256": digest,
                    },
                    "tokenizer": {
                        "repo": checkpoint.tokenizer_repo,
                        "revision": checkpoint.tokenizer_revision,
                    },
                },
            )
            stage = "CLI generation"
            print(f"{size}: {stage}", flush=True)
            peaks = []
            for prompt, _ in PROMPTS:
                peaks.append(
                    measure(
                        [
                            python,
                            "generate.py",
                            "--model",
                            str(model),
                            "--tokenizer",
                            checkpoint.tokenizer_repo,
                            "--tokenizer-revision",
                            checkpoint.tokenizer_revision,
                            "--device",
                            "cuda",
                            "--prompt",
                            prompt,
                            "--max-tokens",
                            "32",
                            "--report-cuda-memory",
                        ],
                        transcript,
                        cwd=project,
                    )
                )
            emit(f"{size}/transcript.log", transcript.read_text())
            emit(
                f"{size}/generation-vram.json",
                {"peak_device_mib": max(peaks), "sample_interval_ms": 100},
            )
            stage = "qwenference fixed-token decode and graph comparison"
            print(f"{size}: {stage}", flush=True)
            decode_peak = measure(
                [
                    *runner,
                    "--decode",
                    size,
                    str(directory),
                    str(model),
                    "cuda",
                ],
                decode_log,
                cwd=project,
            )
            emit(
                f"{size}/decode.json",
                json.loads((directory / "decode.json").read_text()),
            )

            stage = "llama.cpp build"
            if build_failure is not None:
                raise RuntimeError(f"Earlier llama.cpp build failed: {build_failure}")
            if binary is None:
                print("Building pinned llama.cpp for same-file logits", flush=True)
                try:
                    binary = build_llama(work, project, capability)
                except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                    build_failure = str(error)
                    raise

            stage = "llama.cpp fixed-token decode"
            print(f"{size}: {stage}", flush=True)
            llama_peak = measure(
                [
                    str(binary),
                    str(model),
                    str(directory / "tokens.txt"),
                    str(directory / "llama.f32"),
                ],
                llama_log,
                env={**os.environ, "NVIDIA_TF32_OVERRIDE": "0"},
            )
            offload = re.search(
                r"offloaded (\d+)/(\d+) layers to GPU", llama_log.read_text()
            )
            if not offload or offload[1] != offload[2] or offload[1] == "0":
                raise ValueError("llama.cpp did not offload every layer to the GPU")
            stage = "logits parity"
            run_logged([*runner, "--compare", str(directory)], llama_log, cwd=project)
            result = json.loads((directory / "parity.json").read_text())
            emit(
                f"{size}/parity.json",
                {
                    **result,
                    "qwenference_peak_device_mib": decode_peak,
                    "llama_peak_device_mib": llama_peak,
                    "sample_interval_ms": 100,
                },
            )
            if not result["passed"]:
                raise ValueError("Logits parity failed")
            passed.add(size)
        except (
            OSError,
            RuntimeError,
            subprocess.CalledProcessError,
            ValueError,
        ) as error:
            emit(f"{size}/failure.json", {"stage": stage, "error": str(error)})
        finally:
            for log in (download_log, transcript, decode_log, llama_log):
                if log.exists():
                    emit(f"{size}/{log.name}", log.read_text()[-16000:])
            model.unlink(missing_ok=True)
    if set(sizes) != passed:
        raise SystemExit(
            f"Verification incomplete for {', '.join(sorted(set(sizes) - passed))}"
        )


def launch(destination, gpu, sizes, high_mem):
    root = Path(__file__).resolve().parents[1]
    revision = output(["git", "rev-parse", "HEAD"], cwd=root)
    files = [
        SCRIPT,
        "benchmarks/llama_logits.cpp",
        "generate.py",
        "qwenference",
        "pyproject.toml",
        "uv.lock",
    ]
    bundle = subprocess.check_output(
        ["git", "archive", "--format=tar.gz", revision, *files], cwd=root
    )
    destination.mkdir(parents=True, exist_ok=False)
    reproduce = ["python3", SCRIPT, "--gpu", gpu, "--output", str(destination)]
    if high_mem:
        reproduce.append("--high-mem")
    (destination / "command.json").write_text(
        json.dumps(
            {"command": reproduce + sizes, "qwenference_commit": revision}, indent=2
        )
        + "\n"
    )
    with tempfile.TemporaryDirectory(prefix="qwenference-colab-") as temp:
        with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as archive:
            archive.extract(SCRIPT, temp, filter="data")
        command = ["colab", "run", "--gpu", gpu, "--timeout", "10800"]
        if high_mem:
            command.append("--high-mem")
        command += [
            str(Path(temp) / SCRIPT),
            "--remote",
            revision,
            base64.b64encode(bundle).decode(),
            gpu,
            *sizes,
        ]
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process:
            assert process.stdout is not None
            with (destination / "colab.log").open("w") as log:
                for line in process.stdout:
                    if line.startswith(ARTIFACT):
                        artifact = json.loads(line.removeprefix(ARTIFACT))
                        name, value = artifact["name"], artifact["value"]
                        directory, slash, filename = name.rpartition("/")
                        if (slash and directory not in sizes) or not re.fullmatch(
                            r"[a-z-]+\.(json|log)", filename
                        ):
                            raise ValueError(f"Invalid artifact name: {name}")
                        path = destination / name
                        path.parent.mkdir(exist_ok=True)
                        path.write_text(
                            value
                            if isinstance(value, str)
                            else json.dumps(value, indent=2) + "\n"
                        )
                    else:
                        log.write(line)
                        log.flush()
                        print(line, end="", flush=True)
            if process.wait() != 0:
                raise SystemExit(process.returncode)
    for size in sizes:
        if not json.loads((destination / size / "parity.json").read_text())["passed"]:
            raise SystemExit(f"{size}: Logits parity failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--output", type=Path, help="Save artifacts in a new directory.")
    modes.add_argument("--remote", nargs="+", help=argparse.SUPPRESS)
    modes.add_argument("--decode", nargs=4, help=argparse.SUPPRESS)
    modes.add_argument("--compare", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--gpu", choices=("T4", "L4", "A100", "H100"))
    parser.add_argument(
        "--high-mem", action="store_true", help="Request a high-RAM VM."
    )
    parser.add_argument("sizes", nargs="*", metavar="{0.8B,2B,4B,9B,27B}")
    args = parser.parse_args()
    if args.output:
        if not args.gpu or not args.sizes or set(args.sizes) - CHECKPOINTS.keys():
            parser.error(
                "--output requires --gpu and at least one supported checkpoint size"
            )
        if len(set(args.sizes)) != len(args.sizes):
            parser.error("Checkpoint sizes must be unique")
        if "27B" in args.sizes and args.gpu != "H100":
            parser.error("The 27B run requires an 80 GB H100")
        launch(args.output, args.gpu, args.sizes, args.high_mem)
    elif args.remote:
        revision, bundle, gpu, *sizes = args.remote
        with tempfile.TemporaryDirectory(prefix="qwen-bf16-") as directory:
            remote(Path(directory), revision, bundle, gpu, sizes)
    elif args.decode:
        size, directory, model, device = args.decode
        decode(size, Path(directory), Path(model), device)
    else:
        compare(args.compare)


if __name__ == "__main__":
    main()

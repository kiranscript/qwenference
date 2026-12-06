"""Run a single-GPU Qwen3.8-27B Q4_K_M generation check with llama.cpp."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tarfile
import tempfile
from contextlib import nullcontext
from pathlib import Path

GGUF_REPO = "ggml-org/Qwen3.8-27B-GGUF"
GGUF_REVISION = "04022f64f79dd60cc01a1916a0021683f6bf5a06"
GGUF_FILE = "Qwen3.8-27B-Q4_K_M.gguf"
GGUF_SHA256 = "53c76c79094c8f908c185c12a7b341454be014f18bf43f140c4589890657c8cb"
LLAMA_RELEASE = "b12942"
LLAMA_COMMIT = "111f429748689473e3c7250278cb1e45e2b44892"
RELEASE_ASSET = f"llama-{LLAMA_RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz"
RELEASE_FILES = {
    RELEASE_ASSET: "5fa7b3b47d567d108207d60d19695a7077d38f380f1a7c58d8b5e5c5e37c7422",
    f"cudart-{RELEASE_ASSET}": "c45c8ae33174fb4bfbfa8dc094c2a8cfced2094b3ef7d9801300186b031dbe4c",
}
PROMPT = "A solar eclipse occurs when the Moon"
GPU_NAMES = {"L4": "L4", "A100": "A100", "G4": "RTX PRO 6000", "T4": "T4"}


def command_output(*args, **kwargs):
    return subprocess.check_output(
        args, text=True, stderr=subprocess.STDOUT, **kwargs
    ).strip()


def verified_download(url, path, expected_sha256):
    if not path.is_file():
        print(f"Downloading {path.name}", flush=True)
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "-o", str(path), url], check=True
        )
    print(f"Verifying {path.name}", flush=True)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {path.name}: {digest}")


def prepare_llama(work):
    for filename, digest in RELEASE_FILES.items():
        asset = work / filename
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE}/{filename}"
        verified_download(url, asset, digest)
        with tarfile.open(asset, "r:gz") as archive:
            archive.extractall(work, filter="data")
    (binary,) = work.rglob("llama-completion")
    libraries = sorted({str(path.parent) for path in work.rglob("lib*.so*")})
    if os.environ.get("LD_LIBRARY_PATH"):
        libraries.append(os.environ["LD_LIBRARY_PATH"])
    env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(libraries)}
    version = command_output(str(binary), "--version", env=env)
    if LLAMA_COMMIT[:7] not in version or LLAMA_RELEASE[1:] not in version:
        raise RuntimeError(f"Unexpected llama.cpp release: {version}")
    return binary, env, version


def generation_command(binary, model, gpu_layers, max_tokens):
    return [
        str(binary),
        "-m",
        model.name,
        "-p",
        PROMPT,
        "-n",
        str(max_tokens),
        "-c",
        "512",
        "-ngl",
        gpu_layers,
        "-fit",
        "off",
        "-no-cnv",
        "--temp",
        "0",
        "--log-verbosity",
        "4",
        "--simple-io",
    ]


def generate(command, env, work, gpu_layers):
    stdout, stderr = work / "transcript.txt", work / "llama.log"
    with (
        stdout.open("w") as transcript,
        stderr.open("w") as log,
        tempfile.TemporaryFile() as samples,
    ):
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
            result = subprocess.run(
                command,
                cwd=work,
                env=env,
                stdout=transcript,
                stderr=log,
                check=False,
            )
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        peaks = [int(line) for line in samples if line.strip().isdigit()]
    log = stderr.read_text()
    transcript = stdout.read_text().strip()
    print("\n" + transcript, flush=True)
    offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if not offload:
        raise RuntimeError(
            f"GPU layer placement is missing (exit {result.returncode}):\n{log[-8000:]}"
        )
    actual, total = map(int, offload.groups())
    target = total if gpu_layers == "all" else min(int(gpu_layers), total)
    if result.returncode or actual < target or actual == 0:
        raise RuntimeError(
            f"Generation or requested offload failed (exit {result.returncode}):\n{log[-8000:]}"
        )
    count = re.search(r"eval time.*?/\s*(\d+) runs", log)
    if (
        not transcript.startswith(PROMPT)
        or len(transcript) <= len(PROMPT)
        or count is None
    ):
        raise RuntimeError(f"Missing generation evidence:\n{log[-8000:]}")
    return {
        "command": [Path(command[0]).name, *command[1:]],
        "transcript": transcript,
        "layers_offloaded": actual,
        "layers_offloadable": total,
        "decode_evaluations": int(count[1]),
        "peak_device_mib": max(peaks),
        "vram_sample_interval_ms": 100,
        "llama_log": log[-12000:],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-gpu", required=True, choices=GPU_NAMES)
    parser.add_argument(
        "--gpu-layers", default="all", help="Layer count to offload or 'all'."
    )
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--work-dir", type=Path, help="Reuse verified downloads in this directory."
    )
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 500:
        parser.error("--max-tokens must be between 1 and 500 for the 512-token context")
    gpu_layers = args.gpu_layers
    if gpu_layers != "all" and (
        not gpu_layers.isascii() or not gpu_layers.isdecimal() or int(gpu_layers) < 1
    ):
        parser.error("--gpu-layers must be a positive integer or 'all'")
    gpu = command_output(
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    )
    if "\n" in gpu or GPU_NAMES[args.expected_gpu] not in gpu.split(",")[0]:
        raise RuntimeError(f"Expected one {args.expected_gpu}, got {gpu}")
    name, total_mib, driver, capability = gpu.split(", ")
    print(f"Running on {name} with {total_mib} MiB VRAM", flush=True)
    directory = (
        nullcontext(args.work_dir)
        if args.work_dir
        else tempfile.TemporaryDirectory(prefix="qwen-q4km-")
    )
    with directory as location:
        work = Path(location).resolve()
        work.mkdir(parents=True, exist_ok=True)
        binary, env, version = prepare_llama(work)
        model = work / GGUF_FILE
        command = generation_command(binary, model, gpu_layers, args.max_tokens)
        command_output(*command, "--help", cwd=work, env=env)
        verified_download(
            f"https://huggingface.co/{GGUF_REPO}/resolve/{GGUF_REVISION}/{GGUF_FILE}",
            model,
            GGUF_SHA256,
        )
        print(f"Starting greedy generation with --gpu-layers {gpu_layers}", flush=True)
        result = generate(command, env, work, gpu_layers)
        result.update(
            {
                "checkpoint": {
                    "repo": GGUF_REPO,
                    "revision": GGUF_REVISION,
                    "file": GGUF_FILE,
                    "bytes": model.stat().st_size,
                    "sha256": GGUF_SHA256,
                },
                "llama_cpp": {
                    "release": LLAMA_RELEASE,
                    "commit": LLAMA_COMMIT,
                    "version": version,
                    "release_assets_sha256": RELEASE_FILES,
                },
                "gpu": {
                    "name": name,
                    "total_mib": int(total_mib),
                    "driver": driver,
                    "compute_capability": capability,
                },
                "speculation": False,
            }
        )
        print("QWENFERENCE_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

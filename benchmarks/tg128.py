"""Run issue #26's BF16 tg128 cell on a fresh Colab T4."""

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid

CELL = {
    "checkpoint": "Qwen3.5-0.8B",
    "format": "BF16",
    "gpu": "T4",
    "batch_size": 1,
    "n_prompt": 0,
    "n_gen": 128,
    "n_depth": 0,
    "repetitions": 5,
    "file": {
        "repo": "ggml-org/Qwen3.5-0.8B-GGUF",
        "revision": "1c0b5292de5ccd62235595d1557c0d70d46c3d9d",
        "name": "Qwen3.5-0.8B-BF16.gguf",
        "sha256": "1ca0d083937afb71f6d8b21b509e99ffa03d16a9d94ac949dbdd75240357d4de",
    },
    "llama_cpp_commit": "111f429748689473e3c7250278cb1e45e2b44892",
}
ARTIFACT = "QWENFERENCE_ARTIFACT "
GPU_FIELDS = "name,uuid,driver_version,compute_cap"
TELEMETRY_FIELDS = (
    "timestamp,clocks.current.sm,clocks.current.memory,power.draw,"
    "temperature.gpu,clocks_event_reasons.active"
)


def output(command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def logged(command, log, **kwargs):
    with log.open("a") as file:
        file.write(f"$ {shlex.join(command)}\n")
        file.flush()
        subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, check=True, **kwargs)


def emit(name, value):
    print(ARTIFACT + json.dumps({"name": name, "value": value}, allow_nan=False), flush=True)


def prepare(work, session, revision, build_log):
    gpu = output(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader"])
    name, gpu_uuid, driver, capability = gpu.split(", ")
    if name not in ("Tesla T4", "NVIDIA T4", "T4") or capability != "7.5":
        raise RuntimeError(f"Expected one T4, got {gpu}")
    file = CELL["file"]
    model = work / file["name"]
    url = f"https://huggingface.co/{file['repo']}/resolve/{file['revision']}/{file['name']}"
    print("Downloading and verifying the pinned BF16 GGUF", flush=True)
    logged(["curl", "-fLsS", "--retry", "3", "-o", str(model), url], build_log)
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != file["sha256"]:
        raise RuntimeError(f"BF16 SHA-256 mismatch: {digest}")

    source = work / "llama.cpp"
    source.mkdir()
    commit = CELL["llama_cpp_commit"]
    for args in (
        ["init", "-q"],
        ["fetch", "-q", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", commit],
        ["checkout", "-q", "--detach", "FETCH_HEAD"],
    ):
        logged(["git", *args], build_log, cwd=source)
    if output(["git", "rev-parse", "HEAD"], cwd=source) != commit:
        raise RuntimeError("llama.cpp checkout differs from pin")
    build = work / "build"
    options = ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={capability.replace('.', '')}"]
    nvcc = output(["nvcc", "--version"])
    print(f"Building llama-bench at {commit[:7]} for sm_75", flush=True)
    start = time.monotonic()
    logged(["cmake", "-S", str(source), "-B", str(build), *options], build_log)
    logged(
        ["cmake", "--build", str(build), "--target", "llama-bench", "--parallel", "2"],
        build_log,
    )
    emit("session.json", {
        "cell": CELL,
        "session": session,
        "setup_completed_utc": dt.datetime.now(dt.UTC).isoformat(),
        "vm_hostname": os.uname().nodename,
        "vm_os": Path("/etc/os-release").read_text(),
        "colab_image": {
            key: os.environ.get(key)
            for key in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "COLAB_KERNEL_VERSION")
        },
        "gpu": {"name": name, "uuid": gpu_uuid, "driver": driver, "compute_capability": capability},
        "gpu_system": output(["nvidia-smi"]),
        "model_sha256": digest,
        "qwenference_commit": revision,
        "llama_cpp": {
            "commit": commit,
            "cmake_options": options,
            "nvcc": nvcc,
            "build_seconds": time.monotonic() - start,
        },
    })
    return model, build / "bin" / "llama-bench"


def measured(command, work, name):
    stdout, stderr, telemetry = (work / f"{name}.{suffix}" for suffix in ("json", "log", "csv"))
    print(f"Running {name}", flush=True)
    try:
        with stdout.open("w") as out, stderr.open("w") as err, telemetry.open("w") as csv:
            monitor = subprocess.Popen(
                ["nvidia-smi", f"--query-gpu={TELEMETRY_FIELDS}", "--format=csv", "-lms", "250"],
                stdout=csv,
                stderr=err,
            )
            try:
                subprocess.run(command, stdout=out, stderr=err, check=True)
            finally:
                monitor.terminate()
                monitor.wait()
    finally:
        emit(stderr.name, stderr.read_text())
        emit(telemetry.name, telemetry.read_text())
    result = json.loads(stdout.read_text())
    emit(stdout.name, result)
    return result


def baseline(binary, model, work, name):
    # Only select the cell and output format. Verbose logging exposes the resolved
    # GPU offload and flash attention choices that the JSON prints as auto.
    flags = [
        "-m", str(model), "-p", str(CELL["n_prompt"]), "-n", str(CELL["n_gen"]),
        "-d", str(CELL["n_depth"]), "-o", "json", "-v",
    ]
    emit(f"{name}-command.json", [str(binary), *flags])
    return measured([str(binary), *flags], work, name)


def remote(session, revision):
    with tempfile.TemporaryDirectory(prefix="qwenference-") as directory:
        work = Path(directory)
        build_log = work / "build.log"
        try:
            model, binary = prepare(work, session, revision, build_log)
            baseline(binary, model, work, "llama-bench")
        except subprocess.CalledProcessError:
            if build_log.exists():
                print(build_log.read_text()[-12000:], flush=True)
            raise


def launch(destination, session):
    root = Path(__file__).resolve().parents[1]
    revision = output(["git", "rev-parse", "HEAD"], cwd=root)
    # colab run uploads a single script. Export the committed bytes so the
    # recorded revision always describes the code running on the VM.
    source = output(["git", "show", f"{revision}:benchmarks/tg128.py"], cwd=root)
    destination.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="qwenference-colab-") as directory:
        script = Path(directory) / "tg128.py"
        script.write_text(source + "\n")
        command = [
            "colab", "run", "--gpu", CELL["gpu"], "--session", session,
            "--timeout", "7200", str(script), "--remote", session, revision,
        ]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
            assert process.stdout is not None
            for line in process.stdout:
                if line.startswith(ARTIFACT):
                    artifact = json.loads(line.removeprefix(ARTIFACT))
                    name, value = artifact["name"], artifact["value"]
                    if not re.fullmatch(r"[A-Za-z0-9_-]+\.(json|log|csv)", name):
                        raise ValueError(f"Invalid artifact name: {name}")
                    contents = value if isinstance(value, str) else json.dumps(value, indent=2) + "\n"
                    (destination / name).write_text(contents)
                else:
                    print(line, end="", flush=True)
            if process.wait() != 0:
                raise SystemExit(process.returncode)
    if not (destination / "llama-bench.json").is_file():
        raise RuntimeError("Colab returned without llama-bench results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", nargs=2, metavar=("SESSION", "REVISION"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.remote:
        remote(*args.remote)
    elif args.output:
        launch(args.output, f"qwen-tg128-{uuid.uuid4().hex[:8]}")
    else:
        parser.error("--output is required when launching locally")


if __name__ == "__main__":
    main()

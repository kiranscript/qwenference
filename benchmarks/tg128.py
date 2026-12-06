"""Run issue #26's BF16 tg128 cell on a fresh Colab T4."""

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
import time
import uuid
from pathlib import Path
from statistics import median

LLAMA_CPP_COMMIT = "111f429748689473e3c7250278cb1e45e2b44892"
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
    "llama_cpp_commit": LLAMA_CPP_COMMIT,
}
ARTIFACT = "QWENFERENCE_ARTIFACT "
GPU_FIELDS = "name,uuid,driver_version,compute_cap"
TELEMETRY_FIELDS = (
    "timestamp,clocks.current.sm,clocks.current.memory,power.draw,"
    "temperature.gpu,clocks_event_reasons.active"
)
RUN_ORDER = ["llama-bench", "eager", "eager", "llama-bench"] * 2 + [
    "llama-bench",
    "eager",
]
COOLDOWN_SECONDS = 10


def output(command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def logged(command, log, *, progress=False, **kwargs):
    with log.open("a") as file:
        file.write(f"$ {shlex.join(command)}\n")
        file.flush()
        if progress:
            with subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                **kwargs,
            ) as process:
                assert process.stdout is not None
                next_update = 0.0
                for line in process.stdout:
                    file.write(line)
                    if (
                        line.lstrip().startswith("[")
                        and time.monotonic() >= next_update
                    ):
                        print(line.strip(), flush=True)
                        file.flush()
                        next_update = time.monotonic() + 90
                if process.wait() != 0:
                    raise subprocess.CalledProcessError(process.returncode, command)
            return
        subprocess.run(
            command, stdout=file, stderr=subprocess.STDOUT, check=True, **kwargs
        )


def emit(name, value):
    print(
        ARTIFACT + json.dumps({"name": name, "value": value}, allow_nan=False),
        flush=True,
    )


def prepare(work, session, revision, build_log, *, candidate_only=False):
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

    nvcc = output(["nvcc", "--version"])
    binary, baseline_build = (None, None)
    if not candidate_only:
        binary, baseline_build = build_llama(work, capability, nvcc, build_log)
    emit(
        "session.json",
        {
            "cell": CELL,
            "session": session,
            "setup_completed_utc": dt.datetime.now(dt.UTC).isoformat(),
            "vm_hostname": os.uname().nodename,
            "vm_os": Path("/etc/os-release").read_text(),
            "colab_image": {
                key: os.environ.get(key)
                for key in (
                    "COLAB_RELEASE_TAG",
                    "COLAB_BACKEND_VERSION",
                    "COLAB_KERNEL_VERSION",
                )
            },
            "gpu": {
                "name": name,
                "uuid": gpu_uuid,
                "driver": driver,
                "compute_capability": capability,
            },
            "gpu_system": output(["nvidia-smi"]),
            "model_sha256": digest,
            "qwenference_commit": revision,
            "nvcc": nvcc,
            "llama_cpp": baseline_build,
        },
    )
    return model, binary


def build_llama(
    work,
    capability,
    nvcc,
    build_log,
    *,
    commit=LLAMA_CPP_COMMIT,
    ninja=None,
    perplexity=False,
):
    source = work / "llama.cpp"
    source.mkdir()
    for args in (
        ["init", "-q"],
        [
            "fetch",
            "-q",
            "--depth",
            "1",
            "https://github.com/ggml-org/llama.cpp.git",
            commit,
        ],
        ["checkout", "-q", "--detach", "FETCH_HEAD"],
    ):
        logged(["git", *args], build_log, cwd=source)
    if output(["git", "rev-parse", "HEAD"], cwd=source) != commit:
        raise RuntimeError("llama.cpp checkout differs from pin")
    build = work / "build"
    options = [
        "-DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={capability.replace('.', '')}",
    ]
    if ninja is not None:
        options.extend(["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}"])
    jobs = min(4, len(os.sched_getaffinity(0)))
    print(
        f"Building llama-bench at {commit[:7]} for sm_{capability.replace('.', '')} "
        f"with {jobs} jobs",
        flush=True,
    )
    start = time.monotonic()
    targets = ["llama-bench", "llama-perplexity"] if perplexity else ["llama-bench"]
    logged(["cmake", "-S", str(source), "-B", str(build), *options], build_log)
    logged(
        [
            "cmake",
            "--build",
            str(build),
            "--target",
            *targets,
            "--parallel",
            str(jobs),
        ],
        build_log,
        progress=True,
    )
    return build / "bin" / "llama-bench", {
        "commit": commit,
        "cmake_options": options,
        "targets": targets,
        "nvcc": nvcc,
        "build_jobs": jobs,
        "build_seconds": time.monotonic() - start,
    }


def measured(command, work, name, *, prefix="", **kwargs):
    stdout, stderr, telemetry = (
        work / f"{name}.{suffix}" for suffix in ("json", "log", "csv")
    )
    emit(f"{prefix}{name}-command.json", command)
    print(f"Running {prefix}{name}", flush=True)
    try:
        with (
            stdout.open("w") as out,
            stderr.open("w") as err,
            telemetry.open("w") as csv,
        ):
            monitor = subprocess.Popen(
                [
                    "nvidia-smi",
                    f"--query-gpu={TELEMETRY_FIELDS}",
                    "--format=csv",
                    "-lms",
                    "250",
                ],
                stdout=csv,
                stderr=err,
            )
            try:
                subprocess.run(command, stdout=out, stderr=err, check=True, **kwargs)
            finally:
                monitor_exited = monitor.poll() is not None
                if not monitor_exited:
                    monitor.terminate()
                monitor.wait()
    finally:
        emit(prefix + stderr.name, stderr.read_text())
        emit(prefix + telemetry.name, telemetry.read_text())
    result = json.loads(stdout.read_text())
    emit(prefix + stdout.name, result)
    if monitor_exited or len(telemetry.read_text().splitlines()) < 2:
        raise RuntimeError(f"Missing continuous GPU telemetry for {name}")
    return result


def baseline_command(binary, model):
    return [
        str(binary),
        "-m",
        str(model),
        "-p",
        str(CELL["n_prompt"]),
        "-n",
        str(CELL["n_gen"]),
        "-d",
        str(CELL["n_depth"]),
        "-o",
        "json",
    ]


def baseline(binary, model, work, name):
    return measured(baseline_command(binary, model), work, name)


def baseline_resolution(binary, model, work, *, prefix=""):
    # Probe the same context shape with verbose logging outside the reported runs.
    command = [*baseline_command(binary, model), "-v", "-r", "1"]
    path = work / "llama-bench-resolution.log"
    try:
        with path.open("w") as log:
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=log, check=True)
    finally:
        log = path.read_text()
        emit(prefix + path.name, log)
    offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    flash = re.search(
        r"resolve_fused_ops: Flash Attention (enabled|not supported, set to disabled)",
        log,
    )
    context = {
        key: int(value)
        for key, value in re.findall(
            r"llama_context: (n_ctx|n_batch|n_ubatch)\s*= (\d+)", log
        )
    }
    if offload is None or flash is None or len(context) != 3:
        raise RuntimeError(
            "Cannot resolve llama-bench GPU offload, flash attention, or context sizes"
        )
    resolved = {
        "command": command,
        "gpu_layers": int(offload[1]),
        "total_offloadable_layers": int(offload[2]),
        "flash_attention": flash[1] == "enabled",
        **context,
    }
    emit(prefix + "llama-bench-resolved.json", resolved)
    return resolved


def install(work, bundle, *, candidate_only=False):
    project = work / "project"
    project.mkdir()
    with tarfile.open(
        fileobj=io.BytesIO(base64.b64decode(bundle)), mode="r:gz"
    ) as archive:
        archive.extractall(project, filter="data")
    log = work / "install.log"
    try:
        print("Installing locked CUDA and parity dependencies", flush=True)
        logged([sys.executable, "-m", "pip", "install", "uv==0.12.3"], log)
        logged(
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
                "test" if candidate_only else "parity",
            ],
            log,
            cwd=project,
        )
    finally:
        emit("install.log", log.read_text())
    return project


def paired_row(runs, parity, variant="eager"):
    if not parity["passed"]:
        raise ValueError("A paired result requires passing logits parity")
    llama_rate = median(row["avg_ts"] for row in runs["llama-bench"])
    engine_rate = median(row["avg_ts"] for row in runs[variant])
    name = variant.replace("-", "_")
    return {
        "label": "preliminary, single session",
        "llama_cpp_tokens_per_second": llama_rate,
        f"{name}_tokens_per_second": engine_rate,
        f"{name}_over_llama_cpp": engine_rate / llama_rate,
    }


def cuda_environment(python):
    return os.environ | {
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "OMP_NUM_THREADS": "2",
        "PATH": f"{python.parent}{os.pathsep}{os.environ['PATH']}",
    }


def paired(work, project, model, binary, revision, *, variant="eager"):
    python = project / ".venv" / "bin" / "python"
    eager = [str(python), "-m", "benchmarks.eager"]
    env = cuda_environment(python)
    flags = [] if variant == "eager" else [f"--{variant}"]
    print(f"Checking {variant} logits against the FP32 reference", flush=True)
    parity_log = work / "parity.log"
    try:
        with parity_log.open("w") as log:
            parity = json.loads(
                output(
                    [*eager, "parity", str(model), revision, *flags],
                    cwd=project,
                    env=env,
                    stderr=log,
                )
            )
        emit("parity.json", parity)
    finally:
        emit("parity.log", parity_log.read_text())
    if not parity["passed"]:
        raise RuntimeError(f"Logits parity failed: {parity}")

    baseline_resolution(binary, model, work)
    runs = {"llama-bench": [], variant: []}
    order = [variant if engine == "eager" else engine for engine in RUN_ORDER]
    emit("run-order.json", {"engines": order, "cooldown_seconds": COOLDOWN_SECONDS})
    for index, engine in enumerate(order, start=1):
        time.sleep(COOLDOWN_SECONDS)
        name = f"{index:02d}-{engine}"
        if engine == "llama-bench":
            result = baseline(binary, model, work, name)
        else:
            command = [*eager, "measure", str(model), revision, *flags]
            result = measured(command, work, name, cwd=project, env=env)
        [row] = result
        if any(row[key] != CELL[key] for key in ("n_gen", "n_prompt", "n_depth")):
            raise ValueError(f"Unexpected benchmark cell from {name}")
        if len(row["samples_ns"]) != CELL["repetitions"]:
            raise ValueError(f"Unexpected repetition count from {name}")
        runs[engine].append(row)
    emit("paired.json", paired_row(runs, parity, variant))


def candidate(work, project, model, revision, *, variant):
    python = project / ".venv" / "bin" / "python"
    run_options = {"cwd": project, "env": cuda_environment(python)}
    test_log = work / "kernel-tests.log"
    try:
        logged(
            [
                str(python),
                "-m",
                "pytest",
                "-q",
                "tests/test_cuda_matvec.py",
                "tests/test_cuda_attention.py",
                "tests/test_cuda_norm.py",
                "tests/test_smoke.py",
            ],
            test_log,
            **run_options,
        )
    finally:
        emit(test_log.name, test_log.read_text())
    eager = [str(python), "-m", "benchmarks.eager"]
    native_flags = [f"--{variant}"]
    parity = measured(
        [*eager, "parity", str(model), revision, *native_flags],
        work,
        "native-parity",
        **run_options,
    )
    if not parity["passed"]:
        raise RuntimeError(f"{variant} logits parity failed: {parity}")
    report = measured(
        [
            str(python),
            "-m",
            "benchmarks.profile_head",
            str(model),
            *(native_flags if variant != "native-head" else []),
        ],
        work,
        "head-profile",
        **run_options,
    )
    control = "eager"
    rates = {control: [], variant: []}
    for index, engine in enumerate((control, variant, variant, control), 1):
        time.sleep(COOLDOWN_SECONDS)
        flags = [f"--{engine}"] if engine != "eager" else []
        [row] = measured(
            [*eager, "measure", str(model), revision, *flags],
            work,
            f"{index:02d}-{engine}",
            **run_options,
        )
        rates[engine].append(row["avg_ts"])
    emit(
        "candidate.json",
        {
            "head_median_ms": report["head_median_ms"],
            f"{control.replace('-', '_')}_tokens_per_second": median(rates[control]),
            f"{variant.replace('-', '_')}_tokens_per_second": median(rates[variant]),
            "parity_passed": parity["passed"],
        },
    )


def remote(session, revision, bundle=None, *, candidate_only=False, variant="eager"):
    with tempfile.TemporaryDirectory(prefix="qwenference-") as directory:
        work = Path(directory)
        build_log = work / "build.log"
        try:
            project = (
                install(work, bundle, candidate_only=candidate_only) if bundle else None
            )
            model, binary = prepare(
                work, session, revision, build_log, candidate_only=candidate_only
            )
            if candidate_only:
                assert project is not None
                candidate(work, project, model, revision, variant=variant)
                return
            assert binary is not None
            baseline(binary, model, work, "llama-bench")
            if project is not None:
                paired(work, project, model, binary, revision, variant=variant)
            else:
                baseline_resolution(binary, model, work)
        except subprocess.CalledProcessError:
            if build_log.exists():
                print(build_log.read_text()[-12000:], flush=True)
            raise


def launch(destination, session, baseline_only, candidate_only, variant):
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
            "colab",
            "run",
            "--gpu",
            CELL["gpu"],
            "--session",
            session,
            "--timeout",
            "7200",
            str(script),
            "--remote",
            session,
            revision,
        ]
        if not baseline_only:
            bundle = subprocess.check_output(
                [
                    "git",
                    "archive",
                    "--format=tar.gz",
                    revision,
                    "benchmarks/eager.py",
                    "benchmarks/profile_head.py",
                    "benchmarks/tg128.py",
                    "generate.py",
                    "pyproject.toml",
                    "qwenference",
                    "tests/test_cuda_matvec.py",
                    "tests/test_cuda_attention.py",
                    "tests/test_cuda_norm.py",
                    "tests/test_smoke.py",
                    "uv.lock",
                ],
                cwd=root,
            )
            command.extend(["--bundle", base64.b64encode(bundle).decode()])
        if candidate_only:
            command.append("--candidate-only")
        if variant in ("native-projections", "graph", "fused-graph"):
            command.append(f"--{variant}")
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
            assert process.stdout is not None
            for line in process.stdout:
                if line.startswith(ARTIFACT):
                    artifact = json.loads(line.removeprefix(ARTIFACT))
                    name, value = artifact["name"], artifact["value"]
                    if not re.fullmatch(r"[A-Za-z0-9_-]+\.(json|log|csv)", name):
                        raise ValueError(f"Invalid artifact name: {name}")
                    contents = (
                        value
                        if isinstance(value, str)
                        else json.dumps(value, indent=2) + "\n"
                    )
                    (destination / name).write_text(contents)
                else:
                    print(line, end="", flush=True)
            if process.wait() != 0:
                raise SystemExit(process.returncode)
    expected = (
        "candidate.json"
        if candidate_only
        else "llama-bench.json"
        if baseline_only
        else "paired.json"
    )
    if not (destination / expected).is_file():
        raise RuntimeError(f"Colab returned without {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", nargs=2, metavar=("SESSION", "REVISION"))
    parser.add_argument("--bundle", help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--baseline-only", action="store_true")
    modes.add_argument("--candidate-only", action="store_true")
    kernels = parser.add_mutually_exclusive_group()
    kernels.add_argument("--native-projections", action="store_true")
    kernels.add_argument("--graph", action="store_true")
    kernels.add_argument("--fused-graph", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    variant = (
        "fused-graph"
        if args.fused_graph
        else "graph"
        if args.graph
        else "native-projections"
        if args.native_projections
        else "native-head"
        if args.candidate_only
        else "eager"
    )
    if args.baseline_only and variant != "eager":
        parser.error(f"--{variant} requires a qwenference run")
    if args.remote:
        session, revision = args.remote
        remote(
            session,
            revision,
            args.bundle,
            candidate_only=args.candidate_only,
            variant=variant,
        )
    elif args.output:
        launch(
            args.output,
            f"qwen-tg128-{uuid.uuid4().hex[:8]}",
            args.baseline_only,
            args.candidate_only,
            variant,
        )
    else:
        parser.error("--output is required when launching locally")


if __name__ == "__main__":
    main()

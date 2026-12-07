"""Run the pinned four-cell BF16 tg128 grid on one fresh Colab A100."""

import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

SCRIPT = "benchmarks/bf16_tg128.py"
GRID = "benchmarks/results/tg128-bf16-a100/grid.json"
ARTIFACT = "QWENFERENCE_ARTIFACT "


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_cell(work, project, binary, logits, grid, size, env):
    from benchmarks.tg128 import (
        RUN_ORDER,
        baseline_command,
        baseline_resolution,
        emit,
        logged,
        measured,
        output,
    )

    work.mkdir()
    prefix = size + "/"
    pin = grid["cells"][size]
    model = work / pin["file"]
    python = str(project / ".venv/bin/python")
    gen_check = [python, "-m", "benchmarks.bf16_generation"]
    release_check = [python, "-m", "benchmarks.bf16_benchmark_parity"]
    eager = [python, "-m", "benchmarks.eager"]
    options = {"cwd": project, "env": env}
    stage = "download and verify GGUF"

    try:
        print(f"{size}: {stage}", flush=True)
        url = f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{pin['file']}"
        logged(
            ["curl", "-fLsS", "--retry", "3", "-o", str(model), url],
            work / "download.log",
        )
        with model.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != pin["sha256"]:
            raise ValueError(f"BF16 SHA-256 mismatch: {digest}")
        emit(prefix + "checkpoint.json", {**pin, "sha256": digest})

        stage = "same-file logits and CUDA graph parity"
        print(f"{size}: {stage}", flush=True)
        logged(
            [*gen_check, "--decode", size, str(work), str(model), "cuda"],
            work / "qwenference-parity.log",
            **options,
        )
        reference_log = work / "llama-parity.log"
        logged(
            [
                str(logits),
                str(model),
                str(work / "tokens.txt"),
                str(work / "llama.f32"),
            ],
            reference_log,
            cwd=project,
            env=env | {"NVIDIA_TF32_OVERRIDE": "0"},
        )
        log = reference_log.read_text()
        layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
        vocab = re.search(r"llama-logits: vocabulary (\d+), add_bos 0", log)
        if not layers or layers[1] != layers[2] or int(layers[1]) == 0:
            raise ValueError("llama.cpp parity probe did not fully offload the model")
        if not vocab:
            raise ValueError("Expected a vocabulary without automatic BOS insertion")
        logged(
            [*gen_check, "--compare", str(work)],
            work / "qwenference-parity.log",
            **options,
        )
        parity = json.loads((work / "parity.json").read_text())
        emit(prefix + "parity.json", parity)
        if not parity["passed"]:
            raise ValueError("Same-file logits or CUDA graph parity failed")

        def parity_check(mode):
            command = [
                *release_check,
                mode,
                str(work),
                str(model),
                str(project / GRID),
            ]
            emit(prefix + f"parity-{mode}-command.json", command)
            with (work / "release-parity.log").open("a") as log:
                return json.loads(output(command, stderr=log, **options))

        stage = "CUDA graph parity at the ADR context depths"
        print(f"{size}: {stage}", flush=True)
        graph = parity_check("graph")
        emit(prefix + "graph-depths.json", graph)
        if not graph["passed"]:
            raise ValueError("CUDA graph depth parity failed")

        if size == grid["parity"]["corpus_checkpoint"]:
            config = grid["parity"]
            parity_env = env | {"NVIDIA_TF32_OVERRIDE": "0"}
            parity_options = {"cwd": project, "env": parity_env}
            stage = "save BF16 corpus log probabilities with llama-perplexity"
            text = work / "corpus.txt"
            text.write_text(
                "\n\n".join(
                    (project / name).read_text() for name in config["corpus_files"]
                )
            )
            perplexity = [
                str(binary.with_name("llama-perplexity")),
                "-m",
                str(model),
                "-c",
                str(config["corpus_chunk_size"]),
                "-b",
                "1",
                "-ub",
                "1",
            ]
            dump_log = work / "llama-perplexity-dump.log"
            logged(
                [
                    *perplexity,
                    "--file",
                    str(text),
                    "--chunks",
                    str(config["corpus_chunks"]),
                    "--kl-divergence-base",
                    str(work / "llama-bf16.kld"),
                ],
                dump_log,
                **parity_options,
            )
            stage = "FP32 reference corpus KLD"
            print(f"{size}: {stage}", flush=True)
            corpus = parity_check("corpus")
            write_json(work / "corpus.json", corpus)
            emit(prefix + "corpus.json", corpus)
            token_ids = [
                list(map(int, line.split()))
                for line in (work / "corpus-tokens.txt").read_text().splitlines()
            ]
            emit(prefix + "corpus-tokens.json", token_ids)
            stage = "validate the corpus scorer against llama-perplexity"
            probe_log = work / "corpus-llama.log"
            logged(
                [
                    str(logits),
                    str(model),
                    str(work / "corpus-tokens.txt"),
                    str(work / "corpus-llama.f32"),
                ],
                probe_log,
                **parity_options,
            )
            score_log = work / "llama-perplexity.log"
            logged(
                [
                    *perplexity,
                    "--kl-divergence",
                    "--kl-divergence-base",
                    str(work / "transformers-fp32.kld"),
                ],
                score_log,
                **parity_options,
            )
            for log_path in (dump_log, probe_log, score_log):
                offload = re.search(
                    r"offloaded (\d+)/(\d+) layers to GPU", log_path.read_text()
                )
                if not offload or offload[1] != offload[2] or int(offload[1]) == 0:
                    raise ValueError(
                        f"Corpus parity did not fully offload the model in {log_path.name}"
                    )
            tier3 = parity_check("compare-llama")
            write_json(work / "tier3.json", tier3)
            emit(prefix + "tier3.json", tier3)
            if not tier3["passed"]:
                raise ValueError("Corpus KLD or Python scorer parity failed")

        stage = "resolve default llama-bench offload and FlashAttention"
        print(f"{size}: {stage}", flush=True)
        defaults = baseline_resolution(binary, model, work, prefix=prefix)
        if (
            defaults["gpu_layers"] != defaults["total_offloadable_layers"]
            or defaults["gpu_layers"] <= 0
        ):
            raise ValueError("Default llama-bench did not fully offload the model")

        engines = [
            "fused-graph" if engine == "eager" else engine for engine in RUN_ORDER
        ]
        emit(
            prefix + "run-order.json",
            {
                "engines": engines,
                "cooldown_seconds": grid["cooldown_seconds"],
                "speculation": False,
                "token_stream": {
                    "glibc_rand_seed": 1,
                    "vocabulary": int(vocab[1]),
                    "add_bos": False,
                },
            },
        )
        commands = {
            "llama-bench": baseline_command(binary, model),
            "fused-graph": [
                *eager,
                "measure",
                str(model),
                grid["qwenference_commit"],
                "--fused-graph",
                "--vocabulary",
                vocab[1],
            ],
        }
        for index, engine in enumerate(engines, start=1):
            name = f"{index:02d}-{engine}"
            stage = f"time {name}"
            time.sleep(grid["cooldown_seconds"])
            [row] = measured(commands[engine], work, name, prefix=prefix, **options)
            if any(
                row[key] != grid["workload"][key]
                for key in ("n_prompt", "n_gen", "n_depth")
            ):
                raise ValueError(f"Unexpected workload from {name}")
            if len(row["samples_ns"]) != grid["repetitions"]:
                raise ValueError(f"Unexpected repetition count from {name}")
            commit = grid[
                "llama_cpp_commit" if engine == "llama-bench" else "qwenference_commit"
            ]
            if len(row["build_commit"]) < 7 or not commit.startswith(
                row["build_commit"]
            ):
                raise ValueError(f"Unexpected engine revision from {name}")
        emit(prefix + "status.json", {"status": "complete"})
        return True
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        emit(
            prefix + "status.json",
            {"status": "blocked", "stage": stage, "reason": str(error)},
        )
        print(f"{size}: blocked during {stage}: {error}", flush=True)
        return False
    finally:
        for name in (
            "download.log",
            "qwenference-parity.log",
            "llama-parity.log",
            "release-parity.log",
            "corpus-llama.log",
            "llama-perplexity-dump.log",
            "llama-perplexity.log",
        ):
            path = work / name
            if path.is_file():
                emit(prefix + name, path.read_text())
        for path in (
            model,
            work / "qwenference.npy",
            work / "llama.f32",
            work / "corpus-llama.f32",
            work / "llama-bf16.kld",
            work / "transformers-fp32.kld",
        ):
            path.unlink(missing_ok=True)


def remote(work, bundle, revision, session):
    project = work / "project"
    with tarfile.open(
        fileobj=io.BytesIO(base64.b64decode(bundle)), mode="r:gz"
    ) as archive:
        archive.extractall(project, filter="data")
    sys.path.insert(0, str(project))

    from benchmarks.tg128 import build_llama, cuda_environment, emit, logged, output

    grid = json.loads((project / GRID).read_text())
    build_log = work / "build.log"
    install_log = work / "install.log"
    stage = "verify single 40 GB A100"
    try:
        query = "name,memory.total,uuid,driver_version,compute_cap"
        gpu = output(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
        )
        rows = gpu.splitlines()
        if len(rows) != 1:
            raise ValueError(f"Expected a single A100, got {gpu}")
        name, memory, gpu_uuid, driver, capability = rows[0].split(", ")
        if (
            "A100" not in name
            or "40GB" not in name
            or not 39500 <= int(memory) <= 41000
            or capability != "8.0"
        ):
            raise ValueError(f"Expected a single 40 GB A100, got {gpu}")
        nvcc = output(["nvcc", "--version"])
        emit(
            "session.json",
            {
                "session": session,
                "started_utc": dt.datetime.now(dt.UTC).isoformat(),
                "vm_hostname": os.uname().nodename,
                "vm_os": Path("/etc/os-release").read_text(),
                "colab_image": os.environ.get("COLAB_RELEASE_TAG"),
                "gpu": {
                    "name": name,
                    "total_mib": int(memory),
                    "uuid": gpu_uuid,
                    "driver": driver,
                    "compute_capability": capability,
                },
                "gpu_system": output(["nvidia-smi"]),
                "nvcc": nvcc,
                "glibc": os.confstr("CS_GNU_LIBC_VERSION"),
                "runner_commit": revision,
                "qwenference_commit": grid["qwenference_commit"],
                "llama_cpp_commit": grid["llama_cpp_commit"],
            },
        )

        stage = "install locked dependencies"
        print(stage, flush=True)
        logged([sys.executable, "-m", "pip", "install", "uv==0.12.3"], install_log)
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
                "parity",
            ],
            install_log,
            cwd=project,
        )
        venv = project / ".venv/bin"
        env = cuda_environment(venv / "python")
        stage = "build pinned llama.cpp"
        binary, build = build_llama(
            work,
            capability,
            nvcc,
            build_log,
            commit=grid["llama_cpp_commit"],
            ninja=venv / "ninja",
            perplexity=True,
        )
        emit("build.json", build)
        source = work / "llama.cpp"
        lib = binary.parent
        logits = work / "llama-logits"
        stage = "build llama.cpp parity probe"
        logged(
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
                str(logits),
            ],
            build_log,
        )
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        emit("failure.json", {"stage": stage, "reason": str(error)})
        raise
    finally:
        for log in (install_log, build_log):
            if log.is_file():
                emit(log.name, log.read_text()[-24000:])

    completed = []
    dev = grid["parity"]["corpus_checkpoint"]
    completed.append(run_cell(work / dev, project, binary, logits, grid, dev, env))
    tier3 = work / dev / "tier3.json"
    corpus_passed = tier3.is_file() and json.loads(tier3.read_text())["passed"]
    for size in grid["cells"]:
        if size == dev:
            continue
        if corpus_passed:
            completed.append(
                run_cell(work / size, project, binary, logits, grid, size, env)
            )
        else:
            emit(
                f"{size}/status.json",
                {
                    "status": "blocked",
                    "stage": "session FP32 corpus KLD",
                    "reason": f"The {dev} dev checkpoint corpus gate did not pass",
                },
            )
            completed.append(False)
    if not all(completed):
        raise SystemExit("One or more cells are blocked")


def launch(destination, *, high_mem):
    from benchmarks.tg128 import output

    root = Path(__file__).resolve().parents[1]
    revision = output(["git", "rev-parse", "HEAD"], cwd=root)
    source = output(["git", "show", f"{revision}:{SCRIPT}"], cwd=root)
    grid = json.loads(output(["git", "show", f"{revision}:{GRID}"], cwd=root))
    engine_files = [
        "qwenference",
        "pyproject.toml",
        "uv.lock",
        *grid["parity"]["corpus_files"],
    ]
    pin = grid["qwenference_commit"]
    subprocess.run(
        ["git", "diff", "--quiet", pin, revision, "--", *engine_files],
        cwd=root,
        check=True,
    )
    bundle = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=tar.gz",
            revision,
            GRID,
            *engine_files,
            "benchmarks/tg128.py",
            "benchmarks/eager.py",
            "benchmarks/bf16_generation.py",
            "benchmarks/bf16_benchmark_parity.py",
            "benchmarks/llama_logits.cpp",
        ],
        cwd=root,
    )
    destination.mkdir(parents=True, exist_ok=False)
    session = f"qwen-bf16-a100-{uuid.uuid4().hex[:8]}"
    reproduce = ["python3", "-m", "benchmarks.bf16_tg128", "--output", str(destination)]
    if high_mem:
        reproduce.append("--high-mem")
    write_json(
        destination / "command.json",
        {
            "command": reproduce,
            "colab_cli": output(["colab", "version"]),
            "runner_commit": revision,
            "session": session,
            "grid": grid,
        },
    )
    with tempfile.TemporaryDirectory(prefix="qwen-tg128-colab-") as temp:
        script = Path(temp) / "bf16_tg128.py"
        script.write_text(source + "\n")
        command = [
            "colab",
            "run",
            "--gpu",
            grid["gpu"],
            "--session",
            session,
            "--timeout",
            "10800",
        ]
        if high_mem:
            command.append("--high-mem")
        command += [
            str(script),
            "--remote",
            base64.b64encode(bundle).decode(),
            revision,
            session,
        ]
        with (
            subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            ) as process,
            (destination / "colab.log").open("w") as log,
        ):
            assert process.stdout is not None
            for line in process.stdout:
                if not line.startswith(ARTIFACT):
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                    continue
                artifact = json.loads(line.removeprefix(ARTIFACT))
                name, value = artifact["name"], artifact["value"]
                directory, slash, filename = name.rpartition("/")
                if (slash and directory not in grid["cells"]) or not re.fullmatch(
                    r"[\w-]+\.(json|log|csv)", filename
                ):
                    raise ValueError(f"Invalid artifact name: {name}")
                path = destination / name
                path.parent.mkdir(exist_ok=True)
                if isinstance(value, str):
                    path.write_text(value)
                else:
                    write_json(path, value)
            exit_code = process.wait()
    if exit_code:
        failure = destination / "failure.json"
        if not failure.exists() and not (destination / "session.json").exists():
            transcript = (destination / "colab.log").read_text()
            reason = f"Colab CLI exited with status {exit_code} before the GPU check"
            for message in (
                "HTTP 503",
                "Service Unavailable",
                "Allocation refused",
                "Backend rejected accelerator",
            ):
                if message in transcript:
                    reason = message
                    break
            write_json(failure, {"stage": "Colab A100 allocation", "reason": reason})
        raise SystemExit(exit_code)
    for size in grid["cells"]:
        if (
            json.loads((destination / size / "status.json").read_text())["status"]
            != "complete"
        ):
            raise SystemExit(f"{size}: incomplete session")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--output", type=Path, help="Save artifacts in a new directory")
    modes.add_argument("--remote", nargs=3, help=argparse.SUPPRESS)
    parser.add_argument(
        "--high-mem", action="store_true", help="Request higher host RAM"
    )
    args = parser.parse_args()
    if args.remote:
        with tempfile.TemporaryDirectory(prefix="qwen-tg128-a100-") as directory:
            remote(Path(directory), *args.remote)
    else:
        launch(args.output, high_mem=args.high_mem)


if __name__ == "__main__":
    main()

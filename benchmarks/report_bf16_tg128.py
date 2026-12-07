"""Summarize two Colab BF16 tg128 sessions and plot their measured rates."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median
from typing import NamedTuple

from benchmarks.bf16_tg128 import GRID
from benchmarks.tg128 import RUN_ORDER, TELEMETRY_FIELDS

ENGINES = ("llama-bench", "fused-graph")


class Rate(NamedTuple):
    median: float
    minimum: float
    maximum: float

    def formatted(self) -> str:
        return f"{self.median:.2f} ({self.minimum:.2f}–{self.maximum:.2f})"


class Pair(NamedTuple):
    llama: Rate
    qwenference: Rate
    gpu_layers: int
    flash_attention: bool

    def outcome(self) -> str:
        if self.qwenference.minimum > self.llama.maximum:
            return "Win"
        if self.llama.minimum > self.qwenference.maximum:
            return "Loss"
        return "Tie"


def read_json(path: Path):
    return json.loads(path.read_text())


def read_rates(directory: Path, grid, size: str, gpu_name: str) -> Pair:
    protocol = read_json(directory / "run-order.json")
    order = protocol["engines"]
    expected = ["fused-graph" if engine == "eager" else engine for engine in RUN_ORDER]
    if order != expected or protocol["cooldown_seconds"] != grid["cooldown_seconds"]:
        raise ValueError("Wrong process order or cooldown")
    if protocol["speculation"] or protocol["token_stream"]["add_bos"]:
        raise ValueError("Unexpected speculation or automatic BOS insertion")
    if read_json(directory / "checkpoint.json") != grid["cells"][size]:
        raise ValueError("Reported checkpoint does not match the pinned file")
    if not read_json(directory / "parity.json")["passed"]:
        raise ValueError("Logits or CUDA graph parity failed")
    graph = read_json(directory / "graph-depths.json")
    if not graph["passed"] or set(map(int, graph["depths"])) != set(
        grid["parity"]["graph_depths"]
    ):
        raise ValueError("Missing passing graph checks at the pinned depths")
    dev = grid["parity"]["corpus_checkpoint"]
    if not read_json(directory.parent / dev / "tier3.json")["passed"]:
        raise ValueError("Missing passing dev checkpoint corpus KLD")
    resolved = read_json(directory / "llama-bench-resolved.json")
    layers = resolved["gpu_layers"]
    if not 0 < layers == resolved["total_offloadable_layers"]:
        raise ValueError("Default llama-bench did not fully offload the model")

    rates: dict[str, list[float]] = {engine: [] for engine in ENGINES}
    for index, engine in enumerate(order, start=1):
        stem = f"{index:02d}-{engine}"
        [row] = read_json(directory / f"{stem}.json")
        if (
            row["gpu_info"] != gpu_name
            or Path(row["model_filename"]).name != grid["cells"][size]["file"]
        ):
            raise ValueError(f"{stem} names the wrong GPU or model")
        if engine == "llama-bench" and any(
            row[key] != value for key, value in grid["llama_bench_defaults"].items()
        ):
            raise ValueError(f"{stem} did not use default llama-bench settings")
        pin = grid[
            "llama_cpp_commit" if engine == "llama-bench" else "qwenference_commit"
        ]
        if len(row["build_commit"]) < 7 or not pin.startswith(row["build_commit"]):
            raise ValueError(f"{stem} has the wrong engine revision")
        if any(
            row[key] != grid["workload"][key]
            for key in ("n_prompt", "n_gen", "n_depth")
        ):
            raise ValueError(f"{stem} has the wrong workload")
        if len(row["samples_ns"]) != grid["repetitions"] or any(
            elapsed <= 0 for elapsed in row["samples_ns"]
        ):
            raise ValueError(f"{stem} has incomplete timing samples")
        if engine == "fused-graph" and (
            row["n_batch"] != grid["workload"]["batch_size"]
            or not row["cuda_graph"]
            or not row["fused_norms"]
        ):
            raise ValueError(f"{stem} did not use batch-1 fused graph decode")
        with (directory / f"{stem}.csv").open() as stream:
            reader = csv.reader(stream, skipinitialspace=True)
            header = [label.split()[0] for label in next(reader, []) if label]
            sample = next(reader, [])
        if header != TELEMETRY_FIELDS.split(",") or len(sample) != len(header):
            raise ValueError(f"{stem} has no valid GPU telemetry")
        rate = row["avg_ts"]
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"{stem} has an invalid rate")
        rates[engine].append(rate)

    llama, qwen = (
        Rate(median(rates[engine]), min(rates[engine]), max(rates[engine]))
        for engine in ENGINES
    )
    return Pair(llama, qwen, layers, resolved["flash_attention"])


def cell_results(directory: Path, grid, gpu_name: str | None) -> dict[str, Pair | str]:
    results: dict[str, Pair | str] = {}
    for size in grid["cells"]:
        cell = directory / size
        status_path = cell / "status.json"
        try:
            if status_path.is_file():
                status = read_json(status_path)
                if status["status"] == "complete" and gpu_name is not None:
                    results[size] = read_rates(cell, grid, size, gpu_name)
                elif status["status"] == "complete":
                    results[size] = "Session GPU or engine pins could not be verified"
                else:
                    results[size] = f"{status['stage']}. {status['reason']}"
            elif (directory / "failure.json").is_file():
                failure = read_json(directory / "failure.json")
                results[size] = f"{failure['stage']}. {failure['reason']}"
            elif not (directory / "session.json").is_file():
                results[size] = "Colab did not provide a verified 40 GB A100 session"
            else:
                results[size] = "Session ended before the cell completed"
        except (KeyError, OSError, ValueError) as error:
            results[size] = f"Evidence is incomplete or invalid. {error}"
    return results


def verified_session(session: Path, grid):
    try:
        device = read_json(session / "session.json")
        gpu = device["gpu"]
        if (
            "A100" in gpu["name"]
            and "40GB" in gpu["name"]
            and 39500 <= gpu["total_mib"] <= 41000
            and gpu["compute_capability"] == "8.0"
            and all(gpu[key] for key in ("driver", "uuid"))
            and all(device[key] for key in ("vm_hostname", "session", "runner_commit"))
            and device["qwenference_commit"] == grid["qwenference_commit"]
            and device["llama_cpp_commit"] == grid["llama_cpp_commit"]
        ):
            return device
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


def report(destination: Path, sessions: list[Path], grid) -> None:
    devices = [verified_session(session, grid) for session in sessions]
    results = [
        cell_results(session, grid, device["gpu"]["name"] if device else None)
        for session, device in zip(sessions, devices, strict=True)
    ]

    comparable = False
    pair_issue = "Both sessions need a verified 40 GB A100"
    first, second = devices
    if first is not None and second is not None:
        comparable = (
            first["vm_hostname"] != second["vm_hostname"]
            and first["session"] != second["session"]
            and first["gpu"]["name"] == second["gpu"]["name"]
            and first["runner_commit"] == second["runner_commit"]
        )
        pair_issue = (
            "Retry on distinct VMs with the same 40 GB A100 model and runner revision"
        )
    lines = [
        "# Qwen3.5 BF16 writing speed on Colab A100",
        "",
        "The chart shows how many tokens each engine decodes per second. A token",
        "is a piece of text such as a word, part of a word, or punctuation.",
        "Higher values mean faster decoding. Each test starts with an empty",
        "context and feeds 128 tokens to one sequence, one token at a time",
        "(`tg128`, batch size 1, depth 0). Both engines use the same BF16 file and",
        "input IDs. Sampling and speculative decoding are disabled.",
        "",
        "![Decode speed by Qwen3.5 model size and Colab session](writing-speed.png)",
        "",
        "Each value is the median of five process means. Parentheses show the",
        "slowest and fastest process mean. Each process includes one untimed",
        "token and five timed repetitions. The percentage is relative to default",
        "llama.cpp. A win or loss requires strictly separated process ranges in",
        "the same direction in both sessions. Overlapping ranges and differing",
        "session outcomes are ties.",
        "",
        "| Checkpoint | Colab session | llama.cpp tokens/s | qwenference tokens/s | Change | GPU offload | FlashAttention | Outcome across sessions |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    if not any(
        isinstance(pair, Pair) for result in results for pair in result.values()
    ):
        lines[2:2] = ["No A100 timing results were recorded.", ""]
    blocked: dict[tuple[int, str], list[str]] = {}
    for size in grid["cells"]:
        pairs = [result[size] for result in results]
        outcome = "Blocked"
        if comparable and all(isinstance(pair, Pair) for pair in pairs):
            first_result, second_result = (
                pair.outcome() for pair in pairs if isinstance(pair, Pair)
            )
            outcome = first_result if first_result == second_result else "Tie"
        for index, (session, pair) in enumerate(
            zip(sessions, pairs, strict=True), start=1
        ):
            link = Path(os.path.relpath(session, destination))
            if isinstance(pair, Pair):
                change = 100 * (pair.qwenference.median / pair.llama.median - 1)
                flash = "On" if pair.flash_attention else "Off"
                lines.append(
                    f"| Qwen3.5-{size} | [{index}]({link / size}) | {pair.llama.formatted()} | "
                    f"{pair.qwenference.formatted()} | {change:+.2f}% | {pair.gpu_layers}/{pair.gpu_layers} | "
                    f"{flash} | {outcome} |"
                )
            else:
                if (session / size).is_dir():
                    evidence = link / size
                elif (session / "failure.json").is_file():
                    evidence = link / "failure.json"
                else:
                    evidence = link / "colab.log"
                lines.append(
                    f"| Qwen3.5-{size} | [{index}]({evidence}) | — | — | — | — | — | Blocked |"
                )
                reason = " ".join(pair.split()).rstrip(".")
                blocked.setdefault((index, reason), []).append(size)
    if blocked or not comparable:
        lines += ["", "## Blocked measurements", ""]
        if not comparable:
            lines += [f"{pair_issue}.", ""]
        lines.extend(
            f"- Session {index}, {', '.join(sizes)}. {reason}."
            for (index, reason), sizes in blocked.items()
        )
        lines += [
            "",
            "Retry each incomplete cell from the beginning on a fresh verified",
            "40 GB Colab A100 after resolving the failure recorded in its logs.",
        ]

    lines += ["", "## Session evidence", ""]
    for index, (session, device) in enumerate(
        zip(sessions, devices, strict=True), start=1
    ):
        link = Path(os.path.relpath(session, destination))
        lines.append(
            f"- Session {index}. [Command]({link / 'command.json'}) · [Colab log]({link / 'colab.log'})"
        )
        if device is not None:
            gpu = device["gpu"]
            lines[-1] += (
                f" · [{gpu['name']} · {gpu['total_mib']:,} MiB · driver {gpu['driver']}]({link / 'session.json'})"
            )
            if (session / "build.json").is_file():
                lines[-1] += f" · [llama.cpp build]({link / 'build.json'})"
    lines += [
        "",
        "Model SHA-256 hashes and both engine revisions are recorded in the pinned",
        "[grid](grid.json). Each measured cell links to its raw timing JSON,",
        "reproduction commands, GPU telemetry, logits checks, and resolved llama-bench settings.",
        "",
        "The previous 0.8B experiment measured about 120 tokens/s for qwenference",
        "and 97–99 tokens/s for default llama.cpp on T4 hardware.",
        "[Earlier Colab T4 measurements](../tg128-fused-graph-repeat/README.md)",
    ]
    plot(destination / "writing-speed.png", results, grid)
    (destination / "README.md").write_text("\n".join(lines) + "\n")


def plot(path: Path, sessions: list[dict[str, Pair | str]], grid) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch

    colors = ("#345a82", "#b75024")
    names = ("llama.cpp defaults", "qwenference")
    sizes = list(grid["cells"])
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), sharex=True, sharey=True)
    max_rate = max(
        (
            rate.maximum
            for session in sessions
            for pair in session.values()
            if isinstance(pair, Pair)
            for rate in (pair.llama, pair.qwenference)
        ),
        default=0,
    )
    for index, (axis, session) in enumerate(zip(axes, sessions, strict=True), start=1):
        label = "Colab session" if max_rate else "Planned Colab session"
        axis.set_title(f"{label} {index}", loc="left", fontweight="semibold")
        axis.set_yticks(range(len(sizes)), sizes)
        axis.set_ylim(len(sizes) - 0.5, -0.5)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        if max_rate:
            axis.set_xlim(0, max_rate * 1.17)
            axis.set_xlabel("Tokens per second")
            axis.grid(axis="x", color="#e4e9ed")
        else:
            axis.set_xticks([])
            axis.spines["bottom"].set_visible(False)
        for row, size in enumerate(sizes):
            pair = session[size]
            if not isinstance(pair, Pair):
                axis.text(
                    0.025,
                    row,
                    "Blocked",
                    transform=axis.get_yaxis_transform(),
                    va="center",
                    color="#5a656b",
                )
                continue
            for rate, color, offset in zip(
                (pair.llama, pair.qwenference), colors, (-0.17, 0.17), strict=True
            ):
                axis.barh(row + offset, rate.median, height=0.27, color=color, zorder=2)
                axis.errorbar(
                    rate.median,
                    row + offset,
                    xerr=[[rate.median - rate.minimum], [rate.maximum - rate.median]],
                    fmt="none",
                    capsize=2,
                    color="#202a33",
                    zorder=3,
                )
                axis.text(
                    rate.maximum + max_rate * 0.012,
                    row + offset,
                    f"{rate.median:.1f}",
                    va="center",
                    fontsize=9,
                )
    figure.suptitle(
        "Qwen3.5 BF16 writing speed by model size"
        if max_rate
        else "Qwen3.5 BF16 benchmark status",
        x=0.08,
        ha="left",
        fontsize=18,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.88,
        "One 40 GB Colab A100 per session · 128 tokens, one sequence, no starting context",
    )
    if max_rate:
        figure.legend(
            handles=[
                Patch(color=color, label=name)
                for color, name in zip(colors, names, strict=True)
            ],
            loc="upper left",
            bbox_to_anchor=(0.07, 0.865),
            ncol=2,
            frameon=False,
        )
    else:
        figure.text(
            0.08, 0.82, "No measured token rates are available.", color="#5a656b"
        )
    figure.subplots_adjust(left=0.084, right=0.98, top=0.74, bottom=0.16, wspace=0.12)
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory containing grid.json"
    )
    parser.add_argument("sessions", type=Path, nargs=2)
    args = parser.parse_args()
    grid = read_json(args.output / Path(GRID).name)
    report(args.output, args.sessions, grid)


if __name__ == "__main__":
    main()

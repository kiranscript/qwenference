"""Measure the output head and collect an eager decode operator profile."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from torch.profiler import ProfilerActivity, profile

from benchmarks.eager import PARITY, fp32_math
from qwenference import Model, kernels


@torch.inference_mode()
def profile_head(path, *, native_projections=False, graph=False, fused_norms=False):
    fp32_math()
    model = Model(path, "cuda", native=native_projections or fused_norms)
    weights = model.lm_head
    generator = torch.Generator(device="cuda").manual_seed(43)
    activation = torch.randn(
        weights.size(1), device=weights.device, dtype=torch.float32, generator=generator
    )
    methods = {
        "torch": lambda: weights.float() @ activation,
        "native": lambda: kernels().bf16_matvec(weights, activation),
    }
    samples = {name: [] for name in methods}
    outputs = {name: fn() for name, fn in methods.items()}
    torch.testing.assert_close(
        outputs["native"], outputs["torch"], rtol=1e-5, atol=3e-4
    )

    for name in ("torch", "native", "native", "torch") * 5:
        begin, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        begin.record()
        methods[name]()
        end.record()
        end.synchronize()
        samples[name].append(begin.elapsed_time(end))

    model.prepare(8, graph=graph)
    decode = model.decode

    for token in PARITY["token_ids"][:4]:
        decode(token)
        torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        for token in PARITY["token_ids"][4:8]:
            decode(token)
            torch.cuda.synchronize()
    operators = sorted(
        trace.key_averages(),
        key=lambda event: event.self_device_time_total,
        reverse=True,
    )
    return {
        "shape": list(weights.shape),
        "weight_bytes": weights.nbytes,
        "head_max_absolute_logit_error": (outputs["native"] - outputs["torch"])
        .abs()
        .max()
        .item(),
        "head_samples_ms": samples,
        "head_median_ms": {name: median(values) for name, values in samples.items()},
        "profiled_tokens": 4,
        "profiled_engine": "fused-graph"
        if fused_norms
        else "graph"
        if graph
        else "native-projections"
        if native_projections
        else "eager",
        "device_event_count": sum(
            event.device_type.name == "CUDA" for event in (trace.events() or [])
        ),
        "operators": [
            {
                "name": event.key,
                "calls": event.count,
                "self_device_us": event.self_device_time_total,
                "self_cpu_us": event.self_cpu_time_total,
            }
            for event in operators[:20]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--native-projections", action="store_true")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--fused-graph", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            profile_head(
                args.model,
                native_projections=args.native_projections
                or args.graph
                or args.fused_graph,
                graph=args.graph or args.fused_graph,
                fused_norms=args.fused_graph,
            ),
            allow_nan=False,
        )
    )

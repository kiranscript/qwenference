# Repeated BF16 decode comparison on two Colab T4 VMs

Both sessions used the same pinned Qwen3.5-0.8B BF16 GGUF, qwenference revision,
and default llama.cpp revision for batch-size-1 `tg128` at depth zero.

| Session | llama.cpp median (tokens/s) | Fused graph median (tokens/s) | Change | llama.cpp process range | Fused graph process range | Max logit error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 97.45 | 119.86 | +23.0% | 95.43–98.64 | 119.09–120.40 | 0.00942 |
| 2 | 98.87 | 120.92 | +22.3% | 97.97–99.37 | 120.03–120.97 | 0.00942 |

Every fused-graph process beat the fastest llama.cpp process in each session.
Each engine ran five separate processes with five repetitions, in ABBA order
with cooldown. Both sessions passed the 32-token FP32 Transformers check and
graph replay and reset parity.

[Session 1 results and raw artifacts](../tg128-fused-graph-paired/README.md) ·
[Session 2 manifest](session.json) · [Session 2 paired JSON](paired.json) ·
[Session 2 parity](parity.json) · [Session 2 llama.cpp settings](llama-bench-resolved.json)

The numbered files in each directory contain raw repetitions, GPU telemetry,
and commands.

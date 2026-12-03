# Native BF16 projections on a Colab T4

Batch-size-1 `tg128` at depth zero on the pinned Qwen3.5-0.8B BF16 GGUF.

| Path | Median throughput (tokens/s) |
| --- | ---: |
| PyTorch eager | 24.06 |
| Native CUDA BF16 projections | 34.38 |

The projector widens BF16 weights in registers and keeps FP32 activations and
accumulation. Kernel time for all native projections was approximately
6.0 ms/token in the four-token profile. The unprofiled native path took about
29.1 ms/token end to end. Fusing weight conversion left a substantial gap
between GPU projection time and decode latency. CUDA graph replay is the next
experiment.

The full-model FP32 reference check passed with 0.00943 maximum absolute logit
error and 32/32 top-1 agreement. Each path ran two processes, five repetitions
per process, in ABBA order.

[Session and verified GGUF](session.json) · [Projection profile](head-profile.json) ·
[Full-model parity](native-parity.json) · [Decode summary](candidate.json)

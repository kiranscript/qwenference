# Fused BF16 decode versus default llama.cpp on a Colab T4

[Repeat on a second T4 and combined results](../tg128-fused-graph-repeat/README.md)

**Preliminary, single session.** One fresh T4 ran Qwen3.5-0.8B BF16, batch
size 1, `tg128` at depth zero with the same SHA-256-verified GGUF.

| Engine | Median (tokens/s) | Process range (tokens/s) | Process means (tokens/s) |
| --- | ---: | ---: | --- |
| llama.cpp defaults | 97.45 | 95.43–98.64 | 98.64, 97.63, 97.45, 95.81, 95.43 |
| qwenference fused graph | 119.86 | 119.09–120.40 | 120.40, 119.86, 119.71, 120.16, 119.09 |

The fused graph reached **1.230×** the default llama.cpp median.
Each engine ran five separate processes in ABBA order with five repetitions
per process and ten seconds of cooldown. Both timed paths evaluated full logits
and synchronized after every token.

The fused graph passed the FP32 Transformers check at **0.00942**
maximum absolute error against the predeclared **0.125** limit,
with 32/32 top-1 agreement. Replay and reset matched uncaptured execution of
the same CUDA operations exactly. llama.cpp enabled FlashAttention and
resolved auto offload to 26/26 layers.

[Paired row](paired.json) · [Session, revisions, and GGUF hash](session.json) ·
[Logits and reset parity](parity.json) · [Resolved llama.cpp flags](llama-bench-resolved.json) ·
[Run order](run-order.json)

The numbered JSON files contain raw repetitions. Each run also has a command
record, GPU telemetry CSV, and stderr log.

# Qwen3.5-0.8B BF16 tg128 on a Colab T4

**Preliminary, single session.** One fresh Tesla T4 ran batch-size-1 decode at
depth 0 with the same SHA-256-verified GGUF for both engines.

| Engine | Median throughput (tokens/s) | Process means (tokens/s) |
| --- | ---: | --- |
| llama.cpp defaults | 94.50 | 101.02, 94.57, 94.50, 91.63, 90.91 |
| Eager qwenference | 24.62 | 24.44, 24.80, 24.67, 24.53, 24.62 |

Eager divided by llama.cpp was **0.260×**. Each process ran five
repetitions. The standalone llama.cpp baseline earlier in this session averaged
102.35 tokens/s. The paired ratio uses the five llama.cpp runs
that followed the logits check in ABBA order with eager.

Cached eager logits passed the Transformers FP32 check on the T4. The maximum
absolute error was **0.00942** against the predeclared **0.125** limit, with
100% top-1 agreement over the 32 fixed token positions.

llama-bench resolved auto offload to 26/26 layers, enabled FlashAttention, and
used a padded context size of 256 with batch and microbatch limits of 128.
Eager's `model_size` records on-disk GGUF bytes. llama-bench's field counts model
tensor bytes. The command records point to the same verified file.

[Session, revisions, and verified file hash](session.json) · [Raw parity](parity.json) ·
[Resolved llama.cpp settings](llama-bench-resolved.json) · [Run order](run-order.json) ·
[Standalone baseline JSON](llama-bench.json) · [Paired row JSON](paired.json)

The numbered JSON files contain the raw repetition times. Each run has a
corresponding GPU telemetry CSV, command JSON, and stderr log.

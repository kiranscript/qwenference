# Native BF16 output head on a Colab T4

Both paths decoded the same pinned Qwen3.5-0.8B BF16 GGUF at batch size 1
for `tg128` at depth zero. The head microbenchmark used the real tied output
matrix and a fixed FP32 input. Full decode used two processes per path in ABBA
order, with five repetitions per process.

| Path | Output-head median (ms) | Full decode median (tokens/s) |
| --- | ---: | ---: |
| PyTorch eager | 13.688 | 24.66 |
| Native CUDA output head | 1.909 | 31.91 |

Full-model logits passed the FP32 Transformers check with 0.00942 maximum
absolute error against the predeclared 0.125 limit and 32/32 top-1 agreement.
The head kernel also passed both standalone FP64-reference CUDA tests.

[Session and verified GGUF](session.json) · [Head timings and eager profile](head-profile.json) ·
[Full-model parity](native-parity.json) · [Decode summary](candidate.json)

The numbered JSON files contain raw timing repetitions. The corresponding CSV
files contain GPU telemetry for each process.

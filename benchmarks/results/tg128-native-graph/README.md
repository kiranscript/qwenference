# Native BF16 decode with CUDA graph replay

Batch-size-1 `tg128` at depth zero on one fresh Colab T4 and the pinned
Qwen3.5-0.8B BF16 GGUF. The two paths used the same native CUDA projections.

| Path | Median throughput (tokens/s) |
| --- | ---: |
| Native projections, uncaptured | 37.09 |
| CUDA graph replay | 101.36 |

Both paths produced full logits and synchronized after every token. The graph
used F16 KV and read the live prefix. Each path ran two processes in ABBA order
with five repetitions per process.

The T4 graph matched uncaptured logits within 0.000801 maximum absolute error,
against the predeclared 0.001 tolerance. Reset reproduced the first-token
logits exactly. Maximum absolute error against FP32 Transformers was 0.00943
with 32/32 top-1 agreement. The prior llama.cpp measurement came from a
different session.

[Session and verified GGUF](session.json) · [Graph operator profile](head-profile.json) ·
[Logits and reset parity](native-parity.json) · [Decode summary](candidate.json)

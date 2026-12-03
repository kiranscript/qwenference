# Fused BF16 decode graph on a Colab T4

Batch-size-1 `tg128` at depth zero on the pinned Qwen3.5-0.8B BF16 GGUF.
Both variants use native BF16 projections, FP32 activations and recurrent
state, and F16 KV. The fused variant also performs FP32 RMS and L2
normalization in native kernels.

| Path | Median throughput (tokens/s) |
| --- | ---: |
| CUDA graph | 102.13 |
| CUDA graph with fused normalization | 117.84 |

Each path ran two processes in ABBA order, with five repetitions per process.
Both paths produced full logits and synchronized after every token. The fused
graph and the same uncaptured CUDA operations produced identical logits,
including after reset. Against FP32 Transformers, the fused graph had 0.00942
maximum absolute error and 32/32 top-1 agreement.

[Session and verified GGUF](session.json) · [Graph profile](head-profile.json) ·
[Logits and reset parity](native-parity.json) · [Raw decode summary](candidate.json)

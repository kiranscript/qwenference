# Minimal 396-line engine verification on a Colab T4

Batch-size-1 `tg128` at depth zero on the pinned `Qwen3.5-0.8B-BF16.gguf`
running the 2-file engine (`223` Python + `173` CUDA = `396` lines total, `365`
non-blank after `ruff format`, commit `ae11e1c`).

| Path | Median throughput (tokens/s) | Process means (tokens/s) |
| --- | ---: | ---: |
| PyTorch eager | 25.38 | 25.35, 25.41 |
| Fused CUDA graph (396 lines) | 119.75 | 120.01, 119.49 |

- **Kernel & smoke tests:** `10 passed in 42.74s` on Tesla T4 (`sm_75`, `nvcc` 13.0).
- **Output head latency:** `13.68 ms` (PyTorch) → `1.91 ms` (native `bf16_matvec`).
- **FP32 Transformers parity:** `0.00942` max absolute logit error (`0.00028` mean)
  against the `0.125` limit, `32/32` (`1.0`) top-1 agreement.
- **CUDA graph parity:** `0.0` max error for replay and state reset vs identical
  uncaptured CUDA operations.

[Session and verified GGUF](session.json) · [Kernel & smoke test log](kernel-tests.log) ·
[Logits and reset parity](native-parity.json) · [Head profile](head-profile.json) ·
[Raw decode summary](candidate.json)

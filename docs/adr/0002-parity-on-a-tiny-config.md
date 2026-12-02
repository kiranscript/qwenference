# Prove correctness by parity, on a tiny config first

Correctness means parity with a reference. The reference is transformers' `qwen3_5` implementation, run on its pure-PyTorch path (flash-linear-attention not installed), so the reference has one numerical behaviour. For quantized GGUF files, which transformers can't run, llama.cpp running the same file is the quant reference. transformers is a test dependency only.

Tiers:
1. Tiny-config parity for prefill, on a CPU with random weights, in FP32, in seconds. Token-by-token decode must match prefill. The tiny config has twice as many linear-attention V heads as K heads, so the converter's V-head reordering is actually exercised (the dev checkpoint has 16 of each, where the reorder is a no-op).
2. GGUF dequantization matches llama.cpp's own `gguf-py` dequantization exactly, in FP32, for every supported format.
3. Full-model logits parity for the dev checkpoint on the GPU being benchmarked, in the same Colab session as the benchmark (ADR 0006), on a fixed committed corpus scored like `llama-perplexity` (512-token chunks, second half of each chunk scored). The reference is run in FP32 and its log-probabilities are saved in `llama-perplexity`'s `--kl-divergence-base` format. In a session it runs on the session's GPU with TF32 disabled, so the 1 GB base file is made where it's used and never hosted; during development it runs on the CPU. llama.cpp then scores any file against them with `--kl-divergence`, and the engine is scored with the same formula in Python. The Python scorer is checked by scoring llama.cpp's own BF16 log-probabilities, saved by `llama-perplexity` in the same format, and matching the statistics `llama-perplexity` reports for that run.
   - BF16: the engine's mean KL divergence against the FP32 reference must not exceed the reference's own BF16 run's. The engine keeps decode activations in FP32, as llama.cpp does, which costs nothing at batch size 1, so its target is llama.cpp's figure.
   - Quantized files: the engine's mean KL divergence against the FP32 reference must be at most the quant reference's on the same file × 1.05 + 1e-4. Its top-1 agreement with the quant reference must be at least 98% (provisional until #5 measures it). Tight logit matching against llama.cpp isn't possible, because its quantized matrix-vector path quantizes activations to Q8_1 and our fallback doesn't.

   Measured in December 2026 on 8 chunks (2,040 scored tokens) of llama.cpp's docs, on the CPU, with transformers 5.25.0 and llama.cpp `111f429`:

   | Run, against the FP32 reference | Mean KLD | 99th-percentile KLD | Top-1 agreement |
   |---|---|---|---|
   | transformers BF16 | 3.7e-4 | 2.1e-3 | 99.2% |
   | llama.cpp BF16 file (FP32 activations) | 3.0e-5 | 2.4e-4 | 99.8% |
   | llama.cpp Q8_0 file | 1.14e-3 | 9.1e-3 | 98.8% |
   | llama.cpp Q4_0 file (ours) | 0.109 ± 0.004 | 0.92 | 87.6% |

   These are CPU numbers. They are re-measured in Colab T4 sessions in #3 and #5, and the bounds in the tests come from those runs.
4. Decode captured as a CUDA graph matches eager decode, at depths 0, 4096 and 16384, in the same session as the benchmark.
5. A transcript. Eval scores from the OpenAI-compatible API that match llama-server's within noise come later, with #18.

Every tolerance, threshold and ε is stated in the test that uses it.

Tiers 3 and 4 are part of every session, and a cell whose parity fails in its session is published as failing parity, not as a speed result. So every published speed comes with proof, from the same GPU and session, that the engine computed the right thing. The same tests run on the local GPU during development, but their numbers aren't published or used to set bounds.

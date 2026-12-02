# Prove correctness by parity, on a tiny config first

Correctness means parity with a reference. The reference is transformers' `qwen3_5` implementation, run on its pure-PyTorch path (flash-linear-attention not installed), so the reference has one numerical behaviour. For quantized GGUF files, which transformers can't run, llama.cpp running the same file is the quant reference. transformers is a test dependency only.

Tiers:
1. Tiny-config parity for prefill, on a CPU with random weights, in FP32, in seconds. Token-by-token decode must match prefill. The tiny config has twice as many linear-attention V heads as K heads, so the converter's V-head reordering is actually exercised (the dev checkpoint has 16 of each, where the reorder is a no-op).
2. GGUF dequantization matches llama.cpp's own `gguf-py` dequantization exactly, in FP32, for every supported format.
3. Full-model logits parity for the dev checkpoint on the local GPU, on a fixed prompt set:
   - BF16: the reference is run in FP32 on the CPU and its logits are cached. The engine's KL divergence and top-1 disagreement against those logits must be no worse than 1.5× the reference's own BF16 run against them. Comparing two BF16 runs directly would mostly measure rounding order.
   - Quantized files: the engine's KL divergence against the BF16 logits must be at most the quant reference's KL divergence on the same file, plus a stated ε, and top-1 agreement with the quant reference must meet a stated threshold. Tight logit matching against llama.cpp isn't possible: its quantized matrix-vector path quantizes activations to Q8_1, while our fallback dequantizes weights.
4. Decode captured as a CUDA graph matches eager decode, at depths 0, 4096 and 16384.
5. A transcript. Eval scores from the OpenAI-compatible API that match llama-server's within noise come later, with #18.

Every tolerance, threshold and ε is stated in the test that uses it.

The dev checkpoint fits on the local 4 GB GPU, so unlike scratchference we don't fall back to layer-by-layer parity on a cloud GPU. Its FP32 reference runs on the CPU because it doesn't fit in 4 GB alongside the engine.

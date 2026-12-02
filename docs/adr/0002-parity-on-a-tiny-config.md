# Prove correctness by parity, on a tiny config first

Correctness means parity with a reference. The reference is transformers' `qwen3_5` implementation. For quantized GGUF files, which transformers can't run, llama.cpp running the same file is the quant reference. transformers is a test dependency only.

Tiers:
1. Tiny-config parity for prefill, on a CPU with random weights, in seconds. Token-by-token decode must match prefill.
2. GGUF dequantization matches llama.cpp's own `gguf-py` dequantization exactly, for every supported format.
3. Full-model logits parity for the dev checkpoint on the local GPU: BF16 against the reference, and quantized files against the quant reference.
4. Decode captured as a CUDA graph matches eager decode.
5. A transcript, and eval scores from the OpenAI-compatible API that match llama-server's within noise.

The dev checkpoint fits on the local 4 GB GPU, so unlike scratchference we don't fall back to layer-by-layer parity on a cloud GPU.

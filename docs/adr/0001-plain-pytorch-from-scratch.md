# Write the engine from scratch in plain PyTorch

The engine is our own PyTorch, written for one architecture: the `qwen3_5` text model. We aren't extending llama.cpp/ggml, vLLM, SGLang or transformers' model classes. The goal is to be free to change any part of inference with little code and quick edit-and-run iteration. Each of those projects would mean working around large abstractions built for many models.

Custom kernels are added only where profiling shows a need, and each keeps a pure-PyTorch fallback. We already expect three Triton kernels: a matrix-vector multiply that reads BF16, Q8_0 or Q4_0 weights in place and multiplies them by FP32 activations, with RMSNorm, SwiGLU and residual-add fused into it, a fused linear-attention decode step, and decode attention that reads the sequence length from a device tensor, so one CUDA graph serves every context depth without reading the unused part of the KV cache. At the dev checkpoint's size, decode is bound by kernel-launch overhead as much as by bandwidth (a few hundred small kernels in a per-token budget of about 2 ms on the T4 and L4 for Q4_0), so more fusion kernels are likely. Each still needs profiling evidence and a fallback. `flash-linear-attention` may be used as a test reference and benchmark, never at inference time.

## Considered Options

- **tinygrad**: its own scheduler decides which kernels run, so we'd give up control of the hot path.
- **JAX/XLA**: opaque compilation and worse latency at batch size 1.
- **Mojo/MAX**: lock-in to one vendor's toolchain.
- **C/CUDA, as llama.cpp does**: the highest speed ceiling, but about ten times the code, and every change needs a rebuild.

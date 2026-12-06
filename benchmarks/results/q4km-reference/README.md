# Qwen3.8-27B Q4_K_M generation with llama.cpp

The 19.4 GB [pinned Q4_K_M GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/blob/04022f64f79dd60cc01a1916a0021683f6bf5a06/Qwen3.8-27B-Q4_K_M.gguf)
ran with llama.cpp `b12942` on a Colab Tesla T4 with 15,360 MiB VRAM.
llama.cpp offloaded 44 of 65 layers to the GPU and ran the remaining layers
on CPU. Sampled device VRAM peaked at **13,163 MiB** during the 16-token pass,
including model loading. Greedy generation used a 512-token context.

The first pass generated [128 tokens](transcript-128.txt). A shorter repeat
in the same session enabled verbose logging and confirmed the actual layer
placement. See the [16-token transcript](transcript.txt),
[placement log](llama.log), and [command, pins, and memory record](result.json).
The [benchmark README](../../README.md#qwen38-27b-q4_k_m-generation-with-llamacpp)
has the Colab command.

The 53.8 GB [BF16 GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/blob/04022f64f79dd60cc01a1916a0021683f6bf5a06/Qwen3.8-27B-BF16.gguf)
is pending an 80 GB H100 allocation in [#35](https://github.com/kiranscript/qwenference/issues/35).
Native qwenference Q4_K_M generation on a 24 GB consumer card is tracked in
[#31](https://github.com/kiranscript/qwenference/issues/31).

# Dense BF16 generation and logits

[Issue #29](https://github.com/kiranscript/qwenference/issues/29) covers
single-GPU text generation and same-file logits with speculation disabled.
[Reproduction commands](../../README.md#bf16-generation-and-logits-across-dense-checkpoints)
use the commits and pins recorded with each session. All VRAM figures are
sampled device usage, in MiB. The CLI logs also report PyTorch allocator peaks.

[T4 session](t4/session.json) and [command](t4/command.json) ·
[A100 session](a100/session.json) and [command](a100/command.json)

| Checkpoint | Pinned GGUF and tokenizer | GPU | CLI peak VRAM | CLI transcript |
| --- | --- | --- | ---: | --- |
| Qwen3.5-0.8B | [Pins](t4/0.8B/checkpoint.json) | Tesla T4, 15,360 MiB | 1,671 | [Transcript](t4/0.8B/transcript.log) |
| Qwen3.5-2B | [Pins](t4/2B/checkpoint.json) | Tesla T4, 15,360 MiB | 3,821 | [Transcript](t4/2B/transcript.log) |
| Qwen3.5-4B | [Pins](t4/4B/checkpoint.json) | Tesla T4, 15,360 MiB | 8,345 | [Transcript](t4/4B/transcript.log) |
| Qwen3.5-9B | [Pins](a100/9B/checkpoint.json) | NVIDIA A100-SXM4-40GB, 40,960 MiB | 17,818 | [Transcript](a100/9B/transcript.log) |
| Qwen3.8-27B | [Pins and allocation record](h100-allocation.json) | 80 GB H100 requested | — | Allocation declined |

Graph replay and replay after reset matched the same uncaptured CUDA
operations at all 61 token positions for each Qwen3.5 checkpoint.

## Same-file logits

Both engines loaded the same verified BF16 file on the GPU listed above and
consumed the same fixed prompt and continuation token IDs. The gate required
a maximum absolute logit error of 0.5 and at least 95% top-1 agreement.

| Checkpoint | Max absolute logit error | Top-1 agreement | Per-position results |
| --- | ---: | ---: | --- |
| Qwen3.5-0.8B | 0.00431 | 61/61 | [Parity](t4/0.8B/parity.json) |
| Qwen3.5-2B | 0.00524 | 61/61 | [Parity](t4/2B/parity.json) |
| Qwen3.5-4B | 0.00346 | 61/61 | [Parity](t4/4B/parity.json) |
| Qwen3.5-9B | 0.00345 | 61/61 | [Parity](a100/9B/parity.json) |

The per-position arrays follow the `sequences` order in each parity file.
Each sequence lists the prompt token IDs followed by the continuation IDs.

## Prior 0.8B evidence

Two [Colab T4 sessions](../tg128-fused-graph-repeat/README.md) checked the same
SHA-256-verified BF16 GGUF against FP32 Transformers at its pinned revision.
The 32-token check had 0.00942 maximum absolute logit error with 100% top-1
agreement. Replay and reset matched uncaptured CUDA operations exactly in
each session. The issue #29 fixed-prompt check uses pinned llama.cpp with the
same file and token IDs as qwenference. Earlier development also exercised
CLI generation and the same-file logits comparison on CPU.

## 27B allocation

Colab rejected the standard and high-memory H100 requests before a VM was
assigned. The CLI reported `Backend rejected accelerator 'H100'. You may not
have quota or entitlement for this accelerator on your account.` Model
load, generation, logits and VRAM measurements are pending. Retry on an 80 GB
Colab H100 when allocation succeeds. [Issue #35](https://github.com/kiranscript/qwenference/issues/35)
[Pinned BF16 GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B/blob/04022f64f79dd60cc01a1916a0021683f6bf5a06/Qwen3.8-27B-BF16.gguf)
[Pinned tokenizer](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)

The [27B Q4_K_M generation check](../q4km-reference/README.md) used llama.cpp
with GPU and CPU layers on a Colab T4.

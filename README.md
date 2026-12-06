<div align="center">

<h1>qwenference</h1>

<h3>501 lines of PyTorch. 327 lines of CUDA. +22% faster than default <code>llama.cpp</code> on a free Colab T4.</h3>

<p>A minimalistic, from-scratch Qwen3.5 GGUF inference engine.<br>Loads <code>llama.cpp</code>'s own GGUF weights. Replays the entire decode step in one CUDA graph.</p>

<p>
<a href="https://colab.research.google.com/github/kiranscript/qwenference/blob/master/colab_demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT License"></a>
<a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12-lightgrey?style=flat-square" alt="Python 3.12"></a>
<a href="qwenference/"><img src="https://img.shields.io/badge/engine-501%20Py%20%2B%20327%20CUDA-059669?style=flat-square" alt="828 lines total"></a>
</p>

<table>
<tr>
<td align="center"><b>501 + 327</b><br><sub>lines (PyTorch + CUDA)</sub></td>
<td align="center"><b>120.9 tok/s</b><br><sub>Colab T4 <code>tg128</code></sub></td>
<td align="center"><b>+22.3–23.0%</b><br><sub>vs <code>llama.cpp</code> defaults</sub></td>
<td align="center"><b>0.0094</b><br><sub>max logit err vs FP32</sub></td>
<td align="center"><b>1 free T4</b><br><sub>to reproduce</sub></td>
</tr>
</table>

<p><b>Four small decisions take plain PyTorch from 0.26&times; to 1.23&times; default <code>llama.cpp</code>:</b></p>

<table>
<tr>
<th align="left">step</th>
<th align="right">Colab T4 <code>tg128</code></th>
<th align="right">vs eager</th>
<th align="left">what changed</th>
</tr>
<tr>
<td align="left">1. Plain PyTorch eager</td>
<td align="right"><b>24.6 tok/s</b></td>
<td align="right">1.0&times;</td>
<td>direct GGUF load, widen BF16 weights to FP32 per matmul</td>
</tr>
<tr>
<td align="left">2. + Native BF16 matvec</td>
<td align="right"><b>34.4 tok/s</b></td>
<td align="right">1.4&times;</td>
<td>108-line CUDA kernel widens BF16 weights in registers</td>
</tr>
<tr>
<td align="left">3. + CUDA Graph &amp; live KV</td>
<td align="right"><b>101.4 tok/s</b></td>
<td align="right">4.1&times;</td>
<td>111-line KV attention + 61-line graph replay <i>(passes <code>llama.cpp</code>)</i></td>
</tr>
<tr>
<td align="left">4. + Fused FP32 norms</td>
<td align="right"><b>119.9–120.9 tok/s</b></td>
<td align="right"><b>4.9&times;</b></td>
<td>108-line fused RMS/L2/SiLU norm kernel <i>(<b>+22.3–23.0%</b> vs <code>llama.cpp</code>)</i></td>
</tr>
</table>

<sub>Measured on the exact same SHA-256-verified <code>Qwen3.5-0.8B-BF16.gguf</code> across two fresh Colab T4 VMs (5 processes &times; 5 reps each, ABBA order, full logits, per-token GPU sync). Max absolute logit error vs FP32 Hugging Face Transformers is <b>0.00942</b> with <b>32/32</b> top-1 agreement; CUDA graph replay &amp; reset match uncaptured ops to <b>0.0</b> error. Raw artifacts in <a href="benchmarks/results/tg128-fused-graph-repeat/README.md"><code>benchmarks/results/</code></a>.</sub>

</div>

<br>

![Qwenference 4-step speedup cascade and paired T4 repeats](docs/images/speedup_cascade.png)

---

## Quick Start

### 1. Run on a free Google Colab T4 (fastest way)

Click [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kiranscript/qwenference/blob/master/colab_demo.ipynb) and select **Runtime → Change runtime type → T4 GPU**. The notebook downloads `Qwen3.5-0.8B-BF16.gguf`, generates text with `generate.py`, and benchmarks eager PyTorch vs the fused CUDA graph on your T4 in ~2 minutes.

### 2. Run locally

```bash
git clone https://github.com/kiranscript/qwenference.git
cd qwenference

# GPU (CUDA 12.6 + ninja for JIT-compiling the 3 .cu kernels)
uv sync --no-default-groups --group cuda --group parity

# Generate text (auto-downloads Qwen3.5-0.8B-BF16.gguf on first run)
uv run python generate.py --prompt "The capital of France is" --max-tokens 64

# Compare against the uncaptured eager path on the same GPU
uv run python generate.py --prompt "The capital of France is" --max-tokens 64 --eager
```

No GPU? You can still run the CPU smoke tests and eager CPU decode:

```bash
uv sync
uv run pytest
uv run python generate.py --device cpu --prompt "The capital of France is" --max-tokens 32
```

---

## How It Works (The 4 Decisions)

Qwen3.5 is a **hybrid architecture**: 3 out of every 4 layers are **Gated DeltaNet** linear-attention blocks (causal 1D conv + recurrent state matrix) and every 4th layer is **grouped-query full attention** with partial RoPE and an F16 KV cache.

Here is the entire path from naive PyTorch (`24.6 tok/s`) to beating default `llama.cpp` (`120.9 tok/s`):

1. **Own the forward pass and load `llama.cpp`'s GGUF directly** ([`qwenference/model.py`](qwenference/model.py))
   Reads `qwen35` BF16/F32 tensors directly via `gguf`, undoes the GGUF converter's grouped V-head tiling at load time, fuses `q/k/v` and `gate/up` projections, and implements both `_LinearAttention` (Gated DeltaNet) and `_FullAttention` in 395 lines of plain PyTorch.
2. **Widen BF16 weights in registers, not VRAM** ([`qwenference/cuda_matvec.cu`](qwenference/cuda_matvec.cu))
   The Tesla T4 (`sm_75`) has no native BF16 tensor cores, so `weights.float() @ vector` materializes a full FP32 copy of every weight matrix on every token. Our 108-line warp-per-row kernel loads 8 BF16 weights at a time via `uint4`, widens each pair in registers with a single bit-shift (`__uint_as_float(packed << 16)`), and accumulates 4 independent FMA lanes in FP32. On the tied output head alone, this drops latency from `13.69 ms` to `1.91 ms` (`24.6 → 34.4 tok/s` end-to-end).
3. **Eliminate Python & launch overhead with a single CUDA Graph** ([`qwenference/graph.py`](qwenference/graph.py) + [`qwenference/cuda_attention.cu`](qwenference/cuda_attention.cu))
   Profiling after step 2 showed all matvecs took `~6.0 ms/token` on GPU while end-to-end latency was `~29.1 ms/token`—nearly 80% was host dispatch and kernel launch overhead. A 111-line decode-attention kernel reads a **device-resident `int64` position** and scans only the live F16 KV prefix `0..*position`, allowing `GraphDecoder` to capture the entire decode step into one `torch.cuda.CUDAGraph` and replay it in a single host call (`34.4 → 101.4 tok/s`).
4. **Fuse FP32 normalization inside the graph** ([`qwenference/cuda_norm.cu`](qwenference/cuda_norm.cu))
   A single 108-line warp-reduction kernel covers all three normalization patterns in Qwen3.5—RMSNorm, SiLU-gated RMSNorm (DeltaNet output), and L2 unit normalization (DeltaNet Q/K)—cutting dozens of small PyTorch elementwise launches per step (`101.4 → 120.9 tok/s`).

---

## The Whole Engine

| File | Lines | Role |
| --- | ---: | --- |
| [`qwenference/model.py`](qwenference/model.py) | 395 | GGUF loader, V-head un-tiling, Gated DeltaNet + GQA full attention |
| [`qwenference/graph.py`](qwenference/graph.py) | 61 | Single-token `torch.cuda.CUDAGraph` capture, replay, and reset |
| [`qwenference/cuda_matvec.py`](qwenference/cuda_matvec.py) | 44 | JIT extension loader and PyTorch custom-op wrappers |
| [`qwenference/__init__.py`](qwenference/__init__.py) | 1 | Package entry point |
| [`qwenference/cuda_matvec.cu`](qwenference/cuda_matvec.cu) | 108 | Vectorized `uint4`/`float4` BF16→FP32 register-widening matvec |
| [`qwenference/cuda_attention.cu`](qwenference/cuda_attention.cu) | 111 | Graph-safe GQA decode attention over the live F16 KV prefix |
| [`qwenference/cuda_norm.cu`](qwenference/cuda_norm.cu) | 108 | Fused FP32 RMSNorm, SiLU-gated RMSNorm, and L2 unit norm |
| **Total engine** | **828** | **501 Python + 327 CUDA** *(plus [`generate.py`](generate.py) CLI)* |

---

## Benchmarks & Receipts

All paired runs compare `qwenference` against `llama.cpp` (`llama-bench` defaults, built from commit `111f4297` for `sm_75`, auto-offloaded 26/26 layers with FlashAttention enabled) on the exact same SHA-256-verified `Qwen3.5-0.8B-BF16.gguf` (`tg128`, batch size 1, depth 0):

| Fresh Colab T4 | `llama.cpp` defaults | `qwenference` fused graph | Gain | `llama.cpp` process range | `qwenference` process range | Max logit err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **VM #1** | 97.45 tok/s | **119.86 tok/s** | **+23.0%** | 95.43–98.64 | 119.09–120.40 | 0.00942 |
| **VM #2** | 98.87 tok/s | **120.92 tok/s** | **+22.3%** | 97.97–99.37 | 120.03–120.97 | 0.00942 |

- **Non-overlapping wins:** Every `qwenference` process beat the fastest `llama.cpp` process on both VMs (5 processes × 5 reps per engine, ABBA order with 10 s cooldown).
- **Verified numerics:** `0.00942` max absolute logit error (`0.00028` mean) against eager FP32 Hugging Face Transformers (`Qwen/Qwen3.5-0.8B`) with `32/32` top-1 agreement; `0.0` max error for CUDA graph replay and state reset vs uncaptured CUDA ops.
- **Full raw logs:** Every command, GPU telemetry CSV, resolved `llama-bench` flag dump, and JSON repetition is committed under [`benchmarks/results/tg128-fused-graph-repeat/`](benchmarks/results/tg128-fused-graph-repeat/README.md) and [`benchmarks/results/tg128-fused-graph-paired/`](benchmarks/results/tg128-fused-graph-paired/README.md).

---

## What This Is — And What It Isn't

To save everyone time in the comments:

- **What this is:** A tiny, readable PyTorch + CUDA inference engine showing how ~830 lines of focused code can beat default `llama.cpp` by +22–23% on a real hybrid-attention model (`Qwen3.5-0.8B` BF16) on a free Colab T4, with reproducible multi-VM benchmarks and strict FP32 parity checks.
- **What this isn't (yet):**
  - **One narrow benchmark cell:** `Qwen3.5-0.8B`, `BF16`, batch size 1, `tg128` at depth 0, Tesla T4 (`sm_75`).
  - **Compared against `llama-bench` defaults**, not hand-tuned `llama.cpp` flags/builds.
  - **No quantized formats yet** (`Q4_K_M`, `Q8_0`, `Q4_0` are not implemented yet—BF16 and F32 GGUFs only).
  - **No chunked prefill, batching, or OpenAI-compatible server.** Prompt tokens are fed sequentially through the single-token decode path.
  - **Not "zero dependencies":** It builds on PyTorch, `gguf`, and `ninja` (plus `transformers` for the tokenizer in `generate.py`).

---

## License

[MIT](LICENSE)

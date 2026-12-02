# Qwenference

A from-scratch inference engine for one model architecture, Qwen's `qwen3_5` text model, built to match or beat llama.cpp.

## Language

### Targets

**Qwen3.5 architecture**:
The hybrid text architecture shared by Qwen3.5 and Qwen3.8 checkpoints (`model_type: qwen3_5`), the only architecture this project targets. Its vision encoder is out of scope.
_Avoid_: Qwen3, Qwen3-Next, Qwen (unqualified)

**Dev checkpoint**:
Qwen3.5-0.8B, the checkpoint the engine is built and tested against first. It is developed on the local GPU, and its claimed results come from Colab T4 sessions.
_Avoid_: small model, test model

**Local GPU**:
The developer's RTX 3050 A Laptop GPU (Ada, sm_89, 14 SMs, 4 GB on a 64-bit bus, 128 GB/s, 16 MB L2, 50 W), used for development and tests only. Its architecture (sm_89) differs from the T4's (sm_75). Nothing measured on it is published or used to set a test bound.
_Avoid_: dev GPU, RTX 3050 (unqualified; the Ampere RTX 3050 Laptop GPU is a different part)

**Headline checkpoint**:
Qwen3.8-27B, the newest Qwen release, used for the published comparison on cloud GPUs.
_Avoid_: big model, flagship

### Layers and state

**Linear-attention layer**:
A layer that mixes tokens through a gated delta rule over a fixed-size recurrent state instead of attending over past tokens. 18 of the dev checkpoint's 24 layers.
_Avoid_: DeltaNet layer, SSM layer, recurrent layer

**Full-attention layer**:
A layer that attends over all previous tokens with gated, grouped-query softmax attention. Every fourth layer.
_Avoid_: global layer, softmax layer, attention layer (unqualified)

**Recurrent state**:
What a linear-attention layer carries between tokens: one fixed-size matrix per head plus its short convolution window. Its size does not grow with context.
_Avoid_: SSM state, hidden state, cache

**KV cache**:
The keys and values a full-attention layer keeps for every previous token. Only full-attention layers have one.
_Avoid_: cache (unqualified), state

### Correctness

**Reference**:
transformers' implementation of the Qwen3.5 architecture. When the engine disagrees with it on BF16 weights, the engine is wrong.
_Avoid_: ground truth, oracle

**Quant reference**:
llama.cpp running the same quantized GGUF file. It plays the reference's role for formats transformers can't run.
_Avoid_: baseline (that word is for speed comparisons)

**Tiny config**:
A shrunken random-weight model with the full Qwen3.5 architecture, used to check parity in seconds on a CPU.
_Avoid_: toy model, mini model

**Parity**:
The engine and a reference produce matching outputs for the same weights and inputs, within a stated tolerance.
_Avoid_: correctness, equivalence

**Transcript**:
The saved output for a fixed set of prompts, which a person reads to judge whether a real checkpoint is coherent.
_Avoid_: sample output, demo

### Benchmarking

**Baseline**:
llama.cpp run by llama-bench with llama-bench's defaults at the pinned llama.cpp commit, in the same session, as the bar to beat. The values the defaults resolve to are recorded. transformers is a slow floor.
_Avoid_: competitor, reference, what most users get

**Tuned baseline**:
llama.cpp with its fastest settings for a cell, found by sweeping. Shown next to the baseline for comparison.
_Avoid_: best-case llama.cpp, optimized baseline

**Pinned file**:
A GGUF file identified by its Hugging Face repo, revision and sha256. Only pinned files appear in the grid, and both engines load the same pinned file for a cell.
_Avoid_: the published file, the GGUF (unqualified)

**Session**:
One fresh Colab VM, provisioned by the runner, in which both engines are measured on a set of cells, together with tier-3 and tier-4 parity on that GPU. Every published number comes from a session (ADR 0006).
_Avoid_: job, machine, notebook

**Run**:
One process invocation of an engine's benchmark for one cell, with its own warmup. A cell's 5 runs per engine alternate between engines.
_Avoid_: repetition, rep (llama-bench's repetitions happen inside one run)

**Grid**:
The fixed set of benchmark cells (checkpoint × format × test × GPU), committed before any benchmark runs. Every cell is published, including losses.
_Avoid_: benchmark suite, matrix

**Win**:
A grid cell where the engine's median beats a baseline's over 5 runs and their min–max ranges don't overlap, in each of two sessions on separate VMs. Each cell is labelled separately against the baseline and the tuned baseline.
_Avoid_: competitive, faster (unqualified)

**Loss**:
A grid cell where a baseline's median beats the engine's over 5 runs and their min–max ranges don't overlap, in each of two sessions on separate VMs.
_Avoid_: regression, slower (unqualified)

**Tie**:
A grid cell that is neither a win nor a loss against a given baseline, including a cell whose two sessions disagree.
_Avoid_: inconclusive, parity (that word is for correctness)

**Headline sentence**:
The claim sentence the report generates from the tg cells' labels, for example "faster than llama.cpp's defaults in 7 of 9 tg cells on the T4 (1 tie, 1 loss)". Nobody writes it by hand, and prefill cells never contribute to it.
_Avoid_: headline claim, tagline

**Claimed GPU**:
The one GPU type a release's headline sentence speaks for: the T4 for Release 1, because anyone can get one free on Colab. The grid also runs on every other Colab GPU type, but those results are published as unclaimed.
_Avoid_: target GPU, main GPU

**Bandwidth ceiling**:
The fastest batch-1 decode a GPU allows for a cell: its memory bandwidth, computed from the measured memory clock, divided by the bytes read per token. Those bytes are the weights (the tied embedding counted once, the MTP head excluded), the recurrent state read and written, and the KV cache read at the test's mean depth.
_Avoid_: roofline, theoretical max

### Speculation

**MTP head**:
The checkpoint's extra layer that predicts the token after next, used to draft tokens for the model to verify.
_Avoid_: draft model, nextn layer

**Lossless speculation**:
Speculative decoding whose output is identical to, or distributed exactly like, decoding without speculation.
_Avoid_: approximate speculation

# Qwenference

A from-scratch inference engine for one model architecture, Qwen's `qwen3_5` text model, built to match or beat llama.cpp.

## Language

### Targets

**Qwen3.5 architecture**:
The hybrid text architecture shared by Qwen3.5 and Qwen3.8 checkpoints (`model_type: qwen3_5`), the only architecture this project targets. Its vision encoder is out of scope.
_Avoid_: Qwen3, Qwen3-Next, Qwen (unqualified)

**Dev checkpoint**:
Qwen3.5-0.8B, the checkpoint the engine is built and tested against on a 4 GB laptop GPU.
_Avoid_: small model, test model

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
Another engine run with its default settings on the same machine, as the bar to beat: llama.cpp, with transformers as a floor.
_Avoid_: competitor, reference

**Tuned baseline**:
llama.cpp with its fastest settings for a cell, found by sweeping. Shown next to the baseline for comparison.
_Avoid_: best-case llama.cpp, optimized baseline

**Grid**:
The fixed set of benchmark cells (checkpoint × format × test × GPU), committed before any benchmark runs. Every cell is published, including losses.
_Avoid_: benchmark suite, matrix

**Win**:
A grid cell where the engine's median beats the baseline's over 5 runs and their min–max ranges don't overlap.
_Avoid_: competitive, faster (unqualified)

**Bandwidth ceiling**:
The fastest batch-1 decode a GPU allows: its memory bandwidth divided by the bytes of weights read per token.
_Avoid_: roofline, theoretical max

### Speculation

**MTP head**:
The checkpoint's extra layer that predicts the token after next, used to draft tokens for the model to verify.
_Avoid_: draft model, nextn layer

**Lossless speculation**:
Speculative decoding whose output is identical to, or distributed exactly like, decoding without speculation.
_Avoid_: approximate speculation

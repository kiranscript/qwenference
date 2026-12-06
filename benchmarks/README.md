# Preliminary BF16 tg128 on a Colab T4

[Fused graph versus llama.cpp on two T4 VMs](results/tg128-fused-graph-repeat/README.md) ·
[Original eager baseline](results/tg128-paired/README.md)

Run from a commit containing the benchmark and lock file, with Python 3.12 and
the authenticated Google Colab CLI available locally.

```sh
python3 benchmarks/tg128.py --baseline-only --output benchmarks/results/tg128-baseline
python3 benchmarks/tg128.py --output benchmarks/results/tg128-paired
python3 benchmarks/tg128.py --graph --output benchmarks/results/tg128-graph-paired
python3 benchmarks/tg128.py --fused-graph --output benchmarks/results/tg128-fused-graph-paired
```

Each command starts and releases a fresh T4 VM. The runner uploads the committed
source, verifies the BF16 GGUF's SHA-256, and builds the pinned llama.cpp for
sm_75. It saves the standalone `llama-bench.json` immediately after the build
and streams artifacts back as each stage finishes. Use a new output directory
for each session. The paired session reruns llama-bench after the logits check.

Before paired timing, the session compares cached eager logits at every position of the
32-token sequence declared in [eager.py](eager.py) against FP32 Transformers
prefill from the pinned original checkpoint. The gate is a maximum absolute
error of 0.125 over all positions and vocabulary logits. This allows for the
eager F16 KV cache and rounding in conversion. The runner also records mean
absolute error and top-1 agreement. Tier-3 corpus KLD and tier-4 CUDA graph
parity belong to the release grid.

The timed cell is batch size 1, generation of 128 input tokens at depth zero.
Eager uses the pinned llama-bench's single-token warmup and glibc token stream,
resets state before each repetition, and synchronizes after each token. Both
engines compute logits at each step. Eager stores the BF16 weights and widens
each matmul to FP32 on the PyTorch fallback path. The timed llama-bench command
only selects the file, cell and output format. A separate verbose probe records
resolved offload and flash attention for the same context shape.

The paired row takes the median of five process means for each engine in one
session. Processes follow ABBA order with ten seconds of cooldown before each
run and five repetitions per process. Review `session.json`, `parity.json`,
`llama-bench-resolved.json` and the per-run JSON and CSV files alongside
`paired.json`. The row is **preliminary, single session**.

## Decode experiments

`--candidate-only` compares the selected qwenference path with its control
on one T4. It verifies the same GGUF and saves parity, an operator profile, and
raw repetitions. This mode runs two processes per path in ABBA order.

```sh
python3 benchmarks/tg128.py --candidate-only --output benchmarks/results/tg128-native-head
python3 benchmarks/tg128.py --candidate-only --native-projections --output benchmarks/results/tg128-native-projections
python3 benchmarks/tg128.py --candidate-only --graph --output benchmarks/results/tg128-native-graph
python3 benchmarks/tg128.py --candidate-only --fused-graph --output benchmarks/results/tg128-fused-graph
```

The graph uses native BF16 projections and reads only the live F16 KV prefix.
The fused graph also uses native FP32 RMS and L2 normalization. The graph
parity check compares replay and reset with the same CUDA operations run
uncaptured at depth zero.

## BF16 generation and logits across dense checkpoints

Run the following commands from a committed checkout with an authenticated
Colab CLI. Each command starts and releases one single-GPU session. Pick a
new output directory for each attempt. A session can verify one checkpoint
or reuse its llama.cpp build for several checkpoints that fit on that GPU.

```sh
python3 benchmarks/bf16_generation.py --gpu T4 --output /tmp/bf16-t4 0.8B 2B 4B
python3 benchmarks/bf16_generation.py --gpu L4 --output /tmp/bf16-l4 9B
python3 benchmarks/bf16_generation.py --gpu A100 --output /tmp/bf16-a100 9B
python3 benchmarks/bf16_generation.py --gpu H100 --output /tmp/bf16-h100 27B
```

Qwen3.8-27B requires an 80 GB H100 for this check. Add `--high-mem` to
request a high-RAM Colab VM if the standard H100 allocation is unavailable.

The runner verifies each pinned BF16 GGUF hash and uses the matching pinned
tokenizer. It saves three greedy CLI transcripts with speculation disabled.
It then feeds the same prompt and fixed continuation token IDs into qwenference
and the pinned llama.cpp build on that GPU, with both engines loading the same
file. `parity.json` records every position's logit error and top-1 agreement.
The provisional same-file gate is a maximum absolute error of 0.5 and at least
95% top-1 agreement. Graph replay and replay after reset use a 0.001 limit
and require exact top-1 agreement with the uncaptured CUDA operations.

The output includes the reproduction command, engine revisions, GPU
and total VRAM, per-checkpoint pins, transcripts, and parity results.
Peak device VRAM is the largest `nvidia-smi` sample at 100 ms intervals.
PyTorch allocator peaks are recorded separately. See
[the five-checkpoint status grid](results/bf16-generation/README.md).

## Qwen3.8-27B Q4_K_M generation with llama.cpp

This generation check uses the 19.4 GB Q4_K_M checkpoint and the pinned
llama.cpp CUDA release. The T4 command offloads 44 layers to its 15 GiB GPU
and runs the remaining layers on CPU.

```sh
colab run --gpu T4 --timeout 1800 benchmarks/q4km_reference.py --expected-gpu T4 --gpu-layers 44 --max-tokens 16
```

The script verifies the model and release SHA-256 hashes, prints the generated
text, and emits `QWENFERENCE_RESULT` JSON with the actual layer placement and
sampled peak VRAM. The default generation limit is 128 tokens. A supplied
`--work-dir` allows retries to reuse downloads after SHA-256 verification.
See the [27B Q4_K_M run record](results/q4km-reference/README.md).

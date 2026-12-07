# Qwen3.5 BF16 writing speed on Colab A100

No A100 timing results were recorded.

The chart shows how many tokens each engine decodes per second. A token
is a piece of text such as a word, part of a word, or punctuation.
Higher values mean faster decoding. Each test starts with an empty
context and feeds 128 tokens to one sequence, one token at a time
(`tg128`, batch size 1, depth 0). Both engines use the same BF16 file and
input IDs. Sampling and speculative decoding are disabled.

![Decode speed by Qwen3.5 model size and Colab session](writing-speed.png)

Each value is the median of five process means. Parentheses show the
slowest and fastest process mean. Each process includes one untimed
token and five timed repetitions. The percentage is relative to default
llama.cpp. A win or loss requires strictly separated process ranges in
the same direction in both sessions. Overlapping ranges and differing
session outcomes are ties.

| Checkpoint | Colab session | llama.cpp tokens/s | qwenference tokens/s | Change | GPU offload | FlashAttention | Outcome across sessions |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3.5-0.8B | [1](session-1/failure.json) | — | — | — | — | — | Blocked |
| Qwen3.5-0.8B | [2](session-2/failure.json) | — | — | — | — | — | Blocked |
| Qwen3.5-2B | [1](session-1/failure.json) | — | — | — | — | — | Blocked |
| Qwen3.5-2B | [2](session-2/failure.json) | — | — | — | — | — | Blocked |
| Qwen3.5-4B | [1](session-1/failure.json) | — | — | — | — | — | Blocked |
| Qwen3.5-4B | [2](session-2/failure.json) | — | — | — | — | — | Blocked |
| Qwen3.5-9B | [1](session-1/failure.json) | — | — | — | — | — | Blocked |
| Qwen3.5-9B | [2](session-2/failure.json) | — | — | — | — | — | Blocked |

## Blocked measurements

Both sessions need a verified 40 GB A100.

- Session 1, 0.8B, 2B, 4B, 9B. Colab A100 allocation. Service Unavailable.
- Session 2, 0.8B, 2B, 4B, 9B. Colab A100 allocation. Service Unavailable.

Retry each incomplete cell from the beginning on a fresh verified
40 GB Colab A100 after resolving the failure recorded in its logs.

## Session evidence

- Session 1. [Command](session-1/command.json) · [Colab log](session-1/colab.log)
- Session 2. [Command](session-2/command.json) · [Colab log](session-2/colab.log)

Model SHA-256 hashes and both engine revisions are recorded in the pinned
[grid](grid.json). Each measured cell links to its raw timing JSON,
reproduction commands, GPU telemetry, logits checks, and resolved llama-bench settings.

The previous 0.8B experiment measured about 120 tokens/s for qwenference
and 97–99 tokens/s for default llama.cpp on T4 hardware.
[Earlier Colab T4 measurements](../tg128-fused-graph-repeat/README.md)

## Allocation attempts

Colab returned Service Unavailable before assigning a VM on both standard
requests and both high-memory requests. The retry with Colab CLI 0.8.1
confirmed HTTP 503. No A100 timing JSON, offload probe results, or GPU telemetry
were produced.

| Request | VM shape | Allocation evidence |
| --- | --- | --- |
| 1 | Standard | [Command](session-1/command.json) · [Failure](session-1/failure.json) |
| 2 | Standard | [Command](session-2/command.json) · [Failure](session-2/failure.json) |
| 3 | High-memory | [Command](high-mem-1/command.json) · [Failure](high-mem-1/failure.json) |
| 4 | High-memory | [Command](high-mem-2/command.json) · [Failure](high-mem-2/failure.json) |
| 5 | Standard | [Command](retry-1/command.json) · [Failure](retry-1/failure.json) |

Retry from runner commit `487ce04` when Colab can assign two fresh 40 GB A100
VMs. The benchmark README contains the session and chart commands.
[Reproduction instructions](../../README.md#qwen35-bf16-decode-on-a-40-gb-colab-a100)

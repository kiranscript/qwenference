"""Minimal greedy text generation CLI for qwenference."""

import argparse
import time
from pathlib import Path

import torch

from qwenference.graph import GraphDecoder
from qwenference.model import load

DEFAULT_GGUF = ("ggml-org/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-BF16.gguf")


def generate(step, prompt_ids: list[int], max_tokens: int, eos_id: int | None, on_token=None):
    for token_id in prompt_ids[:-1]:
        step(token_id)
    next_input, generated = prompt_ids[-1], []
    for _ in range(max_tokens):
        next_token = int(step(next_input).argmax())
        generated.append(next_token)
        if on_token is not None:
            on_token(generated)
        if eos_id is not None and next_token == eos_id:
            break
        next_input = next_token
    return generated


def main() -> None:
    p = argparse.ArgumentParser(description="Greedy text generation with qwenference.")
    p.add_argument("--model", help="Path to a Qwen3.5 BF16/F32 GGUF (downloads 0.8B BF16 if omitted).")
    p.add_argument("--tokenizer", default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--eager", action="store_true", help="Disable CUDA graph and native CUDA kernels.")
    args = p.parse_args()

    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False)
    if not prompt_ids:
        raise SystemExit("Prompt tokenized to zero tokens.")

    gguf_path = Path(args.model) if args.model else Path(hf_hub_download(*DEFAULT_GGUF))
    fused = args.device.startswith("cuda") and not args.eager
    model = load(gguf_path, args.device, native_projections=fused, fused_norms=fused)
    capacity = len(prompt_ids) + args.max_tokens + 1
    if fused:
        step = GraphDecoder(model, capacity).decode
    else:
        state = model.new_state(capacity)
        step = lambda tok: model.decode(tok, state)

    print(args.prompt, end="", flush=True)
    printed = 0

    def stream(ids: list[int]) -> None:
        nonlocal printed
        text = tokenizer.decode(ids, skip_special_tokens=True)
        if len(text) > printed:
            print(text[printed:], end="", flush=True)
            printed = len(text)

    for token_id in prompt_ids[:-1]:
        step(token_id)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = generate(step, [prompt_ids[-1]], args.max_tokens, tokenizer.eos_token_id, stream)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    mode = "fused CUDA graph" if fused else f"eager ({args.device})"
    print(f"\n\n[{len(out)} tokens in {dt:.2f}s | {len(out) / dt:.1f} tok/s | {mode}]")


if __name__ == "__main__":
    main()

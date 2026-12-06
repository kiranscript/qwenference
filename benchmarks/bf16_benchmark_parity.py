"""Same-session corpus KLD and CUDA graph depth checks for the BF16 grid."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
import torch

from benchmarks.bf16_generation import CHECKPOINTS, GRAPH_ATOL, logit_metrics
from benchmarks.eager import fp32_math, load_reference_model
from qwenference import Model


def log_probs(logits):
    shifted = logits - logits.max()
    return shifted - np.float32(np.log(np.exp(shifted).sum(dtype=np.float64)))


def encode_probs(stream, logits):
    shifted = logits - logits.max()
    minimum = max(shifted.min(), np.float32(-16))
    log_total = np.float32(np.log(np.exp(shifted).sum(dtype=np.float64)))
    scale = -minimum / np.float32(65535)
    stream.write(struct.pack("<ff", scale, minimum - log_total))
    codes = np.zeros(len(logits) + len(logits) % 2, dtype="<u2")
    if scale:
        codes[: len(logits)] = np.rint(np.maximum(shifted - minimum, 0) / scale)
    stream.write(codes.tobytes())


def read_base(path):
    with path.open("rb") as stream:
        magic, width, vocab, chunks = struct.unpack("<8sIII", stream.read(20))
    if magic != b"_logits_" or not width or not vocab or not chunks:
        raise ValueError("Invalid llama-perplexity base file")
    row = np.dtype(
        [("scale", "<f4"), ("minimum", "<f4"), ("codes", "<u2", vocab + vocab % 2)]
    )
    offset = 20 + 4 * width * chunks
    shape = (chunks, width - 1 - width // 2)
    if path.stat().st_size != offset + int(np.prod(shape)) * row.itemsize:
        raise ValueError("Incomplete llama-perplexity base file")
    return (
        np.memmap(path, mode="r", dtype=row, offset=offset, shape=shape),
        width,
        vocab,
    )


def score(logits, encoded):
    base = encoded["codes"][: len(logits)] * encoded["scale"] + encoded["minimum"]
    active = base > -16
    candidate = log_probs(logits)
    value = np.sum(
        np.exp(base[active]) * (base[active] - candidate[active]), dtype=np.float64
    )
    return float(value), bool(base.argmax() == logits.argmax())


def statistics(values):
    kld, matches = zip(*values, strict=True)
    return {
        "scored_tokens": len(kld),
        "mean_kld": float(np.mean(kld)),
        "p99_kld": float(np.quantile(kld, 0.99)),
        "top1_agreement": float(np.mean(matches)),
    }


@torch.inference_mode()
def corpus(work, project, model_path, config):
    from transformers import AutoTokenizer

    checkpoint = CHECKPOINTS[config["corpus_checkpoint"]]
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint.tokenizer_repo, revision=checkpoint.tokenizer_revision
    )
    if tokenizer is None:
        raise ValueError("Could not load the pinned reference tokenizer")
    text = "\n\n".join((project / name).read_text() for name in config["corpus_files"])
    chunks = config["corpus_chunks"]
    width = config["corpus_chunk_size"]
    ids = tokenizer.encode(text, add_special_tokens=False)[: chunks * width]
    if len(ids) != chunks * width:
        raise ValueError("Committed corpus is too short")
    tokens = np.asarray(ids, dtype="<i4").reshape(chunks, width)
    (work / "corpus-tokens.txt").write_text(
        "".join(" ".join(map(str, line)) + "\n" for line in tokens.tolist())
    )

    fp32_math()
    reference = load_reference_model("cuda")
    inputs = torch.tensor(tokens, dtype=torch.long, device="cuda")
    positions = slice(width // 2, width - 1)
    vocab = reference.config.vocab_size
    base = work / "transformers-fp32.kld"
    with base.open("wb") as stream:
        stream.write(struct.pack("<8sIII", b"_logits_", width, vocab, chunks))
        stream.write(tokens.tobytes())
        for sequence in inputs:
            logits = reference(sequence.unsqueeze(0), use_cache=False).logits[
                0, positions
            ]
            for row in logits.cpu().numpy():
                encode_probs(stream, row)

    encoded, _, _ = read_base(base)
    reference.bfloat16()
    bf16_scores = []
    for sequence, rows in zip(inputs, encoded, strict=True):
        logits = reference(sequence.unsqueeze(0), use_cache=False).logits[0, positions]
        bf16_scores.extend(
            score(row, target)
            for row, target in zip(logits.float().cpu().numpy(), rows, strict=True)
        )
    del reference

    engine = Model(model_path, "cuda", native=True)
    engine.prepare(width, graph=True)
    engine_scores = []
    for sequence, rows in zip(tokens.tolist(), encoded, strict=True):
        engine.reset()
        for position, token in enumerate(sequence):
            logits = engine.decode(token)
            if width // 2 <= position < width - 1:
                engine_scores.append(
                    score(logits.cpu().numpy(), rows[position - width // 2])
                )

    return {
        "reference": checkpoint.tokenizer_repo,
        "reference_revision": checkpoint.tokenizer_revision,
        "corpus_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "corpus_files": config["corpus_files"],
        "chunk_size": width,
        "chunks": chunks,
        "transformers_bf16": statistics(bf16_scores),
        "qwenference": statistics(engine_scores),
    }


def compare_llama(work):
    encoded, width, vocab = read_base(work / "transformers-fp32.kld")
    logits = np.memmap(
        work / "corpus-llama.f32",
        mode="r",
        dtype="<f4",
        shape=(len(encoded), width, vocab),
    )
    expected = statistics(
        score(row, target)
        for seq, targets in zip(logits, encoded, strict=True)
        for row, target in zip(seq[width // 2 : -1], targets, strict=True)
    )
    log = (work / "llama-perplexity.log").read_text()
    mean = re.search(r"Mean\s+KLD:\s+(-?[\d.]+)", log)
    p99 = re.search(r"99\.0%\s+KLD:\s+(-?[\d.]+)", log)
    same_top = re.search(r"Same top p\s*:\s*([\d.]+)", log)
    if not (mean and p99 and same_top):
        raise ValueError(
            "llama-perplexity did not report corpus KLD and top-1 agreement"
        )
    reported = {
        "mean_kld": float(mean[1]),
        "p99_kld": float(p99[1]),
        "top1_agreement": float(same_top[1]) / 100,
    }
    limits = {"mean_kld": 2e-6, "p99_kld": 2e-6, "top1_agreement": 5.1e-5}
    scorer_passed = all(
        abs(expected[key] - reported[key]) <= limit for key, limit in limits.items()
    )
    results = json.loads((work / "corpus.json").read_text())
    return {
        **results,
        "llama_cpp_python": expected,
        "llama_perplexity": reported,
        "scorer_tolerances": limits,
        "scorer_passed": scorer_passed,
        "passed": scorer_passed
        and results["qwenference"]["mean_kld"]
        <= results["transformers_bf16"]["mean_kld"],
    }


@torch.inference_mode()
def graph_depths(model_path, config):
    fp32_math()
    model = Model(model_path, "cuda", native=True)
    depths = config["graph_depths"]
    count = config["graph_tokens"]
    capacity = max(depths) + count
    generator = np.random.default_rng(1)
    tokens = generator.integers(model.embedding.shape[0], size=capacity).tolist()
    probes = {pos for depth in depths for pos in range(depth, depth + count)}

    def replay(capture):
        model.prepare(capacity, graph=True, capture=capture)
        model.reset()
        rows = []
        for position, token in enumerate(tokens):
            logits = model.decode(token)
            if position in probes:
                rows.append(logits.cpu().numpy())
        return np.stack(rows).reshape(len(depths), count, -1)

    uncaptured, captured = replay(False), replay(True)
    results = {
        str(depth): logit_metrics(actual, expected, GRAPH_ATOL, 1.0)
        for depth, actual, expected in zip(depths, captured, uncaptured, strict=True)
    }
    return {
        "tokens_per_depth": count,
        "depths": results,
        "passed": all(result["passed"] for result in results.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("corpus", "compare-llama", "graph"))
    parser.add_argument("work", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("grid", type=Path)
    args = parser.parse_args()
    config = json.loads(args.grid.read_text())["parity"]
    if args.mode == "corpus":
        result = corpus(args.work, args.project, args.model, config)
    elif args.mode == "compare-llama":
        result = compare_llama(args.work)
    else:
        result = graph_depths(args.model, config)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

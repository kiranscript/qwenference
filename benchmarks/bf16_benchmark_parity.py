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
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite corpus logits")
    shifted = logits - logits.max()
    return shifted - np.float32(np.log(np.exp(shifted).sum(dtype=np.float64)))


def encode_probs(stream, logits):
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite FP32 reference logits")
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
        if magic != b"_logits_" or width < 4 or not vocab or not chunks:
            raise ValueError("Invalid llama-perplexity base file")
        tokens = np.fromfile(stream, dtype="<i4", count=width * chunks).reshape(
            chunks, width
        )
    row = np.dtype(
        [("scale", "<f4"), ("minimum", "<f4"), ("codes", "<u2", vocab + vocab % 2)]
    )
    offset = 20 + 4 * width * chunks
    shape = (chunks, width - 1 - width // 2)
    if path.stat().st_size != offset + int(np.prod(shape)) * row.itemsize:
        raise ValueError("Incomplete llama-perplexity base file")
    return (
        np.memmap(path, mode="r", dtype=row, offset=offset, shape=shape),
        tokens,
        vocab,
    )


def decode_probs(encoded, vocab):
    scale, minimum = encoded["scale"], encoded["minimum"]
    if not np.isfinite([scale, minimum]).all() or scale < 0:
        raise ValueError("Invalid llama-perplexity log probability row")
    return encoded["codes"][:vocab] * scale + minimum


def score(candidate, base):
    active = base > -16
    if candidate.shape != base.shape or not active.any():
        raise ValueError("Invalid candidate vocabulary or empty reference distribution")
    value = np.sum(
        np.exp(base[active]) * (base[active] - candidate[active]), dtype=np.float64
    )
    return float(value), bool(base.argmax() == candidate.argmax())


def statistics(values):
    kld, matches = zip(*values, strict=True)
    return {
        "scored_tokens": len(kld),
        "mean_kld": float(np.mean(kld)),
        "p99_kld": float(np.quantile(kld, 0.99)),
        "top1_agreement": float(np.mean(matches)),
    }


@torch.inference_mode()
def corpus(work, model_path, config):
    checkpoint = CHECKPOINTS[config["corpus_checkpoint"]]
    _, tokens, vocab = read_base(work / "llama-bf16.kld")
    chunks, width = tokens.shape
    if (chunks, width) != (config["corpus_chunks"], config["corpus_chunk_size"]):
        raise ValueError(
            "llama-perplexity did not save the pinned number and size of corpus chunks"
        )
    (work / "corpus-tokens.txt").write_text(
        "".join(" ".join(map(str, line)) + "\n" for line in tokens.tolist())
    )

    fp32_math()
    reference = load_reference_model("cuda")
    inputs = torch.tensor(tokens, dtype=torch.long, device="cuda")
    positions = slice(width // 2, width - 1)
    if reference.config.vocab_size != vocab:
        raise ValueError("FP32 Transformers and llama.cpp vocabularies differ")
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
            score(log_probs(row), decode_probs(target, vocab))
            for row, target in zip(logits.float().cpu().numpy(), rows, strict=True)
        )
    del reference

    engine = Model(model_path, "cuda", native=True)
    if engine.embedding.shape[0] != vocab:
        raise ValueError("qwenference and llama.cpp vocabularies differ")
    engine.prepare(width, graph=True)
    engine_scores = []
    for sequence, rows in zip(tokens.tolist(), encoded, strict=True):
        engine.reset()
        for position, token in enumerate(sequence):
            logits = engine.decode(token)
            if width // 2 <= position < width - 1:
                base_row = decode_probs(rows[position - width // 2], vocab)
                engine_scores.append(score(log_probs(logits.cpu().numpy()), base_row))

    return {
        "reference": checkpoint.tokenizer_repo,
        "reference_revision": checkpoint.tokenizer_revision,
        "corpus_sha256": hashlib.sha256((work / "corpus.txt").read_bytes()).hexdigest(),
        "corpus_files": config["corpus_files"],
        "chunk_size": width,
        "chunks": chunks,
        "transformers_bf16": statistics(bf16_scores),
        "qwenference": statistics(engine_scores),
    }


def compare_llama(work):
    encoded, tokens, vocab = read_base(work / "transformers-fp32.kld")
    llama_encoded, llama_tokens, llama_vocab = read_base(work / "llama-bf16.kld")
    if vocab != llama_vocab or not np.array_equal(tokens, llama_tokens):
        raise ValueError("llama-perplexity dumps did not use identical tokens")
    width = tokens.shape[1]
    logits = np.memmap(
        work / "corpus-llama.f32", mode="r", dtype="<f4", shape=(*tokens.shape, vocab)
    )
    raw_scores, saved_scores, kld_error_bounds, top1_changes = [], [], [], []
    for seq, targets, saved in zip(logits, encoded, llama_encoded, strict=True):
        for row, target, saved_row in zip(
            seq[width // 2 : -1], targets, saved, strict=True
        ):
            base = decode_probs(target, vocab)
            raw = log_probs(row)
            decoded = decode_probs(saved_row, vocab)
            raw_scores.append(score(raw, base))
            saved_scores.append(score(decoded, base))
            # KL changes by the probability-weighted error from saving uint16s.
            active = base > -16
            error = np.abs(decoded[active] - raw[active])
            kld_error_bounds.append(
                float(np.sum(np.exp(base[active]) * error, dtype=np.float64))
            )
            top1_changes.append(raw.argmax() != decoded.argmax())
    expected = statistics(raw_scores)
    saved = statistics(saved_scores)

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
    raw_passed = all(
        abs(expected[key] - reported[key]) <= limit for key, limit in limits.items()
    )
    saved_limits = {
        "mean_kld": limits["mean_kld"] + float(np.mean(kld_error_bounds)),
        "p99_kld": limits["p99_kld"] + max(kld_error_bounds),
        "top1_agreement": limits["top1_agreement"] + float(np.mean(top1_changes)),
    }
    scorer_passed = raw_passed and all(
        abs(saved[key] - reported[key]) <= limit for key, limit in saved_limits.items()
    )
    results = json.loads((work / "corpus.json").read_text())
    return {
        **results,
        "llama_cpp_python": expected,
        "llama_perplexity_dump_python": saved,
        "llama_perplexity": reported,
        "scorer_tolerances": limits,
        "saved_dump_tolerances": saved_limits,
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
    parser.add_argument("model", type=Path)
    parser.add_argument("grid", type=Path)
    args = parser.parse_args()
    config = json.loads(args.grid.read_text())["parity"]
    if args.mode == "corpus":
        result = corpus(args.work, args.model, config)
    elif args.mode == "compare-llama":
        result = compare_llama(args.work)
    else:
        result = graph_depths(args.model, config)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

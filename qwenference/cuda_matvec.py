"""Native CUDA kernels for BF16 decode."""

from functools import cache
from pathlib import Path

import torch
from torch import Tensor


@cache
def _load_kernel() -> None:
    from torch.utils.cpp_extension import load

    load(
        name="qwenference_cuda_matvec",
        sources=[
            str(Path(__file__).with_name(name))
            for name in ("cuda_matvec.cu", "cuda_attention.cu", "cuda_norm.cu")
        ],
        extra_cuda_cflags=["-O3"],
        is_python_module=False,
    )


def bf16_matvec(weights: Tensor, vector: Tensor) -> Tensor:
    """Multiply a CUDA BF16 matrix by a CUDA FP32 vector on the current stream."""
    _load_kernel()
    return torch.ops.qwenference.bf16_matvec(weights, vector)


def decode_attention(
    query: Tensor, keys: Tensor, values: Tensor, position: Tensor
) -> Tensor:
    """Read the active FP16 KV prefix at a device-resident, zero-based position."""
    _load_kernel()
    return torch.ops.qwenference.decode_attention(query, keys, values, position)


def normalize_rows(
    input: Tensor, weight: Tensor | None, gate: Tensor | None, epsilon: float
) -> Tensor:
    """Apply FP32 RMS normalization with an optional SiLU gate, or L2 normalization."""
    _load_kernel()
    return torch.ops.qwenference.normalize_rows(input, weight, gate, epsilon)

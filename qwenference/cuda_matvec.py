"""CUDA BF16 matrix-vector projection with FP32 input, accumulation, and output."""

from functools import cache
from pathlib import Path

import torch
from torch import Tensor


@cache
def _load_kernel() -> None:
    from torch.utils.cpp_extension import load

    load(
        name="qwenference_cuda_matvec",
        sources=[str(Path(__file__).with_name("cuda_matvec.cu"))],
        extra_cuda_cflags=["-O3"],
        is_python_module=False,
    )


def bf16_matvec(weights: Tensor, vector: Tensor) -> Tensor:
    """Multiply a CUDA BF16 matrix by a CUDA FP32 vector on the current stream."""
    _load_kernel()
    return torch.ops.qwenference.bf16_matvec(weights, vector)

import shutil

import pytest
import torch

from qwenference.cuda_matvec import bf16_matvec


@pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvcc") is None,
    reason="the native kernel needs CUDA and nvcc",
)
@pytest.mark.parametrize("columns", [1024, 1021])
def test_cuda_bf16_matvec_matches_fp64_reference(columns):
    random = torch.Generator().manual_seed(638)
    weights = torch.randn(19, columns, generator=random).to(torch.bfloat16)
    vector = torch.randn(columns, generator=random)
    expected = (weights.double() @ vector.double()).float()

    with torch.cuda.stream(torch.cuda.Stream()):
        actual = bf16_matvec(weights.cuda(), vector.cuda()).cpu()

    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-6)

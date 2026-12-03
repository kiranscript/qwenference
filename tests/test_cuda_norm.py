import shutil

import pytest
import torch

from qwenference.cuda_matvec import normalize_rows


@pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvcc") is None,
    reason="the native kernel needs CUDA and nvcc",
)
@pytest.mark.parametrize("mode", ["rms", "gated", "l2"])
def test_cuda_normalization_matches_fp32_reference_on_strided_rows(mode):
    random = torch.Generator().manual_seed(720)
    x = torch.randn(3, 540, generator=random, device="cpu").cuda()[:, :270]
    weight = torch.randn(270, generator=random).cuda() if mode != "l2" else None
    gate = torch.randn(3, 270, generator=random).cuda() if mode == "gated" else None
    eps = 1e-6
    if weight is None:
        expected = x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)
    else:
        expected = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight
        if gate is not None:
            expected = expected * torch.nn.functional.silu(gate)
    torch.testing.assert_close(
        normalize_rows(x, weight, gate, eps), expected, atol=2e-6, rtol=2e-6
    )

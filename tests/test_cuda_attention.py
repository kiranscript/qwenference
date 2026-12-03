import shutil

import pytest
import torch

from qwenference.cuda_matvec import decode_attention


@pytest.mark.skipif(
    not torch.cuda.is_available() or shutil.which("nvcc") is None,
    reason="the native kernel needs CUDA and nvcc",
)
@pytest.mark.parametrize("length", [1, 17, 258])
def test_cuda_attention_uses_only_the_live_fp16_kv_prefix(length):
    random = torch.Generator().manual_seed(200)
    query = torch.randn(4, 32, generator=random)
    keys = torch.randn(2, 264, 32, generator=random).half()
    values = torch.randn(2, 264, 32, generator=random).half()
    keys[:, length:] = float("nan")
    values[:, length:] = float("nan")
    expected = torch.nn.functional.scaled_dot_product_attention(
        query[:, None, :],
        keys[:, :length].float().repeat_interleave(2, dim=0),
        values[:, :length].float().repeat_interleave(2, dim=0),
    ).squeeze(1)
    position = torch.tensor([length - 1], device="cuda")
    actual = decode_attention(query.cuda(), keys.cuda(), values.cuda(), position).cpu()
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)

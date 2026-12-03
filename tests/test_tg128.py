import os
from pathlib import Path

import pytest

from benchmarks.eager import PARITY, check_logits
from benchmarks.tg128 import CELL, paired_row


def test_paired_row_requires_passing_parity():
    runs = {
        "llama-bench": [{"avg_ts": 200}, {"avg_ts": 300}, {"avg_ts": 700}],
        "eager": [{"avg_ts": 10}, {"avg_ts": 30}, {"avg_ts": 40}],
    }
    assert paired_row(runs, {"passed": True}) == {
        "label": "preliminary, single session",
        "llama_cpp_tokens_per_second": 300,
        "eager_tokens_per_second": 30,
        "eager_over_llama_cpp": 0.1,
    }
    with pytest.raises(ValueError, match="parity"):
        paired_row(runs, {"passed": False})


def test_paired_graph_row_uses_real_variant_name():
    runs = {"llama-bench": [{"avg_ts": 100}], "graph": [{"avg_ts": 110}]}
    result = paired_row(runs, {"passed": True}, "graph")
    assert result["graph_tokens_per_second"] == 110
    assert result["graph_over_llama_cpp"] == 1.1


@pytest.mark.skipif(
    not os.environ.get("QWENFERENCE_TEST_GGUF"),
    reason="set QWENFERENCE_TEST_GGUF to the pinned dev checkpoint",
)
def test_eager_cached_logits_match_the_fp32_reference():
    path = Path(os.environ["QWENFERENCE_TEST_GGUF"])
    assert path.name == CELL["file"]["name"]
    max_logit_error = 0.125
    assert PARITY["tolerance"] == max_logit_error
    result = check_logits(path, "cpu")
    assert result["max_absolute_logit_error"] <= max_logit_error, result

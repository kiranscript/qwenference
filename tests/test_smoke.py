from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFWriter

from generate import generate
from qwenference import Model


def _write_tiny_gguf(
    path: Path, *, split=False, interval=False, separate_head=False, kh=2, vh=4
) -> Path:
    rng = np.random.default_rng(0)
    vocab, hidden, ffn = 32, 16, 24
    hd, heads, kv_heads, conv_k = 4, 4, 2, 3
    ks, vs = kh * hd, vh * hd
    w = GGUFWriter(path, "qwen35")
    w.add_uint32("qwen35.block_count", 3)
    w.add_uint32("qwen35.nextn_predict_layers", 1)
    if interval:
        w.add_uint32("qwen35.full_attention_interval", 2)
    else:
        w.add_array("qwen35.attention.recurrent_layers", [1, 0, 0])
    w.add_uint32("qwen35.ssm.group_count", kh)
    w.add_uint32("qwen35.ssm.time_step_rank", vh)
    w.add_uint32("qwen35.ssm.state_size", hd)
    w.add_uint32("qwen35.ssm.inner_size", vs)
    w.add_uint32("qwen35.attention.head_count", heads)
    w.add_uint32("qwen35.attention.head_count_kv", kv_heads)
    w.add_uint32("qwen35.rope.dimension_count", hd // 2)
    w.add_float32("qwen35.rope.freq_base", 10000.0)
    w.add_float32("qwen35.attention.layer_norm_rms_epsilon", 1e-6)

    def add_f32(name: str, shape: tuple[int, ...]) -> None:
        arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        w.add_tensor(name, arr, raw_dtype=GGMLQuantizationType.F32)

    def add_bf16(name: str, shape: tuple[int, ...]) -> None:
        arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        t = torch.from_numpy(arr).to(torch.bfloat16)
        w.add_tensor(
            name,
            t.view(torch.uint16).numpy(),
            raw_shape=shape,
            raw_dtype=GGMLQuantizationType.BF16,
        )

    add_bf16("token_embd.weight", (vocab, hidden))
    if separate_head:
        add_bf16("output.weight", (vocab, hidden))
    add_f32("output_norm.weight", (hidden,))

    p = "blk.0."
    add_f32(p + "attn_norm.weight", (hidden,))
    add_f32(p + "post_attention_norm.weight", (hidden,))
    if split:
        add_bf16(p + "attn_qkv.weight", (2 * ks + vs, hidden))
        add_bf16(p + "attn_gate.weight", (vs, hidden))
        add_bf16(p + "ssm_beta.weight", (vh, hidden))
        add_bf16(p + "ssm_alpha.weight", (vh, hidden))
    else:
        add_bf16(p + "attn_qkv_gate.weight", (2 * ks + 2 * vs, hidden))
        add_bf16(p + "ssm_beta_alpha.weight", (2 * vh, hidden))
    add_f32(p + "ssm_conv1d.weight", (2 * ks + vs, conv_k))
    add_f32(p + "ssm_a", (vh,))
    add_f32(p + "ssm_dt.bias", (vh,))
    add_f32(p + "ssm_norm.weight", (hd,))
    add_bf16(p + "ssm_out.weight", (hidden, vs))
    add_bf16(p + "ffn_gate.weight", (ffn, hidden))
    add_bf16(p + "ffn_up.weight", (ffn, hidden))
    add_bf16(p + "ffn_down.weight", (hidden, ffn))

    p = "blk.1."
    add_f32(p + "attn_norm.weight", (hidden,))
    add_f32(p + "post_attention_norm.weight", (hidden,))
    add_bf16(p + "attn_q.weight", (2 * heads * hd, hidden))
    add_bf16(p + "attn_k.weight", (kv_heads * hd, hidden))
    add_bf16(p + "attn_v.weight", (kv_heads * hd, hidden))
    add_f32(p + "attn_q_norm.weight", (hd,))
    add_f32(p + "attn_k_norm.weight", (hd,))
    add_bf16(p + "attn_output.weight", (hidden, heads * hd))
    add_bf16(p + "ffn_gate.weight", (ffn, hidden))
    add_bf16(p + "ffn_up.weight", (ffn, hidden))
    add_bf16(p + "ffn_down.weight", (hidden, ffn))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_hybrid_linear_and_full_attention_decode_and_reset(tmp_path: Path):
    model = Model(_write_tiny_gguf(tmp_path / "tiny.gguf"), "cpu")
    for *weights, attn in model.layers:
        assert all(t.is_contiguous() for t in (*weights, *attn))
    model.prepare(16)

    first_run = [model.decode(tok) for tok in (1, 5, 9)]
    for logits in first_run:
        assert logits.shape == (32,)
        assert torch.isfinite(logits).all()

    model.reset()
    second_run = [model.decode(tok) for tok in (1, 5, 9)]
    for a, b in zip(first_run, second_run, strict=True):
        assert torch.equal(a, b)


def test_generate_cli_helper_greedy_loop(tmp_path: Path):
    model = Model(_write_tiny_gguf(tmp_path / "tiny.gguf"), "cpu")
    model.prepare(16)
    out = generate(model.decode, [2, 4, 6], max_tokens=5, eos_id=None)
    assert len(out) == 5
    assert all(0 <= tok < 32 for tok in out)


def test_split_and_fused_gguf_produce_the_same_logits(tmp_path: Path):
    fused = Model(
        _write_tiny_gguf(tmp_path / "fused.gguf", separate_head=True, kh=16, vh=48)
    )
    split = Model(
        _write_tiny_gguf(
            tmp_path / "split.gguf",
            split=True,
            interval=True,
            separate_head=True,
            kh=16,
            vh=48,
        )
    )
    for model in (fused, split):
        model.prepare(4)
    for token in (2, 4, 6, 11):
        torch.testing.assert_close(
            split.decode(token), fused.decode(token), rtol=0, atol=0
        )

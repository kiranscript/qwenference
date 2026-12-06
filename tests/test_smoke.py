import torch

from generate import generate
from qwenference.model import Model, _FullAttention, _Layer, _LinearAttention


def _tiny_model() -> Model:
    torch.manual_seed(0)
    vocab, hidden, ffn = 32, 16, 24
    key_heads, value_heads, head_dim, conv_k = 2, 4, 4, 3
    key_size, value_size = key_heads * head_dim, value_heads * head_dim

    linear = _LinearAttention(
        qkv_gate=torch.randn(2 * key_size + 2 * value_size, hidden) * 0.05,
        beta_alpha=torch.randn(2 * value_heads, hidden) * 0.05,
        conv=torch.randn(2 * key_size + value_size, conv_k) * 0.05,
        decay_rate=-torch.ones(value_heads) * 0.1,
        dt_bias=torch.zeros(value_heads),
        norm=torch.ones(head_dim),
        out=torch.randn(hidden, value_size) * 0.05,
        key_heads=key_heads,
        head_dim=head_dim,
    )
    full = _FullAttention(
        qkv=torch.randn(2 * 4 * head_dim + 2 * 2 * head_dim, hidden) * 0.05,
        q_norm=torch.ones(head_dim),
        k_norm=torch.ones(head_dim),
        out=torch.randn(hidden, 4 * head_dim) * 0.05,
        heads=4,
        kv_heads=2,
    )
    layers = [
        _Layer(
            input_norm=torch.ones(hidden),
            post_norm=torch.ones(hidden),
            attention=attn,
            gate_up=torch.randn(2 * ffn, hidden) * 0.05,
            down=torch.randn(hidden, ffn) * 0.05,
        )
        for attn in (linear, full)
    ]
    embedding = torch.randn(vocab, hidden) * 0.05
    rotary_dim = head_dim
    rope_freqs = 10000.0 ** (-torch.arange(0, rotary_dim, 2).float() / rotary_dim)
    return Model(
        embedding=embedding,
        lm_head=embedding,
        layers=layers,
        final_norm=torch.ones(hidden),
        eps=1e-6,
        rope_freqs=rope_freqs,
        n_params=sum(t.numel() for t in (embedding,)),
    )


def test_hybrid_linear_and_full_attention_decode_and_reset():
    model = _tiny_model()
    state = model.new_state(capacity=16)

    first_run = [model.decode(tok, state) for tok in (1, 5, 9)]
    for logits in first_run:
        assert logits.shape == (32,)
        assert torch.isfinite(logits).all()

    state.reset()
    second_run = [model.decode(tok, state) for tok in (1, 5, 9)]
    for a, b in zip(first_run, second_run, strict=True):
        assert torch.equal(a, b)


def test_generate_cli_helper_greedy_loop():
    model = _tiny_model()
    state = model.new_state(capacity=16)
    out = generate(lambda tok: model.decode(tok, state), [2, 4, 6], max_tokens=5, eos_id=None)
    assert len(out) == 5
    assert all(0 <= tok < 32 for tok in out)

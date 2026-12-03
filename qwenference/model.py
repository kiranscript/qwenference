"""Batch-size-1 eager Qwen3.5 text decode from BF16 or F32 GGUF."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from gguf import GGMLQuantizationType, GGUFReader
from torch import Tensor
from torch.nn import functional as F

from qwenference.cuda_matvec import bf16_matvec, decode_attention, normalize_rows


def _eager_matvec(weights: Tensor, vector: Tensor) -> Tensor:
    return weights.float() @ vector


def _native_matvec(weights: Tensor, vector: Tensor) -> Tensor:
    if weights.dtype == torch.bfloat16:
        return bf16_matvec(weights, vector)
    return _eager_matvec(weights, vector)


def _rms(
    x: Tensor,
    weight: Tensor,
    eps: float,
    *,
    fused: bool = False,
    gate: Tensor | None = None,
) -> Tensor:
    if fused:
        return normalize_rows(x, weight, gate, eps)
    result = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight
    return result if gate is None else result * F.silu(gate)


def _unit(x: Tensor, fused: bool) -> Tensor:
    if fused:
        return normalize_rows(x, None, None, 1e-6)
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + 1e-6)


def _rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    first, second = x[:, : 2 * cos.numel()].chunk(2, dim=-1)
    return torch.cat(
        (
            first * cos - second * sin,
            second * cos + first * sin,
            x[:, 2 * cos.numel() :],
        ),
        dim=-1,
    )


@dataclass
class _RecurrentState:
    conv: Tensor
    matrix: Tensor


@dataclass
class _KVCache:
    keys: Tensor
    values: Tensor


class DecodeState:
    def __init__(self, layers: list[_RecurrentState | _KVCache], capacity: int):
        self.layers = layers
        self.capacity = capacity
        self.position = 0

    def reset(self) -> None:
        self.position = 0
        for layer in self.layers:
            if isinstance(layer, _RecurrentState):
                layer.conv.zero_()
                layer.matrix.zero_()


@dataclass
class _LinearAttention:
    qkv_gate: Tensor
    beta_alpha: Tensor
    conv: Tensor
    decay_rate: Tensor
    dt_bias: Tensor
    norm: Tensor
    out: Tensor
    key_heads: int
    head_dim: int

    def new_state(self, capacity: int) -> _RecurrentState:
        value_heads = self.decay_rate.numel()
        return _RecurrentState(
            self.conv.new_zeros(self.conv.shape),
            self.conv.new_zeros((value_heads, self.head_dim, self.head_dim)),
        )

    def step(
        self,
        x: Tensor,
        state: _RecurrentState,
        eps: float,
        matvec: Callable[[Tensor, Tensor], Tensor],
        fused_norms: bool,
    ) -> Tensor:
        value_heads = self.decay_rate.numel()
        key_size = self.key_heads * self.head_dim
        value_size = value_heads * self.head_dim
        projected, gate = matvec(self.qkv_gate, x).split(
            (2 * key_size + value_size, value_size)
        )
        beta, alpha = matvec(self.beta_alpha, x).chunk(2)
        # Shift the causal convolution window and append the current projection.
        window = torch.cat((state.conv[:, 1:], projected[:, None]), dim=1)
        state.conv.copy_(window)
        q, k, v = F.silu((window * self.conv).sum(dim=1)).split(
            (key_size, key_size, value_size)
        )
        repeats = value_heads // self.key_heads
        q = _unit(q.view(-1, self.head_dim), fused_norms)
        k = _unit(k.view(-1, self.head_dim), fused_norms)
        if repeats != 1:
            q = q.repeat_interleave(repeats, dim=0)
            k = k.repeat_interleave(repeats, dim=0)
        v = v.view(value_heads, self.head_dim)
        decay = (self.decay_rate * F.softplus(alpha + self.dt_bias)).exp()
        matrix = state.matrix
        matrix.mul_(decay[:, None, None])
        predicted = torch.bmm(k[:, None, :], matrix).squeeze(1)
        delta = (v - predicted) * beta.sigmoid()[:, None]
        matrix.addcmul_(k[:, :, None], delta[:, None, :])
        mixed = torch.bmm(q[:, None, :], matrix).squeeze(1) * self.head_dim**-0.5
        gated = _rms(mixed, self.norm, eps, fused=fused_norms, gate=gate.view_as(mixed))
        return matvec(self.out, gated.flatten())


@dataclass
class _FullAttention:
    qkv: Tensor
    q_norm: Tensor
    k_norm: Tensor
    out: Tensor
    heads: int
    kv_heads: int

    def new_state(self, capacity: int) -> _KVCache:
        shape = (self.kv_heads, capacity, self.k_norm.numel())
        keys = self.qkv.new_empty(shape, dtype=torch.float16)
        return _KVCache(keys, torch.empty_like(keys))

    def step(
        self,
        x: Tensor,
        state: _KVCache,
        pos: int | Tensor,
        cos: Tensor,
        sin: Tensor,
        eps: float,
        matvec: Callable[[Tensor, Tensor], Tensor],
        fused_norms: bool,
    ) -> Tensor:
        head_dim = self.k_norm.numel()
        q_gate, k, v = matvec(self.qkv, x).split(
            (
                2 * self.heads * head_dim,
                self.kv_heads * head_dim,
                self.kv_heads * head_dim,
            )
        )
        q, gate = q_gate.view(self.heads, 2 * head_dim).chunk(2, dim=-1)
        q = _rope(_rms(q, self.q_norm, eps, fused=fused_norms), cos, sin)
        k = _rope(
            _rms(k.view(self.kv_heads, head_dim), self.k_norm, eps, fused=fused_norms),
            cos,
            sin,
        )
        v = v.view(self.kv_heads, head_dim)
        if isinstance(pos, Tensor):
            state.keys.index_copy_(1, pos, k[:, None, :].half())
            state.values.index_copy_(1, pos, v[:, None, :].half())
            context = decode_attention(q, state.keys, state.values, pos)
        else:
            state.keys[:, pos].copy_(k)
            state.values[:, pos].copy_(v)
            keys = state.keys[:, : pos + 1].float()
            values = state.values[:, : pos + 1].float()
            q = q.view(self.kv_heads, self.heads // self.kv_heads, head_dim)
            scores = (q @ keys.transpose(-1, -2)) * head_dim**-0.5
            context = (scores.softmax(dim=-1) @ values).view_as(gate)
        return matvec(self.out, (context * gate.sigmoid()).flatten())


@dataclass
class _Layer:
    input_norm: Tensor
    post_norm: Tensor
    attention: _LinearAttention | _FullAttention
    gate_up: Tensor
    down: Tensor


@dataclass
class Model:
    embedding: Tensor
    lm_head: Tensor
    layers: list[_Layer]
    final_norm: Tensor
    eps: float
    rope_freqs: Tensor
    n_params: int
    native_head: bool = False
    native_projections: bool = False
    fused_norms: bool = False

    def new_state(self, capacity: int) -> DecodeState:
        if capacity < 1:
            raise ValueError("Decode capacity must be positive")
        return DecodeState(
            [layer.attention.new_state(capacity) for layer in self.layers], capacity
        )

    @torch.inference_mode()
    def decode(self, token: int, state: DecodeState) -> Tensor:
        pos = state.position
        if pos >= state.capacity:
            raise ValueError("Decode state capacity exceeded")
        logits = self._decode(token, pos, state)
        state.position += 1
        return logits

    def _decode(
        self, token: int | Tensor, pos: int | Tensor, state: DecodeState
    ) -> Tensor:
        angles = pos * self.rope_freqs
        cos, sin = angles.cos(), angles.sin()
        if isinstance(token, Tensor):
            x = self.embedding.index_select(0, token).squeeze(0).float()
        else:
            x = self.embedding[token].float()
        matvec = _native_matvec if self.native_projections else _eager_matvec
        for layer, memory in zip(self.layers, state.layers, strict=True):
            normed = _rms(x, layer.input_norm, self.eps, fused=self.fused_norms)
            if isinstance(layer.attention, _LinearAttention):
                assert isinstance(memory, _RecurrentState)
                attention = layer.attention.step(
                    normed, memory, self.eps, matvec, self.fused_norms
                )
            else:
                assert isinstance(memory, _KVCache)
                attention = layer.attention.step(
                    normed, memory, pos, cos, sin, self.eps, matvec, self.fused_norms
                )
            x = x + attention
            gate, up = matvec(
                layer.gate_up,
                _rms(x, layer.post_norm, self.eps, fused=self.fused_norms),
            ).chunk(2)
            x = x + matvec(layer.down, F.silu(gate) * up)
        normed = _rms(x, self.final_norm, self.eps, fused=self.fused_norms)
        if self.native_head or self.native_projections:
            return bf16_matvec(self.lm_head, normed)
        return _eager_matvec(self.lm_head, normed)


def load(
    path: Path,
    device: str | torch.device = "cpu",
    *,
    native_head: bool = False,
    native_projections: bool = False,
    fused_norms: bool = False,
) -> Model:
    """Load text weights and reverse the Qwen3.5 converter's layout changes."""
    reader = GGUFReader(path)
    fields = reader.fields
    if fields["general.architecture"].contents() != "qwen35":
        raise ValueError("Expected a qwen35 GGUF")

    def field(name):
        return fields[f"qwen35.{name}"].contents()

    tensors = {tensor.name: tensor for tensor in reader.tensors}
    n_params = 0

    def read(name: str) -> Tensor:
        nonlocal n_params
        tensor = tensors[name]
        n_params += tensor.n_elements
        if tensor.tensor_type == GGMLQuantizationType.BF16:
            raw = tensor.data.view("i2").copy()
            return torch.from_numpy(raw).view(torch.bfloat16).to(device)
        if tensor.tensor_type == GGMLQuantizationType.F32:
            return torch.from_numpy(tensor.data.copy()).to(device)
        raise ValueError(f"Unsupported tensor type for {name}: {tensor.tensor_type}")

    key_heads = field("ssm.group_count")
    value_heads = field("ssm.time_step_rank")
    head_dim = field("ssm.state_size")
    if value_heads % key_heads or field("ssm.inner_size") != value_heads * head_dim:
        raise ValueError("Unsupported Qwen3.5 recurrent head dimensions")
    key_size = key_heads * head_dim
    value_size = value_heads * head_dim
    # The converter transposes grouped V heads to tiled order. Undo the
    # permutation for each tensor axis that carries V heads.
    group = value_heads // key_heads
    order = torch.arange(value_heads, device=device).view(group, key_heads).T.flatten()

    def grouped(value: Tensor, dim: int, width: int) -> Tensor:
        if group == 1:
            return value
        value = value.movedim(dim, 0)
        shape = value.shape
        value = value.reshape(value_heads, width, *shape[1:]).index_select(0, order)
        return value.reshape(shape).movedim(0, dim)

    def group_qkv(value: Tensor) -> Tensor:
        qk, v = value.split((2 * key_size, value_size))
        return torch.cat((qk, grouped(v, 0, head_dim)))

    n_layers = field("block_count")
    if "qwen35.nextn_predict_layers" in fields:
        n_layers -= field("nextn_predict_layers")
    layers = []
    # GGUF stores the effective RMS scalars and the negative decay rate.
    for index, linear in enumerate(field("attention.recurrent_layers")[:n_layers]):
        prefix = f"blk.{index}."

        def weight(name: str, prefix: str = prefix) -> Tensor:
            return read(f"{prefix}{name}.weight")

        if linear:
            qkv, gate = weight("attn_qkv_gate").split(
                (2 * key_size + value_size, value_size)
            )
            beta, alpha = weight("ssm_beta_alpha").chunk(2)
            attention = _LinearAttention(
                torch.cat((group_qkv(qkv), grouped(gate, 0, head_dim))),
                torch.cat((grouped(beta, 0, 1), grouped(alpha, 0, 1))),
                group_qkv(
                    weight("ssm_conv1d").reshape(2 * key_size + value_size, -1)
                ).float(),
                grouped(read(prefix + "ssm_a"), 0, 1),
                grouped(read(prefix + "ssm_dt.bias"), 0, 1),
                weight("ssm_norm").float(),
                grouped(weight("ssm_out"), 1, head_dim),
                key_heads,
                head_dim,
            )
        else:
            attention = _FullAttention(
                torch.cat((weight("attn_q"), weight("attn_k"), weight("attn_v"))),
                weight("attn_q_norm").float(),
                weight("attn_k_norm").float(),
                weight("attn_output"),
                field("attention.head_count"),
                field("attention.head_count_kv"),
            )
        layers.append(
            _Layer(
                weight("attn_norm").float(),
                weight("post_attention_norm").float(),
                attention,
                torch.cat((weight("ffn_gate"), weight("ffn_up"))),
                weight("ffn_down"),
            )
        )

    embedding = read("token_embd.weight")
    lm_head = read("output.weight") if "output.weight" in tensors else embedding
    if (native_head or native_projections) and (
        not lm_head.is_cuda or lm_head.dtype != torch.bfloat16
    ):
        raise ValueError("Native projections require a CUDA BF16 output head")
    if fused_norms and not lm_head.is_cuda:
        raise ValueError("Fused normalization requires a CUDA model")
    rotary_dim = field("rope.dimension_count")
    rope_freqs = field("rope.freq_base") ** (
        -torch.arange(0, rotary_dim, 2, device=device).float() / rotary_dim
    )
    return Model(
        embedding,
        lm_head,
        layers,
        read("output_norm.weight").float(),
        field("attention.layer_norm_rms_epsilon"),
        rope_freqs,
        n_params,
        native_head,
        native_projections,
        fused_norms,
    )

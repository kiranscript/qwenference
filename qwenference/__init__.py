"""Minimal Qwen3.5 and Qwen3.8 BF16/F32 GGUF inference engine."""

from functools import cache
from pathlib import Path

import torch
from gguf import GGMLQuantizationType, GGUFReader
from torch.nn import functional as F


@cache
def kernels():
    from torch.utils.cpp_extension import load as load_ext

    src = [str(Path(__file__).with_name("kernels.cu"))]
    load_ext("qwenference_cuda", src, extra_cuda_cflags=["-O3"], is_python_module=False)
    return torch.ops.qwenference


def _rope(x, cos, sin):
    d = 2 * cos.numel()
    a, b = x[:, :d].chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, x[:, d:]), -1)


class Model:
    def __init__(self, path: Path, device="cpu", *, native: bool = False):
        r = GGUFReader(path)
        meta = {k.removeprefix("qwen35."): v.contents() for k, v in r.fields.items()}
        if meta["general.architecture"] != "qwen35":
            raise ValueError("Expected a qwen35 GGUF")
        tensors = {t.name: t for t in r.tensors}
        self.n_params = self.capacity = self.position = 0
        self.native, self._state = native, []
        self._graph = self._tok = self._pos = self._logits = None

        def read(name: str, p: str = "") -> torch.Tensor:
            k = p + name
            t = tensors[k if k in tensors else f"{k}.weight"]
            self.n_params += t.n_elements
            if t.tensor_type == GGMLQuantizationType.BF16:
                raw = t.data.view("i2").copy()
                return torch.from_numpy(raw).view(torch.bfloat16).to(device)
            if t.tensor_type == GGMLQuantizationType.F32:
                return torch.from_numpy(t.data.copy()).to(device)
            raise ValueError(f"Unsupported tensor type for {k}: {t.tensor_type}")

        def read_fused(p, name, *parts):
            if p + name in tensors or f"{p}{name}.weight" in tensors:
                return read(name, p)
            return torch.cat([read(part, p) for part in parts])

        kh, vh = meta["ssm.group_count"], meta["ssm.time_step_rank"]
        hd = meta["ssm.state_size"]
        if vh % kh or meta["ssm.inner_size"] != vh * hd:
            raise ValueError("Unsupported Qwen3.5 recurrent head dimensions")
        ks, vs, qkv_s = kh * hd, vh * hd, (2 * kh + vh) * hd
        # GGUF tiles V heads by repetition. Decode groups them by K head.
        order = torch.arange(vh, device=device).view(vh // kh, kh).T.flatten()

        def grp(v, dim=0, w=1):
            shape = (*v.shape[:dim], vh, w, *v.shape[dim + 1 :])
            return v.reshape(shape).index_select(dim, order).reshape(v.shape)

        def grp_qkv(v):
            qk, rest = v[: 2 * ks], v[2 * ks :]
            return torch.cat([qk, *(grp(c, 0, hd) for c in rest.split(vs))])

        n_layers = meta["block_count"] - meta.get("nextn_predict_layers", 0)
        recurrent = meta.get("attention.recurrent_layers")
        if recurrent is None:
            interval = meta.get("full_attention_interval", 4)
            recurrent = [(i + 1) % interval != 0 for i in range(n_layers)]
        self.layers = []
        for i, linear in enumerate(recurrent[:n_layers]):
            p = f"blk.{i}."
            if linear:
                beta_alpha = read_fused(p, "ssm_beta_alpha", "ssm_beta", "ssm_alpha")
                beta_alpha = torch.cat([grp(c) for c in beta_alpha.chunk(2)])
                attn = (
                    grp_qkv(read_fused(p, "attn_qkv_gate", "attn_qkv", "attn_gate")),
                    beta_alpha,
                    grp_qkv(read("ssm_conv1d", p).reshape(qkv_s, -1)).float(),
                    *(grp(read(k, p)) for k in ("ssm_a", "ssm_dt.bias")),
                    read("ssm_norm", p).float(),
                    grp(read("ssm_out", p), 1, hd),
                )
            else:
                qkv = torch.cat([read(f"attn_{k}", p) for k in "qkv"])
                qn, kn = (read(f"attn_{k}_norm", p).float() for k in "qk")
                attn = (qkv, qn, kn, read("attn_output", p))
            gu = torch.cat((read("ffn_gate", p), read("ffn_up", p)))
            n1, n2 = (read(k, p).float() for k in ("attn_norm", "post_attention_norm"))
            self.layers.append((n1, n2, gu, read("ffn_down", p), attn))

        emb = read("token_embd")
        head = read("output") if "output.weight" in tensors else emb
        if native and (not head.is_cuda or head.dtype != torch.bfloat16):
            raise ValueError("Native decode requires a CUDA BF16 model")
        self.embedding, self.lm_head = emb, head
        self.final_norm = read("output_norm").float()
        self.eps = meta["attention.layer_norm_rms_epsilon"]
        rd, base = meta["rope.dimension_count"], meta["rope.freq_base"]
        self.rope_freqs = base ** (-torch.arange(0, rd, 2, device=device) / rd)
        heads, kv_heads = meta["attention.head_count"], meta["attention.head_count_kv"]
        self.dims = (kh, vh, hd, heads, kv_heads)

    def _mv(self, w, x):
        if self.native and w.dtype == torch.bfloat16:
            return kernels().bf16_matvec(w, x)
        return w.float() @ x

    def _norm(self, x, w, g=None, eps=None):
        e = self.eps if eps is None else eps
        if self.native:
            return kernels().normalize_rows(x, w, g, e)
        if w is None:
            return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + e)
        y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + e) * w
        return y if g is None else y * F.silu(g)

    @torch.inference_mode()
    def prepare(self, capacity: int, *, graph=False, capture=True) -> None:
        if capacity < 1 or (graph and not self.embedding.is_cuda):
            raise ValueError("Invalid decode capacity or non-CUDA graph decode")
        _, vh, hd, _, kv_heads = self.dims
        self.capacity, self.position = capacity, 0
        self._state = [
            (a[2].new_zeros(a[2].shape), a[2].new_zeros(vh, hd, hd))
            if len(a) == 7
            else a[0].new_empty((2, kv_heads, capacity, a[2].numel()), dtype=torch.half)
            for *_, a in self.layers
        ]
        self._graph = self._tok = self._pos = self._logits = None
        if not graph:
            return
        dev = self.embedding.device
        with torch.cuda.device(dev):
            self._tok = torch.zeros(1, device=dev, dtype=torch.int64)
            self._pos = torch.zeros_like(self._tok)
            if not capture:
                return
            self._graph = torch.cuda.CUDAGraph()
            cur, stream = torch.cuda.current_stream(), torch.cuda.Stream()
            stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._forward(self._tok, self._pos)
                self.reset()
            cur.wait_stream(stream)
            with torch.cuda.graph(self._graph, stream=stream):
                self._logits = self._forward(self._tok, self._pos)
                self._pos.add_(1)

    @torch.inference_mode()
    def reset(self) -> None:
        self.position = 0
        if self._pos is not None:
            self._pos.zero_()
        for mem in self._state:
            if isinstance(mem, tuple):
                mem[0].zero_()
                mem[1].zero_()

    @torch.inference_mode()
    def decode(self, token: int) -> torch.Tensor:
        if self.position >= self.capacity or not 0 <= token < self.embedding.size(0):
            raise ValueError("Invalid token or decode capacity exceeded")
        if self._tok is None:
            out = self._forward(token, self.position)
        elif self._graph is None:
            self._tok.fill_(token)
            out = self._forward(self._tok, self._pos)
            self._pos.add_(1)
        else:
            self._tok.fill_(token)
            self._graph.replay()
            out = self._logits
        self.position += 1
        return out

    def _forward(self, token, pos) -> torch.Tensor:
        kh, vh, hd, heads, kv_heads = self.dims
        ks, vs = kh * hd, vh * hd
        angles = pos * self.rope_freqs
        cos, sin = angles.cos(), angles.sin()
        e = self.embedding
        t_tok = isinstance(token, torch.Tensor)
        x = (e.index_select(0, token)[0] if t_tok else e[token]).float()
        for (in_n, post_n, gu, down, attn), mem in zip(self.layers, self._state):
            h = self._norm(x, in_n)
            if len(attn) == 7:
                qkv_g, ba, conv_w, decay_r, dt_b, s_norm, out_w = attn
                conv_s, mat = mem
                proj, gate = self._mv(qkv_g, h).split((2 * ks + vs, vs))
                beta, alpha = self._mv(ba, h).chunk(2)
                win = torch.cat((conv_s[:, 1:], proj[:, None]), 1)
                conv_s.copy_(win)
                q, k, v = F.silu((win * conv_w).sum(1)).split((ks, ks, vs))
                q, k = (self._norm(t.view(-1, hd), None, eps=1e-6) for t in (q, k))
                if (rep := vh // kh) != 1:
                    q, k = q.repeat_interleave(rep, 0), k.repeat_interleave(rep, 0)
                mat.mul_((decay_r * F.softplus(alpha + dt_b)).exp()[:, None, None])
                pred = torch.bmm(k[:, None, :], mat).squeeze(1)
                delta = (v.view(vh, hd) - pred) * beta.sigmoid()[:, None]
                mat.addcmul_(k[:, :, None], delta[:, None, :])
                mixed = torch.bmm(q[:, None, :], mat).squeeze(1) * hd**-0.5
                gated = self._norm(mixed, s_norm, gate.view_as(mixed))
                y = self._mv(out_w, gated.flatten())
            else:
                qkv_w, q_norm, k_norm, out_w = attn
                k_cache, v_cache = mem
                fhd, kv = k_norm.numel(), kv_heads * k_norm.numel()
                q_gate, k, v = self._mv(qkv_w, h).split((2 * heads * fhd, kv, kv))
                q, gate = q_gate.view(heads, 2 * fhd).chunk(2, -1)
                q = _rope(self._norm(q, q_norm), cos, sin)
                k = _rope(self._norm(k.view(kv_heads, fhd), k_norm), cos, sin)
                v = v.view(kv_heads, fhd)
                if isinstance(pos, torch.Tensor):
                    k_cache.index_copy_(1, pos, k[:, None, :].half())
                    v_cache.index_copy_(1, pos, v[:, None, :].half())
                    ctx = kernels().decode_attention(q, k_cache, v_cache, pos)
                else:
                    k_cache[:, pos].copy_(k)
                    v_cache[:, pos].copy_(v)
                    q = q.view(kv_heads, heads // kv_heads, fhd)
                    k_f = k_cache[:, : pos + 1].float()
                    v_f = v_cache[:, : pos + 1].float()
                    scores = (q @ k_f.transpose(-1, -2)) * fhd**-0.5
                    ctx = (scores.softmax(-1) @ v_f).view_as(gate)
                y = self._mv(out_w, (ctx * gate.sigmoid()).flatten())
            x = x + y
            gate, up = self._mv(gu, self._norm(x, post_n)).chunk(2)
            x = x + self._mv(down, F.silu(gate) * up)
        return self._mv(self.lm_head, self._norm(x, self.final_norm))

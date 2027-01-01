"""V6.1: static projection packing; optional experimental FP16 GEMMs.
The five V5 slots, caches, RoPE, norms and attention semantics are unchanged.
"""
import torch
import torch.nn.functional as F
from gdnbench.model import Qwen35, rmsnorm_zc, rotate_half
from gdnbench.backbone import SlotBackbone

GROUPS = {"mlp": ("gate", "up"), "gdn": ("qkv", "z", "b", "a"),
          "attn": ("q", "k", "v")}


class ProjectionModel(Qwen35):
    def __init__(self, weights, dims, groups=(), fp16=False):
        super().__init__(weights, dims)
        self.groups = frozenset(groups)
        if self.groups - GROUPS.keys():
            raise ValueError("unknown projection group")
        self.fp16 = bool(fp16)
        # Repack once at construction, never during timed forward.
        # Only replace our own layer references; never mutate source tensors.
        with torch.no_grad():
            for layer in self.layers:
                kind = "gdn" if layer["type"] == "linear_attention" else "attn"
                for group in ("mlp", kind):
                    names = GROUPS[group]
                    if group in self.groups:
                        mats = [layer[n] for n in names]
                        layer[group + "_sizes"] = tuple(w.shape[0] for w in mats)
                        if self.fp16:
                            mats = [w.to(torch.float16) for w in mats]
                        layer[group + "_packed"] = torch.cat(mats, dim=0).contiguous()
                        for n in names:
                            del layer[n]
                    elif self.fp16:
                        for n in names:
                            layer[n] = layer[n].to(torch.float16)
                if self.fp16:
                    for n in ("down", "out" if kind == "gdn" else "o"):
                        layer[n] = layer[n].to(torch.float16)

    @staticmethod
    def _linear(x, w):
        if x.dtype == w.dtype:
            return F.linear(x, w)
        # Retain original model dtype at every projection output boundary.
        return F.linear(x.to(w.dtype), w).to(x.dtype)

    def _project(self, layer, x, group):
        if group in self.groups:
            y = self._linear(x, layer[group + "_packed"])
            return y.split(layer[group + "_sizes"], dim=-1)
        return tuple(self._linear(x, layer[n]) for n in GROUPS[group])

    def _gdn(self, i, L, x, cache, slots, decode):
        if "gdn" not in self.groups and not self.fp16:
            return super()._gdn(i, L, x, cache, slots, decode)
        B, T, _ = x.shape
        d = self.dims
        qkv, z, b, a = self._project(L, x, "gdn")
        if decode:
            q1 = slots.conv1d_decode(qkv[:, 0].contiguous(), cache.conv[i], L["conv_w"])
            o = slots.gdn_decode(q1.contiguous(), a[:, 0].contiguous(),
                                 b[:, 0].contiguous(), L["A_log"], L["dt_bias"], cache.ssm[i])
        else:
            qkv, cache.conv[i] = slots.conv1d_prefill(qkv.contiguous(), L["conv_w"])
            o, cache.ssm[i] = slots.gdn_prefill(qkv.contiguous(), a.contiguous(),
                                                 b.contiguous(), L["A_log"], L["dt_bias"])
        y = slots.gated_rmsnorm(o.reshape(-1, d.lin_dv).contiguous(),
                               z.contiguous().reshape(-1, d.lin_dv),
                               L["norm_w"], d.eps)
        return self._linear(y.reshape(B, T, -1), L["out"])

    def _attn(self, i, L, x, cache, cos, sin, pos0, decode):
        if "attn" not in self.groups and not self.fp16:
            return super()._attn(i, L, x, cache, cos, sin, pos0, decode)
        B, T, _ = x.shape
        d = self.dims
        qg, k, v = self._project(L, x, "attn")
        q, gate = qg.reshape(B, T, d.n_heads, 2 * d.head_dim).chunk(2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = rmsnorm_zc(q, L["q_norm"], d.eps).transpose(1, 2)
        k = rmsnorm_zc(k.reshape(B, T, d.n_kv_heads, d.head_dim),
                       L["k_norm"], d.eps).transpose(1, 2)
        v = v.reshape(B, T, d.n_kv_heads, d.head_dim).transpose(1, 2)
        rd = d.rotary_dim
        c, s = cos[None, None], sin[None, None]
        q = torch.cat((q[..., :rd] * c + rotate_half(q[..., :rd]) * s, q[..., rd:]), dim=-1)
        k = torch.cat((k[..., :rd] * c + rotate_half(k[..., :rd]) * s, k[..., rd:]), dim=-1)
        end = pos0 + T
        cache.k[i][:, :, pos0:end] = k
        cache.v[i][:, :, pos0:end] = v
        out = F.scaled_dot_product_attention(
            q, cache.k[i][:, :, :end], cache.v[i][:, :, :end],
            is_causal=not decode, enable_gqa=True, scale=d.head_dim ** -0.5)
        out = out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate)
        return self._linear(out, L["o"])

    @torch.no_grad()
    def forward(self, ids, cache, slots, all_logits=False):
        d = self.dims
        B, T = ids.shape
        pos0 = cache.length
        decode = pos0 > 0
        assert not decode or T == 1
        assert pos0 + T <= cache.max_len
        h = F.embedding(ids, self.embed)
        pos = torch.arange(pos0, pos0 + T, device=self.device, dtype=torch.float)
        freqs = pos[:, None] * self.inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)
        for i, L in enumerate(self.layers):
            x = rmsnorm_zc(h, L["in_norm"], d.eps)
            if L["type"] == "linear_attention":
                x = self._gdn(i, L, x, cache, slots, decode)
            else:
                x = self._attn(i, L, x, cache, cos, sin, pos0, decode)
            h = h + x
            x = rmsnorm_zc(h, L["post_norm"], d.eps)
            gate, up = self._project(L, x, "mlp")
            h = h + self._linear(F.silu(gate) * up, L["down"])
        h = rmsnorm_zc(h, self.final_norm, d.eps)
        if not all_logits:
            h = h[:, -1:]
        cache.length += T
        # Preserve BF16 embedding and tied LM head for this round.
        return F.linear(h, self.embed)


class ProjectionBackbone(SlotBackbone):
    def __init__(self, weights, dims, slots, groups=(), fp16=False):
        self.model = ProjectionModel(weights, dims, groups, fp16)
        self.slots = slots
        self.cache = None

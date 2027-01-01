"""Standalone and residual-fused zero-centred RMSNorm for V6.4."""
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
from gdnbench.model import rmsnorm_zc

_EXT = None

def extension():
    global _EXT
    if _EXT is None:
        _EXT = load(name="gdn_v65_norm_cuda", sources=[str(Path(__file__).with_suffix(".cu"))],
                    extra_cuda_cflags=["-O3", "--fmad=false"], verbose=False)
    return _EXT

def compatible(x, w):
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
            and w.device == x.device and w.is_contiguous() and w.ndim == 1
            and w.numel() == x.shape[-1] and w.dtype in (torch.bfloat16, torch.float32))

def norm(x, w, eps, threads):
    if compatible(x, w):
        return extension().norm(x, w, eps, threads)
    return rmsnorm_zc(x, w, eps)

def add_norm(r, x, w, eps, threads):
    if (compatible(x, w) and r.dtype == x.dtype and r.device == x.device
            and r.shape == x.shape and r.is_contiguous()):
        return extension().add_norm(r, x, w, eps, threads)
    h = r + x
    return h, norm(h,w,eps,threads)

class NormForward:
    """Mixin: keep inherited GDN/full-attention/precision choices intact."""
    norm_mode = "standalone"
    norm_threads = 128

    @torch.no_grad()
    def forward(self, ids, cache, slots, all_logits=False):
        d = self.dims
        B,T = ids.shape
        pos0 = cache.length
        decode = pos0 > 0
        assert not decode or T == 1
        assert pos0 + T <= cache.max_len
        h = F.embedding(ids, self.embed)
        pos = torch.arange(pos0, pos0+T, device=self.device, dtype=torch.float)
        freqs = pos[:, None] * self.inv_freq[None]
        emb = torch.cat((freqs, freqs),dim=-1)
        cos,sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)
        threads = self.norm_threads
        fused = self.norm_mode == "fused"
        x = norm(h,self.layers[0]["in_norm"],d.eps,threads)
        for i,L in enumerate(self.layers):
            if L["type"] == "linear_attention":
                out = self._gdn(i,L,x,cache,slots,decode)
            else:
                out = self._attn(i,L,x,cache,cos,sin,pos0,decode)
            if fused:
                h,x = add_norm(h,out,L["post_norm"],d.eps,threads)
            else:
                h = h+out
                x = norm(h,L["post_norm"],d.eps,threads)
            gate,up = self._project(L,x,"mlp")
            out = self._linear(F.silu(gate)*up,L["down"])
            w = self.layers[i+1]["in_norm"] if i+1<len(self.layers) else self.final_norm
            if fused:
                h,x = add_norm(h,out,w,d.eps,threads)
            else:
                h = h+out
                x = norm(h,w,d.eps,threads)
        if not all_logits:
            x = x[:, -1:]
        cache.length += T
        return F.linear(x,self.embed)

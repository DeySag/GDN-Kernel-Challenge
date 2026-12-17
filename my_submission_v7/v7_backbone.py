"""Recovered V7 (T4): selected V6.3 adaptive + V6.4 efficient_all + V6.5 fused256
+ V6.6 cast + V6.7 head_all + V6.8 graph. V5 slots are provided by caller.
This is a functionally reconstructed source, not a byte-identical Kaggle snapshot.
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from gdnbench.model import rmsnorm_zc, rotate_half
from gdnbench.backbone import SlotBackbone
from v6_projection import ProjectionModel
from v65_norm import NormForward, extension as _v65_load
from v678_tail import TailForward, GraphBackbone


class AdaptiveModel(ProjectionModel):
    def __init__(self, weights, dims):
        super().__init__(weights,dims,groups=("mlp","gdn","attn"),fp16=False)
        self.fp16_weights={}
        with torch.no_grad():
            for layer in self.layers:
                for name,w in layer.items():
                    if name.endswith("_packed") or name in ("down","out","o"):
                        if torch.cuda.get_device_capability(w.device)==(7,5):
                            self.fp16_weights[id(w)]=w.to(torch.float16)

    def _linear(self,x,w):
        rows=x.numel()//x.shape[-1]
        if rows<=4 or id(w) not in self.fp16_weights:
            return F.linear(x,w)
        return F.linear(x.to(torch.float16),self.fp16_weights[id(w)]).to(x.dtype)


class EfficientAttentionModel(AdaptiveModel):
    def __init__(self, weights, dims):
        super().__init__(weights,dims)
        self.attention_mode="efficient_all"
        self.use_efficient=torch.cuda.get_device_capability(self.embed.device)==(7,5)

    def _attn(self,i,L,x,cache,cos,sin,pos0,decode):
        if not self.use_efficient or (decode and self.attention_mode=="efficient_prefill"):
            return super()._attn(i,L,x,cache,cos,sin,pos0,decode)
        B,T,_=x.shape
        d=self.dims
        qg,k,v=self._project(L,x,"attn")
        q,gate=qg.reshape(B,T,d.n_heads,2*d.head_dim).chunk(2,dim=-1)
        gate=gate.reshape(B,T,-1)
        q=rmsnorm_zc(q,L["q_norm"],d.eps).transpose(1,2)
        k=rmsnorm_zc(k.reshape(B,T,d.n_kv_heads,d.head_dim),L["k_norm"],d.eps).transpose(1,2)
        v=v.reshape(B,T,d.n_kv_heads,d.head_dim).transpose(1,2)
        rd=d.rotary_dim
        c,s=cos[None,None],sin[None,None]
        q=torch.cat((q[...,:rd]*c+rotate_half(q[...,:rd])*s,q[...,rd:]),dim=-1)
        k=torch.cat((k[...,:rd]*c+rotate_half(k[...,:rd])*s,k[...,rd:]),dim=-1)
        end=pos0+T
        cache.k[i][:,:,pos0:end]=k
        cache.v[i][:,:,pos0:end]=v
        ratio=d.n_heads//d.n_kv_heads
        qh=q.half().contiguous()
        kh=cache.k[i][:,:,:end].half().repeat_interleave(ratio,dim=1)
        vh=cache.v[i][:,:,:end].half().repeat_interleave(ratio,dim=1)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out=F.scaled_dot_product_attention(qh,kh,vh,is_causal=not decode,scale=d.head_dim**-0.5)
        out=out.to(x.dtype)
        out=out.transpose(1,2).reshape(B,T,-1)
        out=out*torch.sigmoid(gate)
        return self._linear(out,L["o"])


class V65Model(NormForward,EfficientAttentionModel):
    norm_mode="fused"
    norm_threads=256


class V7Model(TailForward,V65Model):
    activation_mode="cast"
    head_mode="all"


class V7Backbone(GraphBackbone,SlotBackbone):
    graph_enabled=True
    def __init__(self,weights,dims,slots):
        self.slots=slots
        _v65_load()
        self.model=V7Model(weights,dims)
        self.cache=None
        self._drop_graph()

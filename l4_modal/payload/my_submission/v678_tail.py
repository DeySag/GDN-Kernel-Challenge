"""V6.6–8: SwiGLU, tied LM head precision and guarded fixed-capacity decode graphs."""
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load
from torch.nn.attention import sdpa_kernel, SDPBackend
from gdnbench.model import rmsnorm_zc, rotate_half
from v65_norm import norm, add_norm

_ACT = None
def activation_extension():
    global _ACT
    if _ACT is None:
        _ACT = load(name="gdn_v66_swiglu_cuda", sources=[str(Path(__file__).with_name("v66_swiglu.cu"))],
                    extra_cuda_cflags=["-O3","--fmad=false"], verbose=False)
    return _ACT

class TailForward:
    activation_mode="original"
    head_mode="original"

    def __init__(self,weights,dims):
        super().__init__(weights,dims)
        self.head_half = None
        if self.activation_mode != "original":
            activation_extension()
        if self.head_mode != "original" and torch.cuda.get_device_capability(self.embed.device)==(7,5):
            self.head_half = self.embed.to(torch.float16)

    def _mlp_tail(self, gate, up, down):
        if self.activation_mode=="original" or gate.dtype!=torch.bfloat16 or not gate.is_cuda:
            return self._linear(F.silu(gate)*up,down)
        width=gate.shape[-1]
        g,u=gate.reshape(-1,width),up.reshape(-1,width)
        if g.stride(-1)!=1 or u.stride(-1)!=1:
            return self._linear(F.silu(gate)*up,down)
        w16=self.fp16_weights.get(id(down))
        direct=self.activation_mode=="cast" and g.shape[0]>4 and w16 is not None
        y=activation_extension().swiglu(g,u,direct).reshape(gate.shape)
        if direct:
            return F.linear(y,w16).to(gate.dtype)
        return self._linear(y,down)

    def _head(self,x):
        rows=x.numel()//x.shape[-1]
        if self.head_half is not None and (self.head_mode=="all" or rows>4):
            return F.linear(x.to(torch.float16),self.head_half).to(x.dtype)
        return F.linear(x,self.embed)

    def _body(self,ids,cache,slots,cos,sin,pos0,decode,all_logits,graph_pos=None,mask=None):
        d=self.dims
        h=F.embedding(ids,self.embed)
        threads=self.norm_threads
        x=norm(h,self.layers[0]["in_norm"],d.eps,threads)
        for i,L in enumerate(self.layers):
            if L["type"]=="linear_attention":
                out=self._gdn(i,L,x,cache,slots,decode)
            elif graph_pos is not None:
                out=self._static_attn(i,L,x,cache,cos,sin,graph_pos,mask)
            else:
                out=self._attn(i,L,x,cache,cos,sin,pos0,decode)
            h,x=add_norm(h,out,L["post_norm"],d.eps,threads)
            gate,up=self._project(L,x,"mlp")
            out=self._mlp_tail(gate,up,L["down"])
            w=self.layers[i+1]["in_norm"] if i+1<len(self.layers) else self.final_norm
            h,x=add_norm(h,out,w,d.eps,threads)
        if not all_logits:
            x=x[:,-1:]
        return self._head(x)

    @torch.no_grad()
    def forward(self,ids,cache,slots,all_logits=False):
        _,T=ids.shape
        pos0=cache.length
        decode=pos0>0
        assert not decode or T==1
        assert pos0+T<=cache.max_len
        pos=torch.arange(pos0,pos0+T,device=self.device,dtype=torch.float)
        freqs=pos[:,None]*self.inv_freq[None]
        emb=torch.cat((freqs,freqs),dim=-1)
        y=self._body(ids,cache,slots,emb.cos().to(self.dtype),emb.sin().to(self.dtype),
                     pos0,decode,all_logits)
        cache.length+=T
        return y

    def _static_attn(self,i,L,x,cache,cos,sin,pos,mask):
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
        # Device-side cache update; never read position on host during capture.
        cache.k[i].index_copy_(2,pos,k)
        cache.v[i].index_copy_(2,pos,v)
        ratio=d.n_heads//d.n_kv_heads
        kh=cache.k[i].half().repeat_interleave(ratio,dim=1)
        vh=cache.v[i].half().repeat_interleave(ratio,dim=1)
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            out=F.scaled_dot_product_attention(q.half().contiguous(),kh,vh,
                       attn_mask=mask,is_causal=False,scale=d.head_dim**-0.5)
        out=out.to(x.dtype).transpose(1,2).reshape(B,T,-1)*torch.sigmoid(gate)
        return self._linear(out,L["o"])

    @torch.no_grad()
    def graph_step(self,ids,cache,slots,pos,indices):
        freqs=pos.float()[:,None]*self.inv_freq[None]
        emb=torch.cat((freqs,freqs),dim=-1)
        # Additive mask retains all positions <= current cursor, excludes padded tail.
        mask=torch.where(indices<=pos,0.0,float("-inf")).to(torch.float16).view(1,1,1,-1)
        return self._body(ids,cache,slots,emb.cos().to(self.dtype),emb.sin().to(self.dtype),
                          None,True,False,graph_pos=pos,mask=mask)[:,-1]

class GraphBackbone:
    """Mixin for SlotBackbone. Capture is a disposable optimisation, not a requirement."""
    graph_enabled=False

    def _drop_graph(self):
        self._graph=None
        self._gout=None
        self._gids=None
        self._gpos=None
        self._gindices=None

    @staticmethod
    def _states(cache):
        return [v for name in ("conv","ssm","k","v") for v in getattr(cache,name).values()]

    @torch.no_grad()
    def prefill(self,input_ids,max_len):
        self._drop_graph()
        self._limit=max_len
        T=input_ids.shape[1]
        enabled=(self.graph_enabled and max_len>T and
                 torch.cuda.get_device_capability(input_ids.device)==(7,5))
        if not enabled:
            return super().prefill(input_ids,max_len)
        # Pad physical capacity for attention mask alignment; logical limit unchanged.
        padded=((max_len+7)//8)*8
        logits=super().prefill(input_ids,padded)
        tensors=self._states(self.cache)
        backup=[t.clone() for t in tensors]
        static_ids=input_ids[:,-1:].contiguous().clone()
        static_pos=torch.full((1,),T,device=input_ids.device,dtype=torch.long)
        indices=torch.arange(padded,device=input_ids.device,dtype=torch.long)
        stream=torch.cuda.Stream(device=input_ids.device)
        current=torch.cuda.current_stream(input_ids.device)
        def restore():
            for t,b in zip(tensors,backup):
                t.copy_(b)
        try:
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                # Eager reference for this exact static graph computation.
                expected=self.model.graph_step(static_ids,self.cache,self.slots,static_pos,indices).clone()
                expected_state=[t.clone() for t in tensors]
                restore()
            current.wait_stream(stream)
            torch.cuda.synchronize(input_ids.device)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                gout=self.model.graph_step(static_ids,self.cache,self.slots,static_pos,indices)
            # Capture may have touched memory; reset before the independent replay audit.
            restore()
            graph.replay()
            torch.cuda.synchronize(input_ids.device)
            if not torch.allclose(gout,expected,rtol=1e-3,atol=1e-4):
                raise RuntimeError("graph logits replay audit failed")
            for a,b in zip(tensors,expected_state):
                if not torch.allclose(a,b,rtol=1e-5,atol=1e-6):
                    raise RuntimeError("graph recurrent/KV state replay audit failed")
            restore()
            torch.cuda.synchronize(input_ids.device)
            self._graph,self._gout=graph,gout
            self._gids,self._gpos,self._gindices=static_ids,static_pos,indices
            print("GRAPH_READY",input_ids.shape[0],T,max_len,flush=True)
        except Exception as e:
            # Do not silently use incorrect or partially captured state.
            current.wait_stream(stream)
            restore()
            torch.cuda.synchronize(input_ids.device)
            self._drop_graph()
            print("GRAPH_FALLBACK",type(e).__name__,str(e)[:500],flush=True)
        return logits

    @torch.no_grad()
    def decode(self,input_ids):
        if self.cache.length>=self._limit:
            raise ValueError("decode exceeds declared capacity")
        if self._graph is None:
            return super().decode(input_ids)
        self._gids.copy_(input_ids[:,None])
        self._gpos.fill_(self.cache.length)
        self._graph.replay()
        self.cache.length+=1
        # Public logits must be independent of later replay writes.
        return self._gout.clone()

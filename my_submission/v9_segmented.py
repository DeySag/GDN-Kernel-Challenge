"""Split CUDA graphs at dynamic GQA boundaries. No masked attention.

All compute and state layouts remain V8. Only scheduling differs.
Each graph owns its private allocator pool and persistent boundary tensors.
SDPA stays eager with its genuine, growing KV slice and native GQA dispatcher.
"""
import torch
import torch.nn.functional as F
from gdnbench.model import rmsnorm_zc, rotate_half
from gdnbench.backbone import SlotBackbone
from v8_backbone import AdaBackbone, _norm, _close, _logits_agree


class Segments:
    def __init__(self, model, cache, slots, token, position):
        self.m, self.cache, self.slots = model, cache, slots
        self.ids = token[:, None].contiguous().clone()
        self.pos = torch.full((1,), position, device=token.device, dtype=torch.long)
        self.attn = [i for i, L in enumerate(model.layers)
                     if L["type"] != "linear_attention"]
        self.graphs, self.boundaries, self.inputs = [], [], []
        self.logits = None

    def tail(self, i, h, out):
        m = self.m
        L = m.layers[i]
        d = m.dims
        h, x = _norm(out, L["post_norm"], d.eps, m.norm_threads, r=h)
        gate, up = m._project(L, x, "mlp")
        out = m._mlp_tail(gate, up, L["down"])
        w = m.final_norm if i+1 == len(m.layers) else m.layers[i+1]["in_norm"]
        return _norm(out, w, d.eps, m.norm_threads, r=h)

    def advance(self, start, h, x, cos, sin):
        m, c, d = self.m, self.cache, self.m.dims
        for i in range(start, len(m.layers)):
            L = m.layers[i]
            if L["type"] == "linear_attention":
                out = m._gdn(i, L, x, c, self.slots, True)
                h, x = self.tail(i, h, out)
                continue
            B,T,_ = x.shape
            qg,k,v = m._project(L,x,"attn")
            q,gate = qg.reshape(B,T,d.n_heads,2*d.head_dim).chunk(2,dim=-1)
            gate = gate.reshape(B,T,-1)
            q = rmsnorm_zc(q,L["q_norm"],d.eps).transpose(1,2)
            k = rmsnorm_zc(k.reshape(B,T,d.n_kv_heads,d.head_dim),
                           L["k_norm"],d.eps).transpose(1,2)
            v = v.reshape(B,T,d.n_kv_heads,d.head_dim).transpose(1,2)
            rd=d.rotary_dim
            co,si=cos[None,None],sin[None,None]
            q=torch.cat((q[...,:rd]*co+rotate_half(q[...,:rd])*si,q[...,rd:]),dim=-1)
            k=torch.cat((k[...,:rd]*co+rotate_half(k[...,:rd])*si,k[...,rd:]),dim=-1)
            c.k[i].index_copy_(2,self.pos,k)
            c.v[i].index_copy_(2,self.pos,v)
            return h,q,gate,cos,sin
        return m._head(x[:,-1:])[:,-1]

    def first(self):
        m=self.m
        freqs=self.pos.float()[:,None]*m.inv_freq[None]
        emb=torch.cat((freqs,freqs),dim=-1)
        cos,sin=emb.cos().to(m.dtype),emb.sin().to(m.dtype)
        h=F.embedding(self.ids,m.embed)
        x=_norm(h,m.layers[0]["in_norm"],m.dims.eps,m.norm_threads)
        return self.advance(0,h,x,cos,sin)

    def sdpa(self,i,boundary,position):
        # Preserve the exact eager attention call, including unpadded KV strides.
        # This is deliberately outside capture: length is a host integer.
        q=boundary[1]
        end=position+1
        return F.scaled_dot_product_attention(
            q,self.cache.k[i][:,:,:end],self.cache.v[i][:,:,:end],
            is_causal=False,enable_gqa=True,scale=self.m.dims.head_dim**-0.5)

    def continuation(self,i,boundary,out):
        h,q,gate,cos,sin=boundary
        B,T,_=h.shape
        out=out.transpose(1,2).reshape(B,T,-1)*torch.sigmoid(gate)
        out=self.m._linear(out,self.m.layers[i]["o"])
        h,x=self.tail(i,h,out)
        return self.advance(i+1,h,x,cos,sin)

    def eager_warm(self,position):
        b=self.first()
        for i in self.attn:
            b=self.continuation(i,b,self.sdpa(i,b,position))
        return b

    def capture(self,side,position):
        # Capture on a non-default stream. Replays below run on the calling
        # stream, where all producer/consumer dependencies are ordered.
        def record(fn):
            g=torch.cuda.CUDAGraph()
            current=torch.cuda.current_stream(self.ids.device)
            side.wait_stream(current)
            with torch.cuda.graph(g,stream=side):
                out=fn()
            current.wait_stream(side)
            self.graphs.append(g)
            g.replay()
            return out
        b=record(self.first)
        for i in self.attn:
            self.boundaries.append(b)
            out=self.sdpa(i,b,position)
            buf=torch.empty_like(out,memory_format=torch.preserve_format)
            buf.copy_(out)
            self.inputs.append(buf)
            # Each reference points to live, persistent tensors, never a
            # temporary replay output with an expired graph allocation.
            b=record(lambda i=i,b=b,buf=buf:self.continuation(i,b,buf))
        self.logits=b

    def replay(self,token,position):
        self.ids.copy_(token[:,None])
        self.pos.fill_(position)
        self.graphs[0].replay()
        for j,i in enumerate(self.attn):
            self.inputs[j].copy_(self.sdpa(i,self.boundaries[j],position))
            self.graphs[j+1].replay()
        return self.logits.clone()


class SegmentedBackbone(AdaBackbone):
    def _drop_graph(self):
        super()._drop_graph()
        self._segmented=None

    @torch.no_grad()
    def prefill(self,input_ids,max_len):
        self._drop_graph()
        self._limit=max_len
        T=input_ids.shape[1]
        # No artificial capacity padding and no change to timed prefill.
        logits=SlotBackbone.prefill(self,input_ids,max_len)
        if not self._enable_graph or max_len<=T:
            return logits
        tensors=self._states(self.cache)
        cache_bytes=sum(t.numel()*t.element_size() for t in tensors)
        torch.cuda.empty_cache()
        free,_=torch.cuda.mem_get_info(input_ids.device)
        if free<3*cache_bytes+(1<<30):
            print("V9_SEGMENTED_FALLBACK memory_guard",flush=True)
            return logits
        backup=None
        side=None
        plan=None
        current=torch.cuda.current_stream(input_ids.device)
        def restore():
            if backup is not None:
                for t,b in zip(tensors,backup,strict=True):
                    t.copy_(b)
            self.cache.length=T
        try:
            backup=[t.clone() for t in tensors]
            tokens=[input_ids[:,-1].contiguous()]
            if max_len-T>=2:
                tokens.append((tokens[0]+1)%self.model.dims.vocab)
            expected=[SlotBackbone.decode(self,t).clone() for t in tokens]
            expected_state=[t.clone() for t in tensors]
            restore()
            plan=Segments(self.model,self.cache,self.slots,tokens[0],T)
            side=torch.cuda.Stream(device=input_ids.device)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                plan.eager_warm(T)
            current.wait_stream(side)
            restore()
            torch.cuda.synchronize(input_ids.device)
            plan.capture(side,T)
            restore()
            for j,t in enumerate(tokens):
                actual=plan.replay(t,T+j)
                if not _logits_agree(actual,expected[j]):
                    raise RuntimeError(f"eager/segmented logits disagree at audit step {j}")
            for t,e in zip(tensors,expected_state,strict=True):
                limits=(.001,.002) if t.dtype==torch.float32 else (.01,.02)
                if not _close(t,e,*limits):
                    raise RuntimeError("eager/segmented state audit failed")
            restore()
            torch.cuda.synchronize(input_ids.device)
            self._segmented=plan
            print("V9_SEGMENTED_READY",input_ids.shape[0],T,max_len,len(plan.graphs),flush=True)
        except Exception as exc:
            if side is not None:
                current.wait_stream(side)
            # Restore original state before any eager fallback. Fatal CUDA
            # context errors propagate rather than returning a false pass.
            restore()
            torch.cuda.synchronize(input_ids.device)
            self._drop_graph()
            print("V9_SEGMENTED_FALLBACK",type(exc).__name__,str(exc)[:500],flush=True)
        return logits

    @torch.no_grad()
    def decode(self,input_ids):
        if self.cache.length>=self._limit:
            raise ValueError("decode exceeds declared capacity")
        if self._segmented is None:
            return SlotBackbone.decode(self,input_ids)
        out=self._segmented.replay(input_ids,self.cache.length)
        self.cache.length+=1
        return out

"""Ada-specific backbone: native BF16, registered residuals and KV-group graph.

On SM89 the inherited V7 projection/head methods use BF16, as intended.
Only graph decode changes attention layout. Eager attention uses the existing
PyTorch SDPA dispatcher. Every graph is audited before accepting it.
"""
import torch
import torch.nn.functional as F
from gdnbench.model import rmsnorm_zc,rotate_half
from gdnbench.backbone import SlotBackbone
from v7_backbone import V7Model,V7Backbone
from v65_norm import extension as _v65_load
from v8_native import norm as _norm
from v8_policy import cap_for_mask

def _close(a,b,l2,maxerr):
    """Relative norm and normalized max error; outside timed graph replay."""
    if a.shape!=b.shape or a.dtype!=b.dtype:
        return False
    af,bf=a.float(),b.float()
    diff=af-bf
    # These tests disallow NaN/Inf without a separate all-finite allocation.
    dn,en=diff.norm(),bf.norm()
    dm,em=diff.abs().amax(),bf.abs().amax()
    finite=torch.isfinite(dn)&torch.isfinite(en)&torch.isfinite(dm)&torch.isfinite(em)
    return bool(finite & (dn<=l2*en.clamp_min(1e-12)) &
                (dm<=maxerr*em.clamp_min(1e-12)))

def _logits_agree(actual,expected):
    if not _close(actual,expected,0.004,0.015):
        return False
    # Conservative all-row tie-aware audit, never used to replace actual logits.
    top=actual.argmax(-1,keepdim=True)
    return bool((expected.gather(-1,top)==expected.amax(-1,keepdim=True)).all())

class AdaModel(V7Model):
    def _body(self,ids,cache,slots,cos,sin,pos0,decode,all_logits,graph_pos=None,mask=None):
        d=self.dims
        h=F.embedding(ids,self.embed)
        threads=self.norm_threads
        x=_norm(h,self.layers[0]["in_norm"],d.eps,threads)
        for i,L in enumerate(self.layers):
            if L["type"]=="linear_attention":
                out=self._gdn(i,L,x,cache,slots,decode)
            elif graph_pos is not None:
                out=self._static_attn(i,L,x,cache,cos,sin,graph_pos,mask)
            else:
                out=self._attn(i,L,x,cache,cos,sin,pos0,decode)
            last=i+1==len(self.layers)
            if last and not all_logits and h.shape[1]>1:
                # The final layer's attention/recurrent state is already
                # computed for every position. Its MLP and norms are purely
                # positionwise; earlier positions cannot affect returned logits
                # or any later decoding cache. Do not drop any causal work.
                h=h[:,-1:].contiguous()
                out=out[:,-1:].contiguous()
            h,x=_norm(out,L["post_norm"],d.eps,threads,r=h)
            gate,up=self._project(L,x,"mlp")
            out=self._mlp_tail(gate,up,L["down"])
            w=self.final_norm if last else self.layers[i+1]["in_norm"]
            h,x=_norm(out,w,d.eps,threads,r=h)
        if not all_logits:
            x=x[:,-1:]
        return self._head(x)

    def _static_attn(self,i,L,x,cache,cos,sin,pos,mask):
        B,T,_=x.shape
        d=self.dims
        if T!=1 or d.n_heads%d.n_kv_heads:
            raise ValueError("static GQA needs a one-token decode and integral head groups")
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
        cache.k[i].index_copy_(2,pos,k)
        cache.v[i].index_copy_(2,pos,v)
        # Each KV head serves G query heads independently. Treat those G
        # queries as rows of a one-head attention problem (NOT causal between
        # them). No repeat_interleave, no BF16->FP16 KV copy.
        G=d.n_heads//d.n_kv_heads
        heads=B*d.n_kv_heads
        q=q.reshape(heads,1,G,d.head_dim).contiguous()
        kc=cache.k[i]
        vc=cache.v[i]
        K=kc.reshape(heads,1,kc.shape[-2],d.head_dim)
        V=vc.reshape(heads,1,vc.shape[-2],d.head_dim)
        # Default SDPA dispatch: no hard dependency on a particular fused
        # backend. The additive mask excludes unwritten capacity.
        o=F.scaled_dot_product_attention(q,K,V,attn_mask=mask,
                       is_causal=False,dropout_p=0.0,scale=d.head_dim**-0.5)
        o=o.reshape(B,d.n_heads,1,d.head_dim).transpose(1,2).reshape(B,1,-1)
        return self._linear(o*torch.sigmoid(gate),L["o"])

    @torch.no_grad()
    def graph_step(self,ids,cache,slots,pos,indices):
        freqs=pos.float()[:,None]*self.inv_freq[None]
        emb=torch.cat((freqs,freqs),dim=-1)
        mask=torch.where(indices<=pos,0.0,float("-inf")).to(self.dtype).view(1,1,1,-1)
        return self._body(ids,cache,slots,emb.cos().to(self.dtype),emb.sin().to(self.dtype),
                          None,True,False,graph_pos=pos,mask=mask)[:,-1]

class AdaBackbone(V7Backbone):
    def __init__(self,weights,dims,slots,enable_graph=True):
        self.slots=slots
        _v65_load()
        self.model=AdaModel(weights,dims)
        self.cache=None
        self._drop_graph()
        self._enable_graph=bool(enable_graph)
        self._limit=0

    @torch.no_grad()
    def prefill(self,input_ids,max_len):
        self._drop_graph()
        self._limit=max_len
        T=input_ids.shape[1]
        if not self._enable_graph or max_len<=T:
            return SlotBackbone.prefill(self,input_ids,max_len)
        padded=cap_for_mask(max_len)
        logits=SlotBackbone.prefill(self,input_ids,padded)
        tensors=self._states(self.cache)
        cache_bytes=sum(t.numel()*t.element_size() for t in tensors)
        # Reserve room for original and expected snapshots, graph private
        # pool and operator workspace. This is a conservative heuristic.
        # Release unused prefill allocator blocks before judging graph headroom.
        # Only the decode setup path performs this; timed prefill is untouched.
        torch.cuda.empty_cache()
        free,_=torch.cuda.mem_get_info(input_ids.device)
        if free<3*cache_bytes+(1<<30):
            print("V8_GRAPH_FALLBACK memory_guard",flush=True)
            return logits
        backup=None
        side=None
        current=torch.cuda.current_stream(input_ids.device)
        graph=None
        expected_state=None
        def restore():
            if backup is not None:
                for t,b in zip(tensors,backup):
                    t.copy_(b)
            self.cache.length=T
        try:
            backup=[t.clone() for t in tensors]
            # Two distinguishable tokens/positions, limited by declared
            # capacity. These are temporary audit inputs, not cached results.
            steps=min(2,max_len-T)
            toks=[input_ids[:,-1].contiguous()]
            if steps==2:
                toks.append((toks[0]+1)%self.model.dims.vocab)
            expected=[]
            for token in toks:
                expected.append(SlotBackbone.decode(self,token).clone())
            expected_state=[t.clone() for t in tensors]
            restore()
            static_ids=toks[0][:,None].contiguous().clone()
            static_pos=torch.full((1,),T,device=input_ids.device,dtype=torch.long)
            indices=torch.arange(padded,device=input_ids.device,dtype=torch.long)
            side=torch.cuda.Stream(device=input_ids.device)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                # Precompile/warm all static attention and CUDA paths.
                self.model.graph_step(static_ids,self.cache,self.slots,static_pos,indices)
            current.wait_stream(side)
            restore()
            torch.cuda.synchronize(input_ids.device)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=side):
                gout=self.model.graph_step(static_ids,self.cache,self.slots,static_pos,indices)
            restore()
            # Audit against the genuine eager decode, not a replay of the
            # same static calculation alone. Verify dynamic token and cursor.
            for j,token in enumerate(toks):
                static_ids.copy_(token[:,None])
                static_pos.fill_(T+j)
                graph.replay()
                if not _logits_agree(gout,expected[j]):
                    raise RuntimeError(f"eager/graph logits disagree at audit step {j}")
            for t,e in zip(tensors,expected_state):
                limits=(0.001,0.002) if t.dtype==torch.float32 else (0.01,0.02)
                if not _close(t,e,*limits):
                    raise RuntimeError("eager/graph state audit failed")
            restore()
            torch.cuda.synchronize(input_ids.device)
            self._graph,self._gout=graph,gout
            self._gids,self._gpos,self._gindices=static_ids,static_pos,indices
            print("V8_GRAPH_READY",input_ids.shape[0],T,max_len,flush=True)
        except Exception as exc:
            # Do not advertise a graph until all audits pass. Restore the
            # original recurrent and KV state. If the CUDA context cannot
            # recover, allow the restore error to propagate, not fake success.
            if side is not None:
                current.wait_stream(side)
            restore()
            torch.cuda.synchronize(input_ids.device)
            self._drop_graph()
            print("V8_GRAPH_FALLBACK",type(exc).__name__,str(exc)[:300],flush=True)
        finally:
            # Avoid retaining audit snapshots in the live graph/backbone.
            del backup,expected_state
        return logits

    @torch.no_grad()
    def decode(self,input_ids):
        if self.cache.length>=self._limit:
            raise ValueError("decode exceeds declared capacity")
        if self._graph is None:
            return SlotBackbone.decode(self,input_ids)
        self._gids.copy_(input_ids[:,None])
        self._gpos.fill_(self.cache.length)
        self._graph.replay()
        self.cache.length+=1
        return self._gout.clone()

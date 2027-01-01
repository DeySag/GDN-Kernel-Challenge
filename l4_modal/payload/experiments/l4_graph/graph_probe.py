#!/usr/bin/env python3
"""Focused L4 diagnostic. Never modifies or promotes the original submission.

Each case uses one actual V8 prefill and identical restored cache states.
A: original dynamic eager decode. B: static eager decode. C: CUDA graph replay.
Test attention layout/backend only; retain the original V8 graph numerical gate.
An eligible variant must ALSO agree with its own static eager execution and
pass an independent eight-step trajectory. Then measure 32-step latency.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import traceback
from types import MethodType
import time

ROOT = Path(__file__).resolve().parents[2]
CASES = {"small": (1, 512), "b1": (1, 4096), "b64": (64, 1024)}
MODES = ("grouped_auto", "native_auto", "grouped_efficient",
         "expanded_efficient", "native_cudnn")
OPTIONAL_MODES = ("grouped_math",)
ALL_MODES = MODES + OPTIONAL_MODES

def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)

def view_state(cache):
    return [(f"{kind}.{layer}", value)
            for kind in ("conv", "ssm", "k", "v")
            for layer, value in getattr(cache, kind).items()]

def clone_state(named):
    return [t.clone() for _, t in named]

def restore_state(named, snapshot):
    for (_, t), v in zip(named, snapshot, strict=True):
        t.copy_(v)

def metrics(torch, actual, expected, logits=False):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return {"finite": False, "shape_or_dtype_mismatch": True}
    a, b = actual.float(), expected.float()
    diff = a - b
    dnorm, bnorm = diff.norm(), b.norm()
    dmax, bmax = diff.abs().amax(), b.abs().amax()
    finite = bool(torch.isfinite(dnorm) & torch.isfinite(bnorm) &
                  torch.isfinite(dmax) & torch.isfinite(bmax))
    m = {"finite": finite,
         "rel_l2": float(dnorm / bnorm.clamp_min(1e-12)) if finite else None,
         "max_rel": float(dmax / bmax.clamp_min(1e-12)) if finite else None,
         "max_abs": float(dmax) if finite else None}
    if logits and finite:
        best = actual.argmax(-1, keepdim=True)
        base_top = expected.max(-1, keepdim=True).values
        misses = expected.gather(-1, best) != base_top
        m.update(rows=actual.shape[0], top1_mismatches=int(misses.sum().item()),
                 strict_mismatches=int((actual.argmax(-1) != expected.argmax(-1)).sum().item()),
                 max_top1_gap=float((base_top.float()-expected.gather(-1,best).float()).amax()))
    return m

def bounded(m, rel, maxrel):
    return bool(m.get("finite") and m["rel_l2"] <= rel and m["max_rel"] <= maxrel)

def logits_gate(m):
    # Identical to v8_backbone._logits_agree, including every row's top1.
    return bounded(m, .004, .015) and m.get("top1_mismatches") == 0

def state_comparison(torch, named, expected, replay_exact=False):
    rows = []
    for (name, value), ref in zip(named, expected, strict=True):
        m = metrics(torch, value, ref)
        limits = (.001, .002) if value.dtype == torch.float32 else (.01, .02)
        m["passed"] = bounded(m, *limits)
        if replay_exact:
            # Additional exact-static replay check, from the original V7 graph audit.
            m["replay_allclose"] = bool(torch.allclose(value, ref, rtol=1e-5, atol=1e-6))
            m["passed"] &= m["replay_allclose"]
        rows.append({"tensor": name, **m})
    return {"passed": all(x["passed"] for x in rows),
            "failed": [x["tensor"] for x in rows if not x["passed"]],
            "max_rel_l2": max((x["rel_l2"] for x in rows if x.get("rel_l2") is not None), default=None),
            "max_rel": max((x["max_rel"] for x in rows if x.get("max_rel") is not None), default=None),
            "tensors": rows}

def sdpa_variant(torch, F, q, kc, vc, mask, mode):
    """q [B,Hq,1,D], KV [B,Hkv,capacity,D]. No causal mask between head groups."""
    from torch.nn.attention import sdpa_kernel, SDPBackend
    B,Hq,_,D = q.shape
    Hkv=kc.shape[1]
    if Hq % Hkv:
        raise ValueError("Nonintegral head grouping")
    G=Hq//Hkv
    backend = {
        "grouped_efficient": "EFFICIENT_ATTENTION",
        "expanded_efficient": "EFFICIENT_ATTENTION",
        "native_cudnn": "CUDNN_ATTENTION",
        "grouped_math": "MATH",
    }.get(mode)
    ctx=sdpa_kernel(getattr(SDPBackend,backend)) if backend else nullcontext()
    with ctx:
        if mode.startswith("grouped_"):
            out=F.scaled_dot_product_attention(
                q.reshape(B*Hkv,1,G,D).contiguous(),
                kc.reshape(B*Hkv,1,kc.shape[-2],D),
                vc.reshape(B*Hkv,1,vc.shape[-2],D),
                attn_mask=mask,is_causal=False,dropout_p=0.0,scale=D**-0.5)
            return out.reshape(B,Hq,1,D)
        if mode=="expanded_efficient":
            return F.scaled_dot_product_attention(
                q.contiguous(),kc.repeat_interleave(G,dim=1),vc.repeat_interleave(G,dim=1),
                attn_mask=mask,is_causal=False,dropout_p=0.0,scale=D**-0.5)
        if mode in ("native_auto","native_cudnn"):
            return F.scaled_dot_product_attention(q,kc,vc,attn_mask=mask,
                is_causal=False,dropout_p=0.0,enable_gqa=True,scale=D**-0.5)
        raise ValueError(mode)

def make_static_method(mode):
    """Same projection, cache update, RoPE and gate as V8; only SDPA changes."""
    import torch
    import torch.nn.functional as F
    from gdnbench.model import rmsnorm_zc,rotate_half
    def static(model,i,L,x,cache,cos,sin,pos,mask):
        B,T,_=x.shape
        d=model.dims
        if T!=1 or d.n_heads%d.n_kv_heads:
            raise ValueError("Static GQA requires one token and integral head groups")
        qg,k,v=model._project(L,x,"attn")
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
        o=sdpa_variant(torch,F,q,cache.k[i],cache.v[i],mask,mode)
        o=o.transpose(1,2).reshape(B,1,-1)
        return model._linear(o*torch.sigmoid(gate),L["o"])
    return static

def attention_microprobe(torch, B, T, dims, modes):
    """Isolate SDPA arithmetic & operator selection independent of recurrence.
    Synthetic data only, never timed or used for model dispatch.
    """
    import torch.nn.functional as F
    D,Hq,Hkv=dims.head_dim,dims.n_heads,dims.n_kv_heads
    cap=((T+32+7)//8)*8
    valid=T+1
    g=torch.Generator(device="cuda").manual_seed(90210)
    def rnd(shape):
        return torch.randn(shape,device="cuda",dtype=torch.bfloat16,generator=g)
    q=rnd((B,Hq,1,D))
    k=rnd((B,Hkv,cap,D))
    v=rnd((B,Hkv,cap,D))
    # Nonzero padded tail tests actual mask exclusion.
    mask=torch.where(torch.arange(cap,device="cuda")<valid,0.,-float("inf")).to(q.dtype).view(1,1,1,-1)
    def eager():
        return F.scaled_dot_product_attention(q,k[:,:,:valid],v[:,:,:valid],
                     is_causal=False,enable_gqa=True,scale=D**-0.5)
    def identify(fn):
        # Profile CPU operator names only; profiling never overlaps graph capture.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            out=fn()
            torch.cuda.synchronize()
        ops=[e.key for e in prof.key_averages() if "scaled_dot_product" in e.key]
        return out,ops
    rows={}
    # Numerical diagnostics must still run even if this runtime cannot profile.
    try:
        ref,ops=identify(eager)
    except Exception as exc:
        ref=eager()
        ops=[f"profiler unavailable: {type(exc).__name__}"]
    rows["dynamic_eager"]={"operators":ops}
    for mode in modes:
        try:
            fn=lambda:sdpa_variant(torch,F,q,k,v,mask,mode)
            try:
                out,ops=identify(fn)
            except Exception:
                out=fn()
                ops=["operator trace unavailable"]
            m=metrics(torch,out,ref)
            rows[mode]={"operators":ops,**m}
        except Exception as exc:
            rows[mode]={"error":f"{type(exc).__name__}: {exc}"}
        print("SDPA",B,T,mode,json.dumps(rows[mode]),flush=True)
    return rows

def timed_steps(torch, fn, tokens):
    torch.cuda.synchronize()
    e0,e1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start=time.perf_counter()
    e0.record()
    for j,token in enumerate(tokens):
        fn(token,j)
    e1.record()
    e1.synchronize()
    return {"event_ms":float(e0.elapsed_time(e1)),
            "wall_ms":(time.perf_counter()-start)*1000}

def diagnostic_case(torch, bb, B, T, modes, result, persist, timing=True):
    from gdnbench.backbone import SlotBackbone
    from gdnbench.e2e_bench import _compare
    from v8_policy import cap_for_mask
    from v8_backbone import AdaModel
    dims=bb.model.dims
    capacity=cap_for_mask(T+32)
    print(f"CASE B={B} T={T} capacity={capacity}",flush=True)
    bb._drop_graph()
    bb.cache=None
    torch.cuda.empty_cache()
    result["sdpa_microprobe"]=attention_microprobe(torch,B,T,dims,modes)
    persist()
    gen=torch.Generator(device="cuda").manual_seed(75123+B)
    # Match development protocol token range, separate seeds per purpose.
    prompt=torch.randint(1000,min(150000,dims.vocab),(B,T),device="cuda",generator=gen)
    print("PREFILL ONCE",flush=True)
    SlotBackbone.prefill(bb,prompt,capacity)
    named=view_state(bb.cache)
    backup=clone_state(named)
    current=torch.cuda.current_stream()
    def restore():
        restore_state(named,backup)
        bb.cache.length=T
    toks=[prompt[:,-1].contiguous(),((prompt[:,-1]+1)%dims.vocab).contiguous()]
    # These are the original V8 audit token choices, not new timing inputs.
    expected=[SlotBackbone.decode(bb,t).clone() for t in toks]
    expected_state=clone_state(named)
    restore()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    result["free_after_reference_mib"]=round(torch.cuda.mem_get_info()[0]/2**20,1)
    print("INITIAL_STATE_MIB",sum(t.numel()*t.element_size() for _,t in named)/2**20,flush=True)
    result["modes"]={}
    for mode in modes:
        print("TEST_LAYOUT",B,T,mode,flush=True)
        rec={"eligible":False,"timing":None}
        result["modes"][mode]=rec
        persist()
        if "error" in result["sdpa_microprobe"].get(mode,{}):
            rec["error"]="Unsupported isolated SDPA: "+result["sdpa_microprobe"][mode]["error"]
            print("SKIP UNSUPPORTED",mode,rec["error"],flush=True)
            persist()
            continue
        # Critical: original candidate is tested without rewriting its method.
        method=AdaModel._static_attn if mode=="grouped_auto" else make_static_method(mode)
        bb.model._static_attn=MethodType(method,bb.model)
        graph=gout=side=static_state=None
        try:
            restore()
            ids=toks[0][:,None].clone()
            pos=torch.full((1,),T,device="cuda",dtype=torch.long)
            indices=torch.arange(capacity,device="cuda",dtype=torch.long)
            def set_input(token,j):
                ids.copy_(token[:,None])
                pos.fill_(T+j)
            static=[]
            # B: static eager with dynamic cursor and exact original cache.
            for j,t in enumerate(toks):
                set_input(t,j)
                static.append(bb.model.graph_step(ids,bb.cache,bb.slots,pos,indices).clone())
            static_state=clone_state(named)
            rec["static_vs_dynamic"]=[metrics(torch,a,b,True) for a,b in zip(static,expected)]
            rec["static_state_vs_dynamic"]=state_comparison(torch,named,expected_state)
            print("STATIC_VS_DYNAMIC",mode,json.dumps(rec["static_vs_dynamic"]),flush=True)
            persist()
            # C: warm and capture the exact static computation, then restore.
            restore()
            set_input(toks[0],0)
            side=torch.cuda.Stream()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                bb.model.graph_step(ids,bb.cache,bb.slots,pos,indices)
            current.wait_stream(side)
            restore()
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=side):
                gout=bb.model.graph_step(ids,bb.cache,bb.slots,pos,indices)
            restore()
            ds,ss=[],[]
            for j,t in enumerate(toks):
                set_input(t,j)
                graph.replay()
                ds.append(metrics(torch,gout,expected[j],True))
                m=metrics(torch,gout,static[j],True)
                m["replay_allclose"]=bool(torch.allclose(gout,static[j],rtol=1e-3,atol=1e-4))
                ss.append(m)
            rec["graph_vs_dynamic"]=ds
            rec["graph_vs_static"]=ss
            rec["graph_state_vs_dynamic"]=state_comparison(torch,named,expected_state)
            rec["graph_state_vs_static"]=state_comparison(torch,named,static_state,replay_exact=True)
            rec["original_v8_gate"]=all(logits_gate(m) for m in ds) and rec["graph_state_vs_dynamic"]["passed"]
            rec["static_replay_gate"]=all(m.get("replay_allclose",False) and m.get("finite",False) for m in ss) and rec["graph_state_vs_static"]["passed"]
            print("GRAPH_VS_DYNAMIC",mode,json.dumps(ds),flush=True)
            print("GRAPH_VS_STATIC",mode,json.dumps(ss),flush=True)
            static_gate=all(logits_gate(m) for m in rec["static_vs_dynamic"]) and rec["static_state_vs_dynamic"]["passed"]
            rec["static_dynamic_gate"]=static_gate
            if rec["static_replay_gate"] and not static_gate:
                rec["diagnosis"]="Static attention differs from dynamic eager; replay itself agrees."
            elif not rec["static_replay_gate"] and static_gate:
                rec["diagnosis"]="Static eager agrees with dynamic; graph replay differs."
            elif not rec["static_replay_gate"]:
                rec["diagnosis"]="Both static attention and/or replay differ; inspect metrics."
            else:
                rec["diagnosis"]="Static and replay gates passed."
            print("STATE_GATES",mode,rec["graph_state_vs_dynamic"]["passed"],rec["graph_state_vs_static"]["passed"],flush=True)
            print("DIAGNOSIS",mode,rec["diagnosis"],flush=True)
            # Release this extra snapshot before independent trajectory.
            static_state=None
            persist()
            if not rec["original_v8_gate"] or not rec["static_replay_gate"] or not rec["static_dynamic_gate"]:
                print("REJECT",mode,"unchanged V8 audit or static replay gate",flush=True)
                continue
            # Additional independent eight-step trajectory, distinct tokens.
            gen2=torch.Generator(device="cuda").manual_seed(23005+B)
            trajectory=[t.contiguous() for t in torch.randint(1000,min(150000,dims.vocab),
                    (8,B),device="cuda",generator=gen2)]
            restore()
            # CPU copies avoid retaining 8 vocabulary outputs on GPU.
            truths=[SlotBackbone.decode(bb,t).cpu() for t in trajectory]
            trajectory_state=clone_state(named)
            restore()
            agree=strict=count=0
            kl_total=0.0
            finite=True
            for j,t in enumerate(trajectory):
                set_input(t,j)
                graph.replay()
                a,s,k,f=_compare(truths[j].cuda(),gout,dims.vocab)
                agree+=int(a.sum());strict+=int(s.sum());count+=int(a.numel())
                val=float(k.sum())
                finite &= f and bool(torch.isfinite(k).all())
                kl_total+=val
            traj_state=state_comparison(torch,named,trajectory_state)
            del truths,trajectory_state
            tr={"top1":agree/count,"strict":strict/count,"positions":count,
                "kl_mean":kl_total/count if finite else None,"finite":bool(finite),
                "state_gate":traj_state}
            tr["passed"]=bool(finite and tr["top1"]>=.98 and tr["kl_mean"]<=.01 and traj_state["passed"])
            rec["independent_8_step"]=tr
            rec["eligible"]=tr["passed"]
            print("TRAJECTORY",mode,{k:v for k,v in tr.items() if k!="state_gate"},flush=True)
            persist()
            if not rec["eligible"] or not timing:
                continue
            # Time paired complete 32-step sequences. Untimed: restore cache
            # (same prompt), generate distinct inputs and synchronize.
            timing_rows=[]
            for r in range(3):
                gt=torch.Generator(device="cuda").manual_seed(91001+r)
                tokens=[t.contiguous() for t in torch.randint(1000,min(150000,dims.vocab),
                       (32,B),device="cuda",generator=gt)]
                def eager(t,j):
                    return SlotBackbone.decode(bb,t)
                def replay(t,j):
                    set_input(t,j)
                    graph.replay()
                    bb.cache.length+=1
                    return gout.clone() # same public output ownership as V8
                pair={}
                for name,fn in (("eager",eager),("graph",replay)) if r%2==0 else (("graph",replay),("eager",eager)):
                    restore()
                    pair[name]=timed_steps(torch,fn,tokens)
                timing_rows.append(pair)
            te=statistics.median(r["eager"]["event_ms"] for r in timing_rows)
            tg=statistics.median(r["graph"]["event_ms"] for r in timing_rows)
            rec["timing"]={"eager_ms_32":te,"graph_ms_32":tg,"speedup":te/tg,
                           "rounds":timing_rows}
            print("ELIGIBLE",B,T,mode,rec["timing"],flush=True)
        except Exception as exc:
            rec["eligible"]=False
            rec["error"]=f"{type(exc).__name__}: {exc}"
            rec["trace"]=traceback.format_exc()[-5000:]
            print("LAYOUT_ERROR",mode,rec["error"],flush=True)
        finally:
            # Never reuse a partially advanced cache. A fatal CUDA context
            # error is allowed to propagate here and stop the job.
            if side is not None:
                current.wait_stream(side)
            restore()
            torch.cuda.synchronize()
            bb.model._static_attn=MethodType(AdaModel._static_attn,bb.model)
            graph=gout=side=static_state=None
            torch.cuda.empty_cache()
            persist()
    result["eligible_modes"]=[m for m,r in result["modes"].items() if r.get("eligible")]
    result["complete"]=True
    persist()
    print("CASE COMPLETE",B,T,"eligible=",result["eligible_modes"],flush=True)
    bb.cache=None
    del named,backup,expected_state,expected
    torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", nargs="+", choices=tuple(CASES), default=["b1","b64"])
    p.add_argument("--modes", nargs="+", choices=ALL_MODES, default=list(MODES))
    p.add_argument("--no-timing",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("Output already exists")
    os.environ["GDN_V8_PROFILE"]="auto"
    os.environ["GDN_V8_DISABLE_GRAPH"]="1" # use our independent harness, not built-in prefill audit
    sys.path.insert(0,str(ROOT/"handout"))
    import torch
    from gdnbench import load_submission,load_dims,model_path
    from gdnbench.weights import load_weights
    if torch.cuda.get_device_capability()!=(8,9) or "L4" not in torch.cuda.get_device_name().split():
        p.error("Requires actual NVIDIA L4")
    subdir=ROOT/"my_submission_v8"
    d={"kind":"L4 graph diagnostic, not official evaluation",
       "gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),
       "torch_cuda":str(torch.version.cuda),
       "model_path":model_path(),
       "v8_backbone_sha256":hashlib.sha256((subdir/"v8_backbone.py").read_bytes()).hexdigest(),
       "complete":False,"cases":{}}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    def persist(): save_json(a.out,d)
    persist()
    t=time.monotonic()
    sub=load_submission(str(subdir))
    from v8_native import _load
    for kind in ("decode","norm"):
        if _load(kind)[1] is None:
            raise RuntimeError("V8 native build fallback: "+kind)
    dims=load_dims(model_path())
    weights=load_weights(model_path())
    bb=sub.backbone(weights,dims)
    del weights
    with torch.no_grad():
        for case in a.case:
            B,T=CASES[case]
            r={"batch":B,"context":T,"complete":False}
            d["cases"][case]=r
            persist()
            diagnostic_case(torch,bb,B,T,a.modes,r,persist,timing=not a.no_timing)
    d["complete"]=True
    d["elapsed_s"]=time.monotonic()-t
    persist()
    # Completion is not a correctness pass. No eligible candidates is useful
    # diagnostic evidence; do not mislabel it as a failed process.
    print("GRAPH PROBE COMPLETE", {k:v["eligible_modes"] for k,v in d["cases"].items()},flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())

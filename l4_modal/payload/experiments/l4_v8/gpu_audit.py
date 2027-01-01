#!/usr/bin/env python3
"""Targeted GPU correctness audit for changed V8 paths (no performance claim).

Use --profile portable on T4 to exercise new native arithmetic and backbone
math, without enabling Ada graphs. Use --profile auto on L4.
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handout",type=Path,default=ROOT/"handout")
    p.add_argument("--submission",type=Path,default=ROOT/"my_submission_v8")
    p.add_argument("--profile",choices=("portable","auto"),default="portable")
    p.add_argument("--scope",choices=("kernels","e2e","all"),default="kernels")
    p.add_argument("--large",action="store_true",help="also run announced high-memory kernel shapes")
    p.add_argument("--out",type=Path,default=ROOT/"benchmarks"/"l4"/"v8_gpu_audit.json")
    p.add_argument("--force",action="store_true",help="explicitly replace an existing report")
    a=p.parse_args()
    if a.out.exists() and not a.force:
        p.error("report exists; select a different --out, or intentionally --force")
    os.environ["GDN_V8_PROFILE"]=a.profile
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    sys.path.insert(0,str(a.handout.resolve()))
    import torch
    from gdnbench import load_submission
    from gdnbench import kernel_bench as kb
    from gdnbench.model import rmsnorm_zc
    if not torch.cuda.is_available():
        p.error("CUDA is required")
    if a.profile=="auto" and torch.cuda.get_device_capability()!=(8,9):
        p.error("Use portable profile to exercise candidate arithmetic on non-Ada")
    sub=load_submission(str(a.submission.resolve()))
    from v8_native import _load,norm
    report=dict(gpu=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__),profile=a.profile,large=a.large,cases=[])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        a.out.write_text(json.dumps(report,indent=2,default=str))
    def record(name,ok,metrics=None):
        report["cases"].append(dict(case=name,passed=bool(ok),metrics=metrics))
        save()
        print("PASS" if ok else "FAIL",name,flush=True)
    if a.scope!="e2e":
        for kind in ("decode","norm"):
            _,fn=_load(kind)
            record("new_native_library:"+kind,fn is not None)
        if not all(x["passed"] for x in report["cases"]):
            print("Native build fallback occurred; cannot claim new kernels were audited.")
            return 1
        g=torch.Generator(device="cuda")
        def rand(shape,seed,dtype=torch.bfloat16,scale=1.):
            g.manual_seed(seed)
            return (torch.randn(shape,device="cuda",generator=g)*scale).to(dtype)
        def gdn_inputs(B,T=None,seed=10,offset=False):
            shape=(B,) if T is None else (B,T)
            qkv=torch.nn.functional.silu(rand((*shape,6144),seed,scale=1.5))
            aa=rand((*shape,16),seed+1);bb=rand((*shape,16),seed+2)
            al=rand((16,),seed+3,torch.float32,0.5)
            dt=rand((16,),seed+4,torch.float32,0.5)
            if T is not None:
                return (qkv,aa,bb,al,dt)
            s=rand((B,16,128,128),seed+5,torch.float32,0.1)
            if offset:
                base=torch.empty((s.numel()+1,),dtype=s.dtype,device=s.device)
                view=base[1:].view(s.shape);view.copy_(s);s=view
            return (qkv,aa,bb,al,dt,s)
        def official_case(slot,args,label):
            try:
                ok,metrics=kb.check_case(getattr(sub.slots,slot),slot,args)
                record(label,ok,metrics)
            except Exception as exc:
                record(label,False,str(exc))
            torch.cuda.empty_cache()

        for B in [8,17,64]+([512] if a.large else []):
            official_case("gdn_decode",gdn_inputs(B,seed=B+100),f"gdn_decode B{B}")
        # check_case clones tensors, so exercise a real non-16-byte-aligned
        # contiguous state independently to ensure dispatch takes V7's safe path.
        args=gdn_inputs(8,seed=721,offset=True)
        expected=kb.reference_outputs("gdn_decode",args)
        actual=kb.run_slot(sub.slots.gdn_decode,"gdn_decode",args)
        ok,metrics=kb.compare("gdn_decode",actual,expected)
        record("gdn_decode misaligned state fallback",ok,metrics)
        del args,expected,actual
        # Compare full state after each successive update of an independent sequence.
        args=gdn_inputs(8,seed=831)
        actual_state=args[-1].clone();ref_state=args[-1].clone()
        for step in range(8):
            qkv,aa,bb,al,dt,_=gdn_inputs(8,seed=840+step)
            aa=(qkv,aa,bb,al,dt)
            from gdnbench import reference
            ref=reference.gdn_decode(*aa,ref_state)
            out=sub.slots.gdn_decode(*aa,actual_state)
            ok,metrics=kb.compare("gdn_decode",[out,actual_state],[ref,ref_state])
            record(f"gdn_decode recurrent step {step+1}",ok,metrics)
        del args,actual_state,ref_state
        for B,T in [(4,37),(8,127),(1,513),(16,129)]+([(64,512),(1,16384),(64,1024)] if a.large else []):
            official_case("gdn_prefill",gdn_inputs(B,T,seed=B+T),f"gdn_prefill {B}x{T}")
        for N in [1024,8193,65537]+([1048576] if a.large else []):
            official_case("gated_rmsnorm",(rand((N,128),N),rand((N,128),N+1),
                          rand((128,),N+2,torch.float32,0.3)+1,1e-5),f"gated_rmsnorm N{N}")
        for D in (768,1024,2048):
            for wt in (torch.bfloat16,torch.float32):
                x=rand((3,17,D),D);r=rand(x.shape,D+1);w=rand((D,),D+2,wt,0.1)
                h,y=norm(x,w,1e-6,r=r)
                refh=r+x;refy=rmsnorm_zc(refh,w,1e-6)
                rel=(y.float()-refy.float()).norm()/refy.float().norm().clamp_min(1e-12)
                mr=(y.float()-refy.float()).abs().max()/refy.float().abs().max().clamp_min(1e-12)
                ok=torch.equal(h,refh) and bool(rel<=0.002 and mr<=0.01)
                record(f"fused residual RMSNorm D{D} {wt}",ok,dict(rel_l2=float(rel),max_rel=float(mr)))
    if a.scope!="kernels":
        # Official development top-1/KL logic only; no timing rerun.
        from gdnbench import load_dims, model_path, baseline_slots
        from gdnbench.backbone import SlotBackbone
        from gdnbench.weights import load_weights
        from gdnbench.e2e_bench import check_top1, load_test_set
        path=model_path();dims=load_dims(path);weights=load_weights(path)
        base=SlotBackbone(weights,dims,baseline_slots())
        mine=sub.backbone({k:v.clone() for k,v in weights.items()},dims)
        result=check_top1(base,mine,load_test_set(),dims.vocab)
        record("e2e official development correctness",result["passed"],result)
    report["passed"]=all(x["passed"] for x in report["cases"])
    save()
    print("Result:",report["passed"],a.out,flush=True)
    return int(not report["passed"])
if __name__=="__main__":
    raise SystemExit(main())

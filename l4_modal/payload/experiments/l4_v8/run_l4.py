#!/usr/bin/env python3
"""Development benchmark of the announced L4 workloads, not the final evaluator.

The handout remains unmodified. Official reference, comparison tolerances,
kernel timing primitives and development top-1/KL checks are reused.
New E2E decode timing follows the organizers' announced 32-step / 3-round format.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
SHAPES={
    "gdn_prefill":[(64,512),(1,16384)],
    "gdn_decode":[512,64],
    "gated_rmsnorm":[1048576,1024],
    "conv1d_prefill":[(64,512),(1,16384)],
    "conv1d_decode":[512,64],
}
SCENARIOS=[
    ("prefill_b1_t4096",1,4096,0),("prefill_b8_t512",8,512,0),
    ("prefill_b8_t4096",8,4096,0),("decode_b1_ctx4096",1,4096,32),
    ("decode_b64_ctx1024",64,1024,32),
]
def gmean(values):
    return math.exp(statistics.mean(map(math.log,values))) if values else None

def time_scenario(torch,bb,B,T,steps,seed,vocab):
    g=torch.Generator(device="cuda").manual_seed(seed)
    ids=torch.randint(0,vocab,(B,T),device="cuda",generator=g)
    nxt=torch.randint(0,vocab,(B,steps),device="cuda",generator=g) if steps else None
    if steps:
        # Materialize the decode inputs outside the timed region.
        tokens=[nxt[:,j].contiguous() for j in range(steps)]
        bb.prefill(ids,T+steps)
    torch.cuda.synchronize()
    e0,e1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start=time.perf_counter()
    e0.record()
    if steps:
        for tok in tokens: bb.decode(tok)
    else:
        bb.prefill(ids,T)
    e1.record()
    e1.synchronize()
    elapsed=e0.elapsed_time(e1)
    wall=(time.perf_counter()-start)*1000
    bb.cache=None
    if hasattr(bb,"_drop_graph"): bb._drop_graph()
    torch.cuda.empty_cache()
    return dict(event_ms=elapsed,wall_ms=wall)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handout",type=Path,default=ROOT/"handout")
    p.add_argument("--submission",type=Path,default=ROOT/"my_submission_v8")
    p.add_argument("--profile",choices=("auto","v7","kernels","backbone"),default="auto")
    p.add_argument("--scope",choices=("all","kernels","e2e"),default="all")
    p.add_argument("--slots",nargs="+",choices=tuple(SHAPES),default=list(SHAPES))
    p.add_argument("--legacy-checks",action="store_true",help="also check old timed kernel shapes, not time them")
    p.add_argument("--quick",action="store_true",help="shorter kernel timing; prefill uses 3 instead of 11 rounds")
    p.add_argument("--out",type=Path,default=ROOT/"benchmarks"/"l4"/"v8_development.json")
    p.add_argument("--force",action="store_true",help="explicitly replace an existing report")
    a=p.parse_args()
    if a.out.exists() and not a.force:
        p.error("report exists; select a different --out, or intentionally --force")
    os.environ["GDN_V8_PROFILE"]=a.profile
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    sys.path.insert(0,str(a.handout.resolve()))
    import torch
    from gdnbench import load_submission, load_dims, model_path, baseline_slots
    from gdnbench.backbone import SlotBackbone
    from gdnbench.weights import load_weights
    from gdnbench import kernel_bench as kb, e2e_bench as eb
    from gdnbench.timing import L2Flush, Spin
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()!=(8,9) or "L4" not in torch.cuda.get_device_name().split():
        p.error("this runner requires an NVIDIA L4; use gpu_audit.py for T4 correctness")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    report=dict(kind="L4 development surrogate; not official score",profile=a.profile,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                capability=list(torch.cuda.get_device_capability()),quick=a.quick,
                legacy_checks=a.legacy_checks,submission=str(a.submission.resolve()),complete=False)
    def save():
        report["elapsed_s"]=round(time.monotonic()-start,3)
        tmp=a.out.with_suffix(a.out.suffix+".tmp")
        tmp.write_text(json.dumps(report,indent=2,default=str))
        tmp.replace(a.out)
    save()
    sub=load_submission(str(a.submission.resolve()))
    path=model_path();dims=load_dims(path);weights=load_weights(path)
    base=SlotBackbone(weights,dims,baseline_slots())
    if a.scope!="e2e":
        params=kb.LayerParams(base.model)
        real_inputs=kb.record_real_inputs(base.model,eb.eval_token_ids(2,300))
    if a.scope!="kernels":
        report["e2e"]=e=dict(correctness=None,timing=[],passed=False)
        try:
            mine=sub.backbone({k:v.clone() for k,v in weights.items()},dims) if sub.backbone else SlotBackbone(weights,dims,sub.slots)
            e["correctness"]=eb.check_top1(base,mine,eb.load_test_set(),dims.vocab)
            print("E2E dev correctness:",e["correctness"],flush=True)
            save()
            if e["correctness"]["passed"]:
                for name,B,T,steps in SCENARIOS:
                    # Full decode uses precisely three complete 32-step rounds.
                    rounds=3 if steps or a.quick else 11
                    for bb in (base,mine):
                        time_scenario(torch,bb,B,T,steps,1000,dims.vocab)
                    samples={"baseline":[],"submission":[]}
                    for r in range(rounds):
                        pairs=[("baseline",base),("submission",mine)]
                        if r%2:pairs.reverse()
                        for n,bb in pairs:
                            samples[n].append(time_scenario(torch,bb,B,T,steps,r,dims.vocab))
                    bs=statistics.median(x["event_ms"] for x in samples["baseline"])
                    ss=statistics.median(x["event_ms"] for x in samples["submission"])
                    e["timing"].append(dict(scenario=name,baseline_ms=bs,submission_ms=ss,
                        speedup=bs/ss,rounds=rounds,unit="ms per 32 decode steps" if steps else "ms per prefill",
                        samples=samples))
                    print(name,round(bs,3),round(ss,3),round(bs/ss,4),"x",flush=True);save()
                e["passed"]=True
                e["geomean_speedup"]=gmean([x["speedup"] for x in e["timing"]])
        except Exception as exc:
            e["error"]=f"{type(exc).__name__}: {exc}"
            print("E2E FAIL:",e["error"],flush=True);save()
        finally:
            base.cache=None
            if "mine" in locals():
                mine.cache=None
                if hasattr(mine,"_drop_graph"):mine._drop_graph()
                del mine
            torch.cuda.empty_cache()
    del base,weights
    torch.cuda.empty_cache()
    if a.scope!="e2e":
        report["kernels"]=k={}
        flush,spin=L2Flush(),Spin(1.0)
        bs=baseline_slots()
        for slot in a.slots:
            k[slot]=r=dict(correctness=[],timing=[],passed=False)
            fn=getattr(sub.slots,slot)
            check=list(kb.CHECK_SHAPES[slot])+SHAPES[slot]
            if a.legacy_checks:check+=list(kb.BENCH_SHAPES[slot])
            check=list(dict.fromkeys(check))
            # Construct one large case at a time, not all state tensors together.
            try:
                for j,shape in enumerate(check):
                    args=kb.make_inputs(slot,shape,params,100+j)
                    ok,metrics=kb.check_case(fn,slot,args)
                    r["correctness"].append(dict(case=kb.shape_str(shape),ok=ok,metrics=metrics))
                    del args;torch.cuda.empty_cache();save()
                for j,orig in enumerate(real_inputs.get(slot,[])):
                    args=tuple(x.cuda() if isinstance(x,torch.Tensor) else x for x in orig)
                    ok,metrics=kb.check_case(fn,slot,args)
                    r["correctness"].append(dict(case=f"real activations {j}",ok=ok,metrics=metrics))
                    del args;save()
                if all(x["ok"] for x in r["correctness"]):
                    for shape in SHAPES[slot]:
                        t,err=kb.time_shape(slot,fn,getattr(bs,slot),shape,params,flush,spin,a.quick)
                        if err:raise RuntimeError(err)
                        b=t["baseline"]["median_ms"];s=t["submission"]["median_ms"]
                        r["timing"].append(dict(shape=kb.shape_str(shape),baseline_ms=b,submission_ms=s,
                            speedup=b/s,reps=t["baseline"]["reps"]))
                        print(slot,kb.shape_str(shape),round(b,4),round(s,4),round(b/s,4),"x",flush=True)
                        torch.cuda.empty_cache();save()
                    r["passed"]=True
                    r["geomean_speedup"]=gmean([x["speedup"] for x in r["timing"]])
            except Exception as exc:
                r["error"]=f"{type(exc).__name__}: {exc}"
                print(slot,"FAIL",r["error"],flush=True)
            save();torch.cuda.empty_cache()
    report["complete"]=True
    report["passed"]=(report.get("e2e",{}).get("passed",True)
                      and all(x["passed"] for x in report.get("kernels",{}).values()))
    save()
    print("Development result:",report["passed"],a.out,flush=True)
    return int(not report["passed"])
if __name__=="__main__":raise SystemExit(main())

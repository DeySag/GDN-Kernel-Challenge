#!/usr/bin/env python3
"""V9 segmented graph vs identical dynamic V8 arithmetic; decode only."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
CASES={"b1":(1,4096),"b64":(64,1024)}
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

def run_case(torch,bb,B,T,persist,r):
    from gdnbench.backbone import SlotBackbone
    g=torch.Generator(device="cuda").manual_seed(20261231+B)
    ids=torch.randint(0,bb.model.dims.vocab,(B,T),device="cuda",generator=g)
    nxt=torch.randint(0,bb.model.dims.vocab,(B,40),device="cuda",generator=g)
    tokens=[nxt[:,i].contiguous() for i in range(40)]
    bb.prefill(ids,T+32)
    plan=bb._segmented
    r["graph_count"]=len(plan.graphs) if plan else 0
    if not plan:
        r.update(eligible=False,reason="prefill capture/audit fallback")
        return
    named=view_state(bb.cache)
    backup=clone_state(named)
    def reset():
        restore_state(named,backup)
        bb.cache.length=T
    try:
        expected=[SlotBackbone.decode(bb,tok).clone() for tok in tokens[:8]]
        expected_state=clone_state(named)
        reset()
        comparisons=[metrics(torch,bb.decode(tok),ref,logits=True)
                     for tok,ref in zip(tokens[:8],expected,strict=True)]
        state=state_comparison(torch,named,expected_state)
        del expected_state,expected
        r.update(logits=comparisons,state=state,
                 eligible=all(logits_gate(m) for m in comparisons) and state["passed"])
        print("V9 TRAJECTORY",B,T,"PASS" if r["eligible"] else "FAIL",
              "max logit rel L2",max((m["rel_l2"] or 0) for m in comparisons),
              "state failures",state["failed"],flush=True)
        persist()
        if not r["eligible"]:
            return
        eager=lambda tok,j:SlotBackbone.decode(bb,tok)
        graph=lambda tok,j:bb.decode(tok)
        seq=tokens[8:]
        # Same prompt, same tokens, same cache layout. Setup and state
        # restores excluded. Warm both execution paths before timing.
        for fn in (eager,graph):
            reset()
            timed_steps(torch,fn,seq)
        samples={"eager":[],"segmented":[]}
        for n in range(3):
            pairs=[("eager",eager),("segmented",graph)]
            if n%2:
                pairs.reverse()
            for name,fn in pairs:
                reset()
                samples[name].append(timed_steps(torch,fn,seq))
        med={k:statistics.median(x["event_ms"] for x in v) for k,v in samples.items()}
        r.update(samples=samples,median_ms_per_32_steps=med,
                 speedup_vs_v8_eager=med["eager"]/med["segmented"])
        print("V9 DECODE",B,T,med,r["speedup_vs_v8_eager"],"x vs V8 eager",flush=True)
    finally:
        reset()
        torch.cuda.synchronize()
        bb._drop_graph()
        bb.cache=None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if a.out.exists():
        p.error("Report already exists")
    os.environ.update(GDN_V8_PROFILE="auto",GDN_V8_DISABLE_GRAPH="0")
    sys.path.insert(0,str(ROOT/"handout"))
    import torch
    from gdnbench import load_submission,load_dims,model_path,baseline_slots
    from gdnbench.weights import load_weights
    from gdnbench.backbone import SlotBackbone
    from gdnbench import e2e_bench as eb
    if torch.cuda.get_device_capability()!=(8,9) or "L4" not in torch.cuda.get_device_name().split():
        p.error("Actual L4 required")
    d=dict(kind="V9 segmented graph diagnostic, not official benchmark",
           gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
           model_path=model_path(),cases={},complete=False)
    t=time.monotonic()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    def persist():
        d["elapsed_s"]=time.monotonic()-t
        save_json(a.out,d)
    persist()
    sub=load_submission(str(ROOT/"my_submission_v9"))
    from v8_native import _load
    for kind in ("decode","norm"):
        if _load(kind)[1] is None:
            raise RuntimeError("V8 native build fallback: "+kind)
    dims=load_dims(model_path())
    weights=load_weights(model_path())
    bb=sub.backbone({k:v.clone() for k,v in weights.items()},dims)
    with torch.no_grad():
        for case,(B,T) in CASES.items():
            r=d["cases"][case]={"batch":B,"context":T}
            persist()
            run_case(torch,bb,B,T,persist,r)
            bb._drop_graph()
            bb.cache=None
            torch.cuda.empty_cache()
            persist()
        # Only spend time on full dev correctness if an actual improvement
        # was measured. Never re-run unchanged kernel or prefill timings here.
        if any(r.get("eligible") and r.get("speedup_vs_v8_eager",0)>1.03
               for r in d["cases"].values()):
            base=SlotBackbone(weights,dims,baseline_slots())
            d["dev_correctness"]=eb.check_top1(base,bb,eb.load_test_set(),dims.vocab)
            bb._drop_graph()
            print("V9 ORGANIZER DEV CORRECTNESS",d["dev_correctness"],flush=True)
        else:
            d["dev_correctness"]="skipped: no eligible >3% decode improvement"
    d["complete"]=True
    persist()
    print("V9 PROBE COMPLETE", {k:{x:r.get(x) for x in ("eligible","speedup_vs_v8_eager")} for k,r in d["cases"].items()},flush=True)

if __name__=="__main__":
    main()

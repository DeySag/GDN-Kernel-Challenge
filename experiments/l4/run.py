#!/usr/bin/env python3
"""Development evaluator for the announced L4 shapes; retains official reference/checks."""
import argparse
import datetime as dt
import gc
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from contract import BENCH_SHAPES, SCENARIOS, SLOT_POINTS, atomic_json, geomean, sha, source_digest, verify_handout
from protocol import measure_pair

ROOT = Path(__file__).resolve().parents[2]

def command(*args):
    try:
        p = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
        return p.stdout.strip()
    except OSError as exc:
        return str(exc)

def select(value, available):
    if value is None:
        return list(available)
    items = value.split(",")
    if len(set(items))!=len(items) or any(x not in available for x in items):
        raise ValueError(f"Invalid selection {value!r}; choose from {list(available)}")
    return items

def release(torch, bb):
    # V7's graph handles keep static allocations alive even after cache=None.
    # Release only between independent batches, never between decode steps.
    drop = getattr(bb, "_drop_graph", None)
    if callable(drop):
        drop()
    if hasattr(bb, "cache"):
        bb.cache = None
    gc.collect()
    torch.cuda.empty_cache()

def timed_scenario(torch, bb, sc, seed, vocab):
    g = torch.Generator(device="cuda").manual_seed(seed)
    B, T = sc["batch"], sc["prompt"]
    prompt = torch.randint(1000, min(150000, vocab), (B, T), generator=g, device="cuda")
    if sc["kind"] == "decode":
        steps = sc["steps"]
        nxt = torch.randint(1000, min(150000, vocab), (B, steps), generator=g, device="cuda")
        bb.prefill(prompt, T+steps)  # includes graph capture; intentionally untimed.
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    if sc["kind"] == "decode":
        for i in range(steps):
            logits = bb.decode(nxt[:, i])
    else:
        logits = bb.prefill(prompt, T)
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end)
    # Sanity check outside the measurement; the development set is the actual
    # comparative top-1/KL gate. No hidden-test equivalence is implied.
    if tuple(logits.shape) != (B, vocab) or not bool(torch.isfinite(logits).all()):
        raise ValueError("invalid shape or nonfinite final logits in timing scenario")
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid CUDA event interval")
    del logits
    return elapsed

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handout", type=Path, default=ROOT/"handout")
    p.add_argument("--submission", type=Path, default=ROOT/"my_submission")
    p.add_argument("--scope", choices=["all","kernels","e2e"], default="all")
    p.add_argument("--slots", help="comma separated")
    p.add_argument("--scenarios", help="comma separated")
    p.add_argument("--label", required=True)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--legacy-checks", action="store_true", help="also check old timed shapes (not timed again)")
    p.add_argument("--outdir", type=Path, default=ROOT/"benchmarks"/"l4")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.label):
        p.error("label must contain only letters, digits, underscores or hyphens")
    if (a.scope=="e2e" and a.slots) or (a.scope=="kernels" and a.scenarios):
        p.error("selection does not match scope")
    try:
        slots = select(a.slots, BENCH_SHAPES)
        scenarios = select(a.scenarios, SCENARIOS)
        handout, subpath = a.handout.resolve(), a.submission.resolve()
        handout_hash = verify_handout(handout)
        if not (subpath/"solution.py").is_file():
            raise ValueError("submission/solution.py not found")
    except ValueError as e:
        p.error(str(e))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, str(handout))
    import torch
    from gdnbench import load_dims, load_submission, model_path, baseline_slots
    from gdnbench.backbone import SlotBackbone
    from gdnbench import e2e_bench as e2
    from gdnbench import kernel_bench as kb
    from gdnbench.weights import load_weights
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(8,9) or not re.search(r"\bL4\b",torch.cuda.get_device_name(0)):
        p.error("This campaign requires an NVIDIA L4 (compute capability 8.9)")
    print("GPU:", torch.cuda.get_device_properties(0), flush=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = a.outdir.resolve()/f"{a.label}_{stamp}"
    run.mkdir(parents=True, exist_ok=False)
    reportpath = run/"report.json"
    report = dict(protocol="announced-l4-development-v1", official_final_score=False,
                  label=a.label, submission=str(subpath), submission_sha256=source_digest(subpath),
                  handout=str(handout), handout_sha256=handout_hash,
                  evaluator_sha256=sha(handout/"evaluate.py"),
                  dev_test_sha256=sha(handout/"data"/"dev_test_set.json"),
                  gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                  vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                  torch=str(torch.__version__), torch_cuda=torch.version.cuda,
                  python=sys.version, nvcc=command("nvcc","--version"),
                  nvidia_smi=command("nvidia-smi"),
                  git_commit=command("git","rev-parse","HEAD"), parameters=vars(a),
                  requested_slots=slots if a.scope!="e2e" else [],
                  requested_scenarios=scenarios if a.scope!="kernels" else [],
                  status="running", kernels={})
    if (ROOT/"payload_info.json").is_file():
        report["payload"]=json.loads((ROOT/"payload_info.json").read_text())
    print("Report:", reportpath, flush=True)
    t0=time.monotonic()
    def save():
        report["wall_seconds"]=round(time.monotonic()-t0,1)
        atomic_json(reportpath,report)
    save()
    failures=[]
    try:
        checkpoint=model_path()
        report["model_path"]=checkpoint
        report["model_config_sha256"]=sha(Path(checkpoint)/"config.json")
        save()
        dims=load_dims(checkpoint)
        weights=load_weights(checkpoint)
        base=SlotBackbone(weights,dims,baseline_slots())
        sub=load_submission(str(subpath))
        if a.scope!="e2e":
            params=kb.LayerParams(base.model)
            real=kb.record_real_inputs(base.model,e2.eval_token_ids(2,300))
        if a.scope!="kernels":
            report["e2e"]={"correctness":{"passed":False},"timing":[],"speedup":0.}
            er=report["e2e"]
            mine=None
            try:
                # Preserve official private-weight isolation.
                mine=sub.backbone({k:v.clone() for k,v in weights.items()},dims) if sub.backbone else SlotBackbone(weights,dims,sub.slots)
                er["correctness"]=e2.check_top1(base,mine,e2.load_test_set(),dims.vocab)
                print("[e2e] correctness:",er["correctness"],flush=True)
                save()
                release(torch,base)
                release(torch,mine)
                if er["correctness"]["passed"]:
                    for name in scenarios:
                        sc=SCENARIOS[name]
                        print(f"[e2e] {name} starting",flush=True)
                        bb={"baseline":base,"submission":mine}
                        torch.cuda.reset_peak_memory_stats()
                        def measure(side,seed):
                            try:
                                with torch.no_grad():
                                    return timed_scenario(torch,bb[side],sc,seed,dims.vocab)
                            finally:
                                release(torch,bb[side])
                        try:
                            row=measure_pair(sc,measure,a.quick)
                            row.update(scenario=name,points=sc["points"],
                                       peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                       peak_reserved_bytes=torch.cuda.max_memory_reserved())
                            er["timing"].append(row)
                            print(f"[e2e] {name}: {row['baseline_ms']:.3f} / {row['submission_ms']:.3f} ms | {row['speedup']:.3f}x ({row['unit']})",flush=True)
                        except Exception as exc:
                            er.setdefault("scenario_errors",{})[name]=f"{type(exc).__name__}: {exc}"
                            failures.append("e2e:"+name)
                            print(traceback.format_exc(),flush=True)
                        save()
                        del bb
                    if not er.get("scenario_errors") and len(er["timing"])==len(scenarios):
                        er["speedup"]=geomean(er["timing"])
                else:
                    failures.append("e2e correctness")
            except Exception as exc:
                er["error"]=f"{type(exc).__name__}: {exc}"
                failures.append("e2e")
                print(traceback.format_exc(),flush=True)
            finally:
                if mine is not None:
                    release(torch,mine)
                del mine
                release(torch,base)
                save()
        del base,weights
        gc.collect()
        torch.cuda.empty_cache()
        if a.scope!="e2e":
            # Patch workload selection in this process only; original source
            # files, tolerances, correctness and kernel timing remain intact.
            if a.legacy_checks:
                kb.CHECK_SHAPES={s:list(kb.CHECK_SHAPES[s])+[x for x in kb.BENCH_SHAPES[s] if x not in BENCH_SHAPES[s]] for s in BENCH_SHAPES}
            kb.BENCH_SHAPES=BENCH_SHAPES
            for slot in slots:
                print(f"[{slot}] starting",flush=True)
                torch.cuda.reset_peak_memory_stats()
                try:
                    r=kb.evaluate_kernels(sub.slots,sub.provided,params,real,slots=[slot],quick=a.quick)[slot]
                    # Explicit coverage/gate even when the evaluator exits normally on failure.
                    labels={x["shape"] for x in r.get("timing",[])}
                    if not r.get("passed") or labels!=set(SLOT_POINTS[slot]):
                        failures.append(slot)
                    for row in r["timing"]:
                        row["points"]=SLOT_POINTS[slot][row["shape"]]
                    r.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved())
                except Exception as exc:
                    r={"passed":False,"error":f"{type(exc).__name__}: {exc}","timing":[],"speedup":0.}
                    failures.append(slot)
                    print(traceback.format_exc(),flush=True)
                report["kernels"][slot]=r
                save()
                gc.collect()
                torch.cuda.empty_cache()
    except Exception as exc:
        failures.append("runner")
        report["fatal_error"]=f"{type(exc).__name__}: {exc}"
        print(traceback.format_exc(),flush=True)
    report["failures"]=failures
    report["status"]="failed" if failures else "passed"
    report["full_coverage"]=(a.scope=="all" and len(slots)==len(BENCH_SHAPES) and len(scenarios)==len(SCENARIOS))
    save()
    print("Status:",report["status"],"Artifacts:",run,flush=True)
    return int(bool(failures))

if __name__=="__main__":
    sys.exit(main())

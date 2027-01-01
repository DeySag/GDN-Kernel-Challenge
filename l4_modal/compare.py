"""Compare complete same-protocol V7/V8 reports; no timing or GPU usage."""
import argparse
import json
from pathlib import Path

def choose(stage):
    candidates=sorted((Path(__file__).parent/"results").glob(f"*_{stage}_*/report.json"))
    if not candidates:
        raise SystemExit(f"No {stage} report found")
    return candidates[-1]

def read(path):
    d=json.loads(path.read_text())
    if not d.get("complete") or not d.get("passed"):
        raise SystemExit(f"Not a complete passing benchmark: {path}")
    return d

def rows(d):
    r={}
    for x in d["e2e"]["timing"]:
        r[("E2E",x["scenario"])]=x
    for slot,details in d["kernels"].items():
        for x in details["timing"]:
            r[(slot,x["shape"])]=x
    return r

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--v7",type=Path)
    p.add_argument("--v8",type=Path)
    a=p.parse_args()
    p7,p8=a.v7 or choose("v7"),a.v8 or choose("v8")
    d7,d8=read(p7),read(p8)
    for k in ("gpu","torch","capability","quick","legacy_checks"):
        if d7[k]!=d8[k]: raise SystemExit(f"Mismatched protocol: {k}")
    if d7["profile"]!="v7" or d8["profile"]!="auto":
        raise SystemExit("Expected V7 control and V8 auto")
    for path in (p7,p8):
        if not (path.parent/"model_snapshot.json").exists(): raise SystemExit("Missing model provenance")
    if json.loads((p7.parent/"model_snapshot.json").read_text())!=json.loads((p8.parent/"model_snapshot.json").read_text()):
        raise SystemExit("Model snapshots differ")
    r7,r8=rows(d7),rows(d8)
    if set(r7)!=set(r8): raise SystemExit("Workloads differ")
    print("V7:",p7,"\nV8:",p8)
    print(f"{'Workload':43s} {'V7 ms':>10s} {'V8 ms':>10s} {'V7/ref':>9s} {'V8/ref':>9s} {'V7/V8':>9s}")
    for k,x in r7.items():
        y=r8[k]
        print(f"{'/'.join(k):43s} {x['submission_ms']:10.4f} {y['submission_ms']:10.4f} {x['speedup']:9.3f} {y['speedup']:9.3f} {x['submission_ms']/y['submission_ms']:9.3f}")
    for d in (d7,d8):
        print(d["profile"],"E2E geomean",d["e2e"]["geomean_speedup"],"correctness",d["e2e"]["correctness"])
    print("Separate Modal containers: close differences can reflect clock/host variation. Decode times are totals over 32 steps. Not official score.")
if __name__=="__main__": main()

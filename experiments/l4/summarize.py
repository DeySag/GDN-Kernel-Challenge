#!/usr/bin/env python3
"""Print results and optional V7 latency comparisons, not competition scores."""
import argparse
import json
from pathlib import Path
from contract import SLOT_POINTS,SCENARIOS

def rows(report):
    for slot,result in report.get("kernels",{}).items():
        for row in result.get("timing",[]):
            yield (slot,row["shape"]),row,bool(result.get("passed"))
    e=report.get("e2e",{})
    for row in e.get("timing",[]):
        yield ("e2e",row["scenario"]),row,bool(e.get("correctness",{}).get("passed") and not e.get("error") and not e.get("scenario_errors"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--against",type=Path,help="V7 control report from same L4/protocol")
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    ctrl={}
    if a.against:
        c=json.loads(a.against.read_text())
        for k in ("gpu","protocol","torch","torch_cuda","model_config_sha256","handout_sha256"):
            if r.get(k)!=c.get(k):
                p.error(f"Control differs: {k}")
        ctrl={k:row for k,row,ok in rows(c) if ok}
    print(r["label"],r["gpu"],r["status"],"elapsed:",r.get("wall_seconds"))
    print(f"{'component':18} {'shape/scenario':24} {'points':>6} {'ref ms':>12} {'ours ms':>12} {'ratio':>8} {'vs V7':>9}")
    for k,row,ok in rows(r):
        slot,shape=k
        points=SCENARIOS[shape]["points"] if slot=="e2e" else SLOT_POINTS[slot][shape]
        old=ctrl.get(k)
        delta=f"{old['submission_ms']/row['submission_ms']:.3f}x" if old and ok and old.get("unit")==row.get("unit") else "-"
        print(f"{slot:18} {shape:24} {points:6} {row['baseline_ms']:12.4f} {row['submission_ms']:12.4f} {row['speedup']:7.3f}x {delta:>9} {'PASS' if ok else 'FAIL'}")
    for slot,result in r.get("kernels",{}).items():
        cases=result.get("correctness",[])
        print(slot, f"{sum(x['ok'] for x in cases)}/{len(cases)}",result.get("passed"),result.get("error",result.get("timing_error","")))
    if r.get("e2e"):
        print("E2E correctness:",r["e2e"]["correctness"])
        print("E2E diagnostic geomean:",r["e2e"]["speedup"])
        print("E2E errors:",r["e2e"].get("scenario_errors",{}))
    print("Failures:",r.get("failures"))
    print("Absolute timing determines competition points; ratios shown are diagnostics.")
if __name__=="__main__":
    main()

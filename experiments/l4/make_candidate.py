#!/usr/bin/env python3
"""One isolated candidate: enable V7's existing audited decode graph on sm_89."""
import argparse
import json
from pathlib import Path
import shutil
from contract import source_digest
ROOT=Path(__file__).resolve().parents[2]
OLD="torch.cuda.get_device_capability(input_ids.device)==(7,5)"
NEW="torch.cuda.get_device_capability(input_ids.device) in ((7,5), (8,9))"
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"my_submission")
    p.add_argument("--output",type=Path,default=ROOT/"my_submission_l4_graph")
    a=p.parse_args()
    src,dst=a.source.resolve(),a.output.resolve()
    if dst.exists() or src==dst or src in dst.parents:
        p.error("output must be a new, separate directory")
    file=src/"v678_tail.py"
    if not (src/"solution.py").is_file() or not file.is_file() or file.read_text().count(OLD)!=1:
        p.error("V7 code differs from the expected single graph capability guard; inspect manually")
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns(".build","__pycache__","*.pyc","*.so","score*.json"))
    f=dst/file.name
    f.write_text(f.read_text().replace(OLD,NEW))
    (dst/"l4_candidate.json").write_text(json.dumps({"variant":"graph_guard_only",
          "source_sha256":source_digest(src),"candidate_sha256":source_digest(dst),
          "change": "allow existing graph path on sm_89; leave T4-only projection and head casts unchanged"},indent=2)+"\n")
    print("Created",dst,"(unvalidated candidate; run correctness + selected decode scenarios)")
if __name__=="__main__":
    main()

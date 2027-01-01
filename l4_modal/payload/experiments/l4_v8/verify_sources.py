#!/usr/bin/env python3
"""Confirm unchanged V7 files in candidate have the exact tagged Git blob IDs."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
def git_blob(path):
    b=path.read_bytes()
    return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v7",type=Path,help="optional local V7 directory to verify as well")
    a=p.parse_args()
    manifest=json.loads(Path(__file__).with_name("v7_manifest.json").read_text())
    fail=[]
    for name,expected in manifest["files"].items():
        if a.v7:
            f=a.v7/name
            if not f.is_file() or git_blob(f)!=expected: fail.append(str(f))
        candidate=ROOT/"my_submission_v8"/("v7_solution.py" if name=="solution.py" else name)
        if not candidate.is_file() or git_blob(candidate)!=expected: fail.append(str(candidate))
    print("V7 manifest:",manifest["commit"],"files:",len(manifest["files"]))
    if fail:
        print("Mismatched/missing:",*fail,sep="\n")
        return 1
    print("All frozen V7 Git blobs preserved.")
    return 0
if __name__=="__main__":
    raise SystemExit(main())

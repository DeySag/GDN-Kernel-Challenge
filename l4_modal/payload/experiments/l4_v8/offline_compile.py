#!/usr/bin/env python3
"""Compile actual CUDA ctypes libraries on a CPU-only host with nvcc.

No GPU, PyTorch or model weights are needed. Does not execute CUDA code.
Matches the official load_cuda compiler command and V7/V8 flags.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
SUB=ROOT/"my_submission_v8"
JOBS=[
 ("v8_decode",["kernels/ada/ada_decode.cu"],[]),
 ("v8_norm",["kernels/ada/ada_norm.cu"],["--fmad=false"]),
 ("conv1d_decode",["kernels/conv1d_decode.cu"],["-DDECODE_VERSION=6","-DDECODE_BLOCK=128","-DDECODE_SMALL_BLOCK=64"]),
 ("conv1d_prefill",["kernels/conv1d_prefill.cu"],["-DPREFILL_VERSION=4","-DPREFILL_BLOCK=256","-DPREFILL_TILE=4"]),
 ("v7_gdn_decode_small",["kernels/gdn_decode/d12_factor_decay.cu"],["-DGDN_D_COLS=16","-DGDN_D_ROWS=16","-DGDN_D_VEC=1","-DGDN_D_ALG=1","-DGDN_D_MINBLOCKS=1"]),
 ("v7_gdn_decode_large",["kernels/gdn_decode/d9_occupancy.cu"],["-DGDN_D_COLS=32","-DGDN_D_ROWS=16","-DGDN_D_VEC=4","-DGDN_D_ALG=0","-DGDN_D_MINBLOCKS=1"]),
 ("v7_rms_small",["kernels/gated_rmsnorm/r6_gate_math.cu"],["-DRMS_THREADS=128","-DRMS_WIDTH=32","-DRMS_VEC=4","-DRMS_CAP=0","-DRMS_MATH=1"]),
 ("v8_rms_large",["kernels/gated_rmsnorm/r2_warp_vector.cu"],["-DRMS_THREADS=128","-DRMS_WIDTH=32","-DRMS_VEC=4","-DRMS_CAP=0","-DRMS_MATH=0"]),
 ("v7_rms_large",["kernels/gated_rmsnorm/r2_warp_vector.cu"],["-DRMS_THREADS=32","-DRMS_WIDTH=32","-DRMS_VEC=4","-DRMS_CAP=0","-DRMS_MATH=0"]),
 ("gdn_prefill",["kernels/gdn_prefill_cuda_r6/"+n for n in (
   "c1_prepare.cu","c2_fused_factors.cu","c3_split_recurrence.cu","c4_triangular.cu","c6_warp_mma.cu",
   "c8_fused_rhs.cu","c9_fused_recurrence.cu","c11_reuse_recurrence.cu","c13_fused_factors_solve.cu",
   "c15_lowreg_factors.cu","c16_vector_recurrence.cu")],[]),
]

def ptxas_resources(log):
    """Best-effort parse; retain complete ptxas output as authority."""
    rows=[]
    name=None
    spill_load=spill_store=stack=None
    for line in log.splitlines():
        m=re.search(r"Compiling entry function ['\"]([^'\"]+)['\"]",line)
        if m:
            name=m.group(1);spill_load=spill_store=stack=None
        m=re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",line)
        if m:
            stack,spill_store,spill_load=map(int,m.groups())
        m=re.search(r"Used\s+(\d+) registers",line)
        if m:
            sm=re.search(r"(\d+) bytes smem",line)
            rows.append(dict(kernel=name,registers=int(m.group(1)),
                shared_bytes=int(sm.group(1)) if sm else None,
                stack_bytes=stack,spill_store_bytes=spill_store,spill_load_bytes=spill_load))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch",choices=("sm_75","sm_89"),default="sm_89")
    p.add_argument("--nvcc",default=os.environ.get("GDN_NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc")
    p.add_argument("--out",type=Path,default=ROOT/"benchmarks"/"l4"/"v8_compile")
    p.add_argument("--new-only",action="store_true",help="only the two new CUDA libraries")
    a=p.parse_args()
    nvcc=shutil.which(a.nvcc) or (a.nvcc if Path(a.nvcc).is_file() else None)
    if not nvcc:
        p.error("nvcc not found; run on your WSL CUDA toolkit or set --nvcc")
    out=a.out.resolve()/a.arch
    out.mkdir(parents=True,exist_ok=True)
    version=subprocess.check_output([nvcc,"--version"],text=True)
    report=dict(arch=a.arch,nvcc=version,compile_only=True,jobs=[])
    for name,files,flags in (JOBS[:2] if a.new_only else JOBS):
        lib=out/(name+".so")
        lib.unlink(missing_ok=True) # never mistake a stale binary for a successful build
        cmd=[nvcc,"-O3","-std=c++17",f"-arch={a.arch}","-shared","-Xcompiler","-fPIC",
            "-Xptxas=-v",*flags,"-o",str(lib),*[str(SUB/f) for f in files]]
        t=time.monotonic()
        proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        log=proc.stdout
        (out/(name+".log")).write_text(log)
        row=dict(name=name,returncode=proc.returncode,elapsed_s=round(time.monotonic()-t,2),
                 command=cmd,compiled=proc.returncode==0 and lib.is_file(),resources=ptxas_resources(log))
        report["jobs"].append(row)
        (out/"report.json").write_text(json.dumps(report,indent=2))
        print(name,"PASS" if row["compiled"] else "FAIL","time",row["elapsed_s"],"s",flush=True)
        if not row["compiled"]:
            print(log[-4000:],flush=True)
    good=all(x["compiled"] for x in report["jobs"])
    report["passed"]=good
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("Compile-only artifact:",out/"report.json")
    return 0 if good else 1
if __name__=="__main__":
    raise SystemExit(main())

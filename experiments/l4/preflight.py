#!/usr/bin/env python3
"""Verify exact GPU, CUDA build tools and local model cache; optionally fetch model."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from contract import MODEL_ID, verify_handout, sha, source_digest
ROOT=Path(__file__).resolve().parents[2]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download",action="store_true",help="download official model if absent")
    a=p.parse_args()
    verify_handout(ROOT/"handout")
    if not (ROOT/"my_submission"/"solution.py").is_file():
        sys.exit("Missing submission")
    import torch
    import safetensors
    from huggingface_hub import snapshot_download
    from torch.utils.cpp_extension import CUDA_HOME
    if not torch.cuda.is_available():
        sys.exit("CUDA not available in PyTorch")
    props=torch.cuda.get_device_properties(0)
    print(props)
    if not re.search(r"\bL4\b",props.name) or (props.major,props.minor)!=(8,9):
        sys.exit("Wrong GPU: require NVIDIA L4 / sm_89")
    print("PyTorch",torch.__version__,"CUDA runtime",torch.version.cuda,"CUDA_HOME",CUDA_HOME)
    print("Python",sys.version)
    nvcc=shutil.which("nvcc") or (str(Path(CUDA_HOME)/"bin/nvcc") if CUDA_HOME else None)
    if not nvcc or not Path(nvcc).is_file() or not CUDA_HOME:
        sys.exit("nvcc / CUDA_HOME missing: select a CUDA development image")
    subprocess.run([nvcc,"--version"],check=True)
    if not shutil.which("ninja"):
        sys.exit("ninja required by torch cpp_extension: install ninja first")
    # Verify tensor-core dtypes execute and the output is finite.
    for dtype in (torch.bfloat16,torch.float16):
        x=torch.randn((128,128),dtype=dtype,device="cuda")
        y=x@x
        torch.cuda.synchronize()
        if not bool(torch.isfinite(y).all()):
            sys.exit("Nonfinite matmul")
        print(dtype,"matmul PASS")
    if os.environ.get("GDN_MODEL_PATH"):
        checkpoint=Path(os.environ["GDN_MODEL_PATH"])
    else:
        checkpoint=Path(snapshot_download(MODEL_ID,local_files_only=not a.download))
    if not (checkpoint/"config.json").is_file() or not list(checkpoint.glob("*.safetensors")):
        sys.exit("Incomplete model checkpoint")
    print("Checkpoint:",checkpoint)
    print("Config SHA256:",sha(checkpoint/"config.json"))
    print("V7 source SHA256:",source_digest(ROOT/"my_submission"))
    print("PREFLIGHT PASS")
if __name__=="__main__":
    main()

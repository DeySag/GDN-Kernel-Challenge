#!/usr/bin/env python3
"""Extra GPU checks, not a replacement for the official evaluator."""
import importlib.util
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'handout'))
from gdnbench.reference import gated_rmsnorm as reference
sub=Path(sys.argv[1]).resolve();sys.path.insert(0,str(sub))
spec=importlib.util.spec_from_file_location('v4_audit_submission',sub/'solution.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
fn=module.gated_rmsnorm

def main():
    torch.manual_seed(2026)
    cases=0
    for n in (0,1,3,7,16,31,63,65,127,257,1000,4097,8193,65537,131073):
        for offset in (0,1):
            # Contiguous slices with arbitrary storage alignment; non-default CUDA stream.
            s=torch.cuda.Stream()
            with torch.cuda.stream(s):
                x=torch.randn(n*128+offset,device='cuda').to(torch.bfloat16)[offset:].reshape(n,128)
                z=torch.randn(n*128+offset,device='cuda').to(torch.bfloat16)[offset:].reshape(n,128)
                w=torch.randn(128+offset,device='cuda')[offset:]
                assert x.is_contiguous() and z.is_contiguous() and w.is_contiguous()
                before=(x.clone(),z.clone(),w.clone())
                for eps in (1e-6,1e-5):
                    y=fn(x,z,w,eps); ref=reference(x,z,w,eps)
                    assert y.shape==x.shape and y.dtype==x.dtype and y.device==x.device and y.is_contiguous()
                    if n:
                        diff=y.float()-ref.float()
                        l2=(diff.norm()/ref.float().norm().clamp_min(1e-30)).item()
                        mx=(diff.abs().max()/ref.float().abs().max().clamp_min(1e-30)).item()
                        assert torch.isfinite(y).all().item() and l2<=.01 and mx<=.02,(n,offset,eps,l2,mx)
                        assert y.data_ptr()!=x.data_ptr() and y.data_ptr()!=z.data_ptr()
                    cases+=1
                assert all(torch.equal(a,b) for a,b in zip((x,z,w),before)),(n,offset,'input modified')
            s.synchronize()
            print('PASS',n,'offset',offset,flush=True)
    # Zero/small/large input scales, and a wide gate range, all finite.
    for scale in (0.0,1e-4,1.0,100.0):
        x=(torch.randn(37,128,device='cuda')*scale).bfloat16()
        z=torch.linspace(-40,40,128,device='cuda').repeat(37,1).bfloat16()
        w=torch.randn(128,device='cuda')
        y=fn(x,z,w,1e-6);r=reference(x,z,w,1e-6);d=y.float()-r.float()
        assert torch.isfinite(y).all().item()
        assert (d.norm()/r.float().norm().clamp_min(1e-30)).item()<=.01
        assert (d.abs().max()/r.float().abs().max().clamp_min(1e-30)).item()<=.02
        cases+=1
    print(f'Additional audit: {cases}/{cases} PASS')
if __name__=='__main__':main()

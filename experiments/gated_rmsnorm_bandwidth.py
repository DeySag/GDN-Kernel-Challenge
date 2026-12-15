#!/usr/bin/env python3
"""Optional warmed streaming reference: BF16 x+z -> y, same logical 6 bytes/element.
Different operation and timing from official cold-cache evaluator; not a hardware ceiling.
"""
import statistics
import torch

@torch.inference_mode()
def main():
    for n in (16,4096,65536,262144):
        x=torch.randn(n,128,device='cuda').bfloat16()
        z=torch.randn_like(x);y=torch.empty_like(x)
        for _ in range(20):torch.add(x,z,out=y)
        torch.cuda.synchronize();times=[]
        for _ in range(10):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(30):torch.add(x,z,out=y)
            end.record();end.synchronize();times.append(start.elapsed_time(end)/30)
        ms=statistics.median(times)
        print(f'N={n:6d} | {ms*1000:9.2f} us | {6*n*128/(ms*1e6):8.2f} GB/s')
if __name__=='__main__':main()

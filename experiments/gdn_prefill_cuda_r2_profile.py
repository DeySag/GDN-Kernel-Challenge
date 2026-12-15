"""Developer-only stage timings; warmed synthetic inputs, not official benchmark."""
import json,sys,statistics
import torch
import torch.nn.functional as F
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'handout'))
from gdn_prefill_cuda_r2 import prefill

config=json.loads(sys.argv[1]);H,D=16,128
for B,T in [(1,4096),(4,2048),(1,16384)]:
    qkv=F.silu(torch.randn(B,T,3*H*D,device='cuda',dtype=torch.bfloat16)*1.5)
    a,b=(torch.randn(B,T,H,device='cuda',dtype=torch.bfloat16) for _ in range(2))
    A=torch.linspace(-3,0,H,device='cuda');dt=torch.zeros_like(A)
    args=(qkv,a,b,A,dt)
    out=prefill(*args,config);torch.cuda.synchronize();del out
    results=[]
    for _ in range(5):
        events=[torch.cuda.Event(enable_timing=True)];events[0].record();names=[]
        def record(name):
            names.append(name);e=torch.cuda.Event(enable_timing=True);e.record();events.append(e)
        out=prefill(*args,config,profile=record);events[-1].synchronize();del out
        results.append([events[i].elapsed_time(events[i+1]) for i in range(len(names))])
    med=[statistics.median(x[i] for x in results) for i in range(len(names))]
    print(f'{B}x{T}: '+', '.join(f'{n}={v:.3f} ms' for n,v in zip(names,med)),flush=True)
    del qkv,a,b,A,dt,args

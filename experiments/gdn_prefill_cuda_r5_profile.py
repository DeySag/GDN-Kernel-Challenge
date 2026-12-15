"""Developer-only stage timings; warmed synthetic inputs, not official benchmark."""
import json,sys,statistics
import torch
import torch.nn.functional as F
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'handout'))
from gdn_prefill_cuda_r5 import prefill

config=json.loads(sys.argv[1]);H,D=16,128
torch.manual_seed(12345)
print("Synthetic profile:",config,flush=True)
for B,T in [(1,4096),(4,2048),(1,16384)]:
    qkv=F.silu(torch.randn(B,T,3*H*D,device='cuda',dtype=torch.bfloat16)*1.5)
    a,b=(torch.randn(B,T,H,device='cuda',dtype=torch.bfloat16) for _ in range(2))
    A=torch.linspace(-3,0,H,device='cuda');dt=torch.zeros_like(A)
    args=(qkv,a,b,A,dt)
    for _ in range(8):
        out=prefill(*args,config);torch.cuda.synchronize();del out
    results=[]
    for _ in range(9):
        events=[torch.cuda.Event(enable_timing=True)];events[0].record();names=[]
        def record(name):
            names.append(name);e=torch.cuda.Event(enable_timing=True);e.record();events.append(e)
        out=prefill(*args,config,profile=record);events[-1].synchronize();del out
        results.append([events[i].elapsed_time(events[i+1]) for i in range(len(names))])
    med=[statistics.median(x[i] for x in results) for i in range(len(names))]
    print(f'{B}x{T}: '+', '.join(f'{n}={v:.3f} ms' for n,v in zip(names,med)),flush=True)
    total=[]
    for _ in range(9):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();out=prefill(*args,config);end.record();end.synchronize()
        total.append(start.elapsed_time(end));del out
    print(f"{B}x{T}: whole-call median={statistics.median(total):.3f} ms, stage-sum={sum(med):.3f} ms",flush=True)
    del qkv,a,b,A,dt,args

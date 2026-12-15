"""Extra correctness checks on non-default streams and misaligned contiguous buffers."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'handout'))
from gdnbench import reference
from gdnbench.slots import load_submission
from gdnbench.kernel_bench import compare
fn=load_submission(sys.argv[1]).slots.gdn_prefill
H,D=16,128
stream=torch.cuda.Stream(); count=0
for B,T in [(1,2),(2,15),(1,17),(2,31),(1,33),(1,63),(1,65),(2,127),(1,129),(2,257),(1,513),(1,1025)]:
    for offset in (0,1):
        with torch.cuda.stream(stream):
            def make(shape,scale=1):
                storage=torch.empty((offset+__import__('math').prod(shape),),device='cuda',dtype=torch.bfloat16)
                x=storage[offset:].view(shape);x.copy_(torch.randn(shape,device='cuda')*scale);return x
            qkv=make((B,T,3*H*D),1.5);qkv.copy_(F.silu(qkv));a=make((B,T,H));b=make((B,T,H))
            A=torch.linspace(-4,1,H,device='cuda');dt=torch.linspace(-3,2,H,device='cuda')
            args=(qkv,a,b,A,dt);copies=tuple(x.clone() for x in args)
            ref=reference.gdn_prefill(*args);out=fn(*args)
            ok,m=compare('gdn_prefill',out,ref)
            assert ok and all(torch.equal(x,y) for x,y in zip(args,copies)),(B,T,offset,m)
            print('PASS',B,T,'offset',offset,m,flush=True);count+=1
stream.synchronize();print(f'Additional audit: {count}/{count} PASS')

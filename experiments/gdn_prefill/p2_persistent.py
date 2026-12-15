"""Persistent chunk recurrence with FP16 dot operands, FP32 accumulation/state.
Original implementation of the handout's chunk recurrence, using Triton tl.dot.
The optional compensated state operand adds a second dot for FP16 rounding residuals.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _persistent(U,W,Q,K,P,CD,O,SOUT,T,N,H:tl.constexpr,D:tl.constexpr,C:tl.constexpr,V:tl.constexpr,COMP:tl.constexpr):
    bh=tl.program_id(0)
    b=bh//H; h=bh%H
    dv=tl.program_id(1)*V+tl.arange(0,V)
    r=tl.arange(0,C); d=tl.arange(0,D)
    s=tl.zeros((D,V),tl.float32)
    for i in range(N):
        off=(bh*N+i)*C*D
        w=tl.load(W+off+r[:,None]*D+d[None,:]).to(tl.float16)
        q=tl.load(Q+off+r[:,None]*D+d[None,:]).to(tl.float16)
        u=tl.load(U+off+r[:,None]*D+dv[None,:]).to(tl.float32)
        sh=s.to(tl.float16)
        ws=tl.dot(w,sh,out_dtype=tl.float32)
        qs=tl.dot(q,sh,out_dtype=tl.float32)
        if COMP:
            sl=(s-sh.to(tl.float32)).to(tl.float16)
            ws=tl.dot(w,sl,acc=ws)
            qs=tl.dot(q,sl,acc=qs)
        vn=(u-ws).to(tl.float16)
        p=tl.load(P+(bh*N+i)*C*C+r[:,None]*C+r[None,:]).to(tl.float16)
        out=tl.dot(p,vn,acc=qs)
        t=i*C+r
        tl.store(O+((b*T+t[:,None])*H+h)*D+dv[None,:],out,t[:,None]<T)
        kd=tl.load(K+off+r[None,:]*D+d[:,None]).to(tl.float16)
        decay=tl.load(CD+bh*N+i)
        s=tl.dot(kd,vn,acc=s*decay)
    tl.store(SOUT+bh*D*D+d[:,None]*D+dv[None,:],s)


def recur_persistent(factors,B,T,H,dtype,tile,warps,compensate=False):
    u,w,qd,kd,p,cd=factors
    BH,N,C,D=u.shape
    assert D==128 and tile in (16,32,64) and C in (16,32,64,128)
    # Prepack four matrix operands, retaining U and final state in FP32.
    w,qd,kd,p=(x.to(torch.float16) for x in (w,qd,kd,p))
    o=torch.empty((B,T,H,D),device=u.device,dtype=dtype)
    s=torch.empty((B,H,D,D),device=u.device,dtype=torch.float32)
    _persistent[(BH,D//tile)](u,w,qd,kd,p,cd,o,s,T,N,H,D,C,tile,compensate,num_warps=warps,num_stages=1)
    return o,s

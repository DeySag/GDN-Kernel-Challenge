"""Experimental nilpotent-series triangular inverse using Tensor Core products.
For strictly lower L, M=-L, M^C=0. (I+L)^-1 = product_j(I+M^(2^j)).
FP16 multiplicands, FP32 accumulated inverse. This is an experimental numerical path.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _inverse(A,I,C:tl.constexpr,STEPS:tl.constexpr):
    ch=tl.program_id(0); r=tl.arange(0,C)
    off=ch*C*C+r[:,None]*C+r[None,:]
    lower=r[:,None]>r[None,:]
    m=tl.where(lower,-tl.load(A+off),0.)
    inv=(r[:,None]==r[None,:]).to(tl.float32)+m
    # inv=I+M; each step appends another factor (I+M^(2^j)).
    for j in tl.static_range(1,STEPS):
        m=tl.where(lower,tl.dot(m.to(tl.float16),m.to(tl.float16),out_dtype=tl.float32),0.)
        inv=tl.dot(m.to(tl.float16),inv.to(tl.float16),acc=inv)
    tl.store(I+off,inv)

@triton.jit
def _apply(I,X,Y,C:tl.constexpr,D:tl.constexpr,V:tl.constexpr):
    ch=tl.program_id(0); col=tl.program_id(1)*V+tl.arange(0,V); r=tl.arange(0,C)
    a=tl.load(I+ch*C*C+r[:,None]*C+r[None,:]).to(tl.float16)
    x=tl.load(X+ch*C*D+r[:,None]*D+col[None,:]).to(tl.float16)
    y=tl.dot(a,x,out_dtype=tl.float32)
    tl.store(Y+ch*C*D+r[:,None]*D+col[None,:],y)

def solve_doubling(A,vb,kb):
    BH,N,C,D=vb.shape
    inv=torch.empty_like(A)
    _inverse[(BH*N,)](A,inv,C,C.bit_length()-1,num_warps=4,num_stages=1)
    out=[]
    for x in (vb,kb):
        x=x.contiguous(); y=torch.empty_like(x)
        _apply[(BH*N,D//32)](inv,x,y,C,D,32,num_warps=4,num_stages=1)
        out.append(y)
    return tuple(out)

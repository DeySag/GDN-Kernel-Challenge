"""Fused per-chunk K K^T and Q K^T with causal decay and beta.
FP16 dot operands, FP32 accumulators/triangular system. FP32 prefix sums.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _gram(Q,K,G,BETA,A,P,C:tl.constexpr,D:tl.constexpr):
    ch=tl.program_id(0)
    r=tl.arange(0,C); d=tl.arange(0,D)
    k=tl.load(K+ch*C*D+r[:,None]*D+d[None,:]).to(tl.float16)
    q=tl.load(Q+ch*C*D+r[:,None]*D+d[None,:]).to(tl.float16)
    kt=tl.trans(k)
    g=tl.load(G+ch*C+r)
    beta=tl.load(BETA+ch*C+r)
    # Evaluate exp only with nonpositive arguments (g is nonpositive).
    diff=tl.minimum(g[:,None]-g[None,:],0.)
    decay=tl.exp(diff)
    aa=tl.dot(k,kt,out_dtype=tl.float32)*beta[:,None]*decay
    pp=tl.dot(q,kt,out_dtype=tl.float32)*decay
    off=ch*C*C+r[:,None]*C+r[None,:]
    tl.store(A+off,tl.where(r[:,None]>r[None,:],aa,0.))
    tl.store(P+off,tl.where(r[:,None]>=r[None,:],pp,0.))


def gram_fused(q,k,gc,beta):
    BH,N,C,D=q.shape
    A=torch.empty((BH,N,C,C),device=q.device,dtype=torch.float32)
    P=torch.empty_like(A)
    _gram[(BH*N,)](q,k,gc,beta,A,P,C,D,num_warps=4,num_stages=1)
    return A,P

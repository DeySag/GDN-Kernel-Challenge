"""Fused split/normalisation/gates/layout/padding; FP32 intermediates."""
import torch
import triton
import triton.language as tl

@triton.jit
def _prep(X,A,BETA_IN,AL,DT,Q,K,V,G,BETA,T,H:tl.constexpr,D:tl.constexpr,PAD:tl.constexpr,R:tl.constexpr):
    bh=tl.program_id(0); batch=bh//H; h=bh%H
    t=tl.program_id(1)*R+tl.arange(0,R)
    d=tl.arange(0,D)
    base=(batch*T+t[:,None])*(3*H*D)+h*D+d[None,:]
    q=tl.load(X+base,t[:,None]<T,0).to(tl.float32)
    k=tl.load(X+base+H*D,t[:,None]<T,0).to(tl.float32)
    v=tl.load(X+base+2*H*D,t[:,None]<T,0).to(tl.float32)
    q=q*tl.rsqrt(tl.sum(q*q,axis=1)+1e-6)[:,None]*(D**-0.5)
    k=k*tl.rsqrt(tl.sum(k*k,axis=1)+1e-6)[:,None]
    av=tl.load(A+(batch*T+t)*H+h,t<T,0).to(tl.float32)+tl.load(DT+h)
    bv=tl.load(BETA_IN+(batch*T+t)*H+h,t<T,0).to(tl.float32)
    soft=tl.maximum(av,0.)+tl.log(1.+tl.exp(-tl.abs(av)))
    soft=tl.where(av < -15.,tl.exp(tl.minimum(av,0.)),soft)
    g=-tl.exp(tl.load(AL+h))*soft
    beta=1./(1.+tl.exp(-bv))
    off=(bh*PAD+t[:,None])*D+d[None,:]
    tl.store(Q+off,q,t[:,None]<PAD); tl.store(K+off,k,t[:,None]<PAD); tl.store(V+off,v,t[:,None]<PAD)
    tl.store(G+bh*PAD+t,tl.where(t<T,g,0.),t<PAD)
    tl.store(BETA+bh*PAD+t,tl.where(t<T,beta,0.),t<PAD)


def prepare_fused(qkv,a,b,A_log,dt_bias,C,rows=4):
    B,T,_=qkv.shape; H=A_log.numel(); D=qkv.shape[-1]//(3*H); N=triton.cdiv(T,C); P=N*C
    q,k,v=(torch.empty((B*H,N,C,D),device=qkv.device,dtype=torch.float32) for _ in range(3))
    g,beta=(torch.empty((B*H,N,C),device=qkv.device,dtype=torch.float32) for _ in range(2))
    _prep[(B*H,triton.cdiv(P,rows))](qkv,a,b,A_log,dt_bias,q,k,v,g,beta,T,H,D,P,rows,num_warps=4)
    return q,k,v,g,beta

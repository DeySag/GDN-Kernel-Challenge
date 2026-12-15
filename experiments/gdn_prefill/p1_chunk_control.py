"""Chunkwise FP32 control and shared host pipeline. No global precision switches.
The reference uses the extended WY formulation from Yang et al. (ICLR 2025).
This variant batches both right-hand sides of the triangular solve, uses explicit
contiguous chunk layout, and optionally replaces preparation/Gram/state kernels.
"""
import torch
import torch.nn.functional as F


def prepare_torch(qkv,a,b,A_log,dt_bias,C):
    B,T,_=qkv.shape; H=A_log.numel(); D=qkv.shape[-1]//(3*H)
    N=(T+C-1)//C; pad=N*C-T
    q,k,v=qkv.float().split(H*D,dim=-1)
    def layout(x):
        x=x.reshape(B,T,H,D).transpose(1,2).contiguous().reshape(B*H,T,D)
        return F.pad(x,(0,0,0,pad)).reshape(B*H,N,C,D).contiguous()
    def norm(x): return x*torch.rsqrt(x.square().sum(-1,keepdim=True)+1e-6)
    q=layout(norm(q.reshape(B,T,H,D))*D**-0.5)
    k=layout(norm(k.reshape(B,T,H,D)))
    v=layout(v)
    g=-A_log.float().exp()*F.softplus(a.float()+dt_bias.float())
    beta=torch.sigmoid(b.float())
    def gate(x): return F.pad(x.transpose(1,2).contiguous().reshape(B*H,T),(0,pad)).reshape(B*H,N,C).contiguous()
    return q,k,v,gate(g),gate(beta)


def build_factors(q,k,v,g,beta,gram='torch',solve='joint'):
    BH,N,C,D=q.shape; M=BH*N
    gc=g.cumsum(-1)
    q3=q.reshape(M,C,D); k3=k.reshape(M,C,D)
    if gram=='torch':
        # Mask before exponentiation: no exp of large positive upper triangle.
        idx=torch.arange(C,device=q.device)
        lower=idx[:,None]>=idx[None,:]
        decay=(gc[..., :,None]-gc[...,None,:]).masked_fill(~lower,float('-inf')).exp()
        A=(torch.bmm(k3,k3.transpose(1,2)).view(BH,N,C,C)*decay)*beta[...,None]
        P=(torch.bmm(q3,k3.transpose(1,2)).view(BH,N,C,C)*decay)
    elif gram=='fused':
        from .p4_fused_gram import gram_fused
        A,P=gram_fused(q,k,gc,beta)
    else: raise ValueError(gram)
    # A's diagonal and upper triangle are ignored by the unit triangular solver.
    qd=q*gc.exp()[...,None]
    kd=k*(gc[...,-1:]-gc).exp()[...,None]
    cd=gc[...,-1].exp().contiguous()
    vb=v*beta[...,None]
    kb=k*(beta*gc.exp())[...,None]
    if solve=='joint':
        rhs=torch.cat((vb,kb),dim=-1)
        uw=torch.linalg.solve_triangular(A,rhs,upper=False,unitriangular=True)
        u,w=(x.contiguous() for x in uw.split(D,dim=-1))
    elif solve=='split':
        u=torch.linalg.solve_triangular(A,vb,upper=False,unitriangular=True).contiguous()
        w=torch.linalg.solve_triangular(A,kb,upper=False,unitriangular=True).contiguous()
    elif solve=='doubling':
        from .p5_doubling import solve_doubling
        u,w=solve_doubling(A,vb,kb)
    else: raise ValueError(solve)
    return tuple(x.contiguous() for x in (u,w,qd,kd,P,cd))


def recur_torch(factors,B,T,H,dtype):
    u,w,qd,kd,P,cd=factors
    BH,N,C,D=u.shape
    # Move chunk index first once, to avoid repeated strided batch packing in GEMMs.
    u,w,qd,kd,P=(x.transpose(0,1).contiguous() for x in (u,w,qd,kd,P))
    cd=cd.transpose(0,1).contiguous()
    S=torch.zeros((BH,D,D),device=u.device,dtype=torch.float32)
    O=torch.empty((N,BH,C,D),device=u.device,dtype=torch.float32)
    for i in range(N):
        vn=u[i]-torch.bmm(w[i],S)
        O[i]=torch.bmm(qd[i],S)+torch.bmm(P[i],vn)
        S=S*cd[i,:,None,None]+torch.bmm(kd[i].transpose(1,2),vn)
    o=O.transpose(0,1).reshape(B,H,N*C,D)[:,:,:T,:].transpose(1,2).to(dtype).contiguous()
    return o,S.reshape(B,H,D,D).contiguous()


def prefill(qkv,a,b,A_log,dt_bias,config,profile=None):
    B,T,_=qkv.shape; H=A_log.numel(); D=qkv.shape[-1]//(3*H)
    C=config['chunk']; dtype=qkv.dtype
    if T==0 or B==0:
        return (torch.empty((B,T,H,D),device=qkv.device,dtype=dtype),torch.zeros((B,H,D,D),device=qkv.device,dtype=torch.float32))
    if config.get('prep')=='fused':
        from .p3_fused_prepare import prepare_fused
        args=prepare_fused(qkv,a,b,A_log,dt_bias,C,config.get('prep_rows',4))
    else: args=prepare_torch(qkv,a,b,A_log,dt_bias,C)
    if profile: profile('prepare')
    factors=build_factors(*args,gram=config.get('gram','torch'),solve=config.get('solve','joint'))
    del args
    if profile: profile('factors')
    if config.get('recur')=='persistent':
        from .p2_persistent import recur_persistent
        out=recur_persistent(factors,B,T,H,dtype,config['tile'],config['warps'],config.get('compensate',False))
    else: out=recur_torch(factors,B,T,H,dtype)
    if profile: profile('recurrence')
    return out

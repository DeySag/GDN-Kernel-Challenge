"""V5 native CUDA experiments. Original kernels implement the challenge's WY recurrence.
Credit: Yang et al., Gated Delta Networks (ICLR 2025), and the supplied reference.
No Triton dependency. Supports native FP32 triangular solving with direct output packing.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import torch
from gdnbench.cuda import load_cuda, ptr, stream
from .fp32_control import build_factors, recur_torch

@lru_cache(None)
def _lib(capability):
    root=Path(__file__).resolve().parent
    lib=load_cuda([str(root/n) for n in ('c1_prepare.cu','c2_fused_factors.cu','c3_split_recurrence.cu','c4_triangular.cu','c6_warp_mma.cu','c8_fused_rhs.cu','c9_fused_recurrence.cu','c11_reuse_recurrence.cu','c13_fused_factors_solve.cu','c15_lowreg_factors.cu','c16_vector_recurrence.cu')],name='v5_native_r6',extra_flags=['-Xptxas=-v'],verbose=True)
    for name,np,ni in [('v5_prepare',10,6),('v5_factors',11,2),('v5_propagate',7,4),('v5_reconstruct',5,5),('v5_triangular',4,4),('v5_warp_propagate',7,6),('v5_warp_reconstruct',5,7),('v5_factors_norhs',9,2),('v5_solve_rhs',7,3),('v5_fused_recurrence',8,6),('v5_reuse_recurrence',8,7),('v5_factors_solve',11,3),('v5_factors_lowreg',11,4),('v5_vec_recurrence',8,7)]:
        f=getattr(lib,name);f.restype=ct.c_int;f.argtypes=[ct.c_void_p]*np+[ct.c_int]*ni+[ct.c_void_p]
    return lib

def call(name, tensors, ints):
    lib=_lib(torch.cuda.get_device_capability())
    rc=getattr(lib,name)(*(ptr(t) for t in tensors),*ints,stream())
    if rc:raise RuntimeError(f'{name} returned CUDA error {rc}')

def prepare_native(qkv,a,b,A_log,dt_bias,C,fp16,rows=4):
    B,T,_=qkv.shape;H=A_log.numel();N=(T+C-1)//C;D=128
    typ=torch.float16 if fp16 else torch.float32
    q,k,v=(torch.empty((B*H,N,C,D),device=qkv.device,dtype=typ) for _ in range(3))
    g,beta=(torch.empty((B*H,N,C),device=qkv.device,dtype=torch.float32) for _ in range(2))
    call('v5_prepare',(qkv,a,b,A_log,dt_bias,q,k,v,g,beta),(B,T,H,N*C,int(fp16),rows))
    return q,k,v,g,beta

def build_native(q,k,v,g,beta,solve='joint',profile=None,solve_threads=64,fuse_rhs=False,factor_threads=0,factor_mode=None):
    BH,N,C,D=q.shape;M=BH*N
    if factor_threads:
        u=torch.empty((BH,N,C,D),device=q.device,dtype=torch.float32)
        w,qd,kd=(torch.empty_like(q) for _ in range(3))
        P=torch.empty((BH,N,C,C),device=q.device,dtype=torch.float16)
        cd=torch.empty((BH,N),device=q.device,dtype=torch.float32)
        if factor_mode is None:
            call('v5_factors_solve',(q,k,v,g,beta,u,w,qd,kd,P,cd),(M,C,factor_threads))
        else:
            call('v5_factors_lowreg',(q,k,v,g,beta,u,w,qd,kd,P,cd),(M,C,factor_threads,factor_mode))
        if profile:profile('fused_gram_and_solve')
        return u,w,qd,kd,P,cd
    L=torch.empty((M,C,C),device=q.device,dtype=torch.float32)
    qd,kd=(torch.empty_like(q) for _ in range(2))
    P=torch.empty((BH,N,C,C),device=q.device,dtype=torch.float16)
    cd=torch.empty((BH,N),device=q.device,dtype=torch.float32)
    if fuse_rhs:
        call('v5_factors_norhs',(q,k,g,beta,L,qd,kd,P,cd),(M,C))
    else:
        rhs=torch.empty((M,C,2*D),device=q.device,dtype=torch.float32)
        call('v5_factors',(q,k,v,g,beta,L,rhs,qd,kd,P,cd),(M,C))
    if profile:profile('gram_and_transforms')
    if solve in ('register','shared','left'):
        u=torch.empty((BH,N,C,D),device=q.device,dtype=torch.float32)
        w=torch.empty((BH,N,C,D),device=q.device,dtype=torch.float16)
        if fuse_rhs:
            if solve!='register':raise ValueError('Fused RHS requires register solver')
            call('v5_solve_rhs',(L,k,v,g,beta,u,w),(M,C,solve_threads))
        else:
            call('v5_triangular',(L,rhs,u,w),(M,C,solve_threads,{'register':0,'shared':1,'left':2}[solve]))
        if profile:profile('triangular_solve_and_pack')
        return u,w,qd,kd,P,cd
    if solve=='joint':
        uw=torch.linalg.solve_triangular(L,rhs,upper=False,unitriangular=True)
        u,w=uw.split(D,dim=-1)
    else:
        u=torch.linalg.solve_triangular(L,rhs[...,:D].contiguous(),upper=False,unitriangular=True)
        w=torch.linalg.solve_triangular(L,rhs[...,D:].contiguous(),upper=False,unitriangular=True)
    u=u.contiguous().view(BH,N,C,D);w=w.to(torch.float16).contiguous().view(BH,N,C,D)
    if profile:profile('triangular_solve_and_pack')
    return u,w,qd,kd,P,cd

def recur_native(factors,B,T,H,dtype,warps,profile=None,config=None):
    config=config or {}
    propagate=config.get('propagate','wmma'); reconstruction=config.get('reconstruction','wmma'); tiled=int(config.get('tiled',False))
    if tiled and (propagate=='wmma' or reconstruction=='wmma'):raise ValueError('Tiled intermediates require both native warp kernels')
    u,w,qd,kd,P,cd=factors;BH,N,C,D=u.shape
    # Inputs are contiguous FP32 U, FP16 matrix operands, FP32 chunk decay.
    w,qd,kd,P=(x.to(torch.float16).contiguous() for x in (w,qd,kd,P))
    if profile:profile('pack_recurrence')
    if config.get('fuse_recurrence',False):
        s=torch.empty((B,H,D,D),device=u.device,dtype=torch.float32)
        o=torch.empty((B,T,H,D),device=u.device,dtype=dtype)
        if 'reuse_mode' in config:
            call('v5_vec_recurrence' if config.get('vector_state') else 'v5_reuse_recurrence',(u,w,kd,cd,qd,P,o,s),(BH,N,T,H,C,warps,config['reuse_mode']))
        else:
            call('v5_fused_recurrence',(u,w,kd,cd,qd,P,o,s),(BH,N,T,H,C,warps))
        if profile:profile('fused_propagation_and_output')
        return o,s
    # Materialize snapshots and VN only to expose chunk-parallel output work.
    snap=torch.empty((BH,N,D,D),device=u.device,dtype=torch.float16)
    vn=torch.empty((BH,N,C,D),device=u.device,dtype=torch.float16)
    s=torch.empty((B,H,D,D),device=u.device,dtype=torch.float32)
    o=torch.empty((B,T,H,D),device=u.device,dtype=dtype)
    if propagate=='wmma':
        call('v5_propagate',(u,w,kd,cd,snap,vn,s),(BH,N,C,warps))
    else:
        call('v5_warp_propagate',(u,w,kd,cd,snap,vn,s),(BH,N,C,warps,int(propagate=='shared'),tiled))
    if profile:profile('state_propagation')
    if reconstruction=='wmma':
        call('v5_reconstruct',(qd,P,snap,vn,o),(BH,N,T,H,C))
    else:
        call('v5_warp_reconstruct',(qd,P,snap,vn,o),(BH,N,T,H,C,config.get('out_warps',4),tiled))
    if profile:profile('output_reconstruction')
    return o,s

def prefill(qkv,a,b,A_log,dt_bias,config,profile=None):
    B,T,_=qkv.shape;H=A_log.numel();D=qkv.shape[-1]//(3*H);C=config['chunk']
    assert D==128 and qkv.dtype==torch.bfloat16
    if not B or not T:return torch.empty((B,T,H,D),device=qkv.device,dtype=qkv.dtype),torch.zeros((B,H,D,D),device=qkv.device,dtype=torch.float32)
    native=config['factors']=='native'
    args=prepare_native(qkv,a,b,A_log,dt_bias,C,native,config['rows'])
    if profile:profile('prepare')
    if native:factors=build_native(*args,solve=config['solve'],profile=profile,solve_threads=config.get('solve_threads',64),fuse_rhs=config.get('fuse_rhs',False),factor_threads=config.get('factor_threads',0),factor_mode=config.get('factor_mode'))
    else:
        factors=build_factors(*args,solve=config['solve'])
        if profile:profile('factors')
    del args
    if config['recur']=='native':return recur_native(factors,B,T,H,qkv.dtype,config['warps'],profile,config)
    out=recur_torch(factors,B,T,H,qkv.dtype)
    if profile:profile('recurrence')
    return out

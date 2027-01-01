"""Optional native candidates; failures to build fall back BEFORE execution."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import warnings
import torch
from gdnbench.cuda import load_cuda,ptr,stream
from v65_norm import norm as legacy_norm, add_norm as legacy_add_norm

ROOT=Path(__file__).resolve().parent/"kernels"/"ada"
P,I,F=ct.c_void_p,ct.c_int,ct.c_float

@lru_cache(None)
def _load(kind):
    # Called outside graph capture during first eager use; if unavailable
    # cache the failure so every subsequent call uses the established path.
    try:
        flags=["-Xptxas=-v"]
        if kind=="norm":
            flags += ["--fmad=false"]
        lib=load_cuda([str(ROOT/f"ada_{kind}.cu")],name=f"gdn_v8_{kind}",extra_flags=flags,verbose=True)
        if kind=="decode":
            fn=lib.v8_ada_gdn_decode
            fn.argtypes=[P]*7+[I,P]
        else:
            fn=lib.v8_ada_norm
            fn.argtypes=[P]*5+[I,I,I,F,P]
        fn.restype=I
        # retain the owning CDLL for the lifetime of the function
        print(f"V8_NATIVE_READY {kind}",flush=True)
        return lib,fn
    except (RuntimeError,OSError,AttributeError) as exc:
        warnings.warn(f"V8_NATIVE_FALLBACK {kind}: {exc}",RuntimeWarning)
        return None,None

def _valid(t,dtype,device,shape):
    return (t.is_cuda and t.device==device and t.dtype==dtype and t.is_contiguous()
            and tuple(t.shape)==tuple(shape))

def gdn_decode(qkv,a,b,al,dt,state,legacy):
    B=qkv.shape[0]
    dev=qkv.device
    if not (_valid(qkv,torch.bfloat16,dev,(B,6144))
            and _valid(a,torch.bfloat16,dev,(B,16))
            and _valid(b,torch.bfloat16,dev,(B,16))
            and _valid(al,torch.float32,dev,(16,))
            and _valid(dt,torch.float32,dev,(16,))
            and _valid(state,torch.float32,dev,(B,16,128,128))
            and state.data_ptr()%16==0):
        return legacy(qkv,a,b,al,dt,state)
    _,fn=_load("decode")
    if fn is None:
        return legacy(qkv,a,b,al,dt,state)
    out=torch.empty((B,16,128),dtype=qkv.dtype,device=dev)
    rc=fn(ptr(qkv),ptr(a),ptr(b),ptr(al),ptr(dt),ptr(state),ptr(out),B,stream())
    # Never retry after a potentially state-mutating launch.
    if rc:
        raise RuntimeError(f"V8 Ada GDN decode CUDA launch error {rc}")
    return out

def norm(x,w,eps,threads=256,r=None):
    d=x.shape[-1]
    rows=x.numel()//d if d else 0
    dev=x.device
    ok=(d in (512,768,1024,1536,2048) and rows<=2147483647
        and threads==256 and x.is_cuda and x.is_contiguous() and x.dtype==torch.bfloat16
        and w.is_cuda and w.device==dev and w.is_contiguous()
        and tuple(w.shape)==(d,) and w.dtype in (torch.bfloat16,torch.float32))
    if r is not None:
        ok=ok and _valid(r,torch.bfloat16,dev,x.shape)
    _,fn=_load("norm") if ok else (None,None)
    if fn is None:
        return legacy_norm(x,w,eps,threads) if r is None else legacy_add_norm(r,x,w,eps,threads)
    y=torch.empty_like(x)
    h=torch.empty_like(x) if r is not None else x
    if rows:
        rc=fn(ptr(x),ptr(w),ptr(r) if r is not None else P(),ptr(h),ptr(y),
              rows,d,int(w.dtype==torch.float32),eps,stream())
        if rc:
            raise RuntimeError(f"V8 Ada RMSNorm CUDA launch error {rc}")
    return y if r is None else (h,y)

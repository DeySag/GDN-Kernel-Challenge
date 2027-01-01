"""V8: SM89-aware submission; frozen V7 implementation for T4 and control runs.

The official five slot signatures are unchanged. Defaults select SM89 based
only on device capability; candidate schedules depend on tensor dimensions.
The optional profile environment variable is for development A/B tests.
"""
import os
import torch
import v7_solution as _v7
from v8_policy import policy,decode_candidate,prefill_policy,rms_large
from v8_native import gdn_decode as _ada_decode
from gdnbench.slots import Slots

_CAP=torch.cuda.get_device_capability()
_POLICY=policy(_CAP,disable_graph=os.environ.get("GDN_V8_DISABLE_GRAPH","0")=="1")
_SM=torch.cuda.get_device_properties(0).multi_processor_count

# The convolution kernels are retained exactly; no unmeasured change.
conv1d_prefill=_v7.conv1d_prefill
conv1d_decode=_v7.conv1d_decode

def gdn_decode(qkv,a,b,A_log,dt_bias,state):
    if _POLICY.kernels and decode_candidate(qkv.shape[0],A_log.numel()):
        return _ada_decode(qkv,a,b,A_log,dt_bias,state,_v7.gdn_decode)
    return _v7.gdn_decode(qkv,a,b,A_log,dt_bias,state)

def gdn_prefill(qkv,a,b,A_log,dt_bias):
    if not _POLICY.kernels:
        return _v7.gdn_prefill(qkv,a,b,A_log,dt_bias)
    B,T,_=qkv.shape
    H=A_log.numel()
    if not B or not T:
        return _v7.gdn_prefill(qkv,a,b,A_log,dt_bias)
    warps,group=prefill_policy(B,T,H,_SM)
    config=dict(_v7._v5_config,warps=warps)
    if group>=B:
        return _v7._v5_prefill(qkv,a,b,A_log,dt_bias,config)
    # Only split independent sequences (never time). Allocate destinations
    # once; copy completed groups, releasing their factor workspace.
    D=qkv.shape[-1]//(3*H)
    out=torch.empty((B,T,H,D),dtype=qkv.dtype,device=qkv.device)
    state=torch.empty((B,H,D,D),dtype=torch.float32,device=qkv.device)
    for lo in range(0,B,group):
        hi=min(lo+group,B)
        wps,_=prefill_policy(hi-lo,T,H,_SM)
        local_config=dict(config,warps=wps)
        o,s=_v7._v5_prefill(qkv[lo:hi],a[lo:hi],b[lo:hi],A_log,dt_bias,local_config)
        out[lo:hi].copy_(o)
        state[lo:hi].copy_(s)
        del o,s
    return out,state

def gated_rmsnorm(x,z,weight,eps):
    N=x.shape[0]
    if not (_POLICY.kernels and rms_large(N)):
        return _v7.gated_rmsnorm(x,z,weight,eps)
    # Reuse V7's 128-thread, vector-4 arithmetic verbatim. On Ada,
    # one-warp CTAs are capped at 24 resident warps by the block limit.
    if N>2147483647:
        raise ValueError("Row count exceeds CUDA launcher int range")
    y=torch.empty_like(x)
    fn=_v7._rms_functions[1]
    rc=fn(_v7._rms_ptr(x),_v7._rms_ptr(z),_v7._rms_ptr(weight),_v7._rms_ptr(y),
          N,eps,_v7._rms_stream())
    if rc:
        raise RuntimeError(f"V8 RMSNorm CUDA launch error {rc}")
    return y

if _POLICY.backbone:
    from v9_segmented import SegmentedBackbone as AdaBackbone
    class Backbone(AdaBackbone):
        def __init__(self,weights,dims):
            slots=Slots(conv1d_prefill=conv1d_prefill,conv1d_decode=conv1d_decode,
                        gdn_prefill=gdn_prefill,gdn_decode=gdn_decode,gated_rmsnorm=gated_rmsnorm)
            super().__init__(weights,dims,slots,enable_graph=_POLICY.graph)
elif _POLICY.kernels:
    from v7_backbone import V7Backbone
    class Backbone(V7Backbone):
        def __init__(self,weights,dims):
            slots=Slots(conv1d_prefill=conv1d_prefill,conv1d_decode=conv1d_decode,
                        gdn_prefill=gdn_prefill,gdn_decode=gdn_decode,gated_rmsnorm=gated_rmsnorm)
            super().__init__(weights,dims,slots)
else:
    # Exact V7 backbone including its T4 graph and FP16 choices.
    Backbone=_v7.Backbone

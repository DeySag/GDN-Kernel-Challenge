"""Pure shape/resource policy for V8. No reference timings or input-content dispatch."""
from dataclasses import dataclass
import os

@dataclass(frozen=True)
class Policy:
    kernels: bool
    backbone: bool
    graph: bool

def policy(capability, profile=None, disable_graph=False):
    """Default: only SM89 uses V8. 'portable' is a developer T4 math test."""
    profile=os.environ.get("GDN_V8_PROFILE","auto") if profile is None else profile
    ada=tuple(capability)==(8,9)
    if profile not in {"auto","v7","kernels","backbone","portable"}:
        raise ValueError("GDN_V8_PROFILE must be auto, v7, kernels, backbone or portable")
    if profile=="v7":
        return Policy(False,False,False)
    if not ada and profile!="portable":
        return Policy(False,False,False)
    return Policy(profile!="backbone",profile!="kernels",
                  ada and profile!="kernels" and not disable_graph)

def decode_candidate(batch, heads=16):
    # 2 CTAs per batch/head; at B=8, 256 CTAs provide several L4 waves.
    return batch>=8 and heads==16

def prefill_policy(batch, tokens, heads, multiprocessors):
    # Preserve the tested chunk-32 solver and mixed precision.
    # With many independent short recurrences, fewer warps per CTA avoid
    # wasting warps on the two 16-row WMMA output tiles of a chunk.
    chunks=(tokens+31)//32
    enough_independent_ctas=batch*heads*8>=8*multiprocessors
    warps=2 if enough_independent_ctas and chunks<=32 else 4
    # Bound scratch to the budget of ~32k tokens per call without splitting
    # the recurrent time dimension. Sequence states are independent.
    group=max(1,min(batch,32768//max(1,tokens)))
    return warps,group

def rms_large(rows):
    return rows>8192

def cap_for_mask(max_len):
    return ((max_len+7)//8)*8

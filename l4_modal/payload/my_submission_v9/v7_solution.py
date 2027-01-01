"""Submission template. Copy this directory, then replace the bodies below with your own kernels.

Rules of the interface (full contracts in GDN_Kernel_Challenge.pdf, section 3):
  * keep these exact function names and signatures;
  * keep all five functions: the evaluator requires every one of them. Optimize any of them in place; a function you
    leave as the baseline call is still evaluated, but shows no improvement;
  * every input tensor is a contiguous CUDA tensor; don't modify inputs except the state marked "in place";
  * launch your work on torch.cuda.current_stream().

As given, every function just calls the baseline, so `python evaluate.py submission_template` reports ~1.0x.
"""
import torch

from gdnbench import reference          # the baseline (= the reference); handy while you build your own kernels


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    return reference.conv1d_prefill(x, weight)


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    return reference.conv1d_decode(x, conv_state, weight)


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    return reference.gdn_prefill(qkv, a, b, A_log, dt_bias)


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (update in place) -> o [B,H,D] bf16."""
    return reference.gdn_decode(qkv, a, b, A_log, dt_bias, state)


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    return reference.gated_rmsnorm(x, z, weight, eps)


# ---------------------------------------------------------------------------------------------------------------
# Part 2 (optional): your own backbone for the end-to-end evaluation (contract: GDN_Kernel_Challenge.pdf, section 4).
# Without a class named `Backbone`, the end-to-end part runs the organizers' pipeline with the five kernels above.
# This version is exactly that, written out, so you can see the interface; replace it with your optimized model.
from gdnbench.backbone import SlotBackbone                                     # noqa: E402
from gdnbench.slots import Slots                                               # noqa: E402


class Backbone(SlotBackbone):
    def __init__(self, weights, dims):
        # weights: your private copy of the bf16 weights ({name: CUDA tensor}); re-layout or quantize them here if you like
        my_kernels = Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm)
        super().__init__(weights, dims, my_kernels)

    # prefill(input_ids [B, T], max_len) -> logits [B, vocab]   and   decode(input_ids [B]) -> logits [B, vocab]
    # are inherited from SlotBackbone; override them in your own backbone.

import ctypes
from pathlib import Path
from gdnbench.cuda import load_cuda, ptr, stream

kernel_dir = Path(__file__).parent / "kernels"

lib_d = load_cuda(
    [str(kernel_dir / "conv1d_decode.cu")],
    name="decode",
    extra_flags=['-DDECODE_VERSION=6', '-DDECODE_BLOCK=128', '-DDECODE_SMALL_BLOCK=64']
)

lib_p = load_cuda(
    [str(kernel_dir / "conv1d_prefill.cu")],
    name="prefill",
    extra_flags=['-DPREFILL_VERSION=4', '-DPREFILL_BLOCK=256', '-DPREFILL_TILE=4']
)

P = ctypes.c_void_p
I = ctypes.c_int

decode = lib_d.launch_conv1d_decode
decode.argtypes = [P, P, P, P, I, I, P]
decode.restype = I

prefill = lib_p.launch_conv1d_prefill
prefill.argtypes = [P, P, P, P, I, I, I, P]
prefill.restype = I

def conv1d_decode(x, conv_state, weight):
    B, C = x.shape
    y = torch.empty_like(x)

    err = decode(
        ptr(x), ptr(conv_state), ptr(weight),
        ptr(y), B, C, stream()
    )

    if err:
        raise RuntimeError(f"Decode CUDA error: {err}")

    return y

def conv1d_prefill(x, weight):
    B, T, C = x.shape

    y = torch.empty_like(x)
    state = torch.empty(
        (B, C, 4), device=x.device, dtype=x.dtype
    )

    err = prefill(
        ptr(x), ptr(weight), ptr(y), ptr(state),
        B, T, C, stream()
    )

    if err:
        raise RuntimeError(f"Prefill CUDA error: {err}")

    return y, state


# === GDN DECODE SPRINT INTEGRATION ===
import ctypes as _gdn_ctypes
from pathlib import Path as _GDNPath
from gdnbench.cuda import load_cuda as _gdn_load, ptr as _gdn_ptr, stream as _gdn_stream
_gdn_dir = _GDNPath(__file__).resolve().parent / "kernels" / "gdn_decode"
_gdn_libs = []
_gdn_launchers = []
_gdn_prepared = [False, False]
for _gdn_name, _gdn_flags, _gdn_is_prepared in zip(['d12_factor_decay.cu', 'd9_occupancy.cu'], [['-DGDN_D_COLS=16', '-DGDN_D_ROWS=16', '-DGDN_D_VEC=1', '-DGDN_D_ALG=1', '-DGDN_D_MINBLOCKS=1'], ['-DGDN_D_COLS=32', '-DGDN_D_ROWS=16', '-DGDN_D_VEC=4', '-DGDN_D_ALG=0', '-DGDN_D_MINBLOCKS=1']], _gdn_prepared):
    _gdn_lib = _gdn_load([str(_gdn_dir / _gdn_name)], name="gdn_decode", extra_flags=_gdn_flags)
    _gdn_libs.append(_gdn_lib)
    _gdn_fn = _gdn_lib.launch_gdn_decode
    _gdn_fn.argtypes = [_gdn_ctypes.c_void_p] * 7 + [_gdn_ctypes.c_int] + [_gdn_ctypes.c_void_p] * (2 if _gdn_is_prepared else 1)
    _gdn_fn.restype = _gdn_ctypes.c_int
    _gdn_launchers.append(_gdn_fn)
_gdn_dispatch = [0, 1, 1]

def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    B = qkv.shape[0]
    o = torch.empty((B, 16, 128), dtype=qkv.dtype, device=qkv.device)
    idx = _gdn_dispatch[0 if B <= 4 else (1 if B <= 64 else 2)]
    fn = _gdn_launchers[idx]
    args = (_gdn_ptr(qkv), _gdn_ptr(a), _gdn_ptr(b), _gdn_ptr(A_log),
            _gdn_ptr(dt_bias), _gdn_ptr(state), _gdn_ptr(o), B)
    if _gdn_prepared[idx]:
        scratch = torch.empty((B, 16, 260), dtype=torch.float32, device=qkv.device)
        err = fn(*args, _gdn_ptr(scratch), _gdn_stream())
    else:
        err = fn(*args, _gdn_stream())
    if err:
        raise RuntimeError(f"GDN decode CUDA launch error: {err}")
    return o


# === V4 GATED RMSNORM INTEGRATION ===
# FP32 intermediate arithmetic, BF16 input/output. Organiser control credited in its source.
import ctypes as _rms_ctypes
from pathlib import Path as _RMSPath
from gdnbench.cuda import load_cuda as _rms_load, ptr as _rms_ptr, stream as _rms_stream
_rms_dir = _RMSPath(__file__).resolve().parent / 'kernels' / 'gated_rmsnorm'
_rms_libraries = []
_rms_functions = []
for _rms_src, _rms_flags in zip(['r6_gate_math.cu', 'r2_warp_vector.cu', 'r2_warp_vector.cu'], [['-DRMS_THREADS=128', '-DRMS_WIDTH=32', '-DRMS_VEC=4', '-DRMS_CAP=0', '-DRMS_MATH=1'], ['-DRMS_THREADS=128', '-DRMS_WIDTH=32', '-DRMS_VEC=4', '-DRMS_CAP=0', '-DRMS_MATH=0'], ['-DRMS_THREADS=32', '-DRMS_WIDTH=32', '-DRMS_VEC=4', '-DRMS_CAP=0', '-DRMS_MATH=0']]):
    _rms_lib = _rms_load([str(_rms_dir / _rms_src)], name='v4_rmsnorm', extra_flags=_rms_flags)
    _rms_libraries.append(_rms_lib)
    _rms_fn = _rms_lib.gated_rmsnorm_launch
    _rms_fn.argtypes = [_rms_ctypes.c_void_p]*4 + [_rms_ctypes.c_int, _rms_ctypes.c_float, _rms_ctypes.c_void_p]
    _rms_fn.restype = _rms_ctypes.c_int
    _rms_functions.append(_rms_fn)
_rms_dispatch = [0, 1, 2, 2]

def gated_rmsnorm(x, z, weight, eps):
    N = x.shape[0]
    y = torch.empty_like(x)
    if N == 0:
        return y
    if N > 2147483647:
        raise ValueError('Row count exceeds CUDA launcher int range')
    fn = _rms_functions[_rms_dispatch[0 if N <= 64 else (1 if N <= 8192 else (2 if N <= 131072 else 3))]]
    err = fn(_rms_ptr(x), _rms_ptr(z), _rms_ptr(weight), _rms_ptr(y), N, eps, _rms_stream())
    if err:
        raise RuntimeError(f'Gated RMSNorm CUDA launch error: {err}')
    return y

# === V5 GDN PREFILL INTEGRATION ===
# Extended WY chunkwise recurrence; see Yang et al., ICLR 2025 and challenge reference.
from kernels.gdn_prefill_cuda_r6 import prefill as _v5_prefill
_v5_config = {'name': 'c17_volatile_vector_c32_w4', 'chunk': 32, 'recur': 'native', 'factors': 'native', 'warps': 4, 'solve': 'register', 'rows': 4, 'solve_threads': 128, 'fuse_rhs': True, 'fuse_recurrence': True, 'reuse_mode': 0, 'factor_threads': 128, 'factor_mode': 0, 'vector_state': True}

def gdn_prefill(qkv, a, b, A_log, dt_bias):
    return _v5_prefill(qkv,a,b,A_log,dt_bias,_v5_config)

# Reconstructed final T4 V7 backbone; five V5 slot functions unchanged.
from v7_backbone import V7Backbone as _RecoveredV7Backbone
from gdnbench.slots import Slots as _RecoveredSlots
class Backbone(_RecoveredV7Backbone):
    def __init__(self,weights,dims):
        slots=_RecoveredSlots(conv1d_prefill=conv1d_prefill,
                            conv1d_decode=conv1d_decode,
                            gdn_prefill=gdn_prefill,
                            gdn_decode=gdn_decode,
                            gated_rmsnorm=gated_rmsnorm)
        super().__init__(weights,dims,slots)

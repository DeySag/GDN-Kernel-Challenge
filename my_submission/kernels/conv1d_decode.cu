// GDN Kernel Challenge: Conv1D decode, independently selectable experiments.
// Copy into my_submission/kernels/conv1d_decode.cu; existing launcher ABI unchanged.
// Select with load_cuda(..., extra_flags=["-DDECODE_VERSION=2", "-DDECODE_BLOCK=64"]).
// V1: original fused scalar (__expf, 128 threads). Default: preserve this checkpoint.
// V2: identical computation; sweep DECODE_BLOCK=32,64,128,256,512.
// V3: aligned 8-byte state/weight loads, packed state store; scalar fallback.
// V4: V3 + batch/channel grid (no per-element channel modulo).
// V5: V4 + expf instead of __expf (arithmetic ablation, NOT presumed faster).
// V6: V4 + provisional size-dependent block selection (fast exp restored).
//     Tune DECODE_SMALL_BLOCK, DECODE_LARGE_BLOCK, DECODE_SMALL_MAX_ELEMENTS.
// All versions use BF16 storage and FP32 math; no Tensor Core requirement.
// No evaluator modifications, caching of outputs, device setting changes, or sync.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>

#ifndef DECODE_VERSION
#define DECODE_VERSION 1
#endif
#ifndef DECODE_BLOCK
#define DECODE_BLOCK 128
#endif
#ifndef DECODE_SMALL_BLOCK
#define DECODE_SMALL_BLOCK 64
#endif
#ifndef DECODE_LARGE_BLOCK
#define DECODE_LARGE_BLOCK DECODE_BLOCK
#endif
#ifndef DECODE_SMALL_MAX_ELEMENTS
#define DECODE_SMALL_MAX_ELEMENTS 16384
#endif
#ifndef DECODE_FAST_EXP
#if DECODE_VERSION == 5
#define DECODE_FAST_EXP 0
#else
#define DECODE_FAST_EXP 1
#endif
#endif
static_assert(DECODE_VERSION >= 1 && DECODE_VERSION <= 6, "invalid DECODE_VERSION");
static_assert(DECODE_BLOCK >= 32 && DECODE_BLOCK <= 1024 && DECODE_BLOCK % 32 == 0, "invalid block size");
static_assert(DECODE_SMALL_BLOCK >= 32 && DECODE_SMALL_BLOCK <= 1024 && DECODE_SMALL_BLOCK % 32 == 0, "invalid small block size");
static_assert(DECODE_LARGE_BLOCK >= 32 && DECODE_LARGE_BLOCK <= 1024 && DECODE_LARGE_BLOCK % 32 == 0, "invalid large block size");
static_assert(DECODE_SMALL_MAX_ELEMENTS >= 1, "invalid dispatch threshold");
static_assert(DECODE_FAST_EXP == 0 || DECODE_FAST_EXP == 1, "invalid exponential selector");
using BF16 = __nv_bfloat16;

// Bit-preserving packed load/store: PTX accesses global memory directly.
// All callers check the 8-byte alignment of state and weight base addresses.
// Each channel's four BF16 values occupy exactly 8 bytes.
struct Words4 { unsigned int lo, hi; };
__device__ __forceinline__ Words4 load4(const BF16* p) {
    Words4 v;
    asm("ld.global.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.lo), "=r"(v.hi) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store4(BF16* p, Words4 v) {
    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
        :: "l"(p), "r"(v.lo), "r"(v.hi) : "memory");
}
__device__ __forceinline__ BF16 low16(unsigned int v) {
    return __ushort_as_bfloat16(static_cast<unsigned short>(v));
}
__device__ __forceinline__ BF16 high16(unsigned int v) {
    return __ushort_as_bfloat16(static_cast<unsigned short>(v >> 16));
}
__device__ __forceinline__ unsigned int pack2(BF16 a, BF16 b) {
    return static_cast<unsigned int>(__bfloat16_as_ushort(a)) |
           (static_cast<unsigned int>(__bfloat16_as_ushort(b)) << 16);
}
__device__ __forceinline__ float silu(float u) {
#if DECODE_FAST_EXP
    return u / (1.0f + __expf(-u));
#else
    return u / (1.0f + expf(-u));
#endif
}

// One thread owns a complete state row; all reads precede state overwrites.
// V1/V2 are the original scalar algorithm. V3+ load/write 8-byte groups.
// Packed loads fetch the discarded oldest value as well: logical traffic rises
// from 26 to 28 bytes/output, but fewer load/store instructions and potentially
// fewer repeated sector requests are the intended benefits, not fewer bytes.
template<bool Packed, typename Index>
__device__ __forceinline__ void decode_one(const BF16* x, BF16* state,
    const BF16* weight, BF16* y, Index i, int c) {
    const Index so = i * 4;
    const Index wo = static_cast<Index>(c) * 4;
    BF16 s0, s1, s2, s3 = x[i];
    float w0, w1, w2, w3;
    if constexpr (Packed) {
        const Words4 sv = load4(state + so);
        const Words4 wv = load4(weight + wo);
        s0 = high16(sv.lo); // old state[1]
        s1 = low16(sv.hi);  // old state[2]
        s2 = high16(sv.hi); // old state[3]
        w0 = __bfloat162float(low16(wv.lo));
        w1 = __bfloat162float(high16(wv.lo));
        w2 = __bfloat162float(low16(wv.hi));
        w3 = __bfloat162float(high16(wv.hi));
    } else {
        s0 = state[so + 1];
        s1 = state[so + 2];
        s2 = state[so + 3];
        w0 = __bfloat162float(weight[wo]);
        w1 = __bfloat162float(weight[wo + 1]);
        w2 = __bfloat162float(weight[wo + 2]);
        w3 = __bfloat162float(weight[wo + 3]);
    }
    // Same FP32 expression and fast exponential as the measured V1 (except V5).
    const float u = w0 * float(s0) + w1 * float(s1) + w2 * float(s2) + w3 * float(s3);
    const float result = silu(u);
    if constexpr (Packed) {
        store4(state + so, Words4{pack2(s0, s1), pack2(s2, s3)});
    } else {
        state[so] = s0;
        state[so + 1] = s1;
        state[so + 2] = s2;
        state[so + 3] = s3;
    }
    y[i] = __float2bfloat16_rn(result);
}

// Flat mapping: V1, V2, V3. The small-index instantiation matches V1's int math.
// The wide instantiation prevents index overflow on exceptionally large tensors.
template<bool Packed, typename Index>
__global__ void decode_flat(const BF16* x, BF16* state, const BF16* weight,
    BF16* y, int B, int C) {
    const Index i = static_cast<Index>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<Index>(B) * C) return;
    const int c = static_cast<int>(i % C);
    decode_one<Packed>(x, state, weight, y, i, c);
}

// V4: grid.x indexes channel blocks; grid.y indexes independent sequences.
// No modulo/division in the per-element channel calculation. Also avoids blocks
// crossing batch boundaries for non-multiple-of-block channel sizes.
template<bool Packed, typename Index>
__global__ void decode_grid(const BF16* __restrict__ x, BF16* __restrict__ state,
    const BF16* __restrict__ weight, BF16* __restrict__ y, int B, int C) {
    const unsigned long long cu = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cu >= static_cast<unsigned>(C)) return;
    const int c = static_cast<int>(cu);
    // A grid-stride batch loop handles B > the CUDA grid.y limit without extra launches.
    for (long long b = blockIdx.y; b < B; b += gridDim.y) {
        const Index i = static_cast<Index>(b) * C + c;
        decode_one<Packed>(x, state, weight, y, i, c);
    }
}

// Use the 2D mapping only when selected; no global mutable configuration.
template<bool Packed, typename Index>
static int dispatch(const BF16* x, BF16* state, const BF16* weight, BF16* y,
    int B, int C, int threads, cudaStream_t stream) {
#if DECODE_VERSION >= 4
    const dim3 grid(static_cast<unsigned>((static_cast<long long>(C) + threads - 1) / threads),
                    static_cast<unsigned>(B < 65535 ? B : 65535));
    decode_grid<Packed, Index><<<grid, threads, 0, stream>>>(x, state, weight, y, B, C);
#else
    const long long n = static_cast<long long>(B) * C;
    const long long blocks = (n + threads - 1) / threads;
    if (blocks > INT_MAX) return static_cast<int>(cudaErrorInvalidConfiguration);
    decode_flat<Packed, Index><<<static_cast<unsigned>(blocks), threads, 0, stream>>>(x, state, weight, y, B, C);
#endif
    return static_cast<int>(cudaGetLastError());
}

// Exactly the same argument ordering and types as the existing Python wrapper.
extern "C" int launch_conv1d_decode(const BF16* x, BF16* state,
    const BF16* weight, BF16* y, int B, int C, cudaStream_t stream) {
    if (B <= 0 || C <= 0) return static_cast<int>(cudaErrorInvalidValue);
    const long long n = static_cast<long long>(B) * C;
    if (n > LLONG_MAX / 4) return static_cast<int>(cudaErrorInvalidValue);
    int threads = DECODE_BLOCK;
#if DECODE_VERSION == 1
    threads = 128; // preserve the original V1 configuration
#elif DECODE_VERSION == 6
    // Candidate heuristic based on amount of work, NOT benchmark-input detection.
    // Treat these values as tunable hypotheses, not proven winners.
    threads = n <= DECODE_SMALL_MAX_ELEMENTS ? DECODE_SMALL_BLOCK : DECODE_LARGE_BLOCK;
#endif
    const bool packed = DECODE_VERSION >= 3 &&
        (reinterpret_cast<uintptr_t>(state) % 8 == 0) &&
        (reinterpret_cast<uintptr_t>(weight) % 8 == 0);
    // Small path: all state and weight element offsets fit in signed int.
    // The +1024 margin also protects the last rounded-up flat block's index.
    const bool narrow = n <= (INT_MAX - 1024LL) / 4;
    if (packed) {
        if (narrow) return dispatch<true, int>(x, state, weight, y, B, C, threads, stream);
        return dispatch<true, long long>(x, state, weight, y, B, C, threads, stream);
    }
    if (narrow) return dispatch<false, int>(x, state, weight, y, B, C, threads, stream);
    return dispatch<false, long long>(x, state, weight, y, B, C, threads, stream);
}

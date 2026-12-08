// GDN Kernel Challenge: Conv1D prefill, independently selectable experiments.
// Copy into my_submission/kernels/conv1d_prefill.cu.
// ABI: launch_conv1d_prefill(x, weight, y, state, B, T, C, stream).
// Select via load_cuda(..., extra_flags=["-DPREFILL_VERSION=3", "-DPREFILL_BLOCK=128", "-DPREFILL_TILE=8"]).
// V1: one thread per output, fused convolution/SiLU and final-state extraction.
// V2: channel/time-row grid, coalesced per-tap input and output accesses.
// V3: tile several time steps per thread, reuse 3 previous samples and 4 weights.
// V4: V3 + two adjacent channels/thread, packed 32-bit input/output accesses,
//     packed 64-bit weights/state. Falls back to V3 for odd C or unaligned data.
// Default V1 for incremental testing. Tune BLOCK and TILE after correctness.
// BF16 storage, FP32 arithmetic, no BF16 Tensor Core instructions required.
// Handles T=1, T<4, arbitrary tails, any positive B/T and fixed K=4.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>

#ifndef PREFILL_VERSION
#define PREFILL_VERSION 1
#endif
#ifndef PREFILL_BLOCK
#define PREFILL_BLOCK 128
#endif
#ifndef PREFILL_TILE
#define PREFILL_TILE 8
#endif
#ifndef PREFILL_FAST_EXP
#define PREFILL_FAST_EXP 1
#endif
static_assert(PREFILL_VERSION >= 1 && PREFILL_VERSION <= 4, "invalid PREFILL_VERSION");
static_assert(PREFILL_BLOCK >= 32 && PREFILL_BLOCK <= 1024 && PREFILL_BLOCK % 32 == 0, "invalid block size");
static_assert(PREFILL_TILE >= 1 && PREFILL_TILE <= 32, "invalid temporal tile size");
static_assert(PREFILL_FAST_EXP == 0 || PREFILL_FAST_EXP == 1, "invalid exponential selector");
using BF16 = __nv_bfloat16;

__device__ __forceinline__ BF16 zero_bf() { return __ushort_as_bfloat16(0); }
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
// Explicit packed accesses; alignment is checked in the host launcher.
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
__device__ __forceinline__ unsigned int load2(const BF16* p) {
    unsigned int v;
    asm("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store2(BF16* p, unsigned int v) {
    asm volatile("st.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
struct Weights { float w0, w1, w2, w3; };
__device__ __forceinline__ Weights scalar_weights(const BF16* p) {
    return {float(p[0]), float(p[1]), float(p[2]), float(p[3])};
}
__device__ __forceinline__ Weights packed_weights(const BF16* p) {
    const Words4 w = load4(p);
    return {float(low16(w.lo)), float(high16(w.lo)), float(low16(w.hi)), float(high16(w.hi))};
}
__device__ __forceinline__ BF16 convolution(Weights w, BF16 s0, BF16 s1, BF16 s2, BF16 s3) {
    const float u = w.w0 * float(s0) + w.w1 * float(s1) + w.w2 * float(s2) + w.w3 * float(s3);
#if PREFILL_FAST_EXP
    return __float2bfloat16_rn(u / (1.0f + __expf(-u)));
#else
    return __float2bfloat16_rn(u / (1.0f + expf(-u)));
#endif
}

// V1/V2: the output at t uses the 4 samples t-3,...,t, zero-padded
// at the start of EACH independent sequence. At t=T-1 these same samples
// are exactly the state required by decode; no extra gather kernel is needed.
template<typename Index>
__device__ __forceinline__ void prefill_one(const BF16* x, const BF16* weight,
    BF16* y, BF16* state, Index row, int t, int c, int T, int C) {
    const Index i = row * C + c;
    const BF16 s0 = t >= 3 ? x[i - 3 * static_cast<Index>(C)] : zero_bf();
    const BF16 s1 = t >= 2 ? x[i - 2 * static_cast<Index>(C)] : zero_bf();
    const BF16 s2 = t >= 1 ? x[i - C] : zero_bf();
    const BF16 s3 = x[i];
    const Weights w = scalar_weights(weight + static_cast<Index>(c) * 4);
    y[i] = convolution(w, s0, s1, s2, s3);
    if (t == T - 1) {
        const Index b = row / T;
        BF16* dst = state + (b * C + c) * 4;
        dst[0] = s0; dst[1] = s1; dst[2] = s2; dst[3] = s3;
    }
}

// V1: flattened (b,t,c) grid. Already parallel over all B*T*C outputs.
template<typename Index>
__global__ void prefill_flat(const BF16* x, const BF16* weight, BF16* y,
    BF16* state, int B, int T, int C, Index n) {
    // Grid-stride iteration also supports arrays larger than the grid.x limit.
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long ii = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         ii < n; ii += stride) {
        const Index i = static_cast<Index>(ii);
        const Index row = i / C;
        const int c = static_cast<int>(i % C);
        const int t = static_cast<int>(row % T);
        prefill_one(x, weight, y, state, row, t, c, T, C);
    }
}

// V2: channel blocks x independent time rows. No division/modulo by C for
// each output; a warp reads adjacent channels of each of the 4 time rows.
// grid.y is capped at 65535 and loops over further rows if necessary.
template<typename Index>
__global__ void prefill_rows(const BF16* __restrict__ x, const BF16* __restrict__ weight,
    BF16* __restrict__ y, BF16* __restrict__ state, int B, int T, int C) {
    const unsigned long long cu = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cu >= static_cast<unsigned>(C)) return;
    const int c = static_cast<int>(cu);
    const long long rows = static_cast<long long>(B) * T;
    for (long long rr = blockIdx.y; rr < rows; rr += gridDim.y) {
        const Index row = static_cast<Index>(rr);
        const int t = static_cast<int>(row % T);
        prefill_one(x, weight, y, state, row, t, c, T, C);
    }
}

// V3: each thread computes up to TILE consecutive outputs of one channel.
// At the start of a tile, load the 3-value causal halo. Then load only one
// new sample per output and shift the previous samples in registers.
// Independent tiles deliberately reload their own halos (no block dependency).
template<int TILE, typename Index>
__global__ void prefill_tiled(const BF16* __restrict__ x, const BF16* __restrict__ weight,
    BF16* __restrict__ y, BF16* __restrict__ state, int B, int T, int C, int tiles) {
    const unsigned long long cu = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (cu >= static_cast<unsigned>(C)) return;
    const int c = static_cast<int>(cu);
    const Weights w = scalar_weights(weight + static_cast<Index>(c) * 4);
    const long long total_tiles = static_cast<long long>(B) * tiles;
    for (long long ti = blockIdx.y; ti < total_tiles; ti += gridDim.y) {
        const Index b = static_cast<Index>(ti / tiles);
        const int t0 = static_cast<int>(ti % tiles) * TILE;
        const int count = T - t0 < TILE ? T - t0 : TILE;
        const Index i0 = (b * T + t0) * C + c;
        BF16 a = t0 >= 3 ? x[i0 - 3 * static_cast<Index>(C)] : zero_bf();
        BF16 d = t0 >= 2 ? x[i0 - 2 * static_cast<Index>(C)] : zero_bf();
        BF16 e = t0 >= 1 ? x[i0 - C] : zero_bf();
        // Compiler may unroll this fixed upper bound; the tail is predicated.
        #pragma unroll
        for (int j = 0; j < TILE; ++j) {
            if (j >= count) break;
            const Index i = i0 + static_cast<Index>(j) * C;
            const BF16 f = x[i];
            y[i] = convolution(w, a, d, e, f);
            if (t0 + j == T - 1) {
                BF16* dst = state + (b * C + c) * 4;
                dst[0] = a; dst[1] = d; dst[2] = e; dst[3] = f;
            }
            a = d; d = e; e = f;
        }
    }
}

// V4: each thread owns two adjacent channels, not two adjacent times.
// This preserves warp coalescing in [B,T,C] layout. BF16 pairs are loaded
// and stored as 32-bit words, but math still uses separate FP32 scalars.
// The two channels have independent weights and independent state rows.
template<int TILE, typename Index>
__global__ void prefill_paired(const BF16* __restrict__ x, const BF16* __restrict__ weight,
    BF16* __restrict__ y, BF16* __restrict__ state, int B, int T, int C, int tiles) {
    const unsigned long long cu = (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    if (cu >= static_cast<unsigned>(C)) return;
    const int c = static_cast<int>(cu); // C is even, so c+1 is valid.
    const Weights w0 = packed_weights(weight + static_cast<Index>(c) * 4);
    const Weights w1 = packed_weights(weight + (static_cast<Index>(c) + 1) * 4);
    const long long total_tiles = static_cast<long long>(B) * tiles;
    for (long long ti = blockIdx.y; ti < total_tiles; ti += gridDim.y) {
        const Index b = static_cast<Index>(ti / tiles);
        const int t0 = static_cast<int>(ti % tiles) * TILE;
        const int count = T - t0 < TILE ? T - t0 : TILE;
        const Index i0 = (b * T + t0) * C + c;
        unsigned int a = t0 >= 3 ? load2(x + i0 - 3 * static_cast<Index>(C)) : 0u;
        unsigned int d = t0 >= 2 ? load2(x + i0 - 2 * static_cast<Index>(C)) : 0u;
        unsigned int e = t0 >= 1 ? load2(x + i0 - C) : 0u;
        #pragma unroll
        for (int j = 0; j < TILE; ++j) {
            if (j >= count) break;
            const Index i = i0 + static_cast<Index>(j) * C;
            const unsigned int f = load2(x + i);
            const BF16 y0 = convolution(w0, low16(a), low16(d), low16(e), low16(f));
            const BF16 y1 = convolution(w1, high16(a), high16(d), high16(e), high16(f));
            store2(y + i, pack2(y0, y1));
            if (t0 + j == T - 1) {
                BF16* dst = state + (b * C + c) * 4;
                // Transpose the four time-wise pairs into two channel-wise rows.
                store4(dst, Words4{pack2(low16(a), low16(d)), pack2(low16(e), low16(f))});
                store4(dst + 4, Words4{pack2(high16(a), high16(d)), pack2(high16(e), high16(f))});
            }
            a = d; d = e; e = f;
        }
    }
}

// Cap grid.y to its portable CUDA limit. The kernels stride over the rest.
static unsigned grid_y(long long n) { return static_cast<unsigned>(n < 65535 ? n : 65535); }

template<typename Index>
static int dispatch(const BF16* x, const BF16* weight, BF16* y, BF16* state,
    int B, int T, int C, long long n, cudaStream_t stream) {
    constexpr int threads = PREFILL_BLOCK;
#if PREFILL_VERSION == 1
    const long long blocks = (n - 1) / threads + 1;
    prefill_flat<Index><<<static_cast<unsigned>(blocks < INT_MAX ? blocks : INT_MAX), threads, 0, stream>>>(
        x, weight, y, state, B, T, C, static_cast<Index>(n));
#elif PREFILL_VERSION == 2
    const dim3 grid(static_cast<unsigned>((static_cast<long long>(C) + threads - 1) / threads),
                    grid_y(static_cast<long long>(B) * T));
    prefill_rows<Index><<<grid, threads, 0, stream>>>(x, weight, y, state, B, T, C);
#else
    constexpr int tile = PREFILL_TILE;
    const int tiles = (T - 1) / tile + 1;
    const unsigned gy = grid_y(static_cast<long long>(B) * tiles);
#if PREFILL_VERSION == 4
    // The tensor contract is contiguous but doesn't promise an aligned storage
    // offset, so explicitly check all packed pointers and even row stride.
    const bool aligned = C % 2 == 0 &&
        reinterpret_cast<uintptr_t>(x) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(y) % 4 == 0 &&
        reinterpret_cast<uintptr_t>(weight) % 8 == 0 &&
        reinterpret_cast<uintptr_t>(state) % 8 == 0;
    if (aligned) {
        const dim3 grid(static_cast<unsigned>((static_cast<long long>(C) / 2 + threads - 1) / threads), gy);
        prefill_paired<tile, Index><<<grid, threads, 0, stream>>>(x, weight, y, state, B, T, C, tiles);
    } else
#endif
    {
        const dim3 grid(static_cast<unsigned>((static_cast<long long>(C) + threads - 1) / threads), gy);
        prefill_tiled<tile, Index><<<grid, threads, 0, stream>>>(x, weight, y, state, B, T, C, tiles);
    }
#endif
    return static_cast<int>(cudaGetLastError());
}

// Allocate y [B,T,C] and state [B,C,4] in Python, then pass their pointers.
// Only these two outputs are written; x and weight are never modified.
extern "C" int launch_conv1d_prefill(const BF16* x, const BF16* weight,
    BF16* y, BF16* state, int B, int T, int C, cudaStream_t stream) {
    if (B <= 0 || T <= 0 || C <= 0) return static_cast<int>(cudaErrorInvalidValue);
    const long long rows = static_cast<long long>(B) * T;
    if (rows > LLONG_MAX / C || static_cast<long long>(B) * C > LLONG_MAX / 4)
        return static_cast<int>(cudaErrorInvalidValue);
    const long long n = rows * C;
    if (n <= INT_MAX && static_cast<long long>(B) * C <= INT_MAX / 4)
        return dispatch<int>(x, weight, y, state, B, T, C, n, stream);
    return dispatch<long long>(x, weight, y, state, B, T, C, n, stream);
}

// Control R1: organisers' examples/cuda_rmsnorm/gated_rmsnorm.cu.
// Original kernel unchanged; safety dispatch added for unaligned contiguous views.
// Example CUDA submission for the gated_rmsnorm slot (D = 128): one warp per row, 4 elements per lane.
// y = weight * x / sqrt(mean(x^2) + eps) * silu(z), fp32 math, bf16 in/out.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

__global__ void gated_rmsnorm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ z,
                                     const float* __restrict__ w, __nv_bfloat16* __restrict__ y, int n_rows, float eps) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= n_rows) return;
    const size_t base = (size_t)row * 128 + lane * 4;
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x + base);
    const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(z + base);
    float xv[4], zv[4];
    for (int i = 0; i < 2; ++i) {
        float2 a = __bfloat1622float2(x2[i]), b = __bfloat1622float2(z2[i]);
        xv[2 * i] = a.x; xv[2 * i + 1] = a.y; zv[2 * i] = b.x; zv[2 * i + 1] = b.y;
    }
    float ss = xv[0] * xv[0] + xv[1] * xv[1] + xv[2] * xv[2] + xv[3] * xv[3];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float r = rsqrtf(ss / 128.f + eps);
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(y + base);
    for (int i = 0; i < 2; ++i) {
        float o[2];
        for (int j = 0; j < 2; ++j) {
            const int k = 2 * i + j;
            const float s = zv[k] / (1.f + __expf(-zv[k]));
            o[j] = w[lane * 4 + k] * xv[k] * r * s;
        }
        y2[i] = __floats2bfloat162_rn(o[0], o[1]);
    }
}

extern "C" int gated_rmsnorm_aligned_launch(const void* x, const void* z, const void* w, void* y, int n_rows, float eps, void* stream) {
    const int rows_per_block = 8;
    dim3 block(32 * rows_per_block), grid((n_rows + rows_per_block - 1) / rows_per_block);
    gated_rmsnorm_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const float*)w, (__nv_bfloat16*)y, n_rows, eps);
    return (int)cudaGetLastError();
}

__global__ void scalar_control(const __nv_bfloat16* x, const __nv_bfloat16* z,
                               const float* w, __nv_bfloat16* y, int n, float eps) {
    const int row = blockIdx.x * (blockDim.x/32) + threadIdx.x/32;
    const int lane = threadIdx.x%32;
    if(row>=n) return;
    const size_t base = (size_t)row*128;
    float a[4], ss=0.f;
    #pragma unroll
    for(int j=0;j<4;++j){ a[j]=__bfloat162float(x[base+lane+32*j]); ss=fmaf(a[j],a[j],ss); }
    for(int off=16;off;off>>=1) ss+=__shfl_xor_sync(0xffffffffu,ss,off);
    const float r=rsqrtf(ss*(1.f/128.f)+eps);
    #pragma unroll
    for(int j=0;j<4;++j){const int i=lane+32*j; float b=__bfloat162float(z[base+i]);
        y[base+i]=__float2bfloat16_rn(((a[j]*r)*w[i])*(b/(1.f+__expf(-b))));}
}
extern "C" int gated_rmsnorm_launch(const void* x,const void* z,const void* w,void* y,int n,float eps,void* stream){
    if(n==0) return 0;
    if(((reinterpret_cast<size_t>(x)|reinterpret_cast<size_t>(z)|reinterpret_cast<size_t>(y))&3u)==0)
        return gated_rmsnorm_aligned_launch(x,z,w,y,n,eps,stream);
    scalar_control<<<(n+7LL)/8,256,0,(cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x,(const __nv_bfloat16*)z,(const float*)w,(__nv_bfloat16*)y,n,eps);
    return (int)cudaGetLastError();
}

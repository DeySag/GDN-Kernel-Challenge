// R4: one CTA per row; distribute 128 elements across 2 or 4 warps.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#ifndef RMS_THREADS
#define RMS_THREADS 64
#endif
static_assert(RMS_THREADS==32 || RMS_THREADS==64 || RMS_THREADS==128,"row CTA");
namespace {
__global__ void cta_row(const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ z,
 const float* __restrict__ w,__nv_bfloat16* __restrict__ y,int n,float eps){
    const int t=threadIdx.x, lane=t%32, warp=t/32;
    const size_t base=(size_t)blockIdx.x*128;
    constexpr int K=128/RMS_THREADS;
    __shared__ float sums[RMS_THREADS/32];
    __shared__ float inv;
    float a[K],ss=0.f;
    #pragma unroll
    for(int j=0;j<K;++j){ a[j]=__bfloat162float(x[base+t+j*RMS_THREADS]);ss=fmaf(a[j],a[j],ss); }
    #pragma unroll
    for(int off=16;off;off>>=1) ss+=__shfl_down_sync(0xffffffffu,ss,off);
    if(lane==0) sums[warp]=ss;
    __syncthreads();
    if(t==0){float s=0.f;
        #pragma unroll
        for(int i=0;i<RMS_THREADS/32;++i) s+=sums[i];
        inv=rsqrtf(s*(1.f/128.f)+eps);
    }
    __syncthreads();
    const float r=inv;
    #pragma unroll
    for(int j=0;j<K;++j){int i=t+j*RMS_THREADS;float g=__bfloat162float(z[base+i]);
        y[base+i]=__float2bfloat16_rn(((a[j]*r)*w[i])*(g/(1.f+__expf(-g))));}
}
}
extern "C" int gated_rmsnorm_launch(const void* x,const void* z,const void* w,void* y,int n,float eps,void* stream){
    if(n==0) return 0;
    cta_row<<<n,RMS_THREADS,0,(cudaStream_t)stream>>>((const __nv_bfloat16*)x,(const __nv_bfloat16*)z,(const float*)w,(__nv_bfloat16*)y,n,eps);
    return (int)cudaGetLastError();
}

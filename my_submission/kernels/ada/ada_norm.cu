// Keep the BF16-rounded residual in registers across RMS reduction.
// Same zero-centred scale and FP32 accumulation boundaries as V7 v65_norm.cu.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
namespace {
using bf16=__nv_bfloat16;
__device__ __forceinline__ float cv(bf16 v){return __bfloat162float(v);}
__device__ __forceinline__ float cv(float v){return v;}
template<int D, typename W, bool ADD>
__global__ __launch_bounds__(256) void norm(const bf16* x,const W* w,
    const bf16* r,bf16* h,bf16* y,float eps) {
    constexpr int NT=256,K=D/NT;
    const int t=threadIdx.x;
    const int64_t row=int64_t(blockIdx.x)*D;
    float vals[K],sum=0.f;
    #pragma unroll
    for(int j=0;j<K;++j) {
        int c=t+j*NT;
        float a=cv(x[row+c]);
        if constexpr(ADD) {
            bf16 b=__float2bfloat16_rn(cv(r[row+c])+a);
            h[row+c]=b;
            a=cv(b);
        }
        vals[j]=a;
        sum+=a*a;
    }
    #pragma unroll
    for(int off=16;off;off>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,off);
    __shared__ float partial[8];
    if((t&31)==0) partial[t>>5]=sum;
    __syncthreads();
    if(t<32) {
        sum=t<8?partial[t]:0.f;
        #pragma unroll
        for(int off=16;off;off>>=1) sum+=__shfl_down_sync(0xffffffffu,sum,off);
        if(t==0) partial[0]=rsqrtf(sum/float(D)+eps);
    }
    __syncthreads();
    float inv=partial[0];
    #pragma unroll
    for(int j=0;j<K;++j) {
        int c=t+j*NT;
        y[row+c]=__float2bfloat16_rn((vals[j]*inv)*(1.f+cv(w[c])));
    }
}
template<int D,typename W>
void launch(const bf16* x,const W* w,const bf16* r,bf16* h,bf16* y,
            int rows,float eps,cudaStream_t s) {
    if(r) norm<D,W,true><<<rows,256,0,s>>>(x,w,r,h,y,eps);
    else norm<D,W,false><<<rows,256,0,s>>>(x,w,r,h,y,eps);
}
template<int D>
void typed(const void* x,const void* w,const void* r,void* h,void* y,
           int rows,int wf32,float eps,cudaStream_t s) {
    if(wf32) launch<D>(static_cast<const bf16*>(x),static_cast<const float*>(w),
        static_cast<const bf16*>(r),static_cast<bf16*>(h),static_cast<bf16*>(y),rows,eps,s);
    else launch<D>(static_cast<const bf16*>(x),static_cast<const bf16*>(w),
        static_cast<const bf16*>(r),static_cast<bf16*>(h),static_cast<bf16*>(y),rows,eps,s);
}
}
extern "C" int v8_ada_norm(const void* x,const void* w,const void* r,void* h,void* y,
                            int rows,int width,int wf32,float eps,cudaStream_t s) {
    if(rows<0) return int(cudaErrorInvalidValue);
    if(!rows) return 0;
    switch(width) {
      case 512: typed<512>(x,w,r,h,y,rows,wf32,eps,s);break;
      case 768: typed<768>(x,w,r,h,y,rows,wf32,eps,s);break;
      case 1024: typed<1024>(x,w,r,h,y,rows,wf32,eps,s);break;
      case 1536: typed<1536>(x,w,r,h,y,rows,wf32,eps,s);break;
      case 2048: typed<2048>(x,w,r,h,y,rows,wf32,eps,s);break;
      default:return int(cudaErrorInvalidValue);
    }
    return int(cudaGetLastError());
}

// R5: grid-stride groups; bounded grid only as a scheduling experiment.
#define RMS_STRIDE 1

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#ifndef RMS_THREADS
#define RMS_THREADS 128
#endif
#ifndef RMS_WIDTH
#define RMS_WIDTH 32
#endif
#ifndef RMS_VEC
#define RMS_VEC 4
#endif
#ifndef RMS_CAP
#define RMS_CAP 0
#endif
#ifndef RMS_MATH
#define RMS_MATH 0
#endif
#ifndef RMS_STRIDE
#define RMS_STRIDE 0
#endif
static_assert(RMS_THREADS%32==0 && RMS_THREADS<=1024 && RMS_THREADS>=32,"whole warps");
static_assert(RMS_WIDTH==4 || RMS_WIDTH==8 || RMS_WIDTH==16 || RMS_WIDTH==32,"subgroup width");
static_assert(RMS_VEC==1 || RMS_VEC==2 || RMS_VEC==4 || RMS_VEC==8,"vector width");
static_assert(128%(RMS_WIDTH*RMS_VEC)==0,"complete row coverage");
namespace {
// BF16 has the same exponent and high mantissa bits as IEEE FP32.
// Convert packed BF16 input bits to FP32 without low precision arithmetic.
__device__ __forceinline__ float lo(unsigned u){return __uint_as_float(u<<16);}
__device__ __forceinline__ float hi(unsigned u){return __uint_as_float(u&0xffff0000u);}
__device__ __forceinline__ unsigned pair_bits(float a,float b){
    return (unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(a)) |
          ((unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(b))<<16);
}
template<int V> __device__ __forceinline__ void load_pack(const __nv_bfloat16* p,float (&a)[V]){
    if constexpr(V==1) a[0]=__bfloat162float(*p);
    else if constexpr(V==2){unsigned u=*reinterpret_cast<const unsigned*>(p); a[0]=lo(u);a[1]=hi(u);}
    else if constexpr(V==4){uint2 u=*reinterpret_cast<const uint2*>(p);a[0]=lo(u.x);a[1]=hi(u.x);a[2]=lo(u.y);a[3]=hi(u.y);}
    else {uint4 u=*reinterpret_cast<const uint4*>(p);a[0]=lo(u.x);a[1]=hi(u.x);a[2]=lo(u.y);a[3]=hi(u.y);a[4]=lo(u.z);a[5]=hi(u.z);a[6]=lo(u.w);a[7]=hi(u.w);}
}
template<int V> __device__ __forceinline__ void store_pack(__nv_bfloat16* p,const float (&a)[V]){
    if constexpr(V==1) *p=__float2bfloat16_rn(a[0]);
    else if constexpr(V==2) *reinterpret_cast<unsigned*>(p)=pair_bits(a[0],a[1]);
    else if constexpr(V==4) *reinterpret_cast<uint2*>(p)=make_uint2(pair_bits(a[0],a[1]),pair_bits(a[2],a[3]));
    else *reinterpret_cast<uint4*>(p)=make_uint4(pair_bits(a[0],a[1]),pair_bits(a[2],a[3]),pair_bits(a[4],a[5]),pair_bits(a[6],a[7]));
}
__device__ __forceinline__ float gate(float z){
    if constexpr(RMS_MATH==1) return __fdividef(z,1.f+__expf(-z));
    else if constexpr(RMS_MATH==2) return z/(1.f+expf(-z));
    else return z/(1.f+__expf(-z));
}
template<int W,int V> __device__ __forceinline__ void process_row(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w,__nv_bfloat16* __restrict__ y,size_t row,float eps){
    constexpr int K=128/(W*V);
    const int lane=threadIdx.x%W;
    unsigned mask;
    if constexpr(W==32) mask=0xffffffffu;
    else mask=((1u<<W)-1u)<<((threadIdx.x%32)/W*W);
    const size_t base=row*128;
    float xv[K][V];
    float ss=0.f;
    #pragma unroll
    for(int j=0;j<K;++j){
        int col=(j*W+lane)*V;
        load_pack<V>(x+base+col,xv[j]);
        #pragma unroll
        for(int k=0;k<V;++k) ss=fmaf(xv[j][k],xv[j][k],ss);
    }
    #pragma unroll
    for(int off=W/2;off>0;off>>=1) ss+=__shfl_xor_sync(mask,ss,off,W);
    float r=rsqrtf(ss*(1.f/128.f)+eps);
    // Load z after reduction to reduce simultaneous live values.
    #pragma unroll
    for(int j=0;j<K;++j){
        int col=(j*W+lane)*V;
        float zv[V],o[V]; load_pack<V>(z+base+col,zv);
        #pragma unroll
        for(int k=0;k<V;++k) o[k]=((xv[j][k]*r)*w[col+k])*gate(zv[k]);
        store_pack<V>(y+base+col,o);
    }
}
template<int W,int V> __global__ void rms_kernel(
    const __nv_bfloat16* __restrict__ x,const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w,__nv_bfloat16* __restrict__ y,int n,float eps){
    constexpr int rows=RMS_THREADS/W;
    size_t row=(size_t)blockIdx.x*rows+threadIdx.x/W;
    if constexpr(RMS_STRIDE){
        for(;row<(size_t)n;row+=(size_t)gridDim.x*rows) process_row<W,V>(x,z,w,y,row,eps);
    }else if(row<(size_t)n) process_row<W,V>(x,z,w,y,row,eps);
}
}
extern "C" int gated_rmsnorm_launch(const void* x,const void* z,const void* w,void* y,int n,float eps,void* stream){
    if(n==0) return 0;
    constexpr int rows=RMS_THREADS/RMS_WIDTH;
    int blocks=(int)(((int64_t)n+rows-1)/rows);
    if constexpr(RMS_STRIDE && RMS_CAP>0) if(blocks>RMS_CAP) blocks=RMS_CAP;
    auto xx=(const __nv_bfloat16*)x; auto zz=(const __nv_bfloat16*)z;
    auto ww=(const float*)w; auto yy=(__nv_bfloat16*)y; auto st=(cudaStream_t)stream;
    // Contiguity alone does not guarantee alignment: handle non-zero storage offsets.
    if(((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(z)|reinterpret_cast<uintptr_t>(y))&((2*RMS_VEC)-1))==0)
        rms_kernel<RMS_WIDTH,RMS_VEC><<<blocks,RMS_THREADS,0,st>>>(xx,zz,ww,yy,n,eps);
    else rms_kernel<RMS_WIDTH,1><<<blocks,RMS_THREADS,0,st>>>(xx,zz,ww,yy,n,eps);
    return (int)cudaGetLastError();
}

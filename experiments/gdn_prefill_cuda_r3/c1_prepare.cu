// Fused split, normalization, gates and padded head-major layout.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
namespace {
constexpr int D=128;
template<typename T> __device__ T cast(float x);
template<> __device__ float cast<float>(float x){return x;}
template<> __device__ half cast<half>(float x){return __float2half_rn(x);}
__device__ float sum_warp(float x){for(int i=16;i;i>>=1)x+=__shfl_xor_sync(0xffffffff,x,i);return x;}
template<typename T,int ROWS> __global__ void prep(const __nv_bfloat16* x,const __nv_bfloat16* a,const __nv_bfloat16* b,const float* al,const float* dt,T* q,T* k,T* v,float* g,float* beta,int B,int Tn,int H,int P){
 int lane=threadIdx.x&31, warp=threadIdx.x>>5;
 int64_t row=(int64_t)blockIdx.x*ROWS+warp; int bh=row/P,t=row%P;
 if(bh>=B*H)return; int batch=bh/H,h=bh%H;
 int64_t off=((int64_t)batch*Tn+t)*3*H*D+h*D;
 float qv[4],kv[4],vv[4],sq=0,sk=0;
 #pragma unroll
 for(int i=0;i<4;i++){int d=lane+32*i; float qi=0,ki=0,vi=0;if(t<Tn){qi=__bfloat162float(x[off+d]);ki=__bfloat162float(x[off+H*D+d]);vi=__bfloat162float(x[off+2*H*D+d]);}qv[i]=qi;kv[i]=ki;vv[i]=vi;sq=fmaf(qi,qi,sq);sk=fmaf(ki,ki,sk);}
 float iq=rsqrtf(sum_warp(sq)+1e-6f)*0.08838834764831845f,ik=rsqrtf(sum_warp(sk)+1e-6f);
 #pragma unroll
 for(int i=0;i<4;i++){int64_t j=row*D+lane+32*i;q[j]=cast<T>(qv[i]*iq);k[j]=cast<T>(kv[i]*ik);v[j]=cast<T>(vv[i]);}
 if(lane==0){float gg=0,bb=0;if(t<Tn){int64_t j=((int64_t)batch*Tn+t)*H+h;float av=__bfloat162float(a[j])+dt[h],bv=__bfloat162float(b[j]);gg=-expf(al[h])*(fmaxf(av,0.f)+log1pf(expf(-fabsf(av))));bb=1.f/(1.f+expf(-bv));}g[row]=gg;beta[row]=bb;}
}
}
extern "C" int v5_prepare(const void* x,const void* a,const void* b,const float* al,const float* dt,void* q,void* k,void* v,float* g,float* beta,int B,int T,int H,int P,int fp16,int rows,cudaStream_t s){
 if(!B||!P)return 0;
 #define LAUNCH(ty,r) prep<ty,r><<<((int64_t)B*H*P+r-1)/r,r*32,0,s>>>((const __nv_bfloat16*)x,(const __nv_bfloat16*)a,(const __nv_bfloat16*)b,al,dt,(ty*)q,(ty*)k,(ty*)v,g,beta,B,T,H,P)
 if(fp16){if(rows==4){LAUNCH(half,4);}else{LAUNCH(half,8);}}else{if(rows==4){LAUNCH(float,4);}else{LAUNCH(float,8);}}
 #undef LAUNCH
 return (int)cudaGetLastError();
}

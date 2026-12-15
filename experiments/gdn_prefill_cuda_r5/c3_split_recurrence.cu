// Native CUDA WMMA recurrence, with independent output reconstruction.
// State is FP32 in thread-local accumulators; WMMA matrix operands are FP16.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>
namespace {
namespace wmma=nvcuda::wmma;
constexpr int D=128,V=16;
template<int C,int WARPS> __global__ void propagate(const float* U,const half* W,const half* K,const float* CD,half* Snap,half* VN,float* SOUT,int N){
 int bh=blockIdx.x/8,col=(blockIdx.x%8)*V,tid=threadIdx.x,warp=tid/32;
 constexpr int NT=WARPS*32,E=D*V/NT;
 __shared__ __align__(32) half sh[D*V],vn[C*V];
 __shared__ __align__(32) float scratch[D*V];
 float state[E];
 #pragma unroll
 for(int i=0;i<E;i++)state[i]=0.f;
 for(int n=0;n<N;n++){
   int64_t m=(int64_t)bh*N+n,off=m*C*D;
   #pragma unroll
   for(int i=0;i<E;i++){int j=tid+i*NT;half x=__float2half_rn(state[i]);sh[j]=x;Snap[m*D*D+(j/V)*D+col+j%V]=x;}
   __syncthreads();
   for(int r0=warp*16;r0<C;r0+=WARPS*16){
     wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
     wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
     wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
     #pragma unroll
     for(int d=0;d<D;d+=16){wmma::load_matrix_sync(a,W+off+r0*D+d,D);wmma::load_matrix_sync(b,sh+d*V,V);wmma::mma_sync(acc,a,b,acc);}
     wmma::store_matrix_sync(scratch+r0*V,acc,V,wmma::mem_row_major);
   }
   __syncthreads();
   for(int j=tid;j<C*V;j+=NT){int64_t pos=off+(j/V)*D+col+j%V;half x=__float2half_rn(U[pos]-scratch[j]);vn[j]=x;VN[pos]=x;}
   __syncthreads();
   for(int d0=warp*16;d0<D;d0+=WARPS*16){
     wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::col_major> a;
     wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
     wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
     #pragma unroll
     for(int r=0;r<C;r+=16){wmma::load_matrix_sync(a,K+off+r*D+d0,D);wmma::load_matrix_sync(b,vn+r*V,V);wmma::mma_sync(acc,a,b,acc);}
     wmma::store_matrix_sync(scratch+d0*V,acc,V,wmma::mem_row_major);
   }
   __syncthreads();float decay=CD[m];
   #pragma unroll
   for(int i=0;i<E;i++){int j=tid+i*NT;state[i]=fmaf(decay,state[i],scratch[j]);}
   // Before scratch can be overwritten, the next iteration's first barrier
   // ensures all threads have consumed the previous update.
 }
 #pragma unroll
 for(int i=0;i<E;i++){int j=tid+i*NT;SOUT[(int64_t)bh*D*D+(j/V)*D+col+j%V]=state[i];}
}
template<int C,int WARPS> __global__ void reconstruct(const half* Q,const half* P,const half* Snap,const half* VN,__nv_bfloat16* O,int N,int T,int H){
 int m=blockIdx.x/8,col=(blockIdx.x%8)*V,warp=threadIdx.x/32,lane=threadIdx.x%32;
 int bh=m/N,n=m%N,batch=bh/H,h=bh%H;
 int64_t off=(int64_t)m*C*D;
 __shared__ __align__(32) float scratch[WARPS][256];
 for(int r0=warp*16;r0<C;r0+=WARPS*16){
   wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
   wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
   wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
   #pragma unroll
   for(int d=0;d<D;d+=16){wmma::load_matrix_sync(a,Q+off+r0*D+d,D);wmma::load_matrix_sync(b,Snap+(int64_t)m*D*D+d*D+col,D);wmma::mma_sync(acc,a,b,acc);}
   #pragma unroll
   for(int r=0;r<C;r+=16){wmma::load_matrix_sync(a,P+(int64_t)m*C*C+r0*C+r,C);wmma::load_matrix_sync(b,VN+off+r*D+col,D);wmma::mma_sync(acc,a,b,acc);}
   wmma::store_matrix_sync(scratch[warp],acc,16,wmma::mem_row_major);__syncwarp();
   for(int j=lane;j<256;j+=32){int t=n*C+r0+j/16;if(t<T)O[(((int64_t)batch*T+t)*H+h)*D+col+j%16]=__float2bfloat16_rn(scratch[warp][j]);}__syncwarp();
 }
}
}
extern "C" int v5_propagate(const float* u,const half* w,const half* k,const float* cd,half* snap,half* vn,float* sout,int BH,int N,int C,int warps,cudaStream_t s){
 #define LAUNCH(c,wps) propagate<c,wps><<<BH*8,wps*32,0,s>>>(u,w,k,cd,snap,vn,sout,N)
 #define CASE(c) if(warps==2){LAUNCH(c,2);}else if(warps==4){LAUNCH(c,4);}else if(warps==8){LAUNCH(c,8);}else{return (int)cudaErrorInvalidValue;}
 if(C==16){CASE(16)}else if(C==32){CASE(32)}else if(C==64){CASE(64)}else{return (int)cudaErrorInvalidValue;}
 #undef CASE
 #undef LAUNCH
 return (int)cudaGetLastError();
}
extern "C" int v5_reconstruct(const half* q,const half* p,const half* snap,const half* vn,void* o,int BH,int N,int T,int H,int C,cudaStream_t s){
 #define GO(c,wps) reconstruct<c,wps><<<BH*N*8,wps*32,0,s>>>(q,p,snap,vn,(__nv_bfloat16*)o,N,T,H)
 if(C==16){GO(16,1);}else if(C==32){GO(32,2);}else if(C==64){GO(64,4);}else{return (int)cudaErrorInvalidValue;}
 #undef GO
 return (int)cudaGetLastError();
}

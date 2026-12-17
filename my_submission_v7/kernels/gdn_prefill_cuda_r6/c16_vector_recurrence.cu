// C16: vectorised state transport; based on C11/C12: reuse incoming state fragments for W and Q or schedule projections concurrently.
// State is FP32 in thread-local accumulators; WMMA matrix operands are FP16.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <stdint.h>
namespace {
namespace wmma=nvcuda::wmma;
constexpr int D=128,V=16;
template<int C,int WARPS,int MODE> __global__ void fused_vec(const float* U,const half* W,const half* K,const float* CD,const half* Q,const half* P,__nv_bfloat16* O,float* SOUT,int N,int T,int H){
 int bh=blockIdx.x/8,col=(blockIdx.x%8)*V,tid=threadIdx.x,warp=tid/32,lane=tid%32;
 int batch=bh/H,h=bh%H;
 constexpr int NT=WARPS*32,E=D*V/NT;
 __shared__ __align__(32) half sh[D*V],vn[C*V];
 __shared__ __align__(32) float scratch[D*V];
 __shared__ __align__(32) float qs[C*V];
 float2 state[E/2];
 #pragma unroll
 for(int i=0;i<E/2;i++)state[i]=make_float2(0.f,0.f);
 for(int n=0;n<N;n++){
   int64_t m=(int64_t)bh*N+n,off=m*C*D;
   #pragma unroll
   for(int i=0;i<E/2;i++){int j=tid+i*NT;reinterpret_cast<half2*>(sh)[j]=__floats2half2_rn(state[i].x,state[i].y);}
   __syncthreads();
   // MODE 0: paired products reuse each loaded state fragment.
   // MODE 1: independent warp groups compute W*S and Q*S concurrently.
   if(MODE==0){
     for(int r0=warp*16;r0<C;r0+=WARPS*16){
       wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
       wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
       wmma::fragment<wmma::accumulator,16,16,16,float> wa,qa;
       wmma::fill_fragment(wa,0.f);wmma::fill_fragment(qa,0.f);
       #pragma unroll
       for(int d=0;d<D;d+=16){
         wmma::load_matrix_sync(b,sh+d*V,V);
         wmma::load_matrix_sync(a,W+off+r0*D+d,D);wmma::mma_sync(wa,a,b,wa);
         wmma::load_matrix_sync(a,Q+off+r0*D+d,D);wmma::mma_sync(qa,a,b,qa);
       }
       wmma::store_matrix_sync(scratch+r0*V,wa,V,wmma::mem_row_major);
       wmma::store_matrix_sync(qs+r0*V,qa,V,wmma::mem_row_major);
     }
   }else{
     constexpr int GROUP=WARPS/2;
     bool isq=warp>=GROUP;
     const half* mat=isq?Q:W;
     float* dst=isq?qs:scratch;
     for(int r0=(warp%GROUP)*16;r0<C;r0+=GROUP*16){
       wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
       wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
       wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
       #pragma unroll
       for(int d=0;d<D;d+=16){wmma::load_matrix_sync(a,mat+off+r0*D+d,D);wmma::load_matrix_sync(b,sh+d*V,V);wmma::mma_sync(acc,a,b,acc);}
       wmma::store_matrix_sync(dst+r0*V,acc,V,wmma::mem_row_major);
     }
   }
   __syncthreads();
   for(int j=2*tid;j<C*V;j+=2*NT){int64_t pos=off+(j/V)*D+col+j%V;float2 a=*reinterpret_cast<const float2*>(U+pos);float2 b=*reinterpret_cast<const float2*>(scratch+j);*reinterpret_cast<half2*>(vn+j)=__floats2half2_rn(a.x-b.x,a.y-b.y);}
   __syncthreads();
   // Reconstruct from the on-chip incoming state and VN; scratch rows are warp-owned.
   for(int r0=warp*16;r0<C;r0+=WARPS*16){
     wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
     wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> b;
     wmma::fragment<wmma::accumulator,16,16,16,float> acc;
     wmma::load_matrix_sync(acc,qs+r0*V,V,wmma::mem_row_major);
     #pragma unroll
     for(int r=0;r<C;r+=16){wmma::load_matrix_sync(a,P+m*C*C+r0*C+r,C);wmma::load_matrix_sync(b,vn+r*V,V);wmma::mma_sync(acc,a,b,acc);}
     wmma::store_matrix_sync(scratch+r0*V,acc,V,wmma::mem_row_major);__syncwarp();
     for(int j=lane;j<256;j+=32){int t=n*C+r0+j/16;if(t<T)O[(((int64_t)batch*T+t)*H+h)*D+col+j%16]=__float2bfloat16_rn(scratch[r0*V+j]);}
     __syncwarp();
   }
   __syncthreads(); // all output scratch reads complete before state update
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
   for(int i=0;i<E/2;i++){int j=tid+i*NT;float2 x=reinterpret_cast<const float2*>(scratch)[j];state[i]=make_float2(fmaf(decay,state[i].x,x.x),fmaf(decay,state[i].y,x.y));}
   // Before scratch can be overwritten, the next iteration's first barrier
   // ensures all threads have consumed the previous update.
 }
 #pragma unroll
 for(int i=0;i<E/2;i++){int j=2*(tid+i*NT);*reinterpret_cast<float2*>(SOUT+(int64_t)bh*D*D+(j/V)*D+col+j%V)=state[i];}
}
 }
extern "C" int v5_vec_recurrence(const float* u,const half* w,const half* k,const float* cd,const half* q,const half* p,void* o,float* sout,int BH,int N,int T,int H,int C,int warps,int mode,cudaStream_t s){
 #define GO(c,wps) if(mode==0){fused_vec<c,wps,0><<<BH*8,wps*32,0,s>>>(u,w,k,cd,q,p,(__nv_bfloat16*)o,sout,N,T,H);}else if(mode==1){fused_vec<c,wps,1><<<BH*8,wps*32,0,s>>>(u,w,k,cd,q,p,(__nv_bfloat16*)o,sout,N,T,H);}else{return (int)cudaErrorInvalidValue;}
 #define CASE(c) if(warps==2){GO(c,2);}else if(warps==4){GO(c,4);}else if(warps==8){GO(c,8);}else{return (int)cudaErrorInvalidValue;}
 if(C==16){CASE(16)}else if(C==32){CASE(32)}else if(C==64){CASE(64)}else{return (int)cudaErrorInvalidValue;}
 #undef CASE
 #undef GO
 return (int)cudaGetLastError();
}

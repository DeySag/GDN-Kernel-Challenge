// Construct decay-weighted Gram matrices and solve operands using FP16 WMMA / FP32 accumulation.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
namespace {
namespace wmma=nvcuda::wmma;
constexpr int D=128;
template<int C,int WARPS> __global__ void factors(const half* q,const half* k,const half* v,const float* g,const float* beta,float* L,float* rhs,half* qd,half* kd,half* P,float* cd){
 int m=blockIdx.x, tid=threadIdx.x, warp=tid/32,lane=tid%32;
 int64_t f=(int64_t)m*C*D,mat=(int64_t)m*C*C;
 __shared__ float G[C];
 __shared__ __align__(32) float scratch[WARPS][256];
 if(tid==0){float sum=0;for(int r=0;r<C;r++){sum+=g[(int64_t)m*C+r];G[r]=sum;}cd[m]=expf(sum);}
 __syncthreads();
 for(int j=tid;j<C*D;j+=WARPS*32){int r=j/D,d=j%D;float dec=expf(G[r]), be=beta[(int64_t)m*C+r];float kv=__half2float(k[f+j]);qd[f+j]=__float2half_rn(__half2float(q[f+j])*dec);kd[f+j]=__float2half_rn(kv*expf(G[C-1]-G[r]));rhs[(int64_t)m*C*2*D+r*2*D+d]=__half2float(v[f+j])*be;rhs[(int64_t)m*C*2*D+r*2*D+D+d]=kv*be*dec;}
 // Distinct warp-owned tiles; no inter-warp dependence.
 for(int tile=warp;tile<(C/16)*(C/16);tile+=WARPS){int r0=(tile/(C/16))*16,c0=(tile%(C/16))*16;
 if(r0<c0){for(int j=lane;j<256;j+=32){int r=r0+j/16,c=c0+j%16;L[mat+r*C+c]=0;P[mat+r*C+c]=__float2half_rn(0);}continue;}
 wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> aa;
 wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bb;
 wmma::fragment<wmma::accumulator,16,16,16,float> kk,qk;
 wmma::fill_fragment(kk,0.f);wmma::fill_fragment(qk,0.f);
 #pragma unroll
 for(int d=0;d<D;d+=16){wmma::load_matrix_sync(bb,k+f+c0*D+d,D);wmma::load_matrix_sync(aa,k+f+r0*D+d,D);wmma::mma_sync(kk,aa,bb,kk);wmma::load_matrix_sync(aa,q+f+r0*D+d,D);wmma::mma_sync(qk,aa,bb,qk);}
 wmma::store_matrix_sync(scratch[warp],kk,16,wmma::mem_row_major);__syncwarp();
 for(int j=lane;j<256;j+=32){int r=r0+j/16,c=c0+j%16;L[mat+r*C+c]=r>c?scratch[warp][j]*expf(G[r]-G[c])*beta[(int64_t)m*C+r]:0.f;}
 __syncwarp();wmma::store_matrix_sync(scratch[warp],qk,16,wmma::mem_row_major);__syncwarp();
 for(int j=lane;j<256;j+=32){int r=r0+j/16,c=c0+j%16;P[mat+r*C+c]=__float2half_rn(r>=c?scratch[warp][j]*expf(G[r]-G[c]):0.f);}
 __syncwarp();
 }
}
}
extern "C" int v5_factors(const half* q,const half* k,const half* v,const float* g,const float* beta,float* L,float* rhs,half* qd,half* kd,half* P,float* cd,int M,int C,cudaStream_t s){
 if(!M)return 0;
 #define GO(c) factors<c,4><<<M,128,0,s>>>(q,k,v,g,beta,L,rhs,qd,kd,P,cd)
 if(C==16){GO(16);}else if(C==32){GO(32);}else if(C==64){GO(64);}else{return (int)cudaErrorInvalidValue;}
 #undef GO
 return (int)cudaGetLastError();
}

// C15: controlled coefficient loading or shared-memory substitution; original C13 untouched.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
namespace {
namespace wmma=nvcuda::wmma;
constexpr int D=128;
template<int C,int WARPS,int MODE> __global__ void factors_lowreg(const half* q,const half* k,const half* v,const float* g,const float* beta,float* U,half* W,half* qd,half* kd,half* P,float* cd){
 int m=blockIdx.x, tid=threadIdx.x, warp=tid/32,lane=tid%32;
 int64_t f=(int64_t)m*C*D,mat=(int64_t)m*C*C;
 __shared__ float G[C],F[C],R[C],BE[C];
 __shared__ float lt[C][C+1];
 __shared__ __align__(32) float scratch[WARPS][256];
 if(tid==0){float sum=0;for(int r=0;r<C;r++){sum+=g[(int64_t)m*C+r];G[r]=sum;}cd[m]=expf(sum);}
 __syncthreads();
 if(tid<C){F[tid]=expf(G[tid]);R[tid]=expf(G[C-1]-G[tid]);BE[tid]=beta[(int64_t)m*C+tid];}
 __syncthreads();
 for(int j=tid;j<C*D;j+=WARPS*32){int r=j/D;qd[f+j]=__float2half_rn(__half2float(q[f+j])*F[r]);kd[f+j]=__float2half_rn(__half2float(k[f+j])*R[r]);}
 // Distinct warp-owned tiles; no inter-warp dependence.
 for(int tile=warp;tile<(C/16)*(C/16);tile+=WARPS){int r0=(tile/(C/16))*16,c0=(tile%(C/16))*16;
 if(r0<c0){for(int j=lane;j<256;j+=32){int r=r0+j/16,c=c0+j%16;lt[c][r]=0;P[mat+r*C+c]=__float2half_rn(0);}continue;}
 wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> aa;
 wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> bb;
 wmma::fragment<wmma::accumulator,16,16,16,float> kk,qk;
 wmma::fill_fragment(kk,0.f);wmma::fill_fragment(qk,0.f);
 #pragma unroll
 for(int d=0;d<D;d+=16){wmma::load_matrix_sync(bb,k+f+c0*D+d,D);wmma::load_matrix_sync(aa,k+f+r0*D+d,D);wmma::mma_sync(kk,aa,bb,kk);wmma::load_matrix_sync(aa,q+f+r0*D+d,D);wmma::mma_sync(qk,aa,bb,qk);}
 wmma::store_matrix_sync(scratch[warp],kk,16,wmma::mem_row_major);__syncwarp();
 for(int j=lane;j<256;j+=32){int r=r0+j/16,c=c0+j%16;lt[c][r]=r>c?scratch[warp][j]*expf(G[r]-G[c])*BE[r]:0.f;}
 __syncwarp();wmma::store_matrix_sync(scratch[warp],qk,16,wmma::mem_row_major);__syncwarp();
 for(int j=lane;j<256;j+=32){int r=r0+j/16,c=c0+j%16;P[mat+r*C+c]=__float2half_rn(r>=c?scratch[warp][j]*expf(G[r]-G[c]):0.f);}
 __syncwarp();
 }
 __syncthreads();
 // All L entries are now local. Each thread processes one or two RHS columns.
 constexpr int NT=WARPS*32;
 __shared__ float xs[MODE==1 ? C*NT : 1];
 volatile float* coeff=&lt[0][0];
 #pragma unroll 1
 for(int col=tid;col<2*D;col+=NT){
   if(MODE==0){
     float x[C];
     #pragma unroll
     for(int r=0;r<C;r++){
       int64_t i=f+r*D+(col%D);
       x[r]=(__half2float(col<D?v[i]:k[i])*BE[r])*(col<D?1.f:F[r]);
     }
     // Volatile coefficient loads prevent speculative caching of the entire triangular matrix.
     #pragma unroll
     for(int i=0;i<C;i++){
       float xi=x[i];
       if(col<D)U[f+i*D+col]=xi;else W[f+i*D+col-D]=__float2half_rn(xi);
       #pragma unroll
       for(int j=i+1;j<C;j++)x[j]=fmaf(-coeff[i*(C+1)+j],xi,x[j]);
     }
   }else{
     // Thread-private column in shared memory: each thread only reads its own writes.
     // Dynamic loop indices and a single live accumulator limit register demand.
     #pragma unroll 1
     for(int i=0;i<C;i++){
       int64_t pos=f+i*D+col%D;
       float xi=(__half2float(col<D?v[pos]:k[pos])*BE[i])*(col<D?1.f:F[i]);
       #pragma unroll 1
       for(int j=0;j<i;j++)xi=fmaf(-coeff[j*(C+1)+i],xs[j*NT+tid],xi);
       xs[i*NT+tid]=xi;
       if(col<D)U[f+i*D+col]=xi;else W[f+i*D+col-D]=__float2half_rn(xi);
     }
   }
 }
}
}
extern "C" int v5_factors_lowreg(const half* q,const half* k,const half* v,const float* g,const float* beta,float* U,half* W,half* qd,half* kd,half* P,float* cd,int M,int C,int threads,int mode,cudaStream_t s){
 if(!M)return 0;
 #define GO(c,w) if(mode==0){factors_lowreg<c,w,0><<<M,w*32,0,s>>>(q,k,v,g,beta,U,W,qd,kd,P,cd);}else if(mode==1){factors_lowreg<c,w,1><<<M,w*32,0,s>>>(q,k,v,g,beta,U,W,qd,kd,P,cd);}else{return (int)cudaErrorInvalidValue;}
 #define CASE(c) if(threads==128){GO(c,4);}else if(threads==256){GO(c,8);}else{return (int)cudaErrorInvalidValue;}
 if(C==16){CASE(16)}else if(C==32){CASE(32)}else{return (int)cudaErrorInvalidValue;}
 #undef CASE
 #undef GO
 return (int)cudaGetLastError();
}

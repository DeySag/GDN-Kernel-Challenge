// Original native unit-lower triangular solve for V5. One thread owns one RHS
// column, a CTA cooperatively caches L, and output is packed directly as U/W.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
namespace {
constexpr int D=128, RHS=2*D;
// Register-resident right-looking substitution. Constant loop bounds are
// unrolled so the compiler can scalarize the private array.
template<int C,int NT> __global__ void solve_register(const float* L,const float* R,float* U,half* W){
 int m=blockIdx.x, col=blockIdx.y*NT+threadIdx.x;
 int64_t mo=(int64_t)m*C;
 __shared__ float lt[C*C];
 for(int i=threadIdx.x;i<C*C;i+=NT) lt[(i%C)*C+i/C]=L[mo*C+i];
 __syncthreads();
 float x[C];
 #pragma unroll
 for(int r=0;r<C;r++) x[r]=R[(mo+r)*RHS+col];
 #pragma unroll
 for(int i=0;i<C;i++){
   float xi=x[i];
   if(col<D) U[(mo+i)*D+col]=xi;
   else W[(mo+i)*D+col-D]=__float2half_rn(xi);
   #pragma unroll
   for(int j=i+1;j<C;j++) x[j]=fmaf(-lt[i*C+j],xi,x[j]);
 }
}
// Shared-memory right-looking control. Each thread exclusively owns a column;
// no intra-solve barriers are needed because no other thread reads that column.
template<int C,int NT> __global__ void solve_shared(const float* L,const float* R,float* U,half* W){
 int m=blockIdx.x,tid=threadIdx.x,col=blockIdx.y*NT+tid;
 int64_t mo=(int64_t)m*C;
 __shared__ float lt[C*C];
 __shared__ float x[C][NT];
 for(int i=tid;i<C*C;i+=NT) lt[(i%C)*C+i/C]=L[mo*C+i];
 for(int r=0;r<C;r++) x[r][tid]=R[(mo+r)*RHS+col];
 __syncthreads();
 for(int i=0;i<C;i++){
   float xi=x[i][tid];
   if(col<D) U[(mo+i)*D+col]=xi;
   else W[(mo+i)*D+col-D]=__float2half_rn(xi);
   for(int j=i+1;j<C;j++) x[j][tid]=fmaf(-lt[i*C+j],xi,x[j][tid]);
 }
}
// Left-looking variant: FP32 accumulation in a register, solved predecessors
// held in shared memory. No dependency on another thread's column.
template<int C,int NT> __global__ void solve_left(const float* L,const float* R,float* U,half* W){
 int m=blockIdx.x,tid=threadIdx.x,col=blockIdx.y*NT+tid;
 int64_t mo=(int64_t)m*C;
 __shared__ float l[C*C];
 __shared__ float x[C][NT];
 for(int i=tid;i<C*C;i+=NT) l[i]=L[mo*C+i];
 __syncthreads();
 for(int i=0;i<C;i++){
   float xi=R[(mo+i)*RHS+col];
   for(int j=0;j<i;j++) xi=fmaf(-l[i*C+j],x[j][tid],xi);
   x[i][tid]=xi;
   if(col<D) U[(mo+i)*D+col]=xi;
   else W[(mo+i)*D+col-D]=__float2half_rn(xi);
 }
}
}
extern "C" int v5_triangular(const float* l,const float* rhs,float* u,half* w,int M,int C,int threads,int mode,cudaStream_t s){
 if(!M)return 0;
 #define LAUNCH(c,t) do {dim3 grid(M,RHS/t);if(mode==0)solve_register<c,t><<<grid,t,0,s>>>(l,rhs,u,w);else if(mode==1)solve_shared<c,t><<<grid,t,0,s>>>(l,rhs,u,w);else if(mode==2)solve_left<c,t><<<grid,t,0,s>>>(l,rhs,u,w);else return (int)cudaErrorInvalidValue;}while(0)
 #define CASE(c) do {if(threads==64){LAUNCH(c,64);}else if(threads==128){LAUNCH(c,128);}else return (int)cudaErrorInvalidValue;}while(0)
 if(C==16){CASE(16);}else if(C==32){CASE(32);}else if(C==64){CASE(64);}else return (int)cudaErrorInvalidValue;
 #undef CASE
 #undef LAUNCH
 return (int)cudaGetLastError();
}

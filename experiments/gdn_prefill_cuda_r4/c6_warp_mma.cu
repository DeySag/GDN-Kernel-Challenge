// Warp-owned 128 x 8 recurrent state tile. Native SM75 mma.m16n8k8.
// Fragment layout: NVIDIA PTX ISA, Matrix Fragments for mma.m16n8k8.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace {
constexpr int D=128;
struct Acc {float a,b,c,d;};
__device__ __forceinline__ unsigned pairbits(half a,half b){return unsigned(__half_as_ushort(a)) | (unsigned(__half_as_ushort(b))<<16);}
__device__ __forceinline__ unsigned pack(float a,float b){return pairbits(__float2half_rn(a),__float2half_rn(b));}
__device__ __forceinline__ unsigned readpair(const half* p){return *reinterpret_cast<const unsigned*>(p);}
__device__ __forceinline__ void putpair(half* p,unsigned x){*reinterpret_cast<unsigned*>(p)=x;}
__device__ __forceinline__ void mma(Acc& c,unsigned a0,unsigned a1,unsigned b){
 asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
 : "+f"(c.a), "+f"(c.b), "+f"(c.c), "+f"(c.d):"r"(a0),"r"(a1),"r"(b));
}
// Convert row-major pairs owned by accumulator lanes into a B fragment.
// t identifies one pair of rows, g identifies one output column.
__device__ __forceinline__ unsigned exchange(unsigned x,int g,int t){
 unsigned a=__shfl_sync(0xffffffffu,x,(2*t)*4+g/2);
 unsigned b=__shfl_sync(0xffffffffu,x,(2*t+1)*4+g/2);
 int shift=(g&1)*16;
 return ((a>>shift)&65535u)|(((b>>shift)&65535u)<<16);
}
template<bool SH> __device__ __forceinline__ unsigned get_b(unsigned p,half* sh,int r,int g,int t){
 if constexpr(SH) return pairbits(sh[(r+2*t)*8+g],sh[(r+2*t+1)*8+g]);
 else return exchange(p,g,t);
}
// Native fragment row-major A load; B is already in the expected lane layout.
__device__ __forceinline__ void dot_row(Acc& a,const half* row,int stride,int g,int t,unsigned b){
 mma(a,readpair(row+g*stride+2*t),readpair(row+(g+8)*stride+2*t),b);
}
// A is K^T, K stored as token rows (row stride 128).
__device__ __forceinline__ void dot_transpose(Acc& a,const half* k,int g,int t,unsigned b){
 int r=2*t;
 mma(a,pairbits(k[r*D+g],k[(r+1)*D+g]),pairbits(k[r*D+g+8],k[(r+1)*D+g+8]),b);
}
template<bool TILED> __device__ __forceinline__ int64_t pos(int64_t m,int row,int tile,int cols,int j){
 if constexpr(TILED) return (m*16+tile)*cols*8+row*8+j;
 else return m*cols*D+row*D+tile*8+j;
}
template<int C,int WP,bool SH,bool TILED> __global__ void propagate(const float* U,const half* W,const half* K,const float* CD,half* Snap,half* VN,float* SOUT,int N){
 int wid=blockIdx.x*WP+threadIdx.x/32,bh=wid/16,tile=wid%16,lane=threadIdx.x%32,g=lane/4,t=lane%4;
 int col=tile*8+2*t;
 __shared__ half storage[SH?WP*D*8:1];
 half* sh=storage+(SH?(threadIdx.x/32)*D*8:0);
 Acc st[D/16];
 #pragma unroll
 for(int i=0;i<D/16;i++)st[i]={0,0,0,0};
 for(int n=0;n<N;n++){
  int64_t m=(int64_t)bh*N+n,off=m*C*D;
  unsigned low[D/16],high[D/16];
  #pragma unroll
  for(int i=0;i<D/16;i++){
   int r=i*16+g;low[i]=pack(st[i].a,st[i].b);high[i]=pack(st[i].c,st[i].d);
   putpair(Snap+pos<TILED>(m,r,tile,D,2*t),low[i]);putpair(Snap+pos<TILED>(m,r+8,tile,D,2*t),high[i]);
   if constexpr(SH){putpair(sh+r*8+2*t,low[i]);putpair(sh+(r+8)*8+2*t,high[i]);}
  }
  if constexpr(SH)__syncwarp();
  Acc delta[C/16];
  #pragma unroll
  for(int i=0;i<C/16;i++)delta[i]={0,0,0,0};
  #pragma unroll
  for(int i=0;i<D/16;i++){
   unsigned b0=get_b<SH>(low[i],sh,i*16,g,t),b1=get_b<SH>(high[i],sh,i*16+8,g,t);
   #pragma unroll
   for(int r=0;r<C/16;r++){
    const half* w=W+off+r*16*D+i*16;
    dot_row(delta[r],w,D,g,t,b0);dot_row(delta[r],w+8,D,g,t,b1);
   }
  }
  if constexpr(SH)__syncwarp(); // all reads of state staging complete
  unsigned dl[C/16],dh[C/16];
  #pragma unroll
  for(int i=0;i<C/16;i++){
   int r=i*16+g;const float* u=U+off+r*D+col;
   dl[i]=pack(u[0]-delta[i].a,u[1]-delta[i].b);dh[i]=pack(u[8*D]-delta[i].c,u[8*D+1]-delta[i].d);
   putpair(VN+pos<TILED>(m,r,tile,C,2*t),dl[i]);putpair(VN+pos<TILED>(m,r+8,tile,C,2*t),dh[i]);
   if constexpr(SH){putpair(sh+r*8+2*t,dl[i]);putpair(sh+(r+8)*8+2*t,dh[i]);}
  }
  if constexpr(SH)__syncwarp();
  unsigned vb[C/8];
  #pragma unroll
  for(int i=0;i<C/16;i++){vb[2*i]=get_b<SH>(dl[i],sh,i*16,g,t);vb[2*i+1]=get_b<SH>(dh[i],sh,i*16+8,g,t);}
  float decay=CD[m];
  #pragma unroll
  for(int d=0;d<D/16;d++){
   Acc a={0,0,0,0};
   #pragma unroll
   for(int r=0;r<C/8;r++)dot_transpose(a,K+off+r*8*D+d*16,g,t,vb[r]);
   st[d].a=fmaf(decay,st[d].a,a.a);st[d].b=fmaf(decay,st[d].b,a.b);
   st[d].c=fmaf(decay,st[d].c,a.c);st[d].d=fmaf(decay,st[d].d,a.d);
  }
  if constexpr(SH)__syncwarp(); // no next-iteration writes while prior B loads remain
 }
 #pragma unroll
 for(int i=0;i<D/16;i++){
  int r=i*16+g;float* p=SOUT+(int64_t)bh*D*D+r*D+col;
  p[0]=st[i].a;p[1]=st[i].b;p[8*D]=st[i].c;p[8*D+1]=st[i].d;
 }
}
// Each warp reconstructs one independent 16 x 8 output tile.
template<int C,int WP,bool TILED> __global__ void reconstruct(const half* Q,const half* P,const half* Snap,const half* VN,__nv_bfloat16* O,int N,int T,int H){
 int wid=blockIdx.x*WP+threadIdx.x/32,lane=threadIdx.x%32,g=lane/4,t=lane%4;
 int m=wid/(16*(C/16)),tile=wid%16,r0=((wid/16)%(C/16))*16;
 int bh=m/N,n=m%N,batch=bh/H,h=bh%H;
 int64_t off=(int64_t)m*C*D;Acc a={0,0,0,0};
 #pragma unroll
 for(int d=0;d<D;d+=8){
  unsigned b=pairbits(Snap[pos<TILED>(m,d+2*t,tile,D,g)],Snap[pos<TILED>(m,d+2*t+1,tile,D,g)]);
  dot_row(a,Q+off+r0*D+d,D,g,t,b);
 }
 #pragma unroll
 for(int r=0;r<C;r+=8){
  unsigned b=pairbits(VN[pos<TILED>(m,r+2*t,tile,C,g)],VN[pos<TILED>(m,r+2*t+1,tile,C,g)]);
  dot_row(a,P+(int64_t)m*C*C+r0*C+r,C,g,t,b);
 }
 int tok=n*C+r0+g,col=tile*8+2*t;
 if(tok<T){auto p=O+(((int64_t)batch*T+tok)*H+h)*D+col;p[0]=__float2bfloat16_rn(a.a);p[1]=__float2bfloat16_rn(a.b);}
 if(tok+8<T){auto p=O+(((int64_t)batch*T+tok+8)*H+h)*D+col;p[0]=__float2bfloat16_rn(a.c);p[1]=__float2bfloat16_rn(a.d);}
}
}
extern "C" int v5_warp_propagate(const float* u,const half* w,const half* k,const float* cd,half* snap,half* vn,float* sout,int BH,int N,int C,int wp,int shared,int tiled,cudaStream_t s){
 #define GO(c,p,h,l) propagate<c,p,h,l><<<BH*16/p,p*32,0,s>>>(u,w,k,cd,snap,vn,sout,N)
 if(C==32 && !shared && !tiled && wp==2){GO(32,2,false,false);}
 else if(C==32 && !shared && !tiled && wp==4){GO(32,4,false,false);}
 else if(C==32 && !shared && !tiled && wp==8){GO(32,8,false,false);}
 else if(C==32 && shared && !tiled && wp==4){GO(32,4,true,false);}
 else if(C==32 && !shared && tiled && wp==4){GO(32,4,false,true);}
 else if(C==32 && shared && tiled && wp==4){GO(32,4,true,true);}
 else if(C==16 && !shared && tiled && wp==4){GO(16,4,false,true);}
 else if(C==32 && !shared && tiled && wp==8){GO(32,8,false,true);}
 else return (int)cudaErrorInvalidValue;
 #undef GO
 return (int)cudaGetLastError();
}
extern "C" int v5_warp_reconstruct(const half* q,const half* p,const half* snap,const half* vn,void* o,int BH,int N,int T,int H,int C,int wp,int tiled,cudaStream_t s){
 #define GO(c,w,l) reconstruct<c,w,l><<<BH*N*16*(c/16)/w,w*32,0,s>>>(q,p,snap,vn,(__nv_bfloat16*)o,N,T,H)
 if(C==32 && wp==4 && !tiled){GO(32,4,false);}
 else if(C==32 && wp==4 && tiled){GO(32,4,true);}
 else if(C==32 && wp==8 && tiled){GO(32,8,true);}
 else if(C==16 && wp==4 && tiled){GO(16,4,true);}
 else return (int)cudaErrorInvalidValue;
 #undef GO
 return (int)cudaGetLastError();
}

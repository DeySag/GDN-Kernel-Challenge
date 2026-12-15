// Standalone Gated DeltaNet decode experiment. Derived from the challenge recurrence.
// D11: parallel cross-row reductions using warp subgroups and padded shared partials.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

#ifndef GDN_D_COLS
#define GDN_D_COLS 32
#endif
#ifndef GDN_D_ROWS
#define GDN_D_ROWS 4
#endif
#ifndef GDN_D_VEC
#define GDN_D_VEC 2
#endif
#ifndef GDN_D_ALG
#define GDN_D_ALG 1
#endif
#ifndef GDN_D_MINBLOCKS
#define GDN_D_MINBLOCKS 2
#endif
namespace {
using bf16 = __nv_bfloat16;
constexpr int H=16, D=128, HD=H*D, QKV=3*HD;
constexpr float Q_SCALE=0.08838834764831845f;

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for(int d=16;d>0;d>>=1) x += __shfl_down_sync(0xffffffffu,x,d);
    return x;
}

// Only warp zero prepares q, k and gates. All callers have >=32 threads.
// Shared arrays are local to the CTA; each tile repeats the inexpensive preparation.
// softplus follows PyTorch's default threshold (20) and avoids exp overflow.
template<bool ALG>
__device__ __forceinline__ void prepare(
    const bf16* qkv,const bf16* a,const bf16* b,const float* alog,
    const float* dt,int bh,float* q,float* k,float* gates) {
    const int tid=threadIdx.x;
    if(tid<32) {
        const int h=bh%H, batch=bh/H;
        const bf16* p=qkv+static_cast<size_t>(batch)*QKV+h*D;
        float qr[4],kr[4],qs=0.f,ks=0.f,cross=0.f;
        #pragma unroll
        for(int n=0;n<4;++n) {
            int i=tid+32*n;
            qr[n]=__bfloat162float(p[i]);
            kr[n]=__bfloat162float(p[HD+i]);
            qs=fmaf(qr[n],qr[n],qs);
            ks=fmaf(kr[n],kr[n],ks);
            if constexpr(ALG) cross=fmaf(qr[n],kr[n],cross);
        }
        qs=warp_sum(qs); ks=warp_sum(ks);
        if constexpr(ALG) cross=warp_sum(cross);
        float qn=rsqrtf(__shfl_sync(0xffffffffu,qs,0)+1.e-6f)*Q_SCALE;
        float kn=rsqrtf(__shfl_sync(0xffffffffu,ks,0)+1.e-6f);
        #pragma unroll
        for(int n=0;n<4;++n) {
            int i=tid+32*n;
            q[i]=qr[n]*qn;
            k[i]=kr[n]*kn;
        }
        if(tid==0) {
            float x=__bfloat162float(a[bh])+dt[h];
            float sp=x>20.f?x:log1pf(expf(x));
            gates[0]=expf(-expf(alog[h])*sp);
            gates[1]=1.f/(1.f+expf(-__bfloat162float(b[bh])));
            if constexpr(ALG) gates[2]=(cross*qn)*kn;
        }
    }
    __syncthreads();
}

// Explicit vector loads/stores. Host checks alignment before using V>1.
template<int V> __device__ __forceinline__ void loadv(const float* p,float (&x)[V]) {
    if constexpr(V==1) x[0]=p[0];
    else if constexpr(V==2) {float2 z=*reinterpret_cast<const float2*>(p); x[0]=z.x;x[1]=z.y;}
    else {float4 z=*reinterpret_cast<const float4*>(p);x[0]=z.x;x[1]=z.y;x[2]=z.z;x[3]=z.w;}
}
template<int V> __device__ __forceinline__ void storev(float* p,const float (&x)[V]) {
    if constexpr(V==1) p[0]=x[0];
    else if constexpr(V==2) *reinterpret_cast<float2*>(p)=make_float2(x[0],x[1]);
    else *reinterpret_cast<float4*>(p)=make_float4(x[0],x[1],x[2],x[3]);
}

// Each CTA owns a disjoint tile of value columns, all 128 key rows.
// Thread (row_group,col_group) holds 128/R rows of V adjacent columns.
// The decayed state is retained in registers across the delta reduction.
// Shared partials exchange data between row groups; no atomics or global scratch.
// ALG=false accumulates output from the updated entries (reference order).
// ALG=true accumulates q dot decayed state during the read, then uses
// o = S_decay^T q + (k^T q) * delta. The state update is identical.
template<int C,int R,int V,bool ALG>
__global__ __launch_bounds__(C*R,GDN_D_MINBLOCKS) void tiled(const bf16* qkv,const bf16* a,const bf16* b,
    const float* alog,const float* dt,float* state,bf16* out) {
    static_assert(V==1||V==2||V==4,"invalid vector width");
    static_assert(D%(C*V)==0 && D%R==0,"invalid tile");
    static_assert(C*R>=32 && C*R<=1024 && C*R%32==0,"invalid block");
    static_assert(R<=32 && (R&(R-1))==0,"warp subgroup rows required");
    constexpr int W=C*V,NT=D/W,L=D/R;
    const int bh=blockIdx.x/NT, tile=blockIdx.x%NT;
    const int tid=threadIdx.x, rg=tid/C, cg=tid%C;
    const int col=tile*W+cg*V;
    __shared__ float q[D],k[D],gates[3];
    __shared__ float pk[R][W+1];
    __shared__ float po[R][W+1];
    __shared__ float delta[W];
    prepare<ALG>(qkv,a,b,alog,dt,bh,q,k,gates);
    float* s=state+static_cast<size_t>(bh)*D*D;
    const bf16* v=qkv+static_cast<size_t>(bh/H)*QKV+2*HD+(bh%H)*D;
    const float decay=gates[0],beta=gates[1];
    float held[L][V], sk[V]={},sq[V]={};
    #pragma unroll
    for(int n=0;n<L;++n) {
        int i=rg+n*R;
        float z[V];loadv<V>(s+i*D+col,z);
        #pragma unroll
        for(int j=0;j<V;++j) {
            float d=z[j]*decay;
            held[n][j]=d;
            sk[j]=fmaf(d,k[i],sk[j]);
            if constexpr(ALG) sq[j]=fmaf(d,q[i],sq[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<V;++j) {
        pk[rg][cg*V+j]=sk[j];
        if constexpr(ALG) po[rg][cg*V+j]=sq[j];
    }
    __syncthreads();
    // Re-map all threads into contiguous R-lane subgroups. Each subgroup
    // reduces one column at a time, rather than one lane looping over R rows.
    const int rr=tid%R, cc=tid/R;
    #pragma unroll
    for(int j=0;j<V;++j) {
        int x=cc*V+j;
        float sumk=pk[rr][x],sumq=0.f;
        if constexpr(ALG) sumq=po[rr][x];
        #pragma unroll
        for(int step=R/2;step>0;step>>=1) {
            sumk+=__shfl_down_sync(0xffffffffu,sumk,step,R);
            if constexpr(ALG) sumq+=__shfl_down_sync(0xffffffffu,sumq,step,R);
        }
        if(rr==0) {
            float dd=(__bfloat162float(v[tile*W+x])-sumk)*beta;
            delta[x]=dd;
            if constexpr(ALG) out[static_cast<size_t>(bh)*D+tile*W+x]=__float2bfloat16_rn(fmaf(gates[2],dd,sumq));
        }
    }
    __syncthreads();
    float dd[V],o[V]={};
    #pragma unroll
    for(int j=0;j<V;++j) dd[j]=delta[cg*V+j];
    #pragma unroll
    for(int n=0;n<L;++n) {
        int i=rg+n*R;
        float z[V];
        #pragma unroll
        for(int j=0;j<V;++j) {
            z[j]=fmaf(k[i],dd[j],held[n][j]);
            if constexpr(!ALG) o[j]=fmaf(z[j],q[i],o[j]);
        }
        storev<V>(s+i*D+col,z);
    }
    if constexpr(!ALG) {
        #pragma unroll
        for(int j=0;j<V;++j) po[rg][cg*V+j]=o[j];
        __syncthreads();
        #pragma unroll
        for(int j=0;j<V;++j) {
            int x=cc*V+j;
            float sum=po[rr][x];
            #pragma unroll
            for(int step=R/2;step>0;step>>=1)
                sum+=__shfl_down_sync(0xffffffffu,sum,step,R);
            if(rr==0) out[static_cast<size_t>(bh)*D+tile*W+x]=__float2bfloat16_rn(sum);
        }
    }
}
}

extern "C" int launch_gdn_decode(const bf16* qkv,const bf16* a,const bf16* b,
    const float* A_log,const float* dt_bias,float* state,bf16* out,int B,cudaStream_t stream) {
    if(B<1) return static_cast<int>(cudaErrorInvalidValue);
    constexpr int C=GDN_D_COLS,R=GDN_D_ROWS,V=GDN_D_VEC;
    constexpr bool ALG=GDN_D_ALG!=0;
    // Contiguous tensors may have a nonzero storage offset. Avoid unaligned vector accesses.
    if(V>1 && reinterpret_cast<uintptr_t>(state)%(V*sizeof(float))) {
        tiled<C,R,1,ALG><<<B*H*(D/C),C*R,0,stream>>>(qkv,a,b,A_log,dt_bias,state,out);
    } else {
        tiled<C,R,V,ALG><<<B*H*(D/(C*V)),C*R,0,stream>>>(qkv,a,b,A_log,dt_bias,state,out);
    }
    return static_cast<int>(cudaGetLastError());
}

// Standalone Gated DeltaNet decode experiment. Derived from the challenge recurrence.
// D3: register-tiled update; output via q^T S_decay + (q^T k) delta.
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

template<int C,int R>
__global__ void tiled(const bf16* qkv,const bf16* a,const bf16* b,
    const float* alog,const float* dt,float* state,bf16* out) {
    constexpr int V=1;
    constexpr bool ALG=true;
    static_assert(D%(C*V)==0 && D%R==0,"invalid tile");
    static_assert(C*R>=32 && C*R<=1024 && C*R%32==0,"invalid block");
    constexpr int W=C*V,NT=D/W,L=D/R;
    const int bh=blockIdx.x/NT, tile=blockIdx.x%NT;
    const int tid=threadIdx.x, rg=tid/C, cg=tid%C;
    const int col=tile*W+cg*V;
    __shared__ float q[D],k[D],gates[3];
    __shared__ float pk[R][W];
    __shared__ float po[R][W];
    __shared__ float delta[W];
    prepare<ALG>(qkv,a,b,alog,dt,bh,q,k,gates);
    float* s=state+static_cast<size_t>(bh)*D*D;
    const bf16* v=qkv+static_cast<size_t>(bh/H)*QKV+2*HD+(bh%H)*D;
    const float decay=gates[0],beta=gates[1];
    float held[L][V], sk[V]={},sq[V]={};
    #pragma unroll
    for(int n=0;n<L;++n) {
        int i=rg+n*R;
        float z[V]={s[i*D+col]};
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
    if(rg==0) {
        #pragma unroll
        for(int j=0;j<V;++j) {
            float sumk=0.f,sumq=0.f;
            #pragma unroll
            for(int r=0;r<R;++r) {
                sumk+=pk[r][cg*V+j];
                if constexpr(ALG) sumq+=po[r][cg*V+j];
            }
            float d=(__bfloat162float(v[col+j])-sumk)*beta;
            delta[cg*V+j]=d;
            if constexpr(ALG)
                out[static_cast<size_t>(bh)*D+col+j]=__float2bfloat16_rn(fmaf(gates[2],d,sumq));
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
        s[i*D+col]=z[0];
    }
    if constexpr(!ALG) {
        #pragma unroll
        for(int j=0;j<V;++j) po[rg][cg*V+j]=o[j];
        __syncthreads();
        if(rg==0) {
            #pragma unroll
            for(int j=0;j<V;++j) {
                float sum=0.f;
                #pragma unroll
                for(int r=0;r<R;++r) sum+=po[r][cg*V+j];
                out[static_cast<size_t>(bh)*D+col+j]=__float2bfloat16_rn(sum);
            }
        }
    }
}
}

extern "C" int launch_gdn_decode(const bf16* qkv,const bf16* a,const bf16* b,
    const float* A_log,const float* dt_bias,float* state,bf16* out,int B,cudaStream_t stream) {
    if(B<1) return static_cast<int>(cudaErrorInvalidValue);
    constexpr int C=GDN_D_COLS,R=GDN_D_ROWS;
    tiled<C,R><<<B*H*(D/C),C*R,0,stream>>>(qkv,a,b,A_log,dt_bias,state,out);
    return static_cast<int>(cudaGetLastError());
}

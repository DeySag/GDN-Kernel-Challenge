// Standalone Gated DeltaNet decode experiment. Derived from the challenge recurrence.
// D1: fused two-pass control; one CTA per head.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>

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

// D1: coalesced rows; each thread owns one output column.
// Two state reads + one write, no scratch allocation.
__global__ void d1(const bf16* qkv,const bf16* a,const bf16* b,
    const float* alog,const float* dt,float* state,bf16* out) {
    const int bh=blockIdx.x,j=threadIdx.x;
    __shared__ float q[D],k[D],gates[3];
    prepare<false>(qkv,a,b,alog,dt,bh,q,k,gates);
    float* s=state+static_cast<size_t>(bh)*D*D;
    const bf16* v=qkv+static_cast<size_t>(bh/H)*QKV+2*HD+(bh%H)*D;
    const float decay=gates[0],beta=gates[1];
    float dot=0.f;
    #pragma unroll 4
    for(int i=0;i<D;++i) dot=fmaf(s[i*D+j]*decay,k[i],dot);
    float delta=(__bfloat162float(v[j])-dot)*beta;
    float o=0.f;
    #pragma unroll 4
    for(int i=0;i<D;++i) {
        float updated=fmaf(k[i],delta,s[i*D+j]*decay);
        s[i*D+j]=updated;
        o=fmaf(updated,q[i],o);
    }
    out[static_cast<size_t>(bh)*D+j]=__float2bfloat16_rn(o);
}

}

extern "C" int launch_gdn_decode(const bf16* qkv,const bf16* a,const bf16* b,
    const float* A_log,const float* dt_bias,float* state,bf16* out,int B,cudaStream_t stream) {
    if(B<1) return static_cast<int>(cudaErrorInvalidValue);
    d1<<<B*H,D,0,stream>>>(qkv,a,b,A_log,dt_bias,state,out);
    return static_cast<int>(cudaGetLastError());
}

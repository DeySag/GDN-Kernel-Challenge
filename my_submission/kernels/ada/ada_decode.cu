// SM89 candidate: two 64-value-column CTAs/head, 256 threads/CTA.
// FP32 recurrent state retained in registers. Pair row groups within each warp
// before crossing warps; arithmetic and BF16 output boundaries follow V7 D9.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>
#include <cmath>

namespace {
using bf16 = __nv_bfloat16;
constexpr int H=16, D=128, HD=H*D, QKV=3*HD;
constexpr int C=16, R=16, V=4, W=C*V, NT=C*R, NW=NT/32, L=D/R;
static_assert(W==64 && NT==256 && NW==8 && L==8);

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int off=16; off; off>>=1) x += __shfl_down_sync(0xffffffffu,x,off);
    return x;
}
__device__ __forceinline__ void prepare(const bf16* qkv,const bf16* a,const bf16* b,
    const float* alog,const float* dt,int bh,float* q,float* k,float* gates) {
    int tid=threadIdx.x;
    if(tid<32) {
        int h=bh%H, batch=bh/H;
        const bf16* p=qkv+size_t(batch)*QKV+h*D;
        float qr[4],kr[4],qs=0.f,ks=0.f;
        #pragma unroll
        for(int n=0;n<4;++n) {
            int i=tid+32*n;
            qr[n]=__bfloat162float(p[i]);
            kr[n]=__bfloat162float(p[HD+i]);
            qs=fmaf(qr[n],qr[n],qs);
            ks=fmaf(kr[n],kr[n],ks);
        }
        qs=warp_sum(qs);ks=warp_sum(ks);
        float qn=rsqrtf(__shfl_sync(0xffffffffu,qs,0)+1.e-6f)*0.08838834764831845f;
        float kn=rsqrtf(__shfl_sync(0xffffffffu,ks,0)+1.e-6f);
        #pragma unroll
        for(int n=0;n<4;++n) {
            int i=tid+32*n; q[i]=qr[n]*qn; k[i]=kr[n]*kn;
        }
        if(tid==0) {
            float x=__bfloat162float(a[bh])+dt[h];
            float sp=x>20.f?x:log1pf(expf(x));
            gates[0]=expf(-expf(alog[h])*sp);
            gates[1]=1.f/(1.f+expf(-__bfloat162float(b[bh])));
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(NT) void decode(const bf16* qkv,const bf16* a,const bf16* b,
    const float* alog,const float* dt,float* state,bf16* out) {
    int bh=blockIdx.x/2, tile=blockIdx.x%2, tid=threadIdx.x;
    int rg=tid/C,cg=tid%C,warp=tid/32,lane=tid%32,col=tile*W+cg*V;
    __shared__ float q[D],k[D],gates[2];
    // Component-major layout: adjacent column groups hit adjacent banks.
    __shared__ float partial[NW][V][C],delta[V][C];
    prepare(qkv,a,b,alog,dt,bh,q,k,gates);
    float* s=state+size_t(bh)*D*D;
    const bf16* value=qkv+size_t(bh/H)*QKV+2*HD+(bh%H)*D;
    float held[L][V],sk[V]={};
    float decay=gates[0],beta=gates[1];
    #pragma unroll
    for(int n=0;n<L;++n) {
        int row=rg+n*R;
        float4 z=*reinterpret_cast<const float4*>(s+row*D+col);
        float v[V]={z.x,z.y,z.z,z.w};
        #pragma unroll
        for(int j=0;j<V;++j) {
            float t=v[j]*decay;
            held[n][j]=t;
            sk[j]=fmaf(t,k[row],sk[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<V;++j) {
        // All lanes participate. Lanes l and l^16 own the same value columns,
        // and disjoint key rows. Only the lower subgroup publishes.
        float t=sk[j]+__shfl_xor_sync(0xffffffffu,sk[j],16);
        if(lane<C) partial[warp][j][cg]=t;
    }
    __syncthreads();
    if(tid<C) {
        #pragma unroll
        for(int j=0;j<V;++j) {
            float sum=0.f;
            #pragma unroll
            for(int w=0;w<NW;++w) sum+=partial[w][j][cg];
            delta[j][cg]=(__bfloat162float(value[col+j])-sum)*beta;
        }
    }
    __syncthreads();
    float dd[V],o[V]={};
    #pragma unroll
    for(int j=0;j<V;++j) dd[j]=delta[j][cg];
    #pragma unroll
    for(int n=0;n<L;++n) {
        int row=rg+n*R;
        float z[V];
        #pragma unroll
        for(int j=0;j<V;++j) {
            z[j]=fmaf(k[row],dd[j],held[n][j]);
            o[j]=fmaf(z[j],q[row],o[j]);
        }
        *reinterpret_cast<float4*>(s+row*D+col)=make_float4(z[0],z[1],z[2],z[3]);
    }
    // The previous partials have already been consumed before the second
    // block barrier, so the same shared allocation can be safely reused.
    #pragma unroll
    for(int j=0;j<V;++j) {
        float t=o[j]+__shfl_xor_sync(0xffffffffu,o[j],16);
        if(lane<C) partial[warp][j][cg]=t;
    }
    __syncthreads();
    if(tid<C) {
        #pragma unroll
        for(int j=0;j<V;++j) {
            float sum=0.f;
            #pragma unroll
            for(int w=0;w<NW;++w) sum+=partial[w][j][cg];
            out[size_t(bh)*D+col+j]=__float2bfloat16_rn(sum);
        }
    }
}
}
extern "C" int v8_ada_gdn_decode(const void* qkv,const void* a,const void* b,
    const float* alog,const float* dt,float* state,void* out,int B,cudaStream_t stream) {
    if(B<1 || B>2147483647/(H*2) || (reinterpret_cast<uintptr_t>(state)&15))
        return int(cudaErrorInvalidValue);
    decode<<<B*H*2,NT,0,stream>>>(static_cast<const bf16*>(qkv),
        static_cast<const bf16*>(a),static_cast<const bf16*>(b),alog,dt,state,
        static_cast<bf16*>(out));
    return int(cudaGetLastError());
}

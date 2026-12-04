#include <cuda_runtime.h> //Gives access to CUDA runtime API
#include <cuda_bf16.h> //Gives acess to BF16 datatype and its conversion functions

#define BF16 __nv_bfloat16
#define BF2F __bfloat162float
#define F2BF __float2bfloat16_rn

// global executes on GPU and can be launched from CPU
__global__ void conv1d_decode_kernel(
    const BF16* x,
    BF16* state,
    const BF16* weight,
    BF16* y,
    int B,
    int C
){
    //x: shape [B,C] BF16 non-writable
    //state: shape [B,C,4] BF16 writable
    //weight: shape [C,4] BF16 non-writable
    //y: shape [B,C] BF16 writable
    //doesnt return anything as it rights directly onto the memory using the pointer

    int i = blockIdx.x * blockDim.x + threadIdx.x; //assign unique thread global index
    if(i>=B*C)
        return;

    //int b = i / C;
    int c = i % C;

    int state_offset = i * 4;
    int weight_offset = c * 4;

    BF16 s0 = state[state_offset + 1];
    BF16 s1 = state[state_offset + 2];
    BF16 s2 = state[state_offset + 3];
    BF16 s3 = x[i];

    float w0 = BF2F(weight[weight_offset]);
    float w1 = BF2F(weight[weight_offset+1]);
    float w2 = BF2F(weight[weight_offset+2]);
    float w3 = BF2F(weight[weight_offset+3]);

    //loads the reqd info from global mem into thread-level vars which the compiler can keep in regs

    float u = w0*(float(s0))+w1*float(s1)+w2*float(s2)+w3*float(s3);
    float res = u / (1.0f + __expf(-u));

    state[state_offset] = s0;
    state[state_offset + 1] = s1;
    state[state_offset + 2] = s2;
    state[state_offset + 3] = s3;

    y[i] = F2BF(res);
}

extern "C" int launch_conv1d_decode(
    const BF16* x,
    BF16* state,
    const BF16* weight,
    BF16* y,
    int B,
    int C,
    cudaStream_t stream
){
    int N = B * C;
    int threads = 128;
    int blocks = (N + threads - 1) / threads; //ceil of BC/128

    conv1d_decode_kernel<<<blocks, threads, 0, stream>>>(x, state, weight, y, B, C);
    return (int)cudaGetLastError();
}
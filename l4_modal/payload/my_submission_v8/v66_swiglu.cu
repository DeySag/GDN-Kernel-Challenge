#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

template<bool HALF>
__global__ void v66_gate_kernel(const __nv_bfloat16* g, const __nv_bfloat16* u,
                               void* out, int64_t n, int64_t width,
                               int64_t gs, int64_t us) {
    int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    int64_t row=i/width, col=i-row*width;
    float a=__bfloat162float(g[row*gs+col]);
    float b=__bfloat162float(u[row*us+col]);
    // Preserve both BF16 operation boundaries before optional FP16 cast.
    auto s=__float2bfloat16_rn(a/(1.f+expf(-a)));
    auto p=__float2bfloat16_rn(__bfloat162float(s)*b);
    if (HALF) reinterpret_cast<__half*>(out)[i]=__float2half_rn(__bfloat162float(p));
    else reinterpret_cast<__nv_bfloat16*>(out)[i]=p;
}
torch::Tensor v66_swiglu_forward(torch::Tensor g, torch::Tensor u, bool half) {
    TORCH_CHECK(g.is_cuda() && u.device()==g.device() && g.scalar_type()==at::kBFloat16 &&
        u.scalar_type()==at::kBFloat16 && g.dim()==2 && g.sizes()==u.sizes() &&
        g.stride(1)==1 && u.stride(1)==1 && g.size(1)>0, "invalid SwiGLU tensors");
    c10::cuda::CUDAGuard guard(g.device());
    auto out=torch::empty(g.sizes(),g.options().dtype(half?at::kHalf:at::kBFloat16));
    int64_t n=g.numel();
    if (!n) return out;
    TORCH_CHECK((n+255)/256 <= 2147483647LL,"too many elements");
    auto* gp=reinterpret_cast<const __nv_bfloat16*>(g.data_ptr<at::BFloat16>());
    auto* up=reinterpret_cast<const __nv_bfloat16*>(u.data_ptr<at::BFloat16>());
    auto stream=at::cuda::getCurrentCUDAStream();
    if (half) v66_gate_kernel<true><<<(n+255)/256,256,0,stream>>>(gp,up,out.data_ptr(),n,g.size(1),g.stride(0),u.stride(0));
    else v66_gate_kernel<false><<<(n+255)/256,256,0,stream>>>(gp,up,out.data_ptr(),n,g.size(1),g.stride(0),u.stride(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("swiglu",&v66_swiglu_forward); }

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <vector>

__device__ inline float cv(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ inline float cv(float v) { return v; }

template<int NT, typename W, bool ADD>
__global__ void rms_kernel(const __nv_bfloat16* x, const W* w,
    const __nv_bfloat16* r, __nv_bfloat16* sum, __nv_bfloat16* y,
    int d, float eps) {
    const int64_t row = (int64_t)blockIdx.x * d;
    const int t = threadIdx.x;
    float s = 0.f;
    for (int j=t; j<d; j+=NT) {
        float a = cv(x[row+j]);
        if (ADD) {
            // Match the reference BF16 residual-add rounding BEFORE RMSNorm.
            __nv_bfloat16 b = __float2bfloat16_rn(a + cv(r[row+j]));
            sum[row+j] = b;
            a = cv(b);
        }
        s += a*a;
    }
    for (int off=16; off; off>>=1) s += __shfl_down_sync(0xffffffff,s,off);
    __shared__ float partial[32];
    if ((t&31)==0) partial[t>>5] = s;
    __syncthreads();
    if (t<32) {
        s = t < NT/32 ? partial[t] : 0.f;
        for (int off=16; off; off>>=1) s += __shfl_down_sync(0xffffffff,s,off);
        if (t==0) partial[0] = rsqrtf(s / float(d) + eps);
    }
    __syncthreads();
    const float inv = partial[0];
    for (int j=t; j<d; j+=NT) {
        const float a = ADD ? cv(sum[row+j]) : cv(x[row+j]);
        y[row+j] = __float2bfloat16_rn((a*inv)*(1.f+cv(w[j])));
    }
}

template<int NT, bool ADD>
void launch(torch::Tensor x, torch::Tensor w, torch::Tensor r,
            torch::Tensor h, torch::Tensor y, float eps) {
    const int d = x.size(-1);
    const int64_t rows = x.numel()/d;
    if (!rows) return;
    TORCH_CHECK(rows <= 2147483647LL, "too many rows");
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    const auto* rp = ADD ? reinterpret_cast<const __nv_bfloat16*>(r.data_ptr<at::BFloat16>()) : nullptr;
    auto* hp = ADD ? reinterpret_cast<__nv_bfloat16*>(h.data_ptr<at::BFloat16>()) : nullptr;
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (w.scalar_type() == at::kFloat) {
        rms_kernel<NT,float,ADD><<<rows,NT,0,stream>>>(xp,w.data_ptr<float>(),rp,hp,yp,d,eps);
    } else {
        auto wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        rms_kernel<NT,__nv_bfloat16,ADD><<<rows,NT,0,stream>>>(xp,wp,rp,hp,yp,d,eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> run(torch::Tensor x, torch::Tensor w,
                              torch::Tensor r, double eps, int threads, bool add) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==at::kBFloat16, "x must be contiguous CUDA BF16");
    TORCH_CHECK(x.dim()>=1 && x.size(-1)>0 && x.size(-1)<=1048576, "invalid hidden width");
    TORCH_CHECK(w.is_cuda() && w.device()==x.device() && w.is_contiguous() &&
                w.dim()==1 && w.numel()==x.size(-1), "invalid norm weight");
    TORCH_CHECK(w.scalar_type()==at::kBFloat16 || w.scalar_type()==at::kFloat, "invalid norm dtype");
    TORCH_CHECK(threads==128 || threads==256, "unsupported block size");
    if (add) TORCH_CHECK(r.is_cuda() && r.device()==x.device() &&
        r.scalar_type()==x.scalar_type() && r.is_contiguous() && r.sizes()==x.sizes(), "invalid residual");
    c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    auto h = add ? torch::empty_like(x) : x;
    if (threads==128) {
        if (add) launch<128,true>(x,w,r,h,y,eps);
        else launch<128,false>(x,w,r,h,y,eps);
    } else {
        if (add) launch<256,true>(x,w,r,h,y,eps);
        else launch<256,false>(x,w,r,h,y,eps);
    }
    return {h,y};
}
torch::Tensor v65_norm_forward(torch::Tensor x, torch::Tensor w, double eps, int threads) {
    return run(x,w,torch::Tensor(),eps,threads,false)[1];
}
std::vector<torch::Tensor> add_norm(torch::Tensor r, torch::Tensor x, torch::Tensor w, double eps, int threads) {
    return run(x,w,r,eps,threads,true);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("norm",&v65_norm_forward);
    m.def("add_norm",&add_norm);
}

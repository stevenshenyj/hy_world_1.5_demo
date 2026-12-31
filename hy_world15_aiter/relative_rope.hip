#include <hip/hip_runtime.h>
#include <ATen/ops/empty_like.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <torch/csrc/utils/pybind.h>

namespace {
using Vec8 = __bf16 __attribute__((ext_vector_type(8)));
using Vec4 = __bf16 __attribute__((ext_vector_type(4)));

__global__ void worldplay_rope(const Vec8* x, const Vec4* cos, const Vec4* sin,
                               Vec8* out) {
#if defined(__gfx1201__)
    // Physical [token, 24 heads, 128 channels]; 3 blocks of 8 heads per token.
    const size_t i = size_t(blockIdx.x) * 128 + threadIdx.x;
    const size_t t = (blockIdx.x / 3) * 16 + threadIdx.x % 16;
    const Vec8 v = x[i];
    const Vec4 c = cos[t], s = sin[t];
    Vec8 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[2 * j], b = v[2 * j + 1];
        // Match the four materialized BF16 products in eager PyTorch.
        const __bf16 ac = a * c[j], bs = b * s[j];
        const __bf16 as = a * s[j], bc = b * c[j];
        result[2 * j] = float(ac) - float(bs);
        result[2 * j + 1] = float(as) + float(bc);
    }
    out[i] = result;
#endif
}

std::optional<at::Tensor> try_rotate(const at::Tensor& x, const at::Tensor& cos,
                                     const at::Tensor& sin) {
    if (!x.is_cuda() || x.dim() != 4 || x.size(0) != 1 || x.size(1) != 24 ||
        x.size(3) != 128 || x.size(2) <= 0 || x.size(2) > INT_MAX / 384 ||
        x.scalar_type() != at::kBFloat16 || x.is_neg() ||
        x.stride(1) != 128 || x.stride(2) != 3072 || x.stride(3) != 1 ||
        reinterpret_cast<uintptr_t>(x.data_ptr()) % alignof(Vec8) != 0) {
        return std::nullopt;
    }
    for (const auto* table : {&cos, &sin}) {
        if (table->device() != x.device() || table->scalar_type() != x.scalar_type() ||
            table->sizes() != at::IntArrayRef({1, 1, x.size(2), 64}) ||
            !table->is_contiguous() || table->is_neg() ||
            reinterpret_cast<uintptr_t>(table->data_ptr()) % alignof(Vec4) != 0) {
            return std::nullopt;
        }
    }
    const c10::DeviceGuard guard(x.device());
    auto out = at::empty_like(x);
    hipLaunchKernelGGL(worldplay_rope, dim3(3 * x.size(2)), dim3(128), 0,
        c10::hip::getCurrentHIPStream(),
        static_cast<const Vec8*>(x.data_ptr()), static_cast<const Vec4*>(cos.data_ptr()),
        static_cast<const Vec4*>(sin.data_ptr()), static_cast<Vec8*>(out.data_ptr()));
    C10_HIP_CHECK(hipGetLastError());
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("try_rotate", &try_rotate);
}

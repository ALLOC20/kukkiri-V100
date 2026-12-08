#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Fast coalesced W8 -> FP16 dequantization using ninfer-v100xN's Volta FP16 magic-number identity:
// 0x6400 | u == (1024 + u) in IEEE fp16 for u in [0, 1023].
// Biasing signed int8 b by XOR 0x80 gives u = b + 128 in [0, 255], so (0x6400 | u) - 1152.0 == float(b).
__global__ void dequant_w8_to_fp16_kernel(
    const int8_t* __restrict__ W,   // [N, K] row-major
    const float* __restrict__ S,    // [N]
    half* __restrict__ Out,         // [N, K] row-major
    int N, int K
) {
    // Each thread processes 8 int8 elements (uint2 -> uint4) along K
    const int k8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int row = blockIdx.y;
    if (row >= N || k8 >= K) return;

    const half sc = __float2half(S[row]);
    const half2 sc2 = __half2half2(sc);
    const half2 bias2 = __float2half2_rn(1152.0f);

    if (k8 + 7 < K) {
        const uint2 raw = *reinterpret_cast<const uint2*>(&W[row * (int64_t)K + k8]);
        const uint32_t b0 = raw.x ^ 0x80808080u;
        const uint32_t b1 = raw.y ^ 0x80808080u;

        auto dec2 = [&](uint32_t u0, uint32_t u1) -> half2 {
            uint32_t packed = (0x6400u | (u0 & 0xFFu)) | ((0x6400u | (u1 & 0xFFu)) << 16);
            half2 h = *reinterpret_cast<const half2*>(&packed);
            return __hmul2(__hsub2(h, bias2), sc2);
        };

        uint4 out4;
        half2* o2 = reinterpret_cast<half2*>(&out4);
        o2[0] = dec2(b0, b0 >> 8);
        o2[1] = dec2(b0 >> 16, b0 >> 24);
        o2[2] = dec2(b1, b1 >> 8);
        o2[3] = dec2(b1 >> 16, b1 >> 24);
        *reinterpret_cast<uint4*>(&Out[row * (int64_t)K + k8]) = out4;
    } else {
        for (int x = 0; x < 8 && (k8 + x) < K; ++x) {
            Out[row * (int64_t)K + k8 + x] = __hmul(__int2half_rn(static_cast<int>(W[row * (int64_t)K + k8 + x])), sc);
        }
    }
}

torch::Tensor w8a16_linear_forward(
    torch::Tensor x,      // [M, K] float16
    torch::Tensor weight, // [N, K] int8
    torch::Tensor scale,  // [N] float32
    c10::optional<torch::Tensor> bias // [N] float16
) {
    TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16, "x must be CUDA float16");
    TORCH_CHECK(weight.is_cuda() && weight.dtype() == torch::kInt8, "weight must be CUDA int8");
    TORCH_CHECK(scale.is_cuda() && scale.dtype() == torch::kFloat32, "scale must be CUDA float32");
    int N = weight.size(0);
    int K = weight.size(1);

    auto w_fp16 = torch::empty({N, K}, x.options());
    if (N > 0 && K > 0) {
        dim3 block(128);
        dim3 grid(((K + 7) / 8 + 127) / 128, N);
        dequant_w8_to_fp16_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            weight.data_ptr<int8_t>(),
            scale.data_ptr<float>(),
            reinterpret_cast<half*>(w_fp16.data_ptr<at::Half>()),
            N, K
        );
    }
    if (bias.has_value()) {
        return torch::addmm(bias.value(), x, w_fp16.t());
    }
    return torch::mm(x, w_fp16.t());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &w8a16_linear_forward, "Volta fast W8->FP16 dequant + cuBLAS Linear");
}

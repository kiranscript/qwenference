#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int warp_size = 32;
constexpr int warps_per_block = 8;

__device__ float accumulate_pair(uint32_t packed, float first, float second, float sum) {
    const float low = __uint_as_float(packed << 16);
    const float high = __uint_as_float(packed & 0xffff0000u);
    return fmaf(high, second, fmaf(low, first, sum));
}

template <bool vectorized>
__global__ void bf16_matvec_kernel(
        const uint16_t* weights, const float* vector, float* output,
        int64_t rows, int64_t columns) {
    const int lane = threadIdx.x % warp_size;
    const int64_t row = int64_t(blockIdx.x) * warps_per_block + threadIdx.x / warp_size;
    if (row >= rows) {
        return;
    }

    const uint16_t* row_weights = weights + row * columns;
    float sum = 0.0f;
    if constexpr (vectorized) {
        const auto* packs = reinterpret_cast<const uint4*>(row_weights);
        const auto* inputs = reinterpret_cast<const float4*>(vector);
        float sum_y = 0.0f;
        float sum_z = 0.0f;
        float sum_w = 0.0f;
        for (int64_t index = lane; index < columns / 8; index += warp_size) {
            const uint4 packed = packs[index];
            const float4 first = inputs[index * 2];
            const float4 second = inputs[index * 2 + 1];
            sum = accumulate_pair(packed.x, first.x, first.y, sum);
            sum_y = accumulate_pair(packed.y, first.z, first.w, sum_y);
            sum_z = accumulate_pair(packed.z, second.x, second.y, sum_z);
            sum_w = accumulate_pair(packed.w, second.z, second.w, sum_w);
        }
        sum = (sum + sum_y) + (sum_z + sum_w);
    } else {
        for (int64_t index = lane; index < columns; index += warp_size) {
            const float weight = __uint_as_float(uint32_t(row_weights[index]) << 16);
            sum = fmaf(weight, vector[index], sum);
        }
    }
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        output[row] = sum;
    }
}

at::Tensor bf16_matvec(const at::Tensor& weights, const at::Tensor& vector) {
    TORCH_CHECK(weights.is_cuda() && weights.device() == vector.device(),
                "weights and vector must share a CUDA device");
    TORCH_CHECK(weights.scalar_type() == at::kBFloat16 && vector.scalar_type() == at::kFloat,
                "expected BF16 weights and a FP32 vector");
    TORCH_CHECK(weights.dim() == 2 && vector.dim() == 1 && weights.size(1) == vector.size(0),
                "expected matching matrix and vector shapes");
    TORCH_CHECK(weights.is_contiguous() && vector.is_contiguous(),
                "weights and vector must be contiguous");
    const c10::cuda::CUDAGuard guard(weights.device());
    const auto rows = weights.size(0);
    const auto columns = weights.size(1);
    if (columns == 0) {
        return at::zeros({rows}, vector.options());
    }

    auto result = at::empty({rows}, vector.options());
    if (rows == 0) {
        return result;
    }
    const auto* packed = reinterpret_cast<const uint16_t*>(weights.const_data_ptr<at::BFloat16>());
    const auto* input = vector.const_data_ptr<float>();
    const auto blocks = (rows + warps_per_block - 1) / warps_per_block;
    const auto stream = c10::cuda::getCurrentCUDAStream(weights.get_device());
    const bool aligned = reinterpret_cast<uintptr_t>(packed) % 16 == 0
                      && reinterpret_cast<uintptr_t>(input) % 16 == 0;
    if (columns % 8 == 0 && aligned) {
        bf16_matvec_kernel<true><<<blocks, warps_per_block * warp_size, 0, stream>>>(
            packed, input, result.mutable_data_ptr<float>(), rows, columns);
    } else {
        bf16_matvec_kernel<false><<<blocks, warps_per_block * warp_size, 0, stream>>>(
            packed, input, result.mutable_data_ptr<float>(), rows, columns);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

}  // namespace

TORCH_LIBRARY(qwenference, library) {
    library.def("bf16_matvec(Tensor weights, Tensor vector) -> Tensor");
}

TORCH_LIBRARY_IMPL(qwenference, CUDA, library) {
    library.impl("bf16_matvec", &bf16_matvec);
}

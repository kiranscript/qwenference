#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_runtime.h>
#include <cstdint>
#include <optional>

namespace {

constexpr int threads = 128;
constexpr int warp_size = 32;
constexpr int warps = threads / warp_size;

__device__ float warp_sum(float value) {
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__global__ void normalize_rows_kernel(
        const float* input, const float* weight, const float* gate,
        float* output, int64_t width, int64_t input_stride, int64_t gate_stride,
        float epsilon) {
    const int64_t row = blockIdx.x;
    const float* in = input + row * input_stride;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    __shared__ float partials[warps];
    __shared__ float inverse;

    float squared = 0.0f;
    for (int64_t col = threadIdx.x; col < width; col += threads) {
        squared = fmaf(in[col], in[col], squared);
    }
    squared = warp_sum(squared);
    if (lane == 0) {
        partials[warp] = squared;
    }
    __syncthreads();
    if (warp == 0) {
        const float total = warp_sum(lane < warps ? partials[lane] : 0.0f);
        if (lane == 0) {
            const float norm = weight ? total / static_cast<float>(width) : total;
            inverse = rsqrtf(norm + epsilon);
        }
    }
    __syncthreads();
    for (int64_t col = threadIdx.x; col < width; col += threads) {
        float value = in[col] * inverse;
        if (weight) {
            value *= weight[col];
        }
        if (gate) {
            const float z = gate[row * gate_stride + col];
            value *= z / (1.0f + expf(-z));
        }
        output[row * width + col] = value;
    }
}

at::Tensor normalize_rows(
        const at::Tensor& input, const std::optional<at::Tensor>& weight,
        const std::optional<at::Tensor>& gate, double epsilon) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kFloat,
                "normalization requires a CUDA FP32 input");
    TORCH_CHECK((input.dim() == 1 || input.dim() == 2) && input.stride(-1) == 1 &&
                input.size(-1) > 0, "expected contiguous nonempty rows");
    const auto width = input.size(-1);
    const auto rows = input.numel() / width;
    if (weight) {
        TORCH_CHECK(weight->device() == input.device() && weight->scalar_type() == at::kFloat &&
                    weight->dim() == 1 && weight->size(0) == width && weight->is_contiguous(),
                    "expected a contiguous FP32 normalization weight");
    }
    if (gate) {
        TORCH_CHECK(weight && gate->device() == input.device() &&
                    gate->scalar_type() == at::kFloat && gate->sizes() == input.sizes() &&
                    gate->stride(-1) == 1, "expected a FP32 RMS gate with matching shape");
    }

    const c10::cuda::CUDAGuard guard(input.device());
    auto result = at::empty(input.sizes(), input.options());
    if (rows == 0) {
        return result;
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    normalize_rows_kernel<<<rows, threads, 0, stream>>>(
        input.const_data_ptr<float>(), weight ? weight->const_data_ptr<float>() : nullptr,
        gate ? gate->const_data_ptr<float>() : nullptr, result.mutable_data_ptr<float>(),
        width, input.dim() == 2 ? input.stride(0) : width,
        gate && gate->dim() == 2 ? gate->stride(0) : width, static_cast<float>(epsilon));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(qwenference, library) {
    library.def("normalize_rows(Tensor input, Tensor? weight, Tensor? gate, float epsilon) -> Tensor");
}

TORCH_LIBRARY_IMPL(qwenference, CUDA, library) {
    library.impl("normalize_rows", &normalize_rows);
}

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {

constexpr int warp_size = 32;
constexpr int threads = 256;

__global__ void decode_attention_kernel(
        const float* queries, const __half* keys, const __half* values,
        const int64_t* position, float* scores, float* output,
        int64_t heads_per_kv, int64_t capacity, int64_t width) {
    const int64_t head = blockIdx.x;
    const int64_t kv_head = head / heads_per_kv;
    const int64_t length = max(int64_t{0}, min(*position, capacity - 1) + 1);
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float* query = queries + head * width;
    const __half* head_keys = keys + kv_head * capacity * width;
    const __half* head_values = values + kv_head * capacity * width;
    float* head_scores = scores + head * capacity;
    const float scale = rsqrtf(static_cast<float>(width));

    for (int64_t token = warp; token < length; token += threads / warp_size) {
        float dot = 0.0f;
        for (int64_t dim = lane; dim < width; dim += warp_size) {
            dot = fmaf(query[dim], __half2float(head_keys[token * width + dim]), dot);
        }
        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            dot += __shfl_down_sync(0xffffffffu, dot, offset);
        }
        if (lane == 0) {
            head_scores[token] = dot * scale;
        }
    }
    __syncthreads();

    // The target depth is tg128. This linear pass keeps the softmax stable
    // and never touches the inactive tail of the cache.
    __shared__ float inverse_sum;
    if (threadIdx.x == 0) {
        float maximum = -CUDART_INF_F;
        for (int64_t token = 0; token < length; ++token) {
            maximum = fmaxf(maximum, head_scores[token]);
        }
        float total = 0.0f;
        for (int64_t token = 0; token < length; ++token) {
            const float mass = expf(head_scores[token] - maximum);
            head_scores[token] = mass;
            total += mass;
        }
        inverse_sum = length == 0 ? 0.0f : 1.0f / total;
    }
    __syncthreads();
    for (int64_t dim = threadIdx.x; dim < width; dim += threads) {
        float mixed = 0.0f;
        for (int64_t token = 0; token < length; ++token) {
            mixed = fmaf(head_scores[token], __half2float(head_values[token * width + dim]), mixed);
        }
        output[head * width + dim] = mixed * inverse_sum;
    }
}

at::Tensor decode_attention(
        const at::Tensor& query, const at::Tensor& keys,
        const at::Tensor& values, const at::Tensor& position) {
    TORCH_CHECK(query.is_cuda() && query.device() == keys.device() &&
                query.device() == values.device() && query.device() == position.device(),
                "query, KV cache and position must share a CUDA device");
    TORCH_CHECK(query.scalar_type() == at::kFloat && keys.scalar_type() == at::kHalf &&
                values.scalar_type() == at::kHalf && position.scalar_type() == at::kLong,
                "expected a FP32 query, F16 KV cache and int64 position");
    TORCH_CHECK(query.dim() == 2 && keys.dim() == 3 && keys.sizes() == values.sizes() &&
                keys.size(0) > 0 && keys.size(1) > 0 && keys.size(2) > 0 &&
                query.size(0) > 0 && query.size(0) % keys.size(0) == 0 &&
                query.size(1) == keys.size(2) && position.numel() == 1,
                "incompatible grouped query, KV cache or position shapes");
    TORCH_CHECK(query.is_contiguous() && keys.is_contiguous() && values.is_contiguous() &&
                position.is_contiguous(), "query, KV cache and position must be contiguous");
    const c10::cuda::CUDAGuard guard(query.device());
    const auto heads = query.size(0);
    auto scores = at::empty({heads, keys.size(1)}, query.options());
    auto result = at::empty_like(query);
    const auto stream = c10::cuda::getCurrentCUDAStream(query.get_device());
    decode_attention_kernel<<<heads, threads, 0, stream>>>(
        query.const_data_ptr<float>(),
        reinterpret_cast<const __half*>(keys.const_data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(values.const_data_ptr<at::Half>()),
        position.const_data_ptr<int64_t>(), scores.mutable_data_ptr<float>(),
        result.mutable_data_ptr<float>(), heads / keys.size(0), keys.size(1), keys.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return result;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(qwenference, library) {
    library.def("decode_attention(Tensor query, Tensor keys, Tensor values, Tensor position) -> Tensor");
}

TORCH_LIBRARY_IMPL(qwenference, CUDA, library) {
    library.impl("decode_attention", &decode_attention);
}

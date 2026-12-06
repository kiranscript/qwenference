#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace {
using namespace c10::cuda;

__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ float acc_pair(uint32_t p, float a, float b, float s) {
    return fmaf(__uint_as_float(p & 0xffff0000u), b, fmaf(__uint_as_float(p << 16), a, s));
}

template <bool vec>
__global__ void bf16_matvec_kernel(
        const uint16_t* w, const float* x, float* out, int64_t rows, int64_t cols) {
    int lane = threadIdx.x & 31;
    int64_t row = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const uint16_t* rw = w + row * cols;
    float s0 = 0.0f;
    if constexpr (vec) {
        auto* pks = reinterpret_cast<const uint4*>(rw);
        auto* ins = reinterpret_cast<const float4*>(x);
        float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int64_t i = lane; i < cols / 8; i += 32) {
            uint4 p = pks[i];
            float4 a = ins[i * 2], b = ins[i * 2 + 1];
            s0 = acc_pair(p.x, a.x, a.y, s0);
            s1 = acc_pair(p.y, a.z, a.w, s1);
            s2 = acc_pair(p.z, b.x, b.y, s2);
            s3 = acc_pair(p.w, b.z, b.w, s3);
        }
        s0 = (s0 + s1) + (s2 + s3);
    } else {
        for (int64_t i = lane; i < cols; i += 32)
            s0 = fmaf(__uint_as_float(uint32_t(rw[i]) << 16), x[i], s0);
    }
    s0 = warp_sum(s0);
    if (lane == 0) out[row] = s0;
}

__global__ void decode_attention_kernel(
        const float* q_all, const __half* k_all, const __half* v_all,
        const int64_t* pos, float* sc_all, float* out,
        int64_t h_per_kv, int64_t cap, int64_t width) {
    int64_t head = blockIdx.x, kv = (head / h_per_kv) * cap * width;
    int64_t len = max(int64_t{0}, min(*pos, cap - 1) + 1);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float* q = q_all + head * width;
    float *sc = sc_all + head * cap, scale = rsqrtf(float(width));
    for (int64_t t = warp; t < len; t += 8) {
        float dot = 0.0f;
        for (int64_t d = lane; d < width; d += 32)
            dot = fmaf(q[d], __half2float(k_all[kv + t * width + d]), dot);
        dot = warp_sum(dot);
        if (lane == 0) sc[t] = dot * scale;
    }
    __syncthreads();
    __shared__ float inv;
    if (threadIdx.x == 0) {
        float hi = -CUDART_INF_F, tot = 0.0f;
        for (int64_t t = 0; t < len; ++t) hi = fmaxf(hi, sc[t]);
        for (int64_t t = 0; t < len; ++t) tot += (sc[t] = expf(sc[t] - hi));
        inv = len ? 1.0f / tot : 0.0f;
    }
    __syncthreads();
    for (int64_t d = threadIdx.x; d < width; d += 256) {
        float acc = 0.0f;
        for (int64_t t = 0; t < len; ++t)
            acc = fmaf(sc[t], __half2float(v_all[kv + t * width + d]), acc);
        out[head * width + d] = acc * inv;
    }
}

__global__ void normalize_rows_kernel(
        const float* x_all, const float* w, const float* g, float* out,
        int64_t width, int64_t x_st, int64_t g_st, float eps) {
    int64_t row = blockIdx.x;
    const float* x = x_all + row * x_st;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __shared__ float parts[4], inv;
    float sq = 0.0f;
    for (int64_t c = threadIdx.x; c < width; c += 128) sq = fmaf(x[c], x[c], sq);
    sq = warp_sum(sq);
    if (lane == 0) parts[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum(lane < 4 ? parts[lane] : 0.0f);
        if (lane == 0) inv = rsqrtf((w ? tot / float(width) : tot) + eps);
    }
    __syncthreads();
    for (int64_t c = threadIdx.x; c < width; c += 128) {
        float v = x[c] * inv * (w ? w[c] : 1.0f);
        if (g) {
            float z = g[row * g_st + c];
            v *= z / (1.0f + expf(-z));
        }
        out[row * width + c] = v;
    }
}

at::Tensor bf16_matvec(const at::Tensor& w, const at::Tensor& x) {
    TORCH_CHECK(w.is_cuda() && w.device() == x.device() && w.scalar_type() == at::kBFloat16 &&
                x.scalar_type() == at::kFloat && w.dim() == 2 && x.dim() == 1 &&
                w.size(1) == x.size(0) && w.is_contiguous() && x.is_contiguous());
    CUDAGuard guard(w.device());
    auto rows = w.size(0), cols = w.size(1);
    auto out = cols ? at::empty({rows}, x.options()) : at::zeros({rows}, x.options());
    if (!rows || !cols) return out;
    auto* pw = reinterpret_cast<const uint16_t*>(w.const_data_ptr<at::BFloat16>());
    auto* px = x.const_data_ptr<float>();
    auto s = getCurrentCUDAStream(w.get_device());
    bool vec = !(cols & 7) && !((reinterpret_cast<uintptr_t>(pw) | reinterpret_cast<uintptr_t>(px)) & 15);
    if (vec) bf16_matvec_kernel<true><<<(rows + 7) / 8, 256, 0, s>>>(pw, px, out.mutable_data_ptr<float>(), rows, cols);
    else bf16_matvec_kernel<false><<<(rows + 7) / 8, 256, 0, s>>>(pw, px, out.mutable_data_ptr<float>(), rows, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor decode_attention(
        const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& pos) {
    TORCH_CHECK(q.is_cuda() && q.device() == k.device() && q.device() == v.device() && q.device() == pos.device() &&
                q.scalar_type() == at::kFloat && k.scalar_type() == at::kHalf && v.scalar_type() == at::kHalf &&
                pos.scalar_type() == at::kLong && q.dim() == 2 && k.dim() == 3 && k.sizes() == v.sizes() &&
                q.size(0) > 0 && k.size(0) > 0 && k.size(1) > 0 && k.size(2) > 0 && q.size(0) % k.size(0) == 0 &&
                q.size(1) == k.size(2) && pos.numel() == 1 && q.is_contiguous() && k.is_contiguous() &&
                v.is_contiguous() && pos.is_contiguous());
    CUDAGuard guard(q.device());
    auto h = q.size(0);
    auto scores = at::empty({h, k.size(1)}, q.options()), out = at::empty_like(q);
    decode_attention_kernel<<<h, 256, 0, getCurrentCUDAStream(q.get_device())>>>(
        q.const_data_ptr<float>(), reinterpret_cast<const __half*>(k.const_data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v.const_data_ptr<at::Half>()), pos.const_data_ptr<int64_t>(),
        scores.mutable_data_ptr<float>(), out.mutable_data_ptr<float>(), h / k.size(0), k.size(1), k.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor normalize_rows(
        const at::Tensor& x, const std::optional<at::Tensor>& w,
        const std::optional<at::Tensor>& g, double eps) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && (x.dim() == 1 || x.dim() == 2) &&
                x.stride(-1) == 1 && x.size(-1) > 0);
    auto width = x.size(-1), rows = x.numel() / width;
    if (w) TORCH_CHECK(w->device() == x.device() && w->scalar_type() == at::kFloat && w->dim() == 1 &&
                       w->size(0) == width && w->is_contiguous());
    if (g) TORCH_CHECK(w && g->device() == x.device() && g->scalar_type() == at::kFloat &&
                       g->sizes() == x.sizes() && g->stride(-1) == 1);
    CUDAGuard guard(x.device());
    auto out = at::empty(x.sizes(), x.options());
    if (!rows) return out;
    normalize_rows_kernel<<<rows, 128, 0, getCurrentCUDAStream(x.get_device())>>>(
        x.const_data_ptr<float>(), w ? w->const_data_ptr<float>() : nullptr,
        g ? g->const_data_ptr<float>() : nullptr, out.mutable_data_ptr<float>(), width,
        x.dim() == 2 ? x.stride(0) : width, g && g->dim() == 2 ? g->stride(0) : width, float(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}  // namespace

TORCH_LIBRARY(qwenference, m) {
    m.def("bf16_matvec", bf16_matvec);
    m.def("decode_attention", decode_attention);
    m.def("normalize_rows", normalize_rows);
}

// Instance-scoped SM103 Blackwell Fused MoE Router.
//
// Accelerates all 63 MoE layers' critical-path routing ([M, 8192] x [8192, 256] BF16 -> FP32
// logits -> Sigmoid + Bias + Deterministic Top-8 + Renorm -> out_idx[pad, 8], out_w[pad, 8]):
// - Strided-batched Split-K (16x / 8x / 4x) cuBLASLt with live per-bucket SM103 auto-tuning
//   and zero weight duplication (raw row-major [8192, 256] BF16).
// - Blackwell PDL (Programmatic Dependent Launch) overlapping Split-K GEMM tail with fused
//   Split-K reduction + Sigmoid + Bias + exact 64-bit bitonic / 24-bit REDUX Top-8 sort.
// - Zero process-global mutable state; all cuBLASLt handles and plans live on ErgoRouter and
//   are released cleanly in close() / ~ErgoRouter().

#include <torch/extension.h>
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

namespace {

constexpr size_t kWorkspaceBytes = 32u << 20;
constexpr size_t kFallbackWorkspaceBytes = 1u << 20;
constexpr unsigned kFullMask = 0xffffffffu;

inline void check_blas(cublasStatus_t status) {
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, "ErgoRouter cuBLAS status ", int(status));
}

// Ordered IEEE-754 FP32 score key for exact deterministic tie-break favoring lower expert ID.
__device__ __forceinline__ unsigned ordered_score(float value) {
    unsigned bits = __float_as_uint(value == 0.f ? 0.f : value);
    return bits ^ ((static_cast<int>(bits) < 0) ? 0xffffffffu : 0x80000000u);
}

using Key = unsigned long long;

__device__ __forceinline__ Key make_key(float value, int id) {
    return (static_cast<Key>(ordered_score(value)) << 32) | static_cast<unsigned>(255 - id);
}

template <int Delta>
__device__ __forceinline__ Key exchange(Key v, bool low) {
    Key other = __shfl_xor_sync(kFullMask, v, Delta);
    return low ? min(v, other) : max(v, other);
}

__device__ __forceinline__ Key sort_octet(Key v, int t) {
    v = exchange<1>(v, (t ^ (t >> 1)) & 1);
    v = exchange<2>(v, (t ^ (t >> 1)) & 2);
    v = exchange<1>(v, (t ^ (t >> 2)) & 1);
    v = exchange<4>(v, t & 4);
    v = exchange<2>(v, t & 2);
    return exchange<1>(v, t & 1);
}

__device__ __forceinline__ Key bitonic_octet(Key v, int t) {
    v = exchange<4>(v, t & 4);
    v = exchange<2>(v, t & 2);
    return exchange<1>(v, t & 1);
}

__device__ __forceinline__ Key merge_four(Key v, int t) {
    v = max(v, __shfl_xor_sync(kFullMask, v, 15));
    v = bitonic_octet(v, t);
    v = max(v, __shfl_xor_sync(kFullMask, v, 23));
    return bitonic_octet(v, t);
}

// 256-thread/CTA exact Split-K reduce + Sigmoid + Bias + 64-bit Bitonic Top-8 + Renorm.
template <int Parts, bool PDL = false>
__global__ void ergo_route_bitonic_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int64_t* __restrict__ idx,
    float* __restrict__ weights,
    int m,
    float scale
) {
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31;
    if (row >= m) {
        if (t < 8) {
            idx[static_cast<int64_t>(row) * 8 + t] = -1;
            weights[static_cast<int64_t>(row) * 8 + t] = 0.0f;
        }
        return;
    }
    __shared__ Key winners[64];
    __shared__ float scores[256];
    const float correction = bias[t];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    float logit = 0.0f;
    #pragma unroll
    for (int i = 0; i < Parts; ++i) {
        logit += logits[(static_cast<int64_t>(i) * m + row) * 256 + t];
    }
    const float s = 1.0f / (1.0f + __expf(-logit));
    scores[t] = s;
    Key v = merge_four(sort_octet(make_key(s + correction, t), lane), lane);
    if (lane < 8) winners[(t >> 5) * 8 + lane] = v;
    __syncthreads();
    if (t < 32) {
        v = max(winners[t], winners[32 + (t ^ 7)]);
        v = merge_four(bitonic_octet(v, t), t);
        const int id = 255 - static_cast<int>(static_cast<unsigned>(v));
        const float w = scores[id];
        float total = w;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            total += __shfl_xor_sync(kFullMask, total, d);
        }
        if (t < 8) {
            idx[static_cast<int64_t>(row) * 8 + t] = id;
            weights[static_cast<int64_t>(row) * 8 + t] = (w / (total + 1e-20f)) * scale;
        }
    }
}

// Fallback exact wide-range selector when top-8 scores span > 2^24 ULPs.
__device__ __noinline__ int wide_winner(const float* scores, const float* bias, int lane) {
    unsigned values[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int id = i * 32 + lane;
        values[i] = ordered_score(scores[id] + bias[id]);
    }
    int selected = 0;
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        unsigned best = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) best = max(best, values[i]);
        best = __reduce_max_sync(kFullMask, best);
        int id = 256;
        #pragma unroll
        for (int i = 7; i >= 0; --i) {
            if (values[i] == best) id = i * 32 + lane;
        }
        id = __reduce_min_sync(kFullMask, id);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i * 32 + lane == id) values[i] = 0;
        }
        if (lane == k) selected = id;
    }
    return selected;
}

// 4-warp/CTA (1 warp per token) REDUX-accelerated Split-K reduce + Top-8 + Renorm for large M.
template <int Parts, int Rows, bool PDL = false>
__global__ void ergo_route_warp_redux_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int64_t* __restrict__ idx,
    float* __restrict__ weights,
    int m,
    int pad,
    float scale
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * Rows + warp;
    if (row >= pad) return;
    if (row >= m) {
        if (lane < 8) {
            idx[static_cast<int64_t>(row) * 8 + lane] = -1;
            weights[static_cast<int64_t>(row) * 8 + lane] = 0.0f;
        }
        return;
    }
    __shared__ __align__(16) float scores[Rows][256];
    unsigned keys[8];
    unsigned high = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int expert = i * 128 + lane * 4;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int j = 0; j < Parts; ++j) {
            const float4 v = *reinterpret_cast<const float4*>(logits + (static_cast<int64_t>(j) * m + row) * 256 + expert);
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        const float4 s = make_float4(
            1.0f / (1.0f + __expf(-sum.x)),
            1.0f / (1.0f + __expf(-sum.y)),
            1.0f / (1.0f + __expf(-sum.z)),
            1.0f / (1.0f + __expf(-sum.w))
        );
        *reinterpret_cast<float4*>(&scores[warp][expert]) = s;
        const float4 b = *reinterpret_cast<const float4*>(bias + expert);
        keys[i * 4 + 0] = ordered_score(s.x + b.x);
        keys[i * 4 + 1] = ordered_score(s.y + b.y);
        keys[i * 4 + 2] = ordered_score(s.z + b.z);
        keys[i * 4 + 3] = ordered_score(s.w + b.w);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) high = max(high, keys[i]);
    high = __reduce_max_sync(kFullMask, high);
    const unsigned base = (high > 0x00fffffeu) ? (high - 0x00fffffeu) : 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int id = (i / 4) * 128 + lane * 4 + (i % 4);
        keys[i] = (keys[i] >= base) ? (((keys[i] - base + 1u) << 8) | static_cast<unsigned>(255 - id)) : 0u;
    }
    unsigned best = 0;
    int selected = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        best = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) best = max(best, keys[i]);
        best = __reduce_max_sync(kFullMask, best);
        if (lane == k) selected = 255 - static_cast<int>(best & 255u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (keys[i] == best) keys[i] = 0u;
        }
    }
    __syncwarp();
    if (!best) selected = wide_winner(scores[warp], bias, lane);
    const float w = scores[warp][selected];
    float total = w;
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) total += __shfl_xor_sync(kFullMask, total, d);
    if (lane < 8) {
        idx[static_cast<int64_t>(row) * 8 + lane] = selected;
        weights[static_cast<int64_t>(row) * 8 + lane] = (w / (total + 1e-20f)) * scale;
    }
}

struct RoutePlan {
    cublasLtMatrixLayout_t a{};
    cublasLtMatrixLayout_t b{};
    cublasLtMatrixLayout_t c{};
    cublasLtMatmulAlgo_t algo{};
    int parts = 1;
    size_t workspace_size = 0;
    bool valid = false;

    void destroy() noexcept {
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        a = b = c = nullptr;
        valid = false;
    }
};

static int choose_parts(int m) {
    if (m <= 144) return 16;
    if (m <= 384) return 8;
    return 4;
}

}  // namespace

class ErgoSm103Router {
public:
    ErgoSm103Router(int dev, int max_m) : dev_(dev), capacity_(max_m) {
        c10::cuda::CUDAGuard guard(dev_);
        check_blas(cublasCreate(&classic_));
        check_blas(cublasLtCreate(&lt_));
        check_blas(cublasLtMatmulDescCreate(&op_, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        check_blas(cublasLtMatmulPreferenceCreate(&pref_));
        size_t ws_lim = kWorkspaceBytes;
        check_blas(cublasLtMatmulPreferenceSetAttribute(
            pref_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)
        ));
        // Reserve scratch for largest Split-K plane buffer + cuBLASLt workspace.
        const size_t max_planes = std::max<size_t>(
            std::max<size_t>(static_cast<size_t>(max_m) * 4u, static_cast<size_t>(std::min(max_m, 384)) * 8u),
            static_cast<size_t>(std::min(max_m, 144)) * 16u
        );
        scratch_bytes_ = max_planes * 256u * sizeof(float) + kWorkspaceBytes;

        // Pre-tune standard Ergo TP=8 local token buckets so CUDA Graph capture has zero tuning overhead.
        static constexpr int kBuckets[] = {
            1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 27, 32, 36, 48, 54, 64, 72,
            96, 108, 128, 144, 180, 216, 256, 288, 384, 512, 768, 1024, 2048,
        };
        auto opts_bf16 = torch::TensorOptions().device(torch::kCUDA, dev_).dtype(torch::kBFloat16);
        auto opts_u8 = torch::TensorOptions().device(torch::kCUDA, dev_).dtype(torch::kUInt8);
        int tune_max_m = 0;
        for (int bm : kBuckets) {
            if (bm <= max_m) tune_max_m = std::max(tune_max_m, bm);
        }
        if (tune_max_m > 0) {
            auto dummy_x = torch::empty({tune_max_m, 8192}, opts_bf16);
            auto dummy_g = torch::empty({8192, 256}, opts_bf16);
            auto dummy_sc = torch::empty({static_cast<int64_t>(scratch_bytes_)}, opts_u8);
            cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_).stream();
            for (int bm : kBuckets) {
                if (bm <= max_m) {
                    build_plan_locked(bm, dummy_x.data_ptr(), dummy_g.data_ptr(), dummy_sc.data_ptr(), stream, true);
                }
            }
            cudaStreamSynchronize(stream);
        }
    }

    ErgoSm103Router(const ErgoSm103Router&) = delete;
    ErgoSm103Router& operator=(const ErgoSm103Router&) = delete;

    ~ErgoSm103Router() {
        close();
    }

    void close() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : plans_) {
            kv.second.destroy();
        }
        plans_.clear();
        if (pref_) { cublasLtMatmulPreferenceDestroy(pref_); pref_ = nullptr; }
        if (op_) { cublasLtMatmulDescDestroy(op_); op_ = nullptr; }
        if (lt_) { cublasLtDestroy(lt_); lt_ = nullptr; }
        if (classic_) { cublasDestroy(classic_); classic_ = nullptr; }
    }

    int64_t scratch_bytes() const noexcept {
        return static_cast<int64_t>(scratch_bytes_);
    }

    void run(
        const at::Tensor& x,
        const at::Tensor& gate,
        const at::Tensor& bias,
        const at::Tensor& scratch,
        const at::Tensor& idx,
        const at::Tensor& w,
        double scale
    ) {
        c10::cuda::CUDAGuard guard(x.device());
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
        const int m = static_cast<int>(x.size(0));
        const int pad = static_cast<int>(idx.size(0));
        TORCH_CHECK(m <= capacity_ && pad >= m, "ErgoSm103Router row capacity exceeded");
        if (pad <= 0) return;

        const float alpha = 1.0f;
        const float beta = 0.0f;
        float* l_ptr = reinterpret_cast<float*>(scratch.data_ptr());
        int parts = 1;

        if (m > 0) {
            const RoutePlan* plan = get_or_build_plan(m, x.data_ptr(), gate.data_ptr(), scratch.data_ptr(), stream);
            if (plan && plan->valid) {
                parts = plan->parts;
                void* ws = plan->workspace_size ? reinterpret_cast<void*>(l_ptr + static_cast<size_t>(parts) * m * 256u) : nullptr;
                check_blas(cublasLtMatmul(
                    lt_, op_, &alpha,
                    gate.data_ptr(), plan->a,
                    x.data_ptr(), plan->b,
                    &beta,
                    l_ptr, plan->c,
                    l_ptr, plan->c,
                    &plan->algo,
                    ws, plan->workspace_size,
                    stream
                ));
            } else {
                parts = 1;
                check_blas(cublasSetStream(classic_, stream));
                check_blas(cublasSetWorkspace(classic_, l_ptr + static_cast<size_t>(m) * 256u, kFallbackWorkspaceBytes));
                check_blas(cublasGemmEx(
                    classic_, CUBLAS_OP_N, CUBLAS_OP_N,
                    256, m, 8192,
                    &alpha,
                    gate.data_ptr(), CUDA_R_16BF, 256,
                    x.data_ptr(), CUDA_R_16BF, 8192,
                    &beta,
                    l_ptr, CUDA_R_32F, 256,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ));
            }
        }

        const float* b_ptr = bias.data_ptr<float>();
        int64_t* oi_ptr = idx.data_ptr<int64_t>();
        float* ow_ptr = w.data_ptr<float>();
        const float sc_f = static_cast<float>(scale);

        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;

        if (parts == 4) {
            cfg.gridDim = dim3((pad + 3) / 4);
            cfg.blockDim = dim3(128);
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ergo_route_warp_redux_kernel<4, 4, true>, l_ptr, b_ptr, oi_ptr, ow_ptr, m, pad, sc_f));
        } else if (parts == 8) {
            cfg.gridDim = dim3(pad);
            cfg.blockDim = dim3(256);
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ergo_route_bitonic_kernel<8, true>, l_ptr, b_ptr, oi_ptr, ow_ptr, m, sc_f));
        } else if (parts == 16) {
            cfg.gridDim = dim3(pad);
            cfg.blockDim = dim3(256);
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ergo_route_bitonic_kernel<16, true>, l_ptr, b_ptr, oi_ptr, ow_ptr, m, sc_f));
        } else {
            ergo_route_bitonic_kernel<1, false><<<pad, 256, 0, stream>>>(l_ptr, b_ptr, oi_ptr, ow_ptr, m, sc_f);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

private:
    int dev_ = 0;
    int capacity_ = 0;
    size_t scratch_bytes_ = 0;
    cublasHandle_t classic_ = nullptr;
    cublasLtHandle_t lt_ = nullptr;
    cublasLtMatmulDesc_t op_ = nullptr;
    cublasLtMatmulPreference_t pref_ = nullptr;
    std::mutex mu_;
    std::map<int, RoutePlan> plans_;

    const RoutePlan* get_or_build_plan(int m, const void* x_ptr, const void* g_ptr, void* sc_ptr, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = plans_.find(m);
        if (it != plans_.end()) return &it->second;
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap);
        const bool can_time = (cap == cudaStreamCaptureStatusNone);
        return build_plan_locked(m, x_ptr, g_ptr, sc_ptr, stream, can_time);
    }

    const RoutePlan* build_plan_locked(int m, const void* x_ptr, const void* g_ptr, void* sc_ptr, cudaStream_t stream, bool can_time) {
        RoutePlan& p = plans_[m];
        p.parts = choose_parts(m);
        const int k = 8192 / p.parts;
        if (cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, 256, k, 256) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, 8192) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&p.c, CUDA_R_32F, 256, m, 256) != CUBLAS_STATUS_SUCCESS) {
            p.destroy();
            return &p;
        }
        auto set_batch = [&](cublasLtMatrixLayout_t l, int64_t stride) -> bool {
            return cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &p.parts, sizeof(p.parts)) == CUBLAS_STATUS_SUCCESS &&
                   cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)) == CUBLAS_STATUS_SUCCESS;
        };
        if (!set_batch(p.a, 256LL * k) || !set_batch(p.b, k) || !set_batch(p.c, static_cast<int64_t>(m) * 256LL)) {
            p.destroy();
            return &p;
        }

        constexpr int kMaxChoices = 16;
        cublasLtMatmulHeuristicResult_t choices[kMaxChoices];
        int found = 0;
        if (cublasLtMatmulAlgoGetHeuristic(lt_, op_, p.a, p.b, p.c, p.c, pref_, kMaxChoices, choices, &found) != CUBLAS_STATUS_SUCCESS || found <= 0) {
            p.destroy();
            return &p;
        }

        int best_idx = 0;
        const size_t plane_bytes = static_cast<size_t>(p.parts) * m * 256u * sizeof(float);
        if (can_time && found > 1 && x_ptr != nullptr && g_ptr != nullptr && sc_ptr != nullptr) {
            const float alpha = 1.0f, beta = 0.0f;
            float* l_ptr = reinterpret_cast<float*>(sc_ptr);
            void* ws_base = reinterpret_cast<uint8_t*>(sc_ptr) + plane_bytes;
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            float best_ms = 1e30f;
            const int eval_n = std::min(found, 10);
            for (int i = 0; i < eval_n; ++i) {
                if (choices[i].state != CUBLAS_STATUS_SUCCESS || choices[i].workspaceSize > kWorkspaceBytes) continue;
                void* ws = choices[i].workspaceSize ? ws_base : nullptr;
                if (cublasLtMatmul(lt_, op_, &alpha, g_ptr, p.a, x_ptr, p.b, &beta, l_ptr, p.c, l_ptr, p.c,
                                   &choices[i].algo, ws, choices[i].workspaceSize, stream) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cublasLtMatmul(lt_, op_, &alpha, g_ptr, p.a, x_ptr, p.b, &beta, l_ptr, p.c, l_ptr, p.c,
                               &choices[i].algo, ws, choices[i].workspaceSize, stream);
                cudaEventRecord(ev0, stream);
                for (int r = 0; r < 6; ++r) {
                    cublasLtMatmul(lt_, op_, &alpha, g_ptr, p.a, x_ptr, p.b, &beta, l_ptr, p.c, l_ptr, p.c,
                                   &choices[i].algo, ws, choices[i].workspaceSize, stream);
                }
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float ms = 1e30f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) {
                    best_ms = ms;
                    best_idx = i;
                }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }

        if (choices[best_idx].state != CUBLAS_STATUS_SUCCESS || choices[best_idx].workspaceSize > kWorkspaceBytes) {
            p.destroy();
            return &p;
        }
        p.algo = choices[best_idx].algo;
        p.workspace_size = choices[best_idx].workspaceSize;
        p.valid = true;
        return &p;
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<ErgoSm103Router>(m, "ErgoSm103Router")
        .def(pybind11::init<int, int>())
        .def("close", &ErgoSm103Router::close)
        .def("scratch_bytes", &ErgoSm103Router::scratch_bytes)
        .def("run", &ErgoSm103Router::run);
}

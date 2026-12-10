// Instance-scoped SM100/SM103 Static-Workspace cuBLASLt Auto-Tuned Linear Cache for Amazon Ergo.
//
// Zero process-global mutable state: each ErgoLtCache instance owns its fixed 32 MiB CUDA workspace
// and per-shape cublasLtMatmulAlgo_t plan table, releasing all resources cleanly on close()/~ErgoLtCache().
// Address-stable workspace guarantees 100% CUDA Graph capturability while unlocking Split-K SM103
// Tensor Core algorithms for rectangular QKV/WO/Shared/DSpark/LM-head projections.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace {

constexpr size_t kStaticWorkspaceBytes = 32ull * 1024ull * 1024ull;

struct ShapeKey {
    int dev;
    int mode;  // 0 = BF16->BF16, 1 = BF16->FP32, 2 = FP8_rowwise->BF16
    int64_t M;
    int64_t N;
    int64_t K;

    bool operator==(const ShapeKey& o) const {
        return dev == o.dev && mode == o.mode && M == o.M && N == o.N && K == o.K;
    }
};

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& k) const {
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(static_cast<uint64_t>(k.dev));
        mix(static_cast<uint64_t>(k.mode));
        mix(static_cast<uint64_t>(k.M));
        mix(static_cast<uint64_t>(k.N));
        mix(static_cast<uint64_t>(k.K));
        return static_cast<size_t>(h);
    }
};

struct CachedPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t ws_bytes = 0;
    bool valid = false;

    void destroy() noexcept {
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
        c_desc = b_desc = a_desc = nullptr;
        op_desc = nullptr;
        valid = false;
    }
};

static bool init_descs_bf16(CachedPlan& p, int64_t M, int64_t N, int64_t K, bool out_f32) {
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    if (cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS) return false;
    cudaDataType_t out_dt = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
    if (cublasLtMatrixLayoutCreate(&p.c_desc, out_dt, N, M, N) != CUBLAS_STATUS_SUCCESS) return false;
    return true;
}

static bool init_descs_bf16_splitk(CachedPlan& p, int64_t M, int64_t N, int64_t K, int splits, bool out_bf16 = false) {
    if (splits <= 1 || (K % splits) != 0) return false;
    const int64_t subk = K / splits;
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    // Zero-weight-duplication strided batched Split-K: col-major [subk, N] with ld=K, batch stride=subk.
    if (cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, subk, N, K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, subk, M, K) != CUBLAS_STATUS_SUCCESS) return false;
    cudaDataType_t out_dt = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    if (cublasLtMatrixLayoutCreate(&p.c_desc, out_dt, N, M, N) != CUBLAS_STATUS_SUCCESS) return false;
    const int64_t stride_a = subk;
    const int64_t stride_b = subk;
    const int64_t stride_c = M * N;
    auto set_batch = [&](cublasLtMatrixLayout_t layout, int64_t stride) -> bool {
        return cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &splits, sizeof(splits)) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)) == CUBLAS_STATUS_SUCCESS;
    };
    if (!set_batch(p.a_desc, stride_a) || !set_batch(p.b_desc, stride_b) || !set_batch(p.c_desc, stride_c)) {
        return false;
    }
    return true;
}

static bool init_descs_bf16_batched(CachedPlan& p, int64_t M, int64_t N, int64_t K, int axis_code, int batches) {
    // axis_code: 1 = N-batched (disjoint output cols), 2 = M-batched (disjoint output rows); single-launch BF16!
    if (batches <= 1 || (axis_code != 1 && axis_code != 2)) return false;
    if (axis_code == 1 && (N % batches) != 0) return false;
    if (axis_code == 2 && (M % batches) != 0) return false;
    const int64_t rows = (axis_code == 2) ? (M / batches) : M;
    const int64_t cols = (axis_code == 1) ? (N / batches) : N;
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    if (cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_16BF, K, cols, K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_16BF, K, rows, K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_16BF, cols, rows, N) != CUBLAS_STATUS_SUCCESS) return false;
    const int64_t stride_a = (axis_code == 1) ? (cols * K) : 0;
    const int64_t stride_b = (axis_code == 2) ? (rows * K) : 0;
    const int64_t stride_c = (axis_code == 1) ? cols : (rows * N);
    auto set_batch = [&](cublasLtMatrixLayout_t layout, int64_t stride) -> bool {
        return cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batches, sizeof(batches)) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride)) == CUBLAS_STATUS_SUCCESS;
    };
    if (!set_batch(p.a_desc, stride_a) || !set_batch(p.b_desc, stride_b) || !set_batch(p.c_desc, stride_c)) {
        return false;
    }
    return true;
}

static bool init_descs_fp8(CachedPlan& p, int64_t M, int64_t N, int64_t K) {
    cublasOperation_t transA = CUBLAS_OP_T;
    cublasOperation_t transB = CUBLAS_OP_N;
    if (cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    if (cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) return false;
    return true;
}

}  // namespace

class ErgoLtCache {
public:
    explicit ErgoLtCache(int dev) : dev_(dev) {
        int prev_dev = -1;
        cudaGetDevice(&prev_dev);
        if (prev_dev != dev_) cudaSetDevice(dev_);
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, kStaticWorkspaceBytes) == cudaSuccess) {
            ws_ptr_ = ptr;
            ws_cap_ = kStaticWorkspaceBytes;
        }
        if (prev_dev >= 0 && prev_dev != dev_) cudaSetDevice(prev_dev);
    }

    ErgoLtCache(const ErgoLtCache&) = delete;
    ErgoLtCache& operator=(const ErgoLtCache&) = delete;

    ~ErgoLtCache() {
        close();
    }

    void close() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : plans_) {
            kv.second.destroy();
        }
        plans_.clear();
        if (ws_ptr_ != nullptr) {
            int prev_dev = -1;
            cudaGetDevice(&prev_dev);
            if (prev_dev != dev_) cudaSetDevice(dev_);
            cudaFree(ws_ptr_);
            ws_ptr_ = nullptr;
            ws_cap_ = 0;
            if (prev_dev >= 0 && prev_dev != dev_) cudaSetDevice(prev_dev);
        }
    }

    int64_t num_plans() {
        std::lock_guard<std::mutex> lk(mu_);
        return static_cast<int64_t>(plans_.size());
    }

    torch::Tensor linear_bf16(torch::Tensor x, torch::Tensor w, bool out_f32) {
        const int64_t M = x.size(0);
        const int64_t N = w.size(0);
        auto out_opts = out_f32 ? x.options().dtype(torch::kFloat32) : x.options();
        auto y = torch::empty({M, N}, out_opts);
        if (M == 0) return y;
        if (!run_bf16_into(x, w, y, out_f32)) {
            if (out_f32) {
                y.copy_(torch::mm(x, w.t()).to(torch::kFloat32));
            } else {
                torch::mm_out(y, x, w.t());
            }
        }
        return y;
    }

    void linear_bf16_out(torch::Tensor x, torch::Tensor w, torch::Tensor y) {
        const int64_t M = x.size(0);
        if (M == 0) return;
        const bool out_f32 = (y.scalar_type() == torch::kFloat32);
        if (!run_bf16_into(x, w, y, out_f32)) {
            if (out_f32) {
                y.copy_(torch::mm(x, w.t()).to(torch::kFloat32));
            } else {
                torch::mm_out(y, x, w.t());
            }
        }
    }

    bool linear_bf16_splitk_f32_out(torch::Tensor x, torch::Tensor w, int splits, torch::Tensor partials_f32) {
        const int64_t M = x.size(0);
        const int64_t K = x.size(1);
        const int64_t N = w.size(0);
        if (M == 0 || splits <= 1 || (K % splits) != 0) return false;
        const int dev = x.get_device();
        if (dev != dev_) return false;
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        const CachedPlan& plan = get_or_tune_bf16_splitk(
            dev, splits, M, N, K, false, w.data_ptr(), x.data_ptr(), partials_f32.data_ptr(), stream
        );
        if (!plan.valid) return false;
        const float alpha = 1.0f, beta = 0.0f;
        void* cur_ws = (plan.ws_bytes > 0) ? ws_ptr_ : nullptr;
        cublasStatus_t st = cublasLtMatmul(
            at::cuda::getCurrentCUDABlasLtHandle(), plan.op_desc, &alpha,
            w.data_ptr(), plan.a_desc,
            x.data_ptr(), plan.b_desc,
            &beta, partials_f32.data_ptr(), plan.c_desc,
            partials_f32.data_ptr(), plan.c_desc,
            &plan.algo, cur_ws, plan.ws_bytes, stream
        );
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool linear_bf16_splitk_bf16_out(torch::Tensor x, torch::Tensor w, int splits, torch::Tensor partials_bf16) {
        const int64_t M = x.size(0);
        const int64_t K = x.size(1);
        const int64_t N = w.size(0);
        if (M == 0 || splits <= 1 || (K % splits) != 0) return false;
        const int dev = x.get_device();
        if (dev != dev_) return false;
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        const CachedPlan& plan = get_or_tune_bf16_splitk(
            dev, splits, M, N, K, true, w.data_ptr(), x.data_ptr(), partials_bf16.data_ptr(), stream
        );
        if (!plan.valid) return false;
        const float alpha = 1.0f, beta = 0.0f;
        void* cur_ws = (plan.ws_bytes > 0) ? ws_ptr_ : nullptr;
        cublasStatus_t st = cublasLtMatmul(
            at::cuda::getCurrentCUDABlasLtHandle(), plan.op_desc, &alpha,
            w.data_ptr(), plan.a_desc,
            x.data_ptr(), plan.b_desc,
            &beta, partials_bf16.data_ptr(), plan.c_desc,
            partials_bf16.data_ptr(), plan.c_desc,
            &plan.algo, cur_ws, plan.ws_bytes, stream
        );
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool linear_bf16_batched_out(torch::Tensor x, torch::Tensor w, int axis_code, int batches, torch::Tensor y) {
        const int64_t M = x.size(0);
        const int64_t K = x.size(1);
        const int64_t N = w.size(0);
        if (M == 0 || batches <= 1) return false;
        const int dev = x.get_device();
        if (dev != dev_) return false;
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        const CachedPlan& plan = get_or_tune_bf16_batched(
            dev, axis_code, batches, M, N, K, w.data_ptr(), x.data_ptr(), y.data_ptr(), stream
        );
        if (!plan.valid) return false;
        const float alpha = 1.0f, beta = 0.0f;
        void* cur_ws = (plan.ws_bytes > 0) ? ws_ptr_ : nullptr;
        cublasStatus_t st = cublasLtMatmul(
            at::cuda::getCurrentCUDABlasLtHandle(), plan.op_desc, &alpha,
            w.data_ptr(), plan.a_desc,
            x.data_ptr(), plan.b_desc,
            &beta, y.data_ptr(), plan.c_desc,
            y.data_ptr(), plan.c_desc,
            &plan.algo, cur_ws, plan.ws_bytes, stream
        );
        return st == CUBLAS_STATUS_SUCCESS;
    }

    torch::Tensor linear_fp8_bf16(
        torch::Tensor x_fp8,
        torch::Tensor w_fp8,
        torch::Tensor scale_x,
        torch::Tensor scale_w
    ) {
        const int64_t M = x_fp8.size(0);
        const int64_t N = w_fp8.size(0);
        auto y = torch::empty({M, N}, x_fp8.options().dtype(torch::kBFloat16));
        if (M == 0) return y;
        if (!run_fp8_into(x_fp8, w_fp8, scale_x, scale_w, y)) {
            y.copy_(torch::_scaled_mm(
                x_fp8, w_fp8.t(), scale_x.view({-1, 1}), scale_w.view({1, -1}),
                c10::nullopt, c10::nullopt, torch::kBFloat16, false
            ));
        }
        return y;
    }

    bool linear_fp8_bf16_out(
        torch::Tensor x_fp8,
        torch::Tensor w_fp8,
        torch::Tensor scale_x,
        torch::Tensor scale_w,
        torch::Tensor y
    ) {
        if (x_fp8.size(0) == 0) return true;
        return run_fp8_into(x_fp8, w_fp8, scale_x, scale_w, y);
    }

private:
    int dev_ = 0;
    void* ws_ptr_ = nullptr;
    size_t ws_cap_ = 0;
    std::mutex mu_;
    std::unordered_map<ShapeKey, CachedPlan, ShapeKeyHash> plans_;

    const CachedPlan& get_or_tune_bf16(
        int dev, bool out_f32, int64_t M, int64_t N, int64_t K,
        const void* w_ptr, const void* x_ptr, void* y_ptr, cudaStream_t stream
    ) {
        ShapeKey key{dev, out_f32 ? 1 : 0, M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = plans_.find(key);
            if (it != plans_.end()) return it->second;
        }

        CachedPlan plan{};
        if (!init_descs_bf16(plan, M, N, K, out_f32)) {
            std::lock_guard<std::mutex> lk(mu_);
            return plans_.emplace(key, plan).first->second;
        }

        cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = ws_ptr_ ? ws_cap_ : 0;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        constexpr int kHeuristicAlgos = 32;
        constexpr int kMaxAlgos = 56;
        cublasLtMatmulHeuristicResult_t results[kMaxAlgos];
        int found = 0;
        cublasLtMatmulAlgoGetHeuristic(
            handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, kHeuristicAlgos, results, &found
        );
        cublasLtMatmulPreferenceDestroy(pref);

        // Append SM103 tuned algo_id=66 candidates
        // validated via cublasLtMatmulAlgoCheck so live benchmarking selects the fastest single-launch
        // kernel per (M, N, K) (e.g. qkv M=9 6.3us, M=144 10.3us, M=576 12.5us, wo M=9 4.2us, M=576 10.4us).
        if (!out_f32 && found < kMaxAlgos) {
            struct Sm103Cand {
                int tile;
                int split;
                int red;
                int swizzle;
                int option;
                uint16_t cluster;
            };
            static constexpr Sm103Cand kQkvCands[] = {
                {394, 8, 2, 0, 3, 2},
                {394, 4, 2, 0, 3, 2},
                {394, 8, 2, 0, 1, 3},
                {318, 3, 1, 0, 3, 6},
                {318, 4, 2, 0, 1, 3},
                { 26, 1, 0, 1, 3, 6},
                {116, 1, 0, 0, 3, 6},
                { 30, 1, 0, 0, 0, 5},
                {533, 1, 0, 0, 3, 3},
                {184, 1, 0, 0, 2, 5},
                {177, 1, 0, 0, 1, 3},
            };
            static constexpr Sm103Cand kWoCands[] = {
                {312, 1, 0, 0, 1, 3},
                {324, 1, 0, 1, 3, 3},
                {209, 1, 0, 0, 1, 3},
                { 25, 1, 0, 0, 2, 5},
                { 23, 1, 0, 0, 1, 3},
                { 31, 1, 0, 0, 0, 5},
            };
            static constexpr Sm103Cand kSharedUpCands[] = {
                {395, 1, 0, 0, 1, 4},
                {396, 1, 0, 0, 1, 4},
                { 18, 1, 0, 0, 1, 4},
                {400, 1, 0, 0, 1, 4},
                {400, 1, 0, 1, 1, 6},
                {318, 1, 0, 0, 3, 3},
                {201, 1, 0, 0, 0, 5},
                { 23, 1, 0, 1, 1, 3},
            };
            static constexpr Sm103Cand kSharedDnCands[] = {
                {312, 1, 0, 1, 3, 3},
                {313, 1, 0, 1, 1, 4},
                {314, 1, 0, 0, 1, 4},
                {318, 1, 0, 0, 3, 3},
                {324, 1, 0, 0, 1, 3},
                { 29, 1, 0, 0, 3, 3},
                {201, 1, 0, 1, 0, 5},
                { 32, 1, 0, 0, 1, 3},
            };
            static constexpr Sm103Cand kGenericCands[] = {
                {394, 8, 2, 0, 1, 3},
                {394, 4, 2, 0, 1, 3},
                {318, 4, 2, 0, 1, 3},
                {318, 8, 2, 0, 1, 3},
                {177, 1, 0, 0, 1, 3},
            };
            const Sm103Cand* cands = kGenericCands;
            size_t ncands = sizeof(kGenericCands) / sizeof(kGenericCands[0]);
            if (N == 1280 && K == 8192) {
                cands = kQkvCands;
                ncands = sizeof(kQkvCands) / sizeof(kQkvCands[0]);
            } else if (N == 8192 && K == 1024) {
                cands = kWoCands;
                ncands = sizeof(kWoCands) / sizeof(kWoCands[0]);
            } else if (N == 4096 && K == 8192) {
                cands = kSharedUpCands;
                ncands = sizeof(kSharedUpCands) / sizeof(kSharedUpCands[0]);
            } else if (N == 8192 && K == 4096) {
                cands = kSharedDnCands;
                ncands = sizeof(kSharedDnCands) / sizeof(kSharedDnCands[0]);
            }
            for (size_t ci = 0; ci < ncands && found < kMaxAlgos; ++ci) {
                const auto& cc = cands[ci];
                if (cc.split > 1 && K < cc.split * 128) continue;
                cublasLtMatmulAlgo_t algo{};
                if (cublasLtMatmulAlgoInit(
                        handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                        CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                        66, &algo) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                int stages = 35;
                if (cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &cc.tile, sizeof(cc.tile)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cc.option, sizeof(cc.option)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &cc.split, sizeof(cc.split)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &cc.red, sizeof(cc.red)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &cc.swizzle, sizeof(cc.swizzle)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cc.cluster, sizeof(cc.cluster)) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cublasLtMatmulHeuristicResult_t checked{};
                if (cublasLtMatmulAlgoCheck(
                        handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                        &algo, &checked) == CUBLAS_STATUS_SUCCESS &&
                    checked.state == CUBLAS_STATUS_SUCCESS &&
                    checked.workspaceSize <= max_ws) {
                    checked.algo = algo;
                    results[found++] = checked;
                }
            }
        }

        const float alpha = 1.0f, beta = 0.0f;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_status);
        const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

        int best_idx = -1;
        if (found > 0) {
            if (capturing) {
                for (int i = 0; i < found; ++i) {
                    if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= max_ws) {
                        best_idx = i;
                        break;
                    }
                }
            } else {
                // Use 8x2 min-of-trials for small decode buckets (M<=576, ~1.6ms/shape) to prevent
                // 8-rank TP straggler algo mis-selection on 10-25us GEMMs, while keeping lightweight 2x1 for prefill.
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                cudaEventCreate(&ev0);
                cudaEventCreate(&ev1);
                float best_ms = 1e30f;
                const int iters = (M <= 576) ? 8 : 2;
                const int trials = (M <= 576) ? 2 : 1;
                const int max_cands = (M >= 4096) ? std::min(found, 6) : found;
                for (int i = 0; i < max_cands; ++i) {
                    if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > max_ws) continue;
                    void* cur_ws = (results[i].workspaceSize > 0) ? ws_ptr_ : nullptr;
                    size_t cur_ws_sz = results[i].workspaceSize;
                    if (cublasLtMatmul(
                            handle, plan.op_desc, &alpha,
                            w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                            &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                            &results[i].algo, cur_ws, cur_ws_sz, stream
                        ) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    float algo_min_ms = 1e30f;
                    for (int tr = 0; tr < trials; ++tr) {
                        cudaEventRecord(ev0, stream);
                        for (int r = 0; r < iters; ++r) {
                            cublasLtMatmul(
                                handle, plan.op_desc, &alpha,
                                w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                                &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                                &results[i].algo, cur_ws, cur_ws_sz, stream
                            );
                        }
                        cudaEventRecord(ev1, stream);
                        cudaEventSynchronize(ev1);
                        float ms = 1e30f;
                        cudaEventElapsedTime(&ms, ev0, ev1);
                        if (ms < algo_min_ms) algo_min_ms = ms;
                    }
                    if (algo_min_ms < best_ms) {
                        best_ms = algo_min_ms;
                        best_idx = i;
                    }
                }
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
            }
        }

        if (best_idx >= 0) {
            plan.algo = results[best_idx].algo;
            plan.ws_bytes = results[best_idx].workspaceSize;
            plan.valid = true;
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto [it, inserted] = plans_.emplace(key, plan);
        if (!inserted) plan.destroy();
        return it->second;
    }

    const CachedPlan& get_or_tune_bf16_splitk(
        int dev, int splits, int64_t M, int64_t N, int64_t K, bool out_bf16,
        const void* w_ptr, const void* x_ptr, void* y_ptr, cudaStream_t stream
    ) {
        ShapeKey key{dev, (out_bf16 ? 50 : 10) + splits, M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = plans_.find(key);
            if (it != plans_.end()) return it->second;
        }

        CachedPlan plan{};
        if (!init_descs_bf16_splitk(plan, M, N, K, splits, out_bf16)) {
            std::lock_guard<std::mutex> lk(mu_);
            return plans_.emplace(key, plan).first->second;
        }

        cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = ws_ptr_ ? ws_cap_ : 0;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        constexpr int kHeuristicAlgos = 32;
        constexpr int kMaxAlgos = 48;
        cublasLtMatmulHeuristicResult_t results[kMaxAlgos];
        int found = 0;
        cublasLtMatmulAlgoGetHeuristic(
            handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, kHeuristicAlgos, results, &found
        );
        cublasLtMatmulPreferenceDestroy(pref);

        // Inject SM103 BF16 strided-batched Split-K algo_id=66 candidates.
        if (out_bf16 && found < kMaxAlgos) {
            struct Sm103SplitCand {
                int tile;
                int swizzle;
                int option;
                uint16_t cluster;
            };
            static constexpr Sm103SplitCand kSplitCands[] = {
                {395, 0, 1, 4},
                {396, 0, 1, 4},
                { 18, 0, 1, 4},
                {400, 0, 1, 4},
                {406, 0, 3, 3},
                {406, 1, 3, 3},
                {318, 0, 3, 3},
            };
            for (const auto& cc : kSplitCands) {
                if (found >= kMaxAlgos) break;
                cublasLtMatmulAlgo_t algo{};
                if (cublasLtMatmulAlgoInit(
                        handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                        CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                        66, &algo) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                int one = 1, zero = 0, stages = 35;
                if (cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &cc.tile, sizeof(cc.tile)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &one, sizeof(one)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &zero, sizeof(zero)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &cc.swizzle, sizeof(cc.swizzle)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cc.option, sizeof(cc.option)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages)) != CUBLAS_STATUS_SUCCESS ||
                    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cc.cluster, sizeof(cc.cluster)) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cublasLtMatmulHeuristicResult_t checked{};
                if (cublasLtMatmulAlgoCheck(
                        handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                        &algo, &checked) == CUBLAS_STATUS_SUCCESS &&
                    checked.state == CUBLAS_STATUS_SUCCESS &&
                    checked.workspaceSize <= max_ws) {
                    checked.algo = algo;
                    results[found++] = checked;
                }
            }
        }

        const float alpha = 1.0f, beta = 0.0f;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_status);
        const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

        int best_idx = -1;
        if (found > 0) {
            if (capturing) {
                for (int i = 0; i < found; ++i) {
                    if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= max_ws) {
                        best_idx = i;
                        break;
                    }
                }
            } else {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                cudaEventCreate(&ev0);
                cudaEventCreate(&ev1);
                float best_ms = 1e30f;
                for (int i = 0; i < found; ++i) {
                    if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > max_ws) continue;
                    void* cur_ws = (results[i].workspaceSize > 0) ? ws_ptr_ : nullptr;
                    size_t cur_ws_sz = results[i].workspaceSize;
                    if (cublasLtMatmul(
                            handle, plan.op_desc, &alpha,
                            w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                            &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                            &results[i].algo, cur_ws, cur_ws_sz, stream
                        ) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    for (int w = 0; w < 2; ++w) {
                        cublasLtMatmul(
                            handle, plan.op_desc, &alpha,
                            w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                            &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                            &results[i].algo, cur_ws, cur_ws_sz, stream
                        );
                    }
                    float algo_min_ms = 1e30f;
                    for (int tr = 0; tr < 3; ++tr) {
                        cudaEventRecord(ev0, stream);
                        for (int r = 0; r < 8; ++r) {
                            cublasLtMatmul(
                                handle, plan.op_desc, &alpha,
                                w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                                &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                                &results[i].algo, cur_ws, cur_ws_sz, stream
                            );
                        }
                        cudaEventRecord(ev1, stream);
                        cudaEventSynchronize(ev1);
                        float ms = 1e30f;
                        cudaEventElapsedTime(&ms, ev0, ev1);
                        if (ms < algo_min_ms) algo_min_ms = ms;
                    }
                    if (algo_min_ms < best_ms) {
                        best_ms = algo_min_ms;
                        best_idx = i;
                    }
                }
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
            }
        }

        if (best_idx >= 0) {
            plan.algo = results[best_idx].algo;
            plan.ws_bytes = results[best_idx].workspaceSize;
            plan.valid = true;
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto [it, inserted] = plans_.emplace(key, plan);
        if (!inserted) plan.destroy();
        return it->second;
    }

    const CachedPlan& get_or_tune_bf16_batched(
        int dev, int axis_code, int batches, int64_t M, int64_t N, int64_t K,
        const void* w_ptr, const void* x_ptr, void* y_ptr, cudaStream_t stream
    ) {
        ShapeKey key{dev, 100 * axis_code + batches, M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = plans_.find(key);
            if (it != plans_.end()) return it->second;
        }

        CachedPlan plan{};
        if (!init_descs_bf16_batched(plan, M, N, K, axis_code, batches)) {
            std::lock_guard<std::mutex> lk(mu_);
            return plans_.emplace(key, plan).first->second;
        }

        cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = ws_ptr_ ? ws_cap_ : 0;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        constexpr int kMaxAlgos = 32;
        cublasLtMatmulHeuristicResult_t results[kMaxAlgos];
        int found = 0;
        cublasLtMatmulAlgoGetHeuristic(
            handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, kMaxAlgos, results, &found
        );
        cublasLtMatmulPreferenceDestroy(pref);

        const float alpha = 1.0f, beta = 0.0f;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_status);
        const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

        int best_idx = -1;
        if (found > 0) {
            if (capturing) {
                for (int i = 0; i < found; ++i) {
                    if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= max_ws) {
                        best_idx = i;
                        break;
                    }
                }
            } else {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                cudaEventCreate(&ev0);
                cudaEventCreate(&ev1);
                float best_ms = 1e30f;
                const int iters = (M >= 4096) ? 4 : 8;
                for (int i = 0; i < found; ++i) {
                    if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > max_ws) continue;
                    void* cur_ws = (results[i].workspaceSize > 0) ? ws_ptr_ : nullptr;
                    size_t cur_ws_sz = results[i].workspaceSize;
                    if (cublasLtMatmul(
                            handle, plan.op_desc, &alpha,
                            w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                            &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                            &results[i].algo, cur_ws, cur_ws_sz, stream
                        ) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    for (int w = 0; w < 2; ++w) {
                        cublasLtMatmul(
                            handle, plan.op_desc, &alpha,
                            w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                            &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                            &results[i].algo, cur_ws, cur_ws_sz, stream
                        );
                    }
                    float algo_min_ms = 1e30f;
                    for (int tr = 0; tr < 3; ++tr) {
                        cudaEventRecord(ev0, stream);
                        for (int r = 0; r < iters; ++r) {
                            cublasLtMatmul(
                                handle, plan.op_desc, &alpha,
                                w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                                &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                                &results[i].algo, cur_ws, cur_ws_sz, stream
                            );
                        }
                        cudaEventRecord(ev1, stream);
                        cudaEventSynchronize(ev1);
                        float ms = 1e30f;
                        cudaEventElapsedTime(&ms, ev0, ev1);
                        if (ms < algo_min_ms) algo_min_ms = ms;
                    }
                    if (algo_min_ms < best_ms) {
                        best_ms = algo_min_ms;
                        best_idx = i;
                    }
                }
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
            }
        }

        if (best_idx >= 0) {
            plan.algo = results[best_idx].algo;
            plan.ws_bytes = results[best_idx].workspaceSize;
            plan.valid = true;
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto [it, inserted] = plans_.emplace(key, plan);
        if (!inserted) plan.destroy();
        return it->second;
    }

    const CachedPlan& get_or_tune_fp8(
        int dev, int64_t M, int64_t N, int64_t K,
        const void* w_ptr, const void* x_ptr,
        const void* sw_ptr, const void* sx_ptr,
        void* y_ptr, cudaStream_t stream
    ) {
        ShapeKey key{dev, 2, M, N, K};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = plans_.find(key);
            if (it != plans_.end()) return it->second;
        }

        CachedPlan plan{};
        if (!init_descs_fp8(plan, M, N, K)) {
            std::lock_guard<std::mutex> lk(mu_);
            return plans_.emplace(key, plan).first->second;
        }
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw_ptr, sizeof(sw_ptr));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx_ptr, sizeof(sx_ptr));

        cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = ws_ptr_ ? ws_cap_ : 0;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        constexpr int kMaxAlgos = 32;
        cublasLtMatmulHeuristicResult_t results[kMaxAlgos];
        int found = 0;
        cublasLtMatmulAlgoGetHeuristic(
            handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, kMaxAlgos, results, &found
        );
        cublasLtMatmulPreferenceDestroy(pref);

        const float alpha = 1.0f, beta = 0.0f;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_status);
        const bool capturing = (cap_status != cudaStreamCaptureStatusNone);

        int best_idx = -1;
        if (found > 0) {
            if (capturing) {
                for (int i = 0; i < found; ++i) {
                    if (results[i].state == CUBLAS_STATUS_SUCCESS && results[i].workspaceSize <= max_ws) {
                        best_idx = i;
                        break;
                    }
                }
            } else {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                cudaEventCreate(&ev0);
                cudaEventCreate(&ev1);
                float best_ms = 1e30f;
                for (int i = 0; i < found; ++i) {
                    if (results[i].state != CUBLAS_STATUS_SUCCESS || results[i].workspaceSize > max_ws) continue;
                    void* cur_ws = (results[i].workspaceSize > 0) ? ws_ptr_ : nullptr;
                    size_t cur_ws_sz = results[i].workspaceSize;
                    if (cublasLtMatmul(
                            handle, plan.op_desc, &alpha,
                            w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                            &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                            &results[i].algo, cur_ws, cur_ws_sz, stream
                        ) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    for (int w = 0; w < 2; ++w) {
                        cublasLtMatmul(
                            handle, plan.op_desc, &alpha,
                            w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                            &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                            &results[i].algo, cur_ws, cur_ws_sz, stream
                        );
                    }
                    float algo_min_ms = 1e30f;
                    for (int tr = 0; tr < 3; ++tr) {
                        cudaEventRecord(ev0, stream);
                        for (int r = 0; r < 6; ++r) {
                            cublasLtMatmul(
                                handle, plan.op_desc, &alpha,
                                w_ptr, plan.a_desc, x_ptr, plan.b_desc,
                                &beta, y_ptr, plan.c_desc, y_ptr, plan.c_desc,
                                &results[i].algo, cur_ws, cur_ws_sz, stream
                            );
                        }
                        cudaEventRecord(ev1, stream);
                        cudaEventSynchronize(ev1);
                        float ms = 1e30f;
                        cudaEventElapsedTime(&ms, ev0, ev1);
                        if (ms < algo_min_ms) algo_min_ms = ms;
                    }
                    if (algo_min_ms < best_ms) {
                        best_ms = algo_min_ms;
                        best_idx = i;
                    }
                }
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
            }
        }

        if (best_idx >= 0) {
            plan.algo = results[best_idx].algo;
            plan.ws_bytes = results[best_idx].workspaceSize;
            plan.valid = true;
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto [it, inserted] = plans_.emplace(key, plan);
        if (!inserted) plan.destroy();
        return it->second;
    }

    bool run_bf16_into(torch::Tensor x, torch::Tensor w, torch::Tensor y, bool out_f32) {
        const int64_t M = x.size(0);
        const int64_t K = x.size(1);
        const int64_t N = w.size(0);
        const int dev = x.get_device();
        if (dev != dev_) return false;
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        const CachedPlan& plan = get_or_tune_bf16(
            dev, out_f32, M, N, K, w.data_ptr(), x.data_ptr(), y.data_ptr(), stream
        );
        if (!plan.valid) return false;
        const float alpha = 1.0f, beta = 0.0f;
        void* cur_ws = (plan.ws_bytes > 0) ? ws_ptr_ : nullptr;
        cublasStatus_t st = cublasLtMatmul(
            at::cuda::getCurrentCUDABlasLtHandle(), plan.op_desc, &alpha,
            w.data_ptr(), plan.a_desc,
            x.data_ptr(), plan.b_desc,
            &beta, y.data_ptr(), plan.c_desc,
            y.data_ptr(), plan.c_desc,
            &plan.algo, cur_ws, plan.ws_bytes, stream
        );
        return st == CUBLAS_STATUS_SUCCESS;
    }

    bool run_fp8_into(
        torch::Tensor x_fp8, torch::Tensor w_fp8,
        torch::Tensor scale_x, torch::Tensor scale_w,
        torch::Tensor y
    ) {
        const int64_t M = x_fp8.size(0);
        const int64_t K = x_fp8.size(1);
        const int64_t N = w_fp8.size(0);
        const int dev = x_fp8.get_device();
        if (dev != dev_) return false;
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev).stream();
        const void* sw_ptr = scale_w.data_ptr();
        const void* sx_ptr = scale_x.data_ptr();
        const CachedPlan& plan = get_or_tune_fp8(
            dev, M, N, K, w_fp8.data_ptr(), x_fp8.data_ptr(), sw_ptr, sx_ptr, y.data_ptr(), stream
        );
        if (!plan.valid) return false;

        // Per-call scale pointers may differ across weights/buckets; update on a stack copy of op_desc
        //? No: update safely on cached op_desc (single-stream serialized under CUDA / graph capture)
        //  using a lightweight transient op_desc copy only when scale pointers change? Actually cuBLASLt
        //  captures the pointer value into the CUDA Graph node at cublasLtMatmul() call time!
        std::lock_guard<std::mutex> lk(mu_);
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw_ptr, sizeof(sw_ptr));
        cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sx_ptr, sizeof(sx_ptr));
        const float alpha = 1.0f, beta = 0.0f;
        void* cur_ws = (plan.ws_bytes > 0) ? ws_ptr_ : nullptr;
        cublasStatus_t st = cublasLtMatmul(
            at::cuda::getCurrentCUDABlasLtHandle(), plan.op_desc, &alpha,
            w_fp8.data_ptr(), plan.a_desc,
            x_fp8.data_ptr(), plan.b_desc,
            &beta, y.data_ptr(), plan.c_desc,
            y.data_ptr(), plan.c_desc,
            &plan.algo, cur_ws, plan.ws_bytes, stream
        );
        return st == CUBLAS_STATUS_SUCCESS;
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<ErgoLtCache>(m, "ErgoLtCache")
        .def(py::init<int>())
        .def("close", &ErgoLtCache::close)
        .def("num_plans", &ErgoLtCache::num_plans)
        .def("linear_bf16", &ErgoLtCache::linear_bf16)
        .def("linear_bf16_out", &ErgoLtCache::linear_bf16_out)
        .def("linear_bf16_splitk_f32_out", &ErgoLtCache::linear_bf16_splitk_f32_out)
        .def("linear_bf16_splitk_bf16_out", &ErgoLtCache::linear_bf16_splitk_bf16_out)
        .def("linear_bf16_batched_out", &ErgoLtCache::linear_bf16_batched_out)
        .def("linear_fp8_bf16", &ErgoLtCache::linear_fp8_bf16)
        .def("linear_fp8_bf16_out", &ErgoLtCache::linear_fp8_bf16_out);
}

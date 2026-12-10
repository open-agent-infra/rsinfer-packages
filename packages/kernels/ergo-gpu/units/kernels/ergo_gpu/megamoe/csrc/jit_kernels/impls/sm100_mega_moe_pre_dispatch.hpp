#pragma once

#include <fmt_compat.hpp>
#include <optional>
#include <torch/python.h>

#include <deep_gemm/common/types.cuh>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/mega_moe.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

static void sm100_mega_moe_pre_dispatch(
    const torch::Tensor& x,
    const torch::Tensor& topk_idx,
    const torch::Tensor& topk_weights,
    const torch::Tensor& buf_x,
    const torch::Tensor& buf_x_sf,
    const torch::Tensor& buf_topk_idx,
    const torch::Tensor& buf_topk_weights,
    const int& num_tokens,
    const int& group_size,
    const std::string& mma_type,
    const std::optional<torch::Tensor>& buf_x_scales,
    const std::optional<torch::Tensor>& expert_scales,
    const bool& use_pdl = false
) {
    DG_HOST_ASSERT(x.is_cuda() and x.scalar_type() == torch::kBFloat16 and x.is_contiguous());
    DG_HOST_ASSERT(topk_idx.is_cuda() and topk_idx.scalar_type() == torch::kInt32 and topk_idx.is_contiguous());
    DG_HOST_ASSERT(topk_weights.is_cuda() and topk_weights.scalar_type() == torch::kFloat32 and topk_weights.is_contiguous());
    DG_HOST_ASSERT(num_tokens >= 0 and num_tokens <= static_cast<int>(x.size(0)));

    const auto mma_kind = parse_mma_kind(mma_type);
    const int hidden = static_cast<int>(x.size(1));
    const int top_k = static_cast<int>(topk_idx.size(1));
    const int padded_max = static_cast<int>(buf_topk_idx.size(0));
    const int num_groups = hidden / group_size;
    DG_HOST_ASSERT(hidden % 8 == 0 and hidden / 8 <= 1024);
    DG_HOST_ASSERT(hidden % group_size == 0);
    DG_HOST_ASSERT(top_k <= hidden / 8);

    const int block_dim = hidden / 8;
    const int pad_tokens = std::max(0, padded_max - num_tokens);
    const int pad_blocks = pad_tokens > 0 ? ceil_div(pad_tokens * top_k, block_dim) : 0;
    const int grid_dim = num_tokens + pad_blocks;

    const auto kernel = jit->compile("sm100_mega_moe_pre_dispatch", fmt_compat::format(R"(
#include <deep_gemm/impls/sm100_mega_moe_pre_dispatch.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&mega_moe_pre_dispatch_kernel<{}, {}, {}>);
}};
)", group_size, to_string(mma_kind), use_pdl ? "true" : "false"));

    if (std::getenv("RSINFER_MEGAMOE_COMPILE_ONLY") != nullptr) return;
    if (grid_dim == 0) return;

    const float* expert_scales_ptr = expert_scales.has_value() ? expert_scales->data_ptr<float>() : nullptr;
    float* buf_x_scales_ptr = buf_x_scales.has_value() ? buf_x_scales->data_ptr<float>() : nullptr;

    jit->launch(
        kernel, {
            .num_smem_bytes = 0,
            .grid_dim = dim3(grid_dim, 1, 1),
            .block_dim = dim3(block_dim, 1, 1),
        },
        x.data_ptr(),
        topk_idx.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        expert_scales_ptr,
        buf_x.data_ptr(),
        buf_x_sf.data_ptr<int32_t>(),
        buf_x_scales_ptr,
        buf_topk_idx.data_ptr<int64_t>(),
        buf_topk_weights.data_ptr<float>(),
        static_cast<uint32_t>(num_tokens),
        static_cast<uint32_t>(padded_max),
        static_cast<uint32_t>(hidden),
        static_cast<uint32_t>(num_groups),
        static_cast<uint32_t>(top_k));
}

}  // namespace deep_gemm

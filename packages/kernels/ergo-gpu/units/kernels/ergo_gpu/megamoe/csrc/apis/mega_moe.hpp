#pragma once

#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>

#include "../runtime/runtime.hpp"
#include "../utils/layout.hpp"
#include "../jit_kernels/heuristics/mega_moe.hpp"
#include "../jit_kernels/impls/sm100_fp8_fp4_mega_moe.hpp"
#include "../jit_kernels/impls/sm100_mega_moe_pre_dispatch.hpp"

namespace deep_gemm::mega {

static int get_token_alignment_for_mega_moe() {
    return 16;
}

static int get_block_m_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const std::string& mma_type,
    const std::optional<int>& global_num_tokens = std::nullopt) {
    DG_HOST_ASSERT(num_tokens >= 0);
    const auto mma_kind = parse_mma_kind(mma_type);
    const auto [cluster_size, block_m, store_block_m, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind, global_num_tokens);
    return block_m;
}

static std::tuple<layout::MegaMoEBuffer, int, int, MmaKind> build_mega_buffer_layout(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0,
    const bool& use_fp8_combine = false) {
    DG_HOST_ASSERT(num_experts % num_ranks == 0);
    DG_HOST_ASSERT(activation == "swiglu" or activation == "relu2");
    DG_HOST_ASSERT(num_shared_experts >= 0);
    const bool is_gated = (activation == "swiglu");

    const auto num_sms = get_num_sms_for_mega_moe();
    const auto num_experts_per_rank = num_experts / num_ranks;
    const auto num_active_topk = std::min(num_topk, num_experts_per_rank);
    const auto num_max_routed_tokens = num_max_tokens_per_rank * num_ranks * num_active_topk;

    int num_ring_tokens = 0;
    for (const auto& block_m : layout::kCandidateBlockM) {
        const auto num_pool_blocks = ceil_div(num_max_routed_tokens, block_m) + num_experts_per_rank;
        const auto num_live_pool_blocks = sched::get_num_max_live_pool_blocks(
            num_pool_blocks, num_sms, hidden, intermediate_hidden, is_gated);
        num_ring_tokens = std::max(num_ring_tokens, num_live_pool_blocks * block_m);
    }
    num_ring_tokens = math::align(num_ring_tokens, layout::kLCMCandidateBlockM);
    if (num_max_tokens_per_rank <= 256) {
        const auto num_max_pool_tokens = layout::get_num_max_pool_tokens<int>(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
        num_ring_tokens = std::max(num_ring_tokens, num_max_pool_tokens);
    }

    const auto mma_kind = parse_mma_kind(mma_type);
    const auto with_sf = is_mma_with_sf(mma_kind);

    int num_sf_ring_tokens = 0;
    if (with_sf) {
        for (const auto& block_m : layout::kCandidateBlockM) {
            num_sf_ring_tokens = std::max(
                num_sf_ring_tokens,
                layout::get_num_sf_ring_tokens(num_ring_tokens, block_m));
        }
    }

    const auto mega_buffer = layout::MegaMoEBuffer(
        nullptr, hidden, intermediate_hidden,
        num_ranks, num_experts, num_max_tokens_per_rank,
        num_topk, num_ring_tokens, num_sf_ring_tokens, mma_kind,
        num_shared_experts, use_fp8_combine);
    return {mega_buffer, num_ring_tokens, num_sf_ring_tokens, mma_kind};
}

static int64_t get_symm_buffer_size_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0,
    const bool& use_fp8_combine = false) {
    const auto [mega_buffer, num_ring_tokens, num_sf_ring_tokens, mma_kind] = build_mega_buffer_layout(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts, use_fp8_combine);
    return mega_buffer.get_num_bytes();
}

static auto slice_symm_buffer_for_mega_moe(
    const torch::Tensor& buffer,
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0,
    const bool& use_fp8_combine = false) {
    const auto [mega_buffer, num_ring_tokens, num_sf_ring_tokens, mma_kind] = build_mega_buffer_layout(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts, use_fp8_combine);
    const bool with_sf = is_mma_with_sf(mma_kind);
    const bool fp4_acts = is_fp4_acts(mma_kind);
    const int gran_k = with_sf ? get_sf_gran_k(mma_kind) : 1;
    const int sf_chunk_k = gran_k * 4;
    const auto act_dtype = fp4_acts ? torch::kInt8 : (with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16);
    const int hidden_cols = fp4_acts ? (hidden / 2) : hidden;
    const int inter_cols = fp4_acts ? (intermediate_hidden / 2) : intermediate_hidden;
    const int shared_inter = intermediate_hidden * num_shared_experts;
    const int shared_inter_cols = fp4_acts ? (shared_inter / 2) : shared_inter;
    const auto dev_opts = [&](torch::ScalarType dt) {
        return torch::TensorOptions().dtype(dt).device(buffer.device());
    };
    auto empty_u8 = torch::empty({0}, dev_opts(torch::kUInt8));

    auto x = torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_token_buffer.base)),
        {num_max_tokens_per_rank, hidden_cols}, dev_opts(act_dtype));
    auto x_sf = with_sf ? torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_sf_buffer.base)),
        {num_max_tokens_per_rank, hidden / sf_chunk_k}, dev_opts(torch::kInt32)) : empty_u8;
    auto topk_idx = torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_topk_idx_buffer.base)),
        {num_max_tokens_per_rank, num_topk}, dev_opts(torch::kInt64));
    auto topk_weights = torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_topk_weights_buffer.base)),
        {num_max_tokens_per_rank, num_topk}, dev_opts(torch::kFloat32));

    auto shared_l1_acts = x;
    auto shared_l1_acts_sf = (with_sf and num_shared_experts > 0) ? torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l1_sf_buffer.base)),
        {layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank), hidden / sf_chunk_k},
        {1, layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank)},
        dev_opts(torch::kInt32)) : empty_u8;
    auto shared_l2_acts = num_shared_experts > 0 ? torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l2_token_buffer.base)),
        {num_max_tokens_per_rank, shared_inter_cols}, dev_opts(act_dtype)) : empty_u8;
    auto shared_l2_acts_sf = (with_sf and num_shared_experts > 0) ? torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.shared_l2_sf_buffer.base)),
        {layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank), shared_inter / sf_chunk_k},
        {1, layout::get_num_max_shared_sf_tokens(num_max_tokens_per_rank)},
        dev_opts(torch::kInt32)) : empty_u8;

    auto l1_acts = torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l1_token_buffer.base)),
        {num_ring_tokens, hidden_cols}, dev_opts(act_dtype));
    auto l1_acts_sf = with_sf ? torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l1_sf_buffer.base)),
        {num_sf_ring_tokens, hidden / sf_chunk_k},
        {1, num_sf_ring_tokens}, dev_opts(torch::kInt32)) : empty_u8;
    auto l2_acts = torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l2_token_buffer.base)),
        {num_ring_tokens, inter_cols}, dev_opts(act_dtype));
    auto l2_acts_sf = with_sf ? torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.l2_sf_buffer.base)),
        {num_sf_ring_tokens, intermediate_hidden / sf_chunk_k},
        {1, num_sf_ring_tokens}, dev_opts(torch::kInt32)) : empty_u8;
    auto x_scales = torch::from_blob(
        math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(mega_buffer.input_x_scales_buffer.base)),
        {num_max_tokens_per_rank}, dev_opts(torch::kFloat32));

    return std::make_tuple(
        x, x_sf, topk_idx, topk_weights,
        shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
        l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, x_scales);
}

static std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t> get_combine_layout_ptrs(
    const torch::Tensor& buffer,
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const std::string& mma_type, const std::string& activation,
    const int& num_shared_experts = 0,
    const bool& use_fp8_combine = false) {
    const auto [mega_buffer, num_ring_tokens, num_sf_ring_tokens, mma_kind] = build_mega_buffer_layout(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts, use_fp8_combine);
    const auto ptr_at = [&](const void* offset_ptr) -> int64_t {
        return reinterpret_cast<int64_t>(
            math::advance_ptr(buffer.data_ptr(), reinterpret_cast<int64_t>(offset_ptr)));
    };
    return std::make_tuple(
        ptr_at(mega_buffer.workspace.get_combine_ready_grid_idx_ptr(0)),
        ptr_at(&mega_buffer.workspace.signals->launch_epoch),
        ptr_at(mega_buffer.input_topk_idx_buffer.base),
        ptr_at(mega_buffer.input_topk_weights_buffer.base),
        ptr_at(mega_buffer.workspace.get_post_norm_sum_sq_ptr(0, 0)),
        ptr_at(mega_buffer.combine_token_buffer.base),
        ptr_at(mega_buffer.combine_sf_buffer.base));
}

static void fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const torch::Tensor& sym_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const std::string& mma_type,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const bool& use_x_scales,
    const std::optional<torch::Tensor>& l1_alphas,
    const std::optional<torch::Tensor>& l2_alphas,
    const std::optional<torch::Tensor>& l2_act_scales,
    const bool& use_fp8_combine,
    const std::optional<int>& global_num_tokens,
    const std::optional<torch::Tensor>& shared_output,
    const std::optional<torch::Tensor>& shared_ready,
    const std::optional<torch::Tensor>& valid_mask,
    const std::optional<torch::Tensor>& fp32_res,
    const std::optional<torch::Tensor>& res_out,
    const bool& post_expert_norm = false,
    const std::optional<torch::Tensor>& post_expert_norm_weight = std::nullopt,
    const float& post_expert_norm_eps = 1e-12f,
    const bool& post_expert_norm_per_expert = false,
    const int64_t& y_multicast_ptr = 0,
    const std::vector<int64_t>& y_peer_ptrs = {},
    const int& y_tok_offset = 0,
    const int& y_total_tokens = 0,
    const int& reserve_sms = 12,
    const bool& skip_combine = false
) {
    const auto [l1_weights, l1_weights_sf] = l1_weights_tuple;
    const auto [l2_weights, l2_weights_sf] = l2_weights_tuple;
    const auto mma_kind = parse_mma_kind(mma_type);
    const int gran_k = get_sf_gran_k(mma_kind);

    const auto num_tokens = (y_total_tokens > 0)
        ? (y_total_tokens > y_tok_offset
            ? std::min(num_max_tokens_per_rank, std::max(0, static_cast<int>(y.size(0))))
            : static_cast<int>(y.size(0)))
        : static_cast<int>(y.size(0));
    DG_HOST_ASSERT(not shared_ready.has_value() or shared_output.has_value());
    DG_HOST_ASSERT(shared_output.has_value() == valid_mask.has_value());
    DG_HOST_ASSERT(fp32_res.has_value() == res_out.has_value());
    if (shared_output.has_value()) {
        DG_HOST_ASSERT(shared_output->sizes() == y.sizes() and shared_output->is_contiguous());
        DG_HOST_ASSERT(shared_output->scalar_type() == torch::kBFloat16);
        if (shared_ready.has_value()) {
            DG_HOST_ASSERT(shared_ready->numel() >= num_tokens and shared_ready->is_contiguous());
            DG_HOST_ASSERT(shared_ready->scalar_type() == torch::kInt);
        }
        DG_HOST_ASSERT(valid_mask->numel() == num_tokens and valid_mask->is_contiguous());
        DG_HOST_ASSERT(valid_mask->scalar_type() == torch::kBool);
    }
    if (fp32_res.has_value()) {
        DG_HOST_ASSERT(fp32_res->sizes() == y.sizes() and fp32_res->is_contiguous());
        DG_HOST_ASSERT(fp32_res->scalar_type() == torch::kFloat32);
        DG_HOST_ASSERT(res_out->sizes() == y.sizes() and res_out->is_contiguous());
        DG_HOST_ASSERT(res_out->scalar_type() == torch::kFloat32);
    }
    const auto [rm, rn, rk] = recipe;
    DG_HOST_ASSERT(rm == 1 and rn == 1 and rk == gran_k);
    DG_HOST_ASSERT(activation == "swiglu" or activation == "relu2");
    const bool is_relu2 = (activation == "relu2");
    DG_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == shared_l2_weights_tuple_opt.has_value());

    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DG_HOST_ASSERT(activation_clamp >= 0);

    const auto [num_experts_per_rank, l1_n, hidden] = check_weights_layout_3d(l1_weights);
    const auto [num_experts_per_rank_, hidden_, intermediate_hidden] = check_weights_layout_3d(l2_weights);
    DG_HOST_ASSERT(num_tokens <= num_max_tokens_per_rank);
    DG_HOST_ASSERT(num_experts_per_rank == num_experts_per_rank_);
    DG_HOST_ASSERT(hidden == hidden_);
    DG_HOST_ASSERT(l1_n == (is_relu2 ? intermediate_hidden : 2 * intermediate_hidden));

    check_sf_layout(l1_weights_sf, l1_n, hidden, 1, gran_k,
                    num_experts_per_rank, true, false, torch::kInt);
    check_sf_layout(l2_weights_sf, hidden, intermediate_hidden, 1, gran_k,
                    num_experts_per_rank, true, false, torch::kInt);
    if (post_expert_norm_weight.has_value()) {
        DG_HOST_ASSERT(post_expert_norm_weight->is_cuda() and post_expert_norm_weight->is_contiguous());
        DG_HOST_ASSERT(post_expert_norm_weight->scalar_type() == torch::kFloat32);
        if (post_expert_norm_per_expert) {
            DG_HOST_ASSERT(post_expert_norm_weight->dim() == 2 and
                           post_expert_norm_weight->size(0) == num_experts_per_rank and
                           post_expert_norm_weight->size(1) == hidden);
        } else {
            DG_HOST_ASSERT(post_expert_norm_weight->numel() == hidden);
        }
    }

    int num_shared_experts = 0;
    torch::Tensor shared_l1_weights, shared_l1_weights_sf, shared_l2_weights, shared_l2_weights_sf;
    if (shared_l1_weights_tuple_opt.has_value()) {
        std::tie(shared_l1_weights, shared_l1_weights_sf) = shared_l1_weights_tuple_opt.value();
        std::tie(shared_l2_weights, shared_l2_weights_sf) = shared_l2_weights_tuple_opt.value();
        const auto [shared_l1_n, shared_l1_k] = check_weights_layout_2d(shared_l1_weights);
        const auto [shared_l2_n, shared_l2_k] = check_weights_layout_2d(shared_l2_weights);
        const int shared_intermediate_hidden = shared_l2_k;
        num_shared_experts = shared_intermediate_hidden / intermediate_hidden;
        DG_HOST_ASSERT(shared_intermediate_hidden % intermediate_hidden == 0);
        DG_HOST_ASSERT(shared_l1_n == shared_intermediate_hidden * 2 and shared_l1_k == hidden and shared_l2_n == hidden);
    }

    if (cumulative_local_expert_recv_stats.has_value()) {
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DG_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
    }

    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    DG_HOST_ASSERT(num_experts == num_experts_per_rank * num_ranks);

    const auto num_required_bytes = get_symm_buffer_size_for_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden, mma_type, activation, num_shared_experts, use_fp8_combine);
    DG_HOST_ASSERT(sym_buffer.nbytes() >= static_cast<size_t>(num_required_bytes));

    const auto [x, x_sf, topk_idx, topk_weights,
                shared_l1_acts, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, x_scales] =
        slice_symm_buffer_for_mega_moe(
            sym_buffer, num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, mma_type, activation, num_shared_experts, use_fp8_combine);

    DG_HOST_ASSERT(jit->device.get_arch_major() == 10);
    sm100_fp8_fp4_mega_moe(
        y,
        l1_acts, l1_acts_sf,
        l2_acts, l2_acts_sf,
        shared_l1_acts, shared_l1_acts_sf,
        shared_l2_acts, shared_l2_acts_sf,
        l1_weights, l2_weights,
        l1_weights_sf, l2_weights_sf,
        shared_l1_weights, shared_l2_weights,
        shared_l1_weights_sf, shared_l2_weights_sf,
        cumulative_local_expert_recv_stats,
        l1_alphas, l2_alphas, l2_act_scales,
        sym_buffer_ptrs,
        rank_idx, num_max_tokens_per_rank,
        num_experts_per_rank,
        num_shared_experts,
        num_tokens, num_topk,
        hidden, intermediate_hidden,
        mma_kind,
        activation_clamp, fast_math,
        use_x_scales, use_fp8_combine, global_num_tokens,
        shared_output, shared_ready, valid_mask, fp32_res, res_out,
        is_relu2, post_expert_norm, post_expert_norm_weight, post_expert_norm_eps,
        post_expert_norm_per_expert, y_multicast_ptr, y_peer_ptrs, y_tok_offset, y_total_tokens, reserve_sms,
        skip_combine);
}

static void register_apis(pybind11::module_& m) {
    m.def("get_token_alignment_for_mega_moe", &get_token_alignment_for_mega_moe);
    m.def("get_block_m_for_mega_moe", &get_block_m_for_mega_moe,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_tokens"),
          pybind11::arg("num_topk"), pybind11::arg("mma_type"),
          pybind11::arg("global_num_tokens") = std::nullopt);
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"),
          pybind11::arg("mma_type"), pybind11::arg("activation"),
          pybind11::arg("num_shared_experts") = 0,
          pybind11::arg("use_fp8_combine") = false);
    m.def("slice_symm_buffer_for_mega_moe", &slice_symm_buffer_for_mega_moe,
          pybind11::arg("buffer"),
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"),
          pybind11::arg("mma_type"), pybind11::arg("activation"),
          pybind11::arg("num_shared_experts") = 0,
          pybind11::arg("use_fp8_combine") = false);
    m.def("get_combine_layout_ptrs", &get_combine_layout_ptrs,
          pybind11::arg("buffer"),
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"),
          pybind11::arg("mma_type"), pybind11::arg("activation"),
          pybind11::arg("num_shared_experts") = 0,
          pybind11::arg("use_fp8_combine") = false);
    m.def("mega_moe_pre_dispatch", &sm100_mega_moe_pre_dispatch,
          pybind11::arg("x"), pybind11::arg("topk_idx"), pybind11::arg("topk_weights"),
          pybind11::arg("buf_x"), pybind11::arg("buf_x_sf"),
          pybind11::arg("buf_topk_idx"), pybind11::arg("buf_topk_weights"),
          pybind11::arg("num_tokens"), pybind11::arg("group_size") = 32,
          pybind11::arg("mma_type") = "fp8xfp4",
          pybind11::arg("buf_x_scales") = std::nullopt,
          pybind11::arg("expert_scales") = std::nullopt,
          pybind11::arg("use_pdl") = false);
    m.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"),
          pybind11::arg("l2_weights"),
          pybind11::arg("shared_l1_weights") = std::nullopt,
          pybind11::arg("shared_l2_weights") = std::nullopt,
          pybind11::arg("cumulative_local_expert_recv_stats") = std::nullopt,
          pybind11::arg("sym_buffer"),
          pybind11::arg("sym_buffer_ptrs"),
          pybind11::arg("rank_idx"),
          pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"),
          pybind11::arg("num_topk"),
          pybind11::arg("mma_type"),
          pybind11::arg("recipe"),
          pybind11::arg("activation"),
          pybind11::arg("activation_clamp") = std::nullopt,
          pybind11::arg("fast_math") = true,
          pybind11::arg("use_x_scales") = false,
          pybind11::arg("l1_alphas") = std::nullopt,
          pybind11::arg("l2_alphas") = std::nullopt,
          pybind11::arg("l2_act_scales") = std::nullopt,
          pybind11::arg("use_fp8_combine") = false,
          pybind11::arg("global_num_tokens") = std::nullopt,
          pybind11::arg("shared_output") = std::nullopt,
          pybind11::arg("shared_ready") = std::nullopt,
          pybind11::arg("valid_mask") = std::nullopt,
          pybind11::arg("fp32_res") = std::nullopt,
          pybind11::arg("res_out") = std::nullopt,
          pybind11::arg("post_expert_norm") = false,
          pybind11::arg("post_expert_norm_weight") = std::nullopt,
          pybind11::arg("post_expert_norm_eps") = 1e-12f,
          pybind11::arg("post_expert_norm_per_expert") = false,
          pybind11::arg("y_multicast_ptr") = 0,
          pybind11::arg("y_peer_ptrs") = std::vector<int64_t>{},
          pybind11::arg("y_tok_offset") = 0,
          pybind11::arg("y_total_tokens") = 0,
          pybind11::arg("reserve_sms") = 12,
          pybind11::arg("skip_combine") = false);
}

}  // namespace deep_gemm::mega

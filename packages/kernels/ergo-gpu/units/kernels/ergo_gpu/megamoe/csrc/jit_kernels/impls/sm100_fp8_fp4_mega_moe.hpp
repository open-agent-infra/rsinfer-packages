#pragma once

#include <cstdlib>
#include <fmt_compat.hpp>
#include <optional>
#include <torch/python.h>

#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../heuristics/mega_moe.hpp"
#include "runtime_utils.hpp"

namespace deep_gemm {

static void sm100_fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const torch::Tensor& l1_acts, const torch::Tensor& l1_acts_sf,
    const torch::Tensor& l2_acts, const torch::Tensor& l2_acts_sf,
    const torch::Tensor& shared_l1_acts, const torch::Tensor& shared_l1_acts_sf,
    const torch::Tensor& shared_l2_acts, const torch::Tensor& shared_l2_acts_sf,
    const torch::Tensor& l1_weights, const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf, const torch::Tensor& l2_weights_sf,
    const torch::Tensor& shared_l1_weights, const torch::Tensor& shared_l2_weights,
    const torch::Tensor& shared_l1_weights_sf, const torch::Tensor& shared_l2_weights_sf,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    const std::optional<torch::Tensor>& l1_alphas,
    const std::optional<torch::Tensor>& l2_alphas,
    const std::optional<torch::Tensor>& l2_act_scales,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const int& rank_idx, const int& num_max_tokens_per_rank,
    const int& num_experts_per_rank,
    const int& num_shared_experts,
    const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const MmaKind& mma_kind,
    const float& activation_clamp,
    const bool& fast_math,
    const bool& use_x_scales,
    const bool& use_fp8_combine,
    const std::optional<int>& global_num_tokens,
    const std::optional<torch::Tensor>& shared_output = std::nullopt,
    const std::optional<torch::Tensor>& shared_ready = std::nullopt,
    const std::optional<torch::Tensor>& valid_mask = std::nullopt,
    const std::optional<torch::Tensor>& fp32_res = std::nullopt,
    const std::optional<torch::Tensor>& res_out = std::nullopt,
    const bool& is_relu2 = false,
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
    const auto num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    const auto num_experts = num_experts_per_rank * num_ranks;
    const auto num_ring_tokens = static_cast<int>(l1_acts.size(0));
    const auto num_sf_ring_tokens = static_cast<int>(l1_acts_sf.size(0));
    const auto shared_intermediate_hidden = intermediate_hidden * num_shared_experts;

    const auto config = get_mega_moe_config(
        num_ranks, num_experts, num_experts_per_rank,
        num_max_tokens_per_rank, num_tokens, num_topk, hidden, intermediate_hidden,
        num_ring_tokens, num_sf_ring_tokens,
        mma_kind, global_num_tokens);

    const bool fp4_acts = is_fp4_acts(mma_kind);
    const int elem_bits = get_element_bits(mma_kind);
    const int gran_k = get_sf_gran_k(mma_kind);
    const int sf_smem_outer_dim = config.block_k / (gran_k * 4);
    const int block_k_bytes = (config.block_k * elem_bits) / 8;
    const int hidden_bytes = (hidden * elem_bits) / 8;
    const int inter_bytes = (intermediate_hidden * elem_bits) / 8;
    const int l1_shape_n = is_relu2 ? intermediate_hidden : (intermediate_hidden * 2);
    const int l1_out_block_n = is_relu2 ? config.block_n : (config.block_n / 2);
    const int l1_out_block_n_bytes = (l1_out_block_n * elem_bits) / 8;

    // For NVFP4 / MXFP4, activations and weights are addressed as packed bytes (UINT8) in TMA.
    // For MXFP8FP4, weights are unpacked to 8-bit in smem via 16U4_ALIGN16B.
    const auto l1_acts_tma_t = fp4_acts ? l1_acts.view(torch::kUInt8) : l1_acts;
    const auto l2_acts_tma_t = fp4_acts ? l2_acts.view(torch::kUInt8) : l2_acts;
    const auto l1_w_tma_t = fp4_acts ? l1_weights.view(torch::kUInt8) : l1_weights;
    const auto l2_w_tma_t = fp4_acts ? l2_weights.view(torch::kUInt8) : l2_weights;

    const int l1_inner = fp4_acts ? hidden_bytes : hidden;
    const int l2_inner = fp4_acts ? inter_bytes : intermediate_hidden;
    const int tma_block_k = fp4_acts ? block_k_bytes : config.block_k;
    const int l1_out_swizzle = is_relu2 ? config.swizzle_acts_mode : (fp4_acts ? 32 : (config.swizzle_acts_mode / 2));

    const auto tensor_map_l1_acts = make_tma_2d_desc(
        l1_acts_tma_t, l1_inner, config.num_ring_tokens,
        tma_block_k, config.load_block_m,
        static_cast<int>(l1_acts_tma_t.stride(-2)),
        config.swizzle_acts_mode, 0, false, !fp4_acts);
    const auto tensor_map_l1_acts_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l1_acts_sf,
        config.num_sf_ring_tokens, hidden,
        config.sf_block_m, gran_k,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l1_acts_sf.stride(-1)));
    const auto tensor_map_l1_weights = make_tma_2d_desc(
        l1_w_tma_t, l1_inner, num_experts_per_rank * l1_shape_n,
        tma_block_k, config.load_block_n,
        static_cast<int>(l1_w_tma_t.stride(-2)),
        config.swizzle_weights_mode, 0, false, !fp4_acts);
    const auto tensor_map_l1_weights_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l1_weights_sf,
        l1_shape_n, hidden,
        config.block_n, gran_k,
        num_experts_per_rank, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l1_weights_sf.stride(-1)));
    const auto tensor_map_l1_output = make_tma_2d_desc(
        l2_acts_tma_t, l2_inner, config.num_ring_tokens,
        fp4_acts ? l1_out_block_n_bytes : l1_out_block_n, config.store_block_m,
        static_cast<int>(l2_acts_tma_t.stride(-2)),
        l1_out_swizzle, 0, false, !fp4_acts);
    const auto tensor_map_l2_acts = make_tma_2d_desc(
        l2_acts_tma_t, l2_inner, config.num_ring_tokens,
        tma_block_k, config.load_block_m,
        static_cast<int>(l2_acts_tma_t.stride(-2)),
        config.swizzle_acts_mode, 0, false, !fp4_acts);
    const auto tensor_map_l2_acts_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l2_acts_sf,
        config.num_sf_ring_tokens, intermediate_hidden,
        config.sf_block_m, gran_k,
        1, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l2_acts_sf.stride(-1)));
    const auto tensor_map_l2_weights = make_tma_2d_desc(
        l2_w_tma_t, l2_inner, num_experts_per_rank * hidden,
        tma_block_k, config.load_block_n,
        static_cast<int>(l2_w_tma_t.stride(-2)),
        config.swizzle_weights_mode, 0, false, !fp4_acts);
    const auto tensor_map_l2_weights_sf = make_tma_sf_desc(
        cute::UMMA::Major::MN, l2_weights_sf,
        hidden, intermediate_hidden,
        config.block_n, gran_k,
        num_experts_per_rank, 0, 0, false,
        sf_smem_outer_dim, static_cast<int>(l2_weights_sf.stride(-1)));

    // Unused shared descriptors when num_shared_experts == 0 reuse routed descriptors
    auto tensor_map_shared_l1_acts = tensor_map_l1_acts;
    auto tensor_map_shared_l1_acts_sf = tensor_map_l1_acts_sf;
    auto tensor_map_shared_l1_weights = tensor_map_l1_weights;
    auto tensor_map_shared_l1_weights_sf = tensor_map_l1_weights_sf;
    auto tensor_map_shared_l1_output = tensor_map_l1_output;
    auto tensor_map_shared_l2_acts = tensor_map_l2_acts;
    auto tensor_map_shared_l2_acts_sf = tensor_map_l2_acts_sf;
    auto tensor_map_shared_l2_weights = tensor_map_l2_weights;
    auto tensor_map_shared_l2_weights_sf = tensor_map_l2_weights_sf;

    if (num_shared_experts > 0) {
        const auto s_l1_a = fp4_acts ? shared_l1_acts.view(torch::kUInt8) : shared_l1_acts;
        const auto s_l2_a = fp4_acts ? shared_l2_acts.view(torch::kUInt8) : shared_l2_acts;
        const auto s_l1_w = fp4_acts ? shared_l1_weights.view(torch::kUInt8) : shared_l1_weights;
        const auto s_l2_w = fp4_acts ? shared_l2_weights.view(torch::kUInt8) : shared_l2_weights;
        const int s_inter_inner = fp4_acts ? (shared_intermediate_hidden * elem_bits) / 8 : shared_intermediate_hidden;

        tensor_map_shared_l1_acts = make_tma_2d_desc(
            s_l1_a, l1_inner, num_max_tokens_per_rank,
            tma_block_k, config.load_block_m,
            static_cast<int>(s_l1_a.stride(-2)), config.swizzle_acts_mode, 0, false, !fp4_acts);
        tensor_map_shared_l1_acts_sf = make_tma_sf_desc(
            cute::UMMA::Major::MN, shared_l1_acts_sf,
            static_cast<int>(shared_l1_acts_sf.size(0)), hidden,
            config.sf_block_m, gran_k, 1, 0, 0, false,
            sf_smem_outer_dim, static_cast<int>(shared_l1_acts_sf.stride(-1)));
        tensor_map_shared_l1_weights = make_tma_2d_desc(
            s_l1_w, l1_inner, shared_intermediate_hidden * 2,
            tma_block_k, config.load_block_n,
            static_cast<int>(s_l1_w.stride(-2)), config.swizzle_weights_mode, 0, false, !fp4_acts);
        tensor_map_shared_l1_weights_sf = make_tma_sf_desc(
            cute::UMMA::Major::MN, shared_l1_weights_sf,
            shared_intermediate_hidden * 2, hidden,
            config.block_n, gran_k, 1, 0, 0, false,
            sf_smem_outer_dim, static_cast<int>(shared_l1_weights_sf.stride(-1)));
        tensor_map_shared_l1_output = make_tma_2d_desc(
            s_l2_a, s_inter_inner, num_max_tokens_per_rank,
            fp4_acts ? l1_out_block_n_bytes : (config.block_n / 2), config.store_block_m,
            static_cast<int>(s_l2_a.stride(-2)), l1_out_swizzle, 0, false, !fp4_acts);
        tensor_map_shared_l2_acts = make_tma_2d_desc(
            s_l2_a, s_inter_inner, num_max_tokens_per_rank,
            tma_block_k, config.load_block_m,
            static_cast<int>(s_l2_a.stride(-2)), config.swizzle_acts_mode, 0, false, !fp4_acts);
        tensor_map_shared_l2_acts_sf = make_tma_sf_desc(
            cute::UMMA::Major::MN, shared_l2_acts_sf,
            static_cast<int>(shared_l2_acts_sf.size(0)), shared_intermediate_hidden,
            config.sf_block_m, gran_k, 1, 0, 0, false,
            sf_smem_outer_dim, static_cast<int>(shared_l2_acts_sf.stride(-1)));
        tensor_map_shared_l2_weights = make_tma_2d_desc(
            s_l2_w, s_inter_inner, hidden,
            tma_block_k, config.load_block_n,
            static_cast<int>(s_l2_w.stride(-2)), config.swizzle_weights_mode, 0, false, !fp4_acts);
        tensor_map_shared_l2_weights_sf = make_tma_sf_desc(
            cute::UMMA::Major::MN, shared_l2_weights_sf,
            hidden, shared_intermediate_hidden,
            config.block_n, gran_k, 1, 0, 0, false,
            sf_smem_outer_dim, static_cast<int>(shared_l2_weights_sf.stride(-1)));
    }

    int* stats_ptr = cumulative_local_expert_recv_stats.has_value()
        ? cumulative_local_expert_recv_stats->data_ptr<int>() : nullptr;
    const float* l1_alphas_ptr = l1_alphas.has_value() ? l1_alphas->data_ptr<float>() : nullptr;
    const float* l2_alphas_ptr = l2_alphas.has_value() ? l2_alphas->data_ptr<float>() : nullptr;
    const float* l2_act_scales_ptr = l2_act_scales.has_value() ? l2_act_scales->data_ptr<float>() : nullptr;
    const float* post_norm_ptr = post_expert_norm_weight.has_value()
        ? post_expert_norm_weight->data_ptr<float>() : nullptr;
    const void* shared_output_ptr = shared_output.has_value() ? shared_output->data_ptr() : nullptr;
    const int* shared_ready_ptr = shared_ready.has_value() ? shared_ready->data_ptr<int>() : nullptr;
    const bool* valid_mask_ptr = valid_mask.has_value() ? valid_mask->data_ptr<bool>() : nullptr;
    const float* fp32_res_ptr = fp32_res.has_value() ? fp32_res->data_ptr<float>() : nullptr;
    float* res_out_ptr = res_out.has_value() ? res_out->data_ptr<float>() : nullptr;
    void* y_mc_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(y_multicast_ptr));
    const bool broadcast_y = (y_total_tokens > 0);

    const int dev_sms = jit->device.get_num_sms();
    int num_sms = get_num_sms_for_mega_moe();
    if (reserve_sms > 0 && dev_sms >= 20) {
        num_sms = std::max(2, (dev_sms - reserve_sms) & ~1);
    }
    const std::string weight_dtype_str = to_string(l1_weights.scalar_type(), !fp4_acts);
    const bool epoch_dispatch = (num_ranks == 8);
    uint32_t combine_chunks = use_fp8_combine
        ? (num_tokens <= 128 ? 8u : (num_tokens >= 512 && num_tokens <= 1024 ? 2u : 4u))
        : (num_tokens <= 64 ? 16u : (num_tokens <= 128 ? 8u : 4u));
    if (const char* cc_env = std::getenv("ERGO_MEGAMOE_COMBINE_CHUNKS")) {
        const int cc = std::atoi(cc_env);
        if (cc > 0) combine_chunks = static_cast<uint32_t>(cc);
    }
    if (skip_combine) {
        // Canonicalize combine_chunks when combine is elided so all buckets share one compiled variant.
        combine_chunks = 4u;
    }
    const bool direct_y_store = !broadcast_y;
    const bool pack_task = true;
    const bool multi_warp_disp = true;
    const bool prefetch_res = false;
    // Streaming EVICT_FIRST for single-M-block decode (16 <= t_loc < 128); keep EVICT_NORMAL at
    // t_loc >= 128 (T >= 1024) so concurrent M-blocks of hot experts reuse 16.8 MB weights in 126 MB L2!
    bool weight_evict_first = (num_tokens >= 16 && num_tokens < 128);
    if (const char* ef_env = std::getenv("ERGO_MEGAMOE_EVICT_FIRST")) {
        weight_evict_first = (std::atoi(ef_env) != 0);
    }
    const bool early_tmem_release = true;
    const bool post_norm_has_weight = post_expert_norm && post_expert_norm_weight.has_value();
    // LPT (largest-expert-first) warp bitonic sort at t_loc >= 64 (T >= 512) eliminates skewed straggler tail.
    bool lpt_order = (num_ranks == 8 && num_experts_per_rank <= 32 && num_tokens >= 64);
    if (const char* lpt_env = std::getenv("ERGO_MEGAMOE_LPT")) {
        lpt_order = (std::atoi(lpt_env) != 0);
    }
    // Single-CTA 12-warp zero-grid-sync dispatch covers C=256 (t_loc=288) & T=3072 (t_loc=384) (-0.41 ms/step).
    uint32_t single_cta_max = 384u;
    if (const char* sc_env = std::getenv("ERGO_MEGAMOE_SINGLE_CTA_MAX")) {
        const int sc = std::atoi(sc_env);
        if (sc > 0) single_cta_max = static_cast<uint32_t>(sc);
    }
    // Pin reused L1/L2 activations in L2 (EVICT_LAST) at small/mid tiles (BM<=128) and large prefill (t_loc>=512, T>=4096),
    // while keeping EVICT_NORMAL at C=256 decode (t_loc=288, BM=240) where hot-expert weights need L2 headroom.
    bool acts_evict_last = (config.block_m <= 128) || (num_tokens >= 512);
    if (const char* ae_env = std::getenv("ERGO_MEGAMOE_ACTS_EVICT_LAST")) {
        acts_evict_last = (std::atoi(ae_env) != 0);
    }
    // Zero-atomic transposed local L2 staging + coalesced 64B SF / 1-float sum_sq NVLink flush,
    // gated to large prefill chunks (t_loc >= 512, T >= 4096) where 64x remote NVLink atomics and 1B SF
    // false sharing dominate, with zero decode L2/sync overhead.
    bool local_coalesce_l2 = (
        num_ranks > 1 && num_experts_per_rank <= 32 && num_tokens > 512 &&
        (use_fp8_combine || post_expert_norm)
    );
    if (const char* lc_env = std::getenv("ERGO_MEGAMOE_LOCAL_COALESCE_L2")) {
        local_coalesce_l2 = (std::atoi(lc_env) != 0);
    }

    const auto kernel = jit->compile("sm100_fp8_fp4_mega_moe", fmt_compat::format(R"(
#include <deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_mega_moe_impl<
        {},
        {}, {},
        {}, {},
        {},
        {}, {}, {},
        {},
        {}, {},
        {},
        {},
        {},
        {},
        {},
        {}, {}, {},
        {}, {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {}, {},
        {}, {}, {}, {}, {},
        {}, {}, {}, {}, {}, {}, {}, {}
    >);
}};
)",
        num_max_tokens_per_rank,
        hidden, intermediate_hidden,
        num_experts, num_shared_experts,
        num_topk,
        config.block_m, config.block_n, config.block_k,
        config.store_block_m,
        config.sf_block_m, config.sf_block_n,
        to_string(mma_kind),
        config.num_ring_tokens,
        config.num_sf_ring_tokens,
        config.num_stages,
        config.num_bytes_per_pull,
        config.num_dispatch_threads, config.num_non_epilogue_threads, config.num_epilogue_threads,
        num_sms, num_ranks,
        to_string(activation_clamp),
        to_string(0.0f),  // kSwiGLUAlpha
        "false",          // kUseSitu
        fast_math ? "true" : "false",
        use_x_scales ? "true" : "false",
        l1_alphas.has_value() ? "true" : "false",
        l2_alphas.has_value() ? "true" : "false",
        l2_act_scales.has_value() ? "true" : "false",
        use_fp8_combine ? "true" : "false",
        epoch_dispatch ? "true" : "false",
        weight_dtype_str,
        combine_chunks,
        direct_y_store ? "true" : "false",
        pack_task ? "true" : "false",
        multi_warp_disp ? "true" : "false",
        prefetch_res ? "true" : "false",
        weight_evict_first ? "true" : "false",
        early_tmem_release ? "true" : "false",
        to_string(4.0f), to_string(25.0f),
        post_expert_norm ? "true" : "false",
        "false",  // kPostNormWeightFirst
        post_norm_has_weight ? "true" : "false",
        to_string(post_expert_norm_eps),
        "false",  // kUseTrtllmWeights
        is_relu2 ? "true" : "false",
        post_expert_norm_per_expert ? "true" : "false",
        broadcast_y ? "true" : "false",
        lpt_order ? "true" : "false",
        single_cta_max,
        skip_combine ? "true" : "false",
        acts_evict_last ? "true" : "false",
        local_coalesce_l2 ? "true" : "false"));

    if (std::getenv("ERGO_MEGAMOE_COMPILE_ONLY") != nullptr) return;

    jit->launch(
        kernel, {
            .num_smem_bytes = config.smem_size,
            .grid_dim = dim3(num_sms, 1, 1),
            .block_dim = dim3(config.num_dispatch_threads + config.num_non_epilogue_threads + config.num_epilogue_threads, 1, 1),
            .cluster_dim = dim3(2, 1, 1),
            .enable_pdl = true,
        },
        y.data_ptr(),
        stats_ptr,
        l1_alphas_ptr,
        l2_alphas_ptr,
        l2_act_scales_ptr,
        post_norm_ptr,
        shared_output_ptr,
        shared_ready_ptr,
        valid_mask_ptr,
        fp32_res_ptr,
        res_out_ptr,
        y_mc_ptr,
        static_cast<uint32_t>(y_tok_offset),
        static_cast<uint32_t>(y_total_tokens),
        static_cast<uint32_t>(num_tokens),
        layout::SymBuffer<>(sym_buffer_ptrs, rank_idx),
        y_peer_ptrs.empty() ? layout::SymBuffer<>(sym_buffer_ptrs, rank_idx)
                            : layout::SymBuffer<>(y_peer_ptrs, rank_idx),
        tensor_map_l1_acts,
        tensor_map_l1_acts_sf,
        tensor_map_l1_weights,
        tensor_map_l1_weights_sf,
        tensor_map_l1_output,
        tensor_map_l2_acts,
        tensor_map_l2_acts_sf,
        tensor_map_l2_weights,
        tensor_map_l2_weights_sf,
        tensor_map_shared_l1_acts,
        tensor_map_shared_l1_acts_sf,
        tensor_map_shared_l1_weights,
        tensor_map_shared_l1_weights_sf,
        tensor_map_shared_l1_output,
        tensor_map_shared_l2_acts,
        tensor_map_shared_l2_acts_sf,
        tensor_map_shared_l2_weights,
        tensor_map_shared_l2_weights_sf);
}

}  // namespace deep_gemm

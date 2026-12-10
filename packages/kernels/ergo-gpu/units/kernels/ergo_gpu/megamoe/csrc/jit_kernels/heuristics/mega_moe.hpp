#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <aka_format.hpp>
#include <iostream>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>
#include <deep_jit/utils/env.hpp>

#include "../../runtime/runtime.hpp"
#include "../../utils/exception.hpp"
#include "../../utils/math.hpp"
#include "sm100.hpp"

namespace deep_gemm {

struct MegaMoEConfig {
    int block_m, block_n, block_k;
    int load_block_m, load_block_n;
    int store_block_m;
    int sf_block_m, sf_block_n;
    int num_ring_tokens;
    int num_sf_ring_tokens;
    int swizzle_acts_mode, swizzle_weights_mode;
    int num_stages, smem_size;
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;
    int num_bytes_per_pull;
};

static int get_num_sms_for_mega_moe() {
    const auto num_sms = runtime->get_num_sms();
    DG_HOST_ASSERT(num_sms > 0 and num_sms <= jit->device.get_num_sms() and num_sms % 2 == 0);
    return num_sms;
}

static MmaKind parse_mma_kind(const std::string& mma_type_str) {
    if (mma_type_str == "bf16xbf16") return MmaKind::BF16;
    if (mma_type_str == "fp8xfp4" or mma_type_str == "fp8xfp8") return MmaKind::MXFP8FP4;
    if (mma_type_str == "mxf4xmxf4") return MmaKind::MXFP4;
    if (mma_type_str == "nvfp4xnvfp4") return MmaKind::NVFP4;
    DG_HOST_UNREACHABLE("Unsupported mma_type");
}

static bool is_mma_with_sf(const MmaKind& mma_kind) {
    return get_sf_gran_k(mma_kind) != 0;
}

static bool is_fp4_acts(const MmaKind& mma_kind) {
    return mma_kind == MmaKind::NVFP4 or mma_kind == MmaKind::MXFP4;
}

static std::tuple<int, int, int, int, int> get_block_config_for_mega_moe(
    const int& num_ranks, const int& num_experts,
    const int& num_max_tokens_per_rank, const int& num_topk,
    const int& num_tokens,
    const MmaKind& mma_kind,
    const std::optional<int>& global_num_tokens = std::nullopt) {
    const float total_tokens = global_num_tokens.has_value()
        ? static_cast<float>(global_num_tokens.value())
        : static_cast<float>(num_tokens) * num_ranks;
    const float num_expected_tokens = total_tokens * num_topk / num_experts;
    // Skew-aware M-tile sizing for MXFP8xFP4 (real Ergo routing skew ~Zipf 0.55-0.65, 32 MB weights/expert):
    // - C=64 (T=576, exp=18): block_m=64 keeps hot experts in 1 M-block (-1.96 ms/step).
    // - C=128 & 1x1K prefill (T=1024..1792, exp in [28, 60)): block_m=96 cuts straggler weight reloads (-1.2..-2.8 ms/step).
    // - C=256 & >=2x1K prefill (T>=1920, exp>=60): block_m=240 (store_block_m=24) cuts straggler M-blocks (-1.6..-3.7 ms/step).
    int block_m = num_expected_tokens < 6.0f ? 16 : 32;
    if (mma_kind == MmaKind::MXFP8FP4) {
        if (num_expected_tokens < 6.0f) {
            block_m = 16;
        } else if (num_expected_tokens < 14.0f) {
            block_m = 32;
        } else if (num_expected_tokens < 28.0f) {
            block_m = 64;
        } else if (num_expected_tokens < 60.0f) {
            block_m = 96;
        } else {
            block_m = 240;
        }
    } else if (num_expected_tokens > 24.0f) {
        const float num_covered_tokens = num_expected_tokens + std::sqrt(std::max(num_expected_tokens, 0.0f));
        int num_blocks = static_cast<int>(std::ceil(num_covered_tokens / 240.0f));
        if (num_blocks == 1 and num_covered_tokens > 192.0f and num_experts / num_ranks < 14)
            num_blocks = 2;
        for (const int& candidate : {64, 96, 128, 192, 240}) {
            block_m = candidate;
            if (num_blocks * candidate >= num_covered_tokens)
                break;
        }
    }

    if (const char* bm_env = std::getenv("ERGO_MEGAMOE_BLOCK_M")) {
        const int bm_override = std::atoi(bm_env);
        if (bm_override > 0)
            block_m = bm_override;
    }

    const int store_block_m = block_m <= 16 ? 8 : block_m <= 96 ? 16 : block_m <= 192 ? 32 : 24;
    const int block_k = (128 * 8) / get_element_bits(mma_kind);  // 128 for FP8, 256 for FP4, 64 for BF16

    DG_HOST_ASSERT(std::any_of(
        layout::kCandidateBlockM, layout::kCandidateBlockM + layout::kNumCandidateBlockMs,
        [=](const auto& candidate) { return candidate == block_m; }));

    return {2, block_m, store_block_m, block_k, 2 * 128};
}

static std::pair<int, int> get_pipeline_config_for_mega_moe(
    const int& smem_capacity,
    const int& num_experts, const int& hidden,
    const int& block_m, const int& block_n, const int& block_k,
    const int& num_bytes_per_pull, const int& store_block_m,
    const int& sf_block_m, const int& sf_block_n,
    const int& num_dispatch_warps, const int& num_epilogue_warps,
    const MmaKind& mma_kind) {
    constexpr int kSmemAlignment = 1024;
    constexpr int kNumEpilogueStages = 2;
    constexpr int kNumTMAStoreStages = 2;
    constexpr int kNumScheduleStages = 2;

    const int elem_bits = get_element_bits(mma_kind);
    const int block_k_bytes = (block_k * elem_bits) / 8;
    const int load_block_m = block_m / 2;
    const int gran_k = is_mma_with_sf(mma_kind) ? get_sf_gran_k(mma_kind) : 1;
    const int sf_chunk_k = gran_k * 4;
    const int num_sf_chunks_per_block = is_mma_with_sf(mma_kind) ? (block_k / sf_chunk_k) : 0;

    // Match SharedStorage in sm100_fp8_fp4_mega_moe.cuh conservatively
    const int smem_expert_count = align(num_experts * static_cast<int>(sizeof(uint32_t)), kSmemAlignment);
    const int smem_dispatch_send = align(num_dispatch_warps * num_bytes_per_pull, kSmemAlignment);

    const int num_epilogue_warpgroups = num_epilogue_warps / 4;
    const int l1_out_block_n_bytes = (block_n * elem_bits) / 8;
    const int smem_cd_l1 = num_epilogue_warpgroups * kNumTMAStoreStages * store_block_m * l1_out_block_n_bytes;
    const int smem_cd_l2 = num_epilogue_warpgroups * store_block_m * block_n * static_cast<int>(sizeof(uint16_t));
    const int smem_cd = align(std::max(smem_cd_l1, smem_cd_l2), kSmemAlignment);

    const int smem_a_per_stage = load_block_m * block_k_bytes;
    const int smem_b_per_stage = block_n * block_k_bytes;
    const int smem_sfa_per_stage = sf_block_m * num_sf_chunks_per_block * static_cast<int>(sizeof(uint32_t));
    const int smem_sfb_per_stage = sf_block_n * num_sf_chunks_per_block * static_cast<int>(sizeof(uint32_t));
    const int smem_stage_barriers = 2 * 8;
    const int smem_size_per_stage = smem_a_per_stage + smem_b_per_stage + smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers;

    const int smem_amax_reduction = num_epilogue_warps * (store_block_m / 2) * static_cast<int>(sizeof(float) * 2);
    const int smem_task_info = kNumScheduleStages * static_cast<int>(sizeof(sched::TaskInfo<true>));
    const int smem_barriers = (num_dispatch_warps + kNumEpilogueStages * 2 + num_epilogue_warps * 2 + kNumScheduleStages * 2) * 8;
    const int smem_nvfp4_lut = (mma_kind == MmaKind::NVFP4 ? 256 : 1) * static_cast<int>(sizeof(float));
    const int smem_tail = align(smem_amax_reduction + smem_task_info + smem_barriers + 64 + smem_nvfp4_lut, kSmemAlignment);

    const int smem_fixed = smem_expert_count + smem_dispatch_send + smem_cd + smem_tail;
    int num_stages = std::min((smem_capacity - smem_fixed) / smem_size_per_stage, 32);
    DG_HOST_ASSERT(num_stages >= 2);

    // Exact conservative dynamic smem allocation
    const int smem_a_total = align(num_stages * smem_a_per_stage, kSmemAlignment);
    const int smem_b_total = align(num_stages * smem_b_per_stage, kSmemAlignment);
    const int smem_sf_total = num_stages * (smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers);
    int smem_total = smem_expert_count + smem_dispatch_send + smem_cd + smem_a_total + smem_b_total + smem_sf_total + smem_tail;
    while (smem_total > smem_capacity and num_stages > 2) {
        --num_stages;
        const int a_tot = align(num_stages * smem_a_per_stage, kSmemAlignment);
        const int b_tot = align(num_stages * smem_b_per_stage, kSmemAlignment);
        const int sf_tot = num_stages * (smem_sfa_per_stage + smem_sfb_per_stage + smem_stage_barriers);
        smem_total = smem_expert_count + smem_dispatch_send + smem_cd + a_tot + b_tot + sf_tot + smem_tail;
    }
    DG_HOST_ASSERT(smem_total <= smem_capacity);
    return {num_stages, smem_total};
}

static MegaMoEConfig get_mega_moe_config(
    const int& num_ranks, const int& num_experts, const int& num_experts_per_rank,
    const int& num_max_tokens_per_rank, const int& num_tokens, const int& num_topk,
    const int& hidden, const int& intermediate_hidden,
    const int& num_ring_tokens,
    const int& num_sf_ring_tokens,
    const MmaKind& mma_kind,
    const std::optional<int>& global_num_tokens = std::nullopt) {
    const auto [cluster_size, block_m, store_block_m, block_k, num_epilogue_threads] =
        get_block_config_for_mega_moe(num_ranks, num_experts, num_max_tokens_per_rank, num_topk, num_tokens, mma_kind, global_num_tokens);
    DG_HOST_ASSERT(num_ring_tokens % block_m == 0);

    const int block_n = 128;
    const int load_block_m = block_m / 2;
    const int load_block_n = block_n;
    const auto [sf_block_m, sf_block_n] = is_mma_with_sf(mma_kind)
        ? SM100ArchSpec::get_sf_uttcp_aligned_block_sizes(block_m, block_n, mma_kind)
        : std::pair<int, int>{0, 0};

    const int swizzle_acts_mode = 128;
    const int swizzle_weights_mode = 128;
    const int num_dispatch_threads = 128;
    const int num_non_epilogue_threads = 128;

    // At BM=240, 4096B pulls + single-stage smem_d.l2 free 28 KB SMEM -> unlock 6th mainloop stage
    // (-0.9 ms/step at C=256, -1.1..-2.3 ms/chunk at 4K/8K/16K); keep 8192B pulls at BM<240 (already 7-9 stages).
    int num_max_pull_bytes = (is_mma_with_sf(mma_kind) && block_m < 240) ? 8192 : 4096;
    if (const char* pb_env = std::getenv("ERGO_MEGAMOE_MAX_PULL_BYTES")) {
        const int pb = std::atoi(pb_env);
        if (pb >= 1024 && (pb & (pb - 1)) == 0) num_max_pull_bytes = pb;
    }
    int num_bytes_per_pull = (hidden * get_element_bits(mma_kind)) / 8;
    while (num_bytes_per_pull > num_max_pull_bytes) {
        DG_HOST_ASSERT(num_bytes_per_pull % 2 == 0);
        num_bytes_per_pull /= 2;
    }

    const auto [num_stages, smem_size] = get_pipeline_config_for_mega_moe(
        SM100ArchSpec::smem_capacity,
        num_experts, hidden,
        block_m, block_n, block_k, num_bytes_per_pull, store_block_m,
        sf_block_m, sf_block_n,
        num_dispatch_threads / 32, num_epilogue_threads / 32,
        mma_kind);

    return MegaMoEConfig{
        block_m, block_n, block_k,
        load_block_m, load_block_n, store_block_m,
        sf_block_m, sf_block_n,
        num_ring_tokens, is_mma_with_sf(mma_kind) ? num_sf_ring_tokens : 0,
        swizzle_acts_mode, swizzle_weights_mode,
        num_stages, smem_size,
        num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads,
        num_bytes_per_pull
    };
}

}  // namespace deep_gemm

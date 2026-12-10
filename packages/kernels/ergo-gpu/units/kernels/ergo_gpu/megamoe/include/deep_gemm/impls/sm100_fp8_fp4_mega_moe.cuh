#pragma once

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/scheduler/mega_moe.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/tma.cuh>
#include <deep_gemm/ptx/utils.cuh>

namespace deep_gemm {

// SiTU (Kimi-K3 / EB): gate beta * tanh(g / beta) * sigmoid(g); up' linear_beta * tanh(u / linear_beta).
//
// The equal-transform shortcut is exact only for the K3 config: the gate identity
//     sigmoid(g) = (1 + tanh(g/2)) / 2,   tanh(g/2) = 2T / (1 + T^2),   T = tanh(g/4)
//   => 4 * tanh(g/4) * sigmoid(g) = 2T(1+T)^2 / (1 + T^2)
// needs beta == 4, and the tanh-only up branch needs linear_beta == 25. Both helpers fall back to
// the literal definition for any other pair, so a different config stays correct -- just slower.
template <bool kFastMath, float kSituBeta, float kSituLinearBeta>
__forceinline__ __device__ float2 sm100_fp8_fp4_mega_moe_situ_gate(float2 gate) {
    if constexpr (kSituBeta == 4.0f and kSituLinearBeta == 25.0f) {
        const float2 one = {1.0f, 1.0f};
        const float2 q = __fmul2_rn(gate, make_float2(0.25f, 0.25f));
        float2 t;
        if constexpr (kFastMath) {
            t = {__tanhf(q.x), __tanhf(q.y)};
        } else {
            t = {tanhf(q.x), tanhf(q.y)};
        }
        const float2 s = __fadd2_rn(t, one);                              // 1 + T
        const float2 d = __ffma2_rn(t, t, one);                           // 1 + T^2
        const float2 n = __fmul2_rn(__fadd2_rn(t, t), __fmul2_rn(s, s));  // 2T (1+T)^2
        if constexpr (kFastMath) {
            return __ffma2_rn(n, make_float2(math::fast_rcp(d.x), math::fast_rcp(d.y)), make_float2(0.0f, 0.0f));
        } else {
            return {n.x / d.x, n.y / d.y};
        }
    } else {
        float2 t;
        if constexpr (kFastMath) {
            t = {__tanhf(gate.x / kSituBeta), __tanhf(gate.y / kSituBeta)};
        } else {
            t = {tanhf(gate.x / kSituBeta), tanhf(gate.y / kSituBeta)};
        }
        const auto neg_gate_exp = make_float2(
            kFastMath ? __expf(-gate.x) : expf(-gate.x),
            kFastMath ? __expf(-gate.y) : expf(-gate.y));
        const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
        float2 sig;
        if constexpr (kFastMath) {
            sig = {math::fast_rcp(denom.x), math::fast_rcp(denom.y)};
        } else {
            sig = {1.0f / denom.x, 1.0f / denom.y};
        }
        return __fmul2_rn(__fmul2_rn(t, make_float2(kSituBeta, kSituBeta)), sig);
    }
}

template <bool kFastMath, float kSituBeta, float kSituLinearBeta>
__forceinline__ __device__ float2 sm100_fp8_fp4_mega_moe_situ_up(float2 up) {
    if constexpr (kSituBeta == 4.0f and kSituLinearBeta == 25.0f) {
        if constexpr (kFastMath) {
            const float2 q = __fmul2_rn(up, make_float2(0.04f, 0.04f));
            const float2 t = {__tanhf(q.x), __tanhf(q.y)};
            return __ffma2_rn(t, make_float2(kSituLinearBeta, kSituLinearBeta), make_float2(0.0f, 0.0f));
        } else {
            return {kSituLinearBeta * tanhf(up.x / kSituLinearBeta),
                    kSituLinearBeta * tanhf(up.y / kSituLinearBeta)};
        }
    } else {
        float2 t;
        if constexpr (kFastMath) {
            t = {__tanhf(up.x / kSituLinearBeta), __tanhf(up.y / kSituLinearBeta)};
        } else {
            t = {tanhf(up.x / kSituLinearBeta), tanhf(up.y / kSituLinearBeta)};
        }
        return __fmul2_rn(t, make_float2(kSituLinearBeta, kSituLinearBeta));
    }
}

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumSharedExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    MmaKind kMmaKind,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    float kSwiGLUAlpha,
    bool kUseSitu,
    bool kFastMath,
    bool kUseXScales,
    bool kWithL1Alphas,
    bool kWithL2Alphas,
    bool kWithL2ActScales,
    // When true, the L2 epilogue ships FP8 E4M3 + a per-(token, N block) UE8M0 SF over
    // NVLink instead of BF16, and the combine reduce dequantizes on the fly. Halves the
    // second all-to-all's bytes per token. Independent of the MMA kind, which only
    // controls the dispatch a2a and the mainloops.
    bool kUseFp8Combine,
    bool kEpochDispatch,
    typename weight_dtype_t,
    uint32_t kCombineChunks = 0,
    bool kDirectYStore = false,
    bool kPackTask = false,
    bool kMultiWarpDisp = false,
    bool kPrefetchRes = false,
    bool kWeightEvictFirst = false,
    bool kEarlyTmemRelease = false,
    float kSituBeta = 4.0f,
    float kSituLinearBeta = 25.0f,
    bool kWithPostExpertNorm = false,
    bool kPostNormWeightFirst = false,
    bool kPostNormHasWeight = false,
    float kPostNormEps = 0.0f,
    bool kUseTrtllmWeights = false,
    bool kUseRelu2 = false,
    bool kPostNormPerExpert = false,
    bool kBroadcastY = false,
    bool kLptOrder = false,
    uint32_t kSingleCtaMaxTokens = 256,
    bool kSkipCombine = false,
    bool kActsEvictLast = false,
    bool kEnableLocalCoalesceL2 = false,
    bool kHasShared = (kNumSharedExperts > 0),
    uint32_t L1_SHAPE_N = kUseRelu2 ? kIntermediateHidden : (kIntermediateHidden * 2),
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kNumRingTokens / BLOCK_M,
    uint32_t kNumSharedSFTokens = layout::get_num_max_shared_sf_tokens(kNumMaxTokensPerRank),
    typename task_info_t = sched::TaskInfo<kHasShared>
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
sm100_fp8_fp4_mega_moe_impl(void* y,
                            int* cumulative_local_expert_recv_stats,
                            const float* __restrict__ l1_alphas,
                            const float* __restrict__ l2_alphas,
                            const float* __restrict__ l2_act_scales,
                            const float* __restrict__ post_expert_norm_weight,
                            const nv_bfloat16* __restrict__ shared_output,
                            const int* __restrict__ shared_ready,
                            const bool* __restrict__ valid_mask,
                            const float* __restrict__ fp32_res,
                            float* __restrict__ res_out,
                            void* y_multicast,
                            const uint32_t y_tok_offset,
                            const uint32_t y_total_tokens,
                            const uint32_t num_tokens,
                            const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                            const __grid_constant__ layout::SymBuffer<kNumRanks> y_peer_buffer,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_shared_l2_weights_sf) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;

    // Template checks
    DG_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    DG_STATIC_ASSERT(not kWithPostExpertNorm or kNumSharedExperts == 0,
                     "Post-expert norm does not support shared experts");
    DG_STATIC_ASSERT(kWithPostExpertNorm or not kPostNormHasWeight,
                     "Post-expert norm weight without the post-expert norm");
    DG_STATIC_ASSERT(not kUseTrtllmWeights or
                     (kMmaKind == MmaKind::NVFP4 and kNumSharedExperts == 0),
                     "TRT weight layout requires routed NVFP4 experts");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
        if constexpr (kHasShared) {
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_acts_sf);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_weights_sf);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l1_output);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l2_acts_sf);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights);
            cute::prefetch_tma_descriptor(&tensor_map_shared_l2_weights_sf);
        }
    }

    DG_STATIC_ASSERT(kMmaKind == MmaKind::NVFP4 or kMmaKind == MmaKind::MXFP4 or kMmaKind == MmaKind::MXFP8FP4,
                     "Invalid MMA kind");
    constexpr bool kIsNVFP4 = kMmaKind == MmaKind::NVFP4;
    constexpr bool kIsMXFP4 = kMmaKind == MmaKind::MXFP4;
    constexpr bool kIsFP4Acts = kIsNVFP4 or kIsMXFP4;

    // Workspaces and Buffer
    const auto buffer = layout::MegaMoEBuffer(
        sym_buffer.get_base_ptr(),
        kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk,
        kNumRingTokens, kNumSFRingTokens,
        kMmaKind,
        kNumSharedExperts,
        kUseFp8Combine
    );
    auto workspace = buffer.workspace;
    constexpr uint32_t kNumMaxPoolTokens = layout::get_num_max_pool_tokens<uint32_t>(
        kNumRanks, kNumMaxTokensPerRank, kNumTopk, kNumExpertsPerRank);
    constexpr bool kRingCoversFullPool = kNumRingTokens >= kNumMaxPoolTokens;
    constexpr bool kUseFullPoolFP8FP4Path =
        not kHasShared and kRingCoversFullPool and BLOCK_K == BLOCK_N and
        (L2_SHAPE_K / BLOCK_K) <= 32 and (kNumBytesPerPull == (kHidden * (kIsFP4Acts ? 4u : 8u) / 8u));
    const auto get_ring_block_idx = [](const uint32_t& pool_block_idx) {
        if constexpr (kRingCoversFullPool)
            return pool_block_idx;
        else
            return pool_block_idx % kNumRingBlocks;
    };
    const auto get_ring_token_idx = [](const uint32_t& pool_token_idx) {
        if constexpr (kRingCoversFullPool)
            return pool_token_idx;
        else
            return pool_token_idx % kNumRingTokens;
    };
    const auto get_ring_wave_idx = [](const uint32_t& pool_block_idx) {
        if constexpr (kRingCoversFullPool)
            return 0u;
        else
            return pool_block_idx / kNumRingBlocks;
    };

    constexpr uint32_t L1_OUT_BLOCK_N = kUseRelu2 ? BLOCK_N : (BLOCK_N / 2);
    using L2KBlockDependency = sched::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K, L1_OUT_BLOCK_N>;

    // SF and its buffer configs
    constexpr uint32_t kGranK = get_sf_gran_k(kMmaKind);
    constexpr uint32_t kSFChunkK = kGranK * 4;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    constexpr uint32_t kNumSFChunksPerBlock = BLOCK_K / kSFChunkK;
    DG_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    DG_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // UTCCP 4x32 transpose index mapping within each 128-element group
    const auto transform_sf_token_idx = [](const uint32_t& token_idx_in_expert) {
        const uint32_t idx = token_idx_in_expert % BLOCK_M;
        return token_idx_in_expert / BLOCK_M * SF_BLOCK_M +
               (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
    };

    constexpr uint32_t kCombineGranK = 128;
    DG_STATIC_ASSERT(kHidden % kCombineGranK == 0, "kHidden must be a multiple of 128 for FP8 combine SF");
    // Data types
    // NOTES: MXFP8FP4 uses FP8 (e4m3) activations with FP4 (e2m1) weights unpacked into
    // 8-bit smem containers; NVFP4/MXFP4 use packed FP4 for both. A and B tiles are therefore
    // always addressed in bytes, and only the MMA instruction descriptor sees the real formats.
    // Dense `float_e2m1_t` resolves to `MXF4Format::E2M1`, `float_e2m1_unpacksmem_t` to
    // `MXF8F6F4Format::E2M1` — mixing them up launches but hits `cudaErrorIllegalInstruction`
    constexpr uint32_t kNumElemBits = kIsFP4Acts ? 4 : 8;
    using a_dtype_t = uint8_t;
    using b_dtype_t = uint8_t;
    using shared_b_dtype_t = uint8_t;
    using mma_a_fmt_t = cute::conditional_t<kIsFP4Acts, cutlass::float_e2m1_t, cutlass::float_e4m3_t>;
    using mma_b_fmt_t = cute::conditional_t<kIsFP4Acts, cutlass::float_e2m1_t, weight_dtype_t>;
    constexpr bool kIsWeightFP8 = cute::is_same_v<weight_dtype_t, cutlass::float_e4m3_t>;
    using mma_shared_b_fmt_t = cute::conditional_t<kIsFP4Acts, cutlass::float_e2m1_t, cutlass::float_e4m3_t>;
    using sf_fmt_t = cute::conditional_t<kIsNVFP4, cutlass::float_ue4m3_t, cutlass::float_ue8m0_t>;

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_M = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t BLOCK_K_BYTES = BLOCK_K * kNumElemBits / 8;
    constexpr uint32_t UMMA_BLOCK_K_BYTES = 128;
    constexpr uint32_t UMMA_K_BYTES = 32;
    constexpr uint32_t UMMA_K = UMMA_K_BYTES * 8 / kNumElemBits;
    constexpr uint32_t kNumMMAsPerSFChunk = kSFChunkK / UMMA_K;
    constexpr uint32_t kNumRoutedBTxTiles = (kIsFP4Acts or kIsWeightFP8) ? 2 : 1;
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    DG_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    DG_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");
    DG_STATIC_ASSERT(BLOCK_K_BYTES % UMMA_BLOCK_K_BYTES == 0, "Invalid block K");
    DG_STATIC_ASSERT(kNumMMAsPerSFChunk == (kIsNVFP4 ? 1u : kIsMXFP4 ? 2u : 4u), "Invalid SF chunking");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = 128;
    constexpr uint32_t kSwizzleBMode = 128;
    constexpr uint32_t kSwizzleCDMode = 128;
    DG_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    constexpr uint64_t kActsCacheHint = static_cast<uint64_t>(kActsEvictLast ?
        cute::TMA::CacheHintSm100::EVICT_LAST : cute::TMA::CacheHintSm100::EVICT_NORMAL);

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr bool kSingleTmaArrival = not kUseTrtllmWeights;
    constexpr bool kWarpConsumerCredits = true;
    constexpr uint32_t kNumConsumerCredits = 2 * (kWarpConsumerCredits ? kNumEpilogueWarps : kNumEpilogueThreads);
    constexpr uint32_t kNumScheduleConsumerThreads = kNumConsumerCredits;
    constexpr bool kUseLptOrder = kLptOrder and (kNumRanks == 8) and (kNumExpertsPerRank <= 32) and (kNumExperts >= 64);
    using scheduler_t = sched::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumRanks,
        kNumRingBlocks,
        kNumSharedExperts,
        kPackTask,
        kUseLptOrder>;

    // Shared memory sizes
    // NOTES: FP8 CD output for L1 (2 TMA stages, BLOCK_N for ReLU^2 or BLOCK_N/2 for SwiGLU), BF16 output for L2 (double-buffered)
    constexpr uint32_t L1_OUT_BLOCK_N_BYTES = L1_OUT_BLOCK_N * kNumElemBits / 8;
    constexpr uint32_t AMAX_REDUCTION_WARP_BUFFER_SIZE = STORE_BLOCK_M / 2; // float2

    struct SharedStorage {
        alignas(kSharedMemoryAlignment) uint32_t expert_token_count[kNumExperts];
        alignas(kSharedMemoryAlignment) uint8_t dispatch_send_buffer[kNumDispatchWarps][kNumBytesPerPull];
        union {
            alignas(kSharedMemoryAlignment) uint8_t l1[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M * L1_OUT_BLOCK_N_BYTES];
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M * BLOCK_N];
        } smem_d;
        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][LOAD_BLOCK_M * BLOCK_K_BYTES];
        alignas(kSharedMemoryAlignment) b_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * BLOCK_K_BYTES];
        uint32_t smem_sfa[kNumStages][SF_BLOCK_M * (BLOCK_K / kSFChunkK)];
        uint32_t smem_sfb[kNumStages][SF_BLOCK_N * (BLOCK_K / kSFChunkK)];
        float2 amax_reduction[kNumEpilogueWarps][AMAX_REDUCTION_WARP_BUFFER_SIZE];
        typename scheduler_t::task_packet_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
        float nvfp4_sf_inv_lut[kIsNVFP4 ? math::kNumNVFP4SFInvLutEntries : 1];
        uint64_t launch_epoch;
        uint64_t shared_epoch;
    };
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, dispatch_barriers);
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // Send buffers
    constexpr auto pull_layout = layout::Data(kNumBytesPerPull);
    const auto smem_send_buffers = layout::Buffer(
        pull_layout, kNumDispatchWarps, 1,
        static_cast<void*>(shared_storage.dispatch_send_buffer));

    // Tensor memory size
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumSFATmemCols = SF_BLOCK_M / 32;
    constexpr uint32_t kNumSFBTmemCols = SF_BLOCK_N / 32;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFATmemCols + kNumSFBTmemCols>();
    constexpr uint32_t kTmemStartColOfSFA = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFB = kNumAccumTmemCols + kNumSFATmemCols;
    DG_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // The scalar stays immutable until every CTA reaches the L2 grid fence.
    // Thus all CTAs observe the same next epoch, even across grid-size changes.
    if constexpr (kEpochDispatch) {
        if (thread_idx == 0) {
            shared_storage.launch_epoch = ptx::ld_volatile(&workspace.signals->launch_epoch) + 1;
            if (shared_ready != nullptr)
                shared_storage.shared_epoch = ptx::ld_volatile(&workspace.signals->shared_epoch) + 1;
        }
    }

    // Initialization
    if (warp_idx == 0) {
        // Clean shared memory
        if (cute::elect_one_sync()) {
            ptx::st_shared_bulk(
                shared_storage.expert_token_count,
                math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment)
            );
        }
    } else if (warp_idx == 1) {
        // Init m-barriers for dispatch
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            shared_storage.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                shared_storage.full_barriers[i].init(kSingleTmaArrival ? 1 : 4);
                shared_storage.empty_barriers[i].init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(kNumConsumerCredits);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    } else if (warp_idx == 4) {
        if constexpr (kIsNVFP4)
            math::init_nvfp4_sf_inv_lut(shared_storage.nvfp4_sf_inv_lut, lane_idx);
    }
    cute::cluster_sync();

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();
    if constexpr (kEpochDispatch)
        workspace.metadata_bank = shared_storage.launch_epoch & 1;

    // Counts are immutable after the existing dispatch publication barrier.
    // Reuse its retired histogram as a CTA-local snapshot for all readers.
    constexpr bool kCacheExpertCounts = (kNumRanks == 8);
    DG_STATIC_ASSERT(not kEpochDispatch or kCacheExpertCounts, "Local sums require cached counts");

    // Task scheduler
    auto scheduler = scheduler_t(
            workspace,
            shared_storage.task_info_full_barriers,
            shared_storage.task_info_empty_barriers,
            shared_storage.task_infos,
            kCacheExpertCounts ? shared_storage.expert_token_count : nullptr
    );

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;
    constexpr uint32_t kExpertCountCacheBarrierIdx = kEpilogueWGBarrierStartIdx + kNumEpilogueWarpgroups;
    constexpr uint32_t kSingleCtaDispBarrierIdx = kExpertCountCacheBarrierIdx + 1;

    // NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 2;

    // Adjust registers
    constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64;
    constexpr uint32_t kNumDispatchRegisters = kUseMoreEpilogueRegisters ? 48 : 96;
    constexpr uint32_t kNumNonEpilogueRegisters = kUseMoreEpilogueRegisters ? 40 : 88;
    constexpr uint32_t kNumEpilogueRegisters = kUseMoreEpilogueRegisters ? 208 : 160;
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= 64512,
                     "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;
    constexpr uint32_t kCoalesceFlushGridSyncIndex = 2;

    // Weight-first folds the producing rank's `post_expert_norm_weight` into the sum of
    // squares, so that weight must be identical on every rank.
    constexpr bool kFusedPostNormPartials = kWithPostExpertNorm;
    constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    constexpr bool kLocalCoalesceL2 =
        kEnableLocalCoalesceL2 and kCacheExpertCounts and (kNumRanks > 1) and (kNumExpertsPerRank <= 32u) and
        (kNumL2BlockNs <= 64u) and ((kNumL2BlockNs % 16u) == 0u) and
        (kUseFp8Combine or kFusedPostNormPartials);

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        // Dispatch warps
        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            // TODO: figure out better unrolling
            // Now, `unroll` is better than `unroll 8`
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                // Allocate slots for each token-topk
                int expert_idx = -1;
                if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[i * kNumTopk + lane_idx]);
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        // Decode batches fit a single CTA histogram. CTA 0 owns all source
        // slots, including the empty-rank case; other CTAs join the dispatch
        // readiness barrier below.
        const bool single_cta = kEpochDispatch && kNumRanks == 8 && num_tokens <= kSingleCtaMaxTokens;

        // Ordered before any adder: locally by CTA 0 / grid sync below, across ranks by
        // the dispatch readiness barrier every rank enters after it.
        if constexpr (kFusedPostNormPartials) {
            if (not single_cta) {
                const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr();
                for (uint32_t i = sm_idx * kNumDispatchThreads + thread_idx;
                     i < num_tokens * kNumTopk; i += kNumSMs * kNumDispatchThreads)
                    sum_sq_ptr[i] = 0.0f;
            }
        }

        if (single_cta) {
            if (sm_idx == 0) {
                constexpr uint32_t kDispThreads = kMultiWarpDisp ? (kNumDispatchThreads + kNumEpilogueThreads) : kNumDispatchThreads;
                if constexpr (kFusedPostNormPartials) {
                    const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr();
                    for (uint32_t i = thread_idx; i < num_tokens * kNumTopk; i += kDispThreads)
                        sum_sq_ptr[i] = 0.0f;
                }
                constexpr uint32_t kDispWarps = kMultiWarpDisp ? (kNumDispatchWarps + kNumEpilogueWarps) : kNumDispatchWarps;
                for (uint32_t base = warp_idx * kNumTokensPerWarp; base < num_tokens;
                     base += kDispWarps * kNumTokensPerWarp) {
                    const uint32_t row = base + lane_idx / kNumTopk;
                    if (row < num_tokens && lane_idx < kNumActivateLanes) {
                        const uint32_t item = base * kNumTopk + lane_idx;
                        const int expert = static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[item]);
                        if (expert >= 0) {
                            const auto slot = atomicAdd_block(shared_storage.expert_token_count + expert, 1);
                            const auto dst = workspace.get_src_token_topk_idx_ptr(
                                expert % kNumExpertsPerRank, sym_buffer.rank_idx, slot);
                            *sym_buffer.map(dst, expert / kNumExpertsPerRank) = item;
                        }
                    }
                }
                if constexpr (kMultiWarpDisp) {
                    ptx::sync_aligned(kNumDispatchThreads + kNumEpilogueThreads, kSingleCtaDispBarrierIdx);
                } else {
                    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
                }
            }
        } else {
            // Count experts' tokens
            read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
               atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
            });
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Get SM offset (~6.5 us)
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(shared_storage.expert_token_count[i]);
                shared_storage.expert_token_count[i] = static_cast<uint32_t>(
                    ptx::atomic_add(workspace.get_expert_send_count_ptr(i), send_value));
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Write source indices (~2 us with 512 tokens)
            read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
                const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
                const auto dst_slot_idx = atomicAdd_block(shared_storage.expert_token_count + expert_idx, 1);
                const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                    expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
                *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
            });

            // Grid sync
            comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(
                workspace, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
            );
        }

        // Write expert count
        if (sm_idx == 0) {
            // Push this launch's grid index to every peer for tagging combine readiness; +1 differs from a zeroed workspace
            DG_STATIC_ASSERT(kNumRanks <= kNumDispatchThreads, "Insufficient threads for the grid index push");
            if (not kEpochDispatch and thread_idx < kNumRanks) {
                // Graph replays reuse grid IDs. Clear local readiness before the
                // dispatch NVLink barrier permits this launch's peer notifications.
                *workspace.get_combine_ready_grid_idx_ptr(thread_idx) = 0;
                *sym_buffer.map(workspace.get_peer_grid_idx_ptr(sym_buffer.rank_idx), thread_idx) = ptx::get_grid_idx() + 1;
            }
            __syncwarp();

            const uint32_t count_stride = (kMultiWarpDisp and single_cta) ? (kNumDispatchThreads + kNumEpilogueThreads) : kNumDispatchThreads;
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += count_stride) {
                const auto dst_rank_idx = i / kNumExpertsPerRank;
                const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                const auto expert_status = single_cta
                    ? (static_cast<uint64_t>(kNumSMs) << 32) | shared_storage.expert_token_count[i]
                    : *workspace.get_expert_send_count_ptr(i);
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                    dst_rank_idx) = expert_status & 0xffffffff;
                if constexpr (not kEpochDispatch) {
                    ptx::atomic_add_sys(
                        sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                        expert_status);
                }
            }
        }
        // Compiler and hardware barrier: peer publications include all threads' stores.
        if (kMultiWarpDisp and single_cta and sm_idx == 0) {
            asm volatile("bar.sync %0, %1;" :: "r"(kSingleCtaDispBarrierIdx),
                         "r"(kNumDispatchThreads + kNumEpilogueThreads) : "memory");
        } else {
            asm volatile("bar.sync %0, %1;" :: "r"(kDispatchBarrierIdx),
                         "r"(kNumDispatchThreads) : "memory");
        }

        if constexpr (kEpochDispatch) {
            // CTA 0 publishes all count/slot stores, including zero-active
            // ranks, with a system release. Each CTA acquires the publications
            // itself, avoiding a grid-wide dispatch completion broadcast.
            if (sm_idx == 0 and thread_idx < kNumRanks)
                ptx::st_rel_sys(sym_buffer.map(
                    workspace.signals->dispatch_ready_epoch + sym_buffer.rank_idx,
                    thread_idx), shared_storage.launch_epoch);
            if (warp_idx == 0) {
                comm::wait_until([&]() {
                    return __all_sync(0xffffffff, lane_idx >= kNumRanks or
                        ptx::ld_acq_sys(workspace.signals->dispatch_ready_epoch + lane_idx) >=
                            shared_storage.launch_epoch);
                }, [&]() { printf("DeepGEMM dispatch epoch timeout: rank=%u, cta=%u\n",
                                   sym_buffer.rank_idx, sm_idx); });
            }
            asm volatile("bar.sync %0, %1;" :: "r"(kDispatchBarrierIdx),
                         "r"(kNumDispatchThreads) : "memory");
        } else {
            // Barrier before pulling
            comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                                 kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                /* After the grid sync above, there is no more writes by other SMs (except 0) */ false,
                /* After the NVLink barrier, there is a grid sync */ true
            );
        }

        if constexpr (kCacheExpertCounts) {
            if constexpr (kUseLptOrder) {
                if (warp_idx == 0) {
                    uint32_t count = 0;
                    if (lane_idx < kNumExpertsPerRank) {
                        if constexpr (kEpochDispatch) {
                            #pragma unroll
                            for (uint32_t peer = 0; peer < kNumRanks; ++peer)
                                count += static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(peer, lane_idx));
                        } else {
                            const auto raw = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(lane_idx));
                            DG_DEVICE_ASSERT(static_cast<uint32_t>(raw >> 32) == kNumSMs * kNumRanks);
                            count = static_cast<uint32_t>(raw);
                        }
                    }
                    // Descending warp bitonic sort over up to 32 local experts.
                    // Tie-break keeps ascending physical expert id; inactive lanes get key 0.
                    uint32_t key = (lane_idx < kNumExpertsPerRank)
                        ? ((count << 6) | (32u - lane_idx))
                        : 0u;
                    #pragma unroll
                    for (uint32_t k = 2; k <= 32; k <<= 1) {
                        #pragma unroll
                        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
                            const uint32_t partner = __shfl_xor_sync(0xffffffffu, key, j);
                            const bool dir = ((lane_idx & k) == 0u);
                            const bool is_lower = ((lane_idx & j) == 0u);
                            const bool take_max = (dir == is_lower);
                            key = take_max ? (key >= partner ? key : partner)
                                           : (key <= partner ? key : partner);
                        }
                    }
                    if (lane_idx < kNumExpertsPerRank) {
                        shared_storage.expert_token_count[lane_idx] = key >> 6;
                        shared_storage.expert_token_count[32u + lane_idx] = 32u - (key & 63u);
                    }
                    __syncwarp();
                }
            } else if constexpr (kEpochDispatch) {
                for (uint32_t expert = thread_idx; expert < kNumExpertsPerRank; expert += kNumDispatchThreads) {
                    uint32_t count = 0;
                    #pragma unroll
                    for (uint32_t peer = 0; peer < kNumRanks; ++peer)
                        count += static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(peer, expert));
                    shared_storage.expert_token_count[expert] = count;
                }
            } else if (warp_idx == 0) {
                for (uint32_t expert = lane_idx; expert < kNumExpertsPerRank; expert += 32) {
                    const auto count = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert));
                    DG_DEVICE_ASSERT(static_cast<uint32_t>(count >> 32) == kNumSMs * kNumRanks);
                    shared_storage.expert_token_count[expert] = static_cast<uint32_t>(count);
                }
            }
            // Both CTA schedulers join, including the otherwise idle follower.
            ptx::sync_unaligned(kNumDispatchThreads + 32, kExpertCountCacheBarrierIdx);
        }

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from remote ranks into local L1 buffer
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];

        // Per-rank counts for current expert (re-loaded when expert changes)
        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int current_pos_idx = -1;
        uint32_t current_expert_idx = 0;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t ep8_stripe_rows = 0, ep8_prefix_end = 0;
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        // Wait token data arrival
        scheduler.fetch_expert_recv_count();

        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
            // Advance expert until within the range
            int old_pos_idx = current_pos_idx;
            while (token_idx >= expert_end_idx) {
                if (++ current_pos_idx >= kNumExpertsPerRank)
                    break;

                // Update pool block offset for the new expert
                expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);

                // Move start and end to the next expert
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_pos_idx);
            }

            // Finish all tokens
            if (current_pos_idx >= kNumExpertsPerRank)
                break;

            // Load per-rank counts when expert changes
            if (old_pos_idx != current_pos_idx) {
                old_pos_idx = current_pos_idx;
                current_expert_idx = scheduler.get_expert_id(static_cast<uint32_t>(current_pos_idx));
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    stored_rank_count[i] = j < kNumRanks ?
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                }
                if constexpr (kNumRanks == 8) {
                    ep8_stripe_rows = __reduce_min_sync(0xffffffff, lane_idx < 8 ? stored_rank_count[0] : ~0u);
                    ep8_prefix_end = lane_idx < 8 ? (stored_rank_count[0] - ep8_stripe_rows) : 0u;
                    #pragma unroll
                    for (uint32_t step = 1; step < 8; step <<= 1) {
                        const uint32_t from = __shfl_up_sync(0xffffffff, ep8_prefix_end, step);
                        if (lane_idx >= step) ep8_prefix_end += from;
                    }
                }
            }

            // Rank selection: O(1) bit-striped + prefix lookup for EP8, generic min-peeling otherwise
            uint32_t current_rank_in_expert_idx;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t token_idx_in_rank;
            if constexpr (kNumRanks == 8) {
                if (token_idx_in_expert < ep8_stripe_rows * 8u) {
                    current_rank_in_expert_idx = token_idx_in_expert & 7u;
                    token_idx_in_rank = token_idx_in_expert >> 3;
                } else {
                    const uint32_t rem = token_idx_in_expert - ep8_stripe_rows * 8u;
                    const uint32_t later = __ballot_sync(0xffffffff, lane_idx < 8u and rem < ep8_prefix_end);
                    const uint32_t owner = static_cast<uint32_t>(__ffs(later) - 1);
                    const uint32_t begin = __shfl_sync(0xffffffff, ep8_prefix_end, (owner + 7u) & 7u);
                    current_rank_in_expert_idx = owner;
                    token_idx_in_rank = ep8_stripe_rows + rem - (owner ? begin : 0u);
                }
            } else {
                uint32_t remaining[kNumRanksPerLane];
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] = stored_rank_count[i];
                uint32_t offset = 0;
                uint32_t slot_idx = token_idx_in_expert;
                while (true) {
                    uint32_t num_actives_in_lane = 0;
                    uint32_t min_in_lane = 0xffffffff;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        num_actives_in_lane += remaining[i] > 0;
                        if (remaining[i] > 0)
                            min_in_lane = cute::min(min_in_lane, remaining[i]);
                    }
                    const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                    const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                    const uint32_t num_round_tokens = length * num_active_ranks;
                    if (slot_idx < num_round_tokens) {
                        const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                        uint32_t num_seen_ranks = 0;
                        current_rank_in_expert_idx = 0;
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                            const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                            const uint32_t num_active_lanes = __popc(mask);
                            if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                                current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                            num_seen_ranks += num_active_lanes;
                        }
                        token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                        break;
                    }

                    slot_idx -= num_round_tokens;
                    offset += length;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                        remaining[i] -= cute::min(remaining[i], length);
                }
            }

            // Read source token-topk index (written by remote dispatch via NVLink)
            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

            // Hidden bytes are divided into chunks
            constexpr uint32_t kNumHiddenTokenBytes = kHidden * kNumElemBits / 8;
            constexpr uint32_t kNumChunks = kNumHiddenTokenBytes / kNumBytesPerPull;
            DG_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kNumHiddenTokenBytes, "kNumBytesPerPull must divide the token bytes");
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;

            // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
            constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
            if constexpr (not kRingCoversFullPool) {
                const auto l1_empty_count_target = get_ring_wave_idx(pool_block_idx) * kNumL1BlockNs;
                if (l1_empty_count_target > 0) {
                    const auto empty_ptr = workspace.get_l1_empty_count_ptr(get_ring_block_idx(pool_block_idx));
                    while (ptx::ld_acq(empty_ptr) < l1_empty_count_target);
                }
            }

            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
            const auto dst_base_ptr = buffer.l1_token_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).get_base_ptr();
            const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                ptx::tma_store_1d(
                    math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull),
                    pull_buffer.get_base_ptr(), kNumBytesPerPull,
                    cute::TMA::CacheHintSm100::EVICT_LAST
                );
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };
            if constexpr (kUseFullPoolFP8FP4Path) {
                if (cute::elect_one_sync()) {
                    ptx::tma_load_1d(
                        pull_buffer.get_base_ptr(), src_base_ptr, pull_mbarrier, kNumHiddenTokenBytes);
                }
            } else {
                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumChunks; ++ i) {
                        ptx::tma_load_1d(
                            pull_buffer.get_base_ptr(),
                            math::advance_ptr(src_base_ptr, i * kNumBytesPerPull),
                            pull_mbarrier, kNumBytesPerPull
                        );
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumBytesPerPull);
                        i != (kNumChunks - 1) ? issue_and_wait_pull_store(i) : void();
                    }
                }
            }
            __syncwarp();

            // Load the weight on lane 0 only, so its remote latency overlaps with the SF copy below
            float weight = 0.0f;
            if (lane_idx == 0) {
                weight = *sym_buffer.map(
                    buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                    current_rank_in_expert_idx);
            }

            // Load and store SF (overlaps with last chunk's TMA load from remote)
            constexpr uint32_t kNumSFUint32 = kHidden / kSFChunkK;
            DG_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % kSFChunkK == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                current_rank_in_expert_idx);
            const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
            const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;
            const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_block);
            if constexpr (kNumSFUint32 % 4 == 0) {
                constexpr uint32_t kNumSFVec = kNumSFUint32 / 4;
                if (lane_idx < kNumSFVec) {
                    const uint4 vec = __ldcg(reinterpret_cast<const uint4*>(remote_sf_ptr) + lane_idx);
                    const uint32_t base = lane_idx * 4;
                    local_sf_ptr[(base + 0) * kNumSFRingTokens + sf_ring_token_idx] = vec.x;
                    local_sf_ptr[(base + 1) * kNumSFRingTokens + sf_ring_token_idx] = vec.y;
                    local_sf_ptr[(base + 2) * kNumSFRingTokens + sf_ring_token_idx] = vec.z;
                    local_sf_ptr[(base + 3) * kNumSFRingTokens + sf_ring_token_idx] = vec.w;
                }
            } else {
                #pragma unroll
                for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    if (j < kNumSFUint32)
                        local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = __ldcg(remote_sf_ptr + j);
                }
            }
            __syncwarp();

            // Store weights and metadata
            if (cute::elect_one_sync()) {
                *buffer.l1_topk_weights_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).template get_base_ptr<float>() = weight;

                if constexpr (kUseXScales) {
                    const auto x_scale = *sym_buffer.map(
                        buffer.input_x_scales_buffer.get_base_ptr<float>() + src_token_idx,
                        current_rank_in_expert_idx);
                    *buffer.l1_x_scales_buffer.get_data_buffer(get_ring_token_idx(pool_token_idx)).template get_base_ptr<float>() = x_scale;
                }

                if constexpr (kUseFullPoolFP8FP4Path) {
                    // Wait for the one-shot TMA token load to complete
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kNumHiddenTokenBytes);
                    ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);

                    // Store token to local L1 buffer via TMA (keep hot in L2 for L1 GEMM)
                    ptx::tma_store_1d(
                        dst_base_ptr, pull_buffer.get_base_ptr(), kNumHiddenTokenBytes,
                        cute::TMA::CacheHintSm100::EVICT_LAST);

                    // Write source metadata for combine write-back (logical pool token)
                    *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                        {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                    cute::tma_store_arrive();
                    ptx::tma_store_wait<0>();
                    ptx::red_add_rel(
                        workspace.get_l1_full_count_ptr(get_ring_block_idx(pool_block_idx)),
                        (token_idx == expert_end_idx - 1) ? BLOCK_M - (token_idx_in_expert % BLOCK_M) : 1u);
                } else {
                    // Write source metadata for combine write-back (logical pool token)
                    *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                        {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                    // Complete last chunk's store
                    issue_and_wait_pull_store(kNumChunks - 1);
                    const bool is_last_token = (token_idx == expert_end_idx - 1);
                    uint32_t ready_ring_block_idx = get_ring_block_idx(pool_block_idx);
                    if constexpr (kIsNVFP4 and not kRingCoversFullPool and kIntermediateHidden > 4096 and not kUseXScales) {
                        // Keep the ready-counter address local to this release. Reusing the
                        // empty-counter base across remote pulls spills dispatch registers.
                        asm volatile("mov.b32 %0, %1;" : "=r"(ready_ring_block_idx) : "r"(ready_ring_block_idx));
                    }
                    ptx::red_add_rel(
                        workspace.get_l1_full_count_ptr(ready_ring_block_idx),
                        is_last_token ? BLOCK_M - (token_idx_in_expert % BLOCK_M) : 1u
                    );
                }
            }
            __syncwarp();
        }

        // Clean workspace for the next usage, and also do cumulative stats
        // NOTES: it is overlapped with combine reduction epilogue
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            // SM 0: clear expert send count and schedule task counters
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync()) {
                *workspace.get_l1_task_count_ptr() = 0;
                *workspace.get_l2_task_count_ptr() = 0;
                *workspace.get_shared_l1_task_count_ptr() = 0;
                *workspace.get_shared_l2_task_count_ptr() = 0;
            }
            __syncwarp();
            for (uint32_t i = thread_idx; i < workspace.num_shared_l2_pool_blocks; i += kNumDispatchThreads)
                *workspace.get_shared_l2_full_count_ptr(i) = 0;
            __syncwarp();
        } else {
            // Other SMs: clean blocks
            for (uint32_t pos = sm_idx - 1; pos < kNumExpertsPerRank; pos += kNumSMs - 1) {
                const uint32_t phys_expert = scheduler.get_expert_id(pos);
                // Read expert token count before clearing
                const auto num_recv_tokens = kEpochDispatch ? scheduler.get_num_tokens(pos) :
                    static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(phys_expert));
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset (in scheduler position order)
                expert_pool_block_offset = scheduler.get_pool_block_offset(pos);

                // Wait read count ready
                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                // Clean expert token count, and add cumulative results
                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0) {
                    if constexpr (not kEpochDispatch)
                        *workspace.get_expert_recv_count_sum_ptr(phys_expert) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + phys_expert, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }

                // Clean per-rank token count
                if constexpr (not kEpochDispatch) {
                    for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
                        *workspace.get_expert_recv_count_ptr(j, phys_expert) = 0;
                }
                __syncwarp();

                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    const uint32_t rb = get_ring_block_idx(expert_pool_block_offset + j);
                    *workspace.get_l1_full_count_ptr(rb) = 0;
                    *workspace.get_l2_full_mask_ptr(rb) = 0;
                    if constexpr (not kRingCoversFullPool) {
                        *workspace.get_l1_empty_count_ptr(rb) = 0;
                        *workspace.get_l2_empty_count_ptr(rb) = 0;
                    }
                }
                __syncwarp();
            }
        }

        // With banked dispatch, a peer can write only the other metadata bank
        // until all ranks reach the next dispatch barrier. That barrier proves
        // this launch (including cleanup and combine) completed before reuse.
        if constexpr (not kEpochDispatch) {
            comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                                 kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                /* Before the NVLink barrier, there is a grid sync */ true,
                /* At the end of kernel does not need to sync */ false
            );
        }
    } else if (warp_idx == kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for tokens with SFA
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto tensor_map_a_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts :
                                          task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_acts :
                                          task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts :
                                        /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts;
            const auto tensor_map_sfa_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf :
                                            task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_acts_sf :
                                            task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_acts_sf :
                                          /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_acts_sf;
            const auto num_k_blocks = math::ceil_div(task_info.shape_k, BLOCK_K);

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;

            // Wait the entire token arrival
            if (task_info.block_phase == sched::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_full_count_ptr(block_idx);
                const auto num_expected_tokens = BLOCK_M * (pool_block_idx / kNumRingBlocks + 1);
                while (ptx::ld_acq(ptr) != num_expected_tokens);
            } else if (task_info.block_phase == sched::BlockPhase::SharedLinear2) {
                const auto ptr = workspace.get_shared_l2_full_count_ptr(block_idx);
                const auto num_expected_blocks = (SHARED_L2_SHAPE_K / BLOCK_N) * 2;
                while (ptx::ld_acq(ptr) != num_expected_blocks);
            }

            L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx), pool_block_idx / kNumRingBlocks);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (task_info.block_phase == sched::BlockPhase::Linear2)
                    l2_k_block_dependency.wait(k_block_idx);

                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute token offsets from block index
                uint32_t m_idx = block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * BLOCK_K_BYTES;
                const uint32_t sfa_m_idx = block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx * (BLOCK_K / kSFChunkK);

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += task_info.get_umma_aligned_valid_m() / 2;

                // TMA copy tokens and SFA, then arrive at full barrier
                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                        tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_a[stage_idx], k_idx, m_idx, 2, 0, kActsCacheHint);
                    tma::copy<SF_BLOCK_M, 1, 0>(
                        tensor_map_sfa_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfa[stage_idx], sfa_m_idx, sfa_k_idx, 2);
                    if constexpr (not kSingleTmaArrival) {
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(sizeof(SharedStorage::smem_a[0]) * 2 + sizeof(SharedStorage::smem_sfa[0]) * 2);
                        } else {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 1) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for weights with SF
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            const auto tensor_map_b_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights :
                                          task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights :
                                          task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights :
                                        /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights;
            const auto tensor_map_sfb_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights_sf :
                                            task_info.block_phase == sched::BlockPhase::Linear2 ? &tensor_map_l2_weights_sf :
                                            task_info.block_phase == sched::BlockPhase::SharedLinear1 ? &tensor_map_shared_l1_weights_sf :
                                          /*task_info.block_phase == sched::BlockPhase::SharedLinear2*/ &tensor_map_shared_l2_weights_sf;

            const auto shape_k = task_info.shape_k;
            const auto shape_n = task_info.shape_n;
            const auto shape_sfb_k = math::ceil_div(shape_k, kSFChunkK);
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const auto num_k_blocks = math::ceil_div(shape_k, BLOCK_K);

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute weight offset
                uint32_t n_idx = task_info.is_shared() ? n_block_idx * BLOCK_N : task_info.local_expert_idx * shape_n + n_block_idx * BLOCK_N;
                uint32_t k_idx = k_block_idx * BLOCK_K_BYTES;
                uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
                uint32_t sfb_k_idx = task_info.is_shared() ? k_block_idx * (BLOCK_K / kSFChunkK) : task_info.local_expert_idx * shape_sfb_k + k_block_idx * (BLOCK_K / kSFChunkK);

                // TMA copy weights with SF
                if constexpr (kUseTrtllmWeights) {
                    // L1's row swap is handled in the epilogue; L2's shuffle in the descriptor.
                    if (task_info.block_phase == sched::BlockPhase::Linear1) {
                        if (cute::elect_one_sync()) {
                            tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(
                                tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], k_idx, n_idx, 2);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t atom = 0; atom < BLOCK_K_BYTES / 128; ++ atom) {
                            auto* tile = shared_storage.smem_b[stage_idx] + atom * LOAD_BLOCK_N * 128;
                            auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
                            const auto cache_hint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
                            if (cute::elect_one_sync()) {
                                cute::SM100_TMA_2SM_LOAD_4D::copy(
                                    tensor_map_b_ptr, full, cache_hint, tile,
                                    k_idx + atom * 128, 0, 0, n_idx / 32);
                            }
                        }
                    }
                    __syncwarp();
                    if (cute::elect_one_sync()) {
                        const bool is_l1 = task_info.block_phase == sched::BlockPhase::Linear1;
                        auto* full = reinterpret_cast<uint64_t*>(&shared_storage.full_barriers[stage_idx]);
                        const auto hint = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_NORMAL);
                        const uint32_t sf_row_block = n_idx / 128;
                        const uint32_t sf_k_chunk = k_block_idx * kNumSFChunksPerBlock;
                        if (is_l1)
                            cute::SM100_TMA_2SM_LOAD_3D::copy(
                                tensor_map_sfb_ptr, full, hint, shared_storage.smem_sfb[stage_idx],
                                0, sf_k_chunk, sf_row_block);
                        else
                            cute::SM100_TMA_2SM_LOAD_5D::copy(
                                tensor_map_sfb_ptr, full, hint, shared_storage.smem_sfb[stage_idx],
                                0, 0, 0, sf_k_chunk, sf_row_block);
                        if (is_leader_cta)
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(
                                (sizeof(SharedStorage::smem_b[0]) + sizeof(SharedStorage::smem_sfb[0])) * 2);
                        else
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                } else if (cute::elect_one_sync()) {
                    constexpr uint32_t kActTxBytes = kSingleTmaArrival
                        ? (sizeof(SharedStorage::smem_a[0]) * 2 + sizeof(SharedStorage::smem_sfa[0]) * 2) : 0u;
                    if (task_info.is_shared()) {
                        tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, shared_b_dtype_t>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], reinterpret_cast<shared_b_dtype_t*>(shared_storage.smem_b[stage_idx]), k_idx, n_idx, 2);
                        tma::copy<BLOCK_N, 1, 0>(
                            tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(sizeof(SharedStorage::smem_b[0]) * 2 + sizeof(SharedStorage::smem_sfb[0]) * 2 + kActTxBytes);
                        } else if constexpr (not kSingleTmaArrival) {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    } else {
                        constexpr uint64_t kWeightCacheHint = static_cast<uint64_t>(
                            kWeightEvictFirst ? cute::TMA::CacheHintSm100::EVICT_FIRST
                                              : cute::TMA::CacheHintSm100::EVICT_NORMAL);
                        tma::copy<BLOCK_K_BYTES, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx], k_idx, n_idx, 2, 0, kWeightCacheHint);
                        tma::copy<BLOCK_N, 1, 0>(
                            tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2, 0, kWeightCacheHint);
                        if (is_leader_cta) {
                            shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(sizeof(SharedStorage::smem_b[0]) * kNumRoutedBTxTiles + sizeof(SharedStorage::smem_sfb[0]) * 2 + kActTxBytes);
                        } else if constexpr (not kSingleTmaArrival) {
                            shared_storage.full_barriers[stage_idx].arrive(0u);
                        }
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 2) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta) {
            // Make instruction descriptor with block scaling
            // NOTES: always swap A/B
            auto routed_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                    mma_b_fmt_t, mma_a_fmt_t, float, sf_fmt_t,
                    UMMA_M, UMMA_N,
                    cute::UMMA::Major::K, cute::UMMA::Major::K
                >();
            auto shared_instr_desc = cute::UMMA::make_instr_desc_block_scaled<
                mma_shared_b_fmt_t, mma_a_fmt_t, float, sf_fmt_t,
                UMMA_M, UMMA_N,
                cute::UMMA::Major::K, cute::UMMA::Major::K
            >();
            auto sf_desc = mma::sm100::make_sf_desc(nullptr);

            DG_STATIC_ASSERT(sizeof(weight_dtype_t) == sizeof(shared_b_dtype_t), "Weight SMEM descriptors must use identical addressing");
            DG_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, UMMA_BLOCK_K_BYTES, kSwizzleAMode>(shared_storage.smem_a[0], 0, 0);
            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, UMMA_BLOCK_K_BYTES, kSwizzleBMode>(shared_storage.smem_b[0], 0, 0);
            const uint32_t a_desc_lo = a_desc.lo;
            const uint32_t b_desc_lo = b_desc.lo;

            // Checks for MMA instructions
            DG_STATIC_ASSERT((UMMA_M == 64  and UMMA_N %  8 == 0 and  8 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256) or
                             (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
                             "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            task_info_t task_info;
            while (scheduler.get_next_task(task_info)) {
                const auto num_k_blocks = task_info.shape_k / BLOCK_K;

                // Dynamic update of UMMA N based on effective M
                auto& instr_desc = task_info.is_shared() ? shared_instr_desc : routed_instr_desc;
                mma::sm100::update_instr_desc_with_umma_n(instr_desc, task_info.get_umma_aligned_valid_m());

                // Wait tensor memory empty barrier arrival
                const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[accum_stage_idx].wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                // Empty barrier arrival
                auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.empty_barriers[stage_idx]));

                    // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(&shared_storage.tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

                // Launch MMAs
                #pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    // Wait TMA load completion
                    shared_storage.full_barriers[stage_idx].wait(phase);
                    ptx::tcgen05_after_thread_sync();

                    const uint32_t a_desc_base_lo = a_desc_lo + stage_idx * sizeof(SharedStorage::smem_a[0]) / 16;
                    const uint32_t b_desc_base_lo = b_desc_lo + stage_idx * sizeof(SharedStorage::smem_b[0]) / 16;
                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t sf_chunk_idx = 0; sf_chunk_idx < BLOCK_K / kSFChunkK; ++ sf_chunk_idx) {
                            // UTCCP copy SFA and SFB to TMEM
                            using cute_utccp_t = cute::SM100_UTCCP_4x32dp128bit_2cta;
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_M / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfa[stage_idx] + sf_chunk_idx * SF_BLOCK_M + i * kNumUTCCPAlignedElems;
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFA + i * 4);
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < SF_BLOCK_N / kNumUTCCPAlignedElems; ++ i) {
                                auto smem_ptr = shared_storage.smem_sfb[stage_idx] +
                                    (kUseTrtllmWeights
                                        ? i * (kNumSFChunksPerBlock * kNumUTCCPAlignedElems) + sf_chunk_idx * kNumUTCCPAlignedElems
                                        : sf_chunk_idx * SF_BLOCK_N + i * kNumUTCCPAlignedElems);
                                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                                cute_utccp_t::copy(sf_desc, kTmemStartColOfSFB + i * 4);
                            }

                            // Issue UMMA
                            #pragma unroll
                            for (uint32_t k = 0; k < kNumMMAsPerSFChunk; ++ k) {
                                const uint32_t mma_idx = sf_chunk_idx * kNumMMAsPerSFChunk + k;
                                const uint32_t atom_byte_offset = (mma_idx * UMMA_K_BYTES / UMMA_BLOCK_K_BYTES) * UMMA_BLOCK_K_BYTES;
                                const uint32_t in_atom_byte_idx = mma_idx * UMMA_K_BYTES - atom_byte_offset;
                                // `kind::mxf4` uses `scale_vec::2X`
                                const uint32_t sf_id = kIsMXFP4 ? k * 2 : k;
                                const auto runtime_instr_desc =
                                    mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, sf_id, sf_id);
                                a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(a_desc_base_lo, atom_byte_offset * LOAD_BLOCK_M, in_atom_byte_idx);
                                b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                    cute::UMMA::Major::K, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(b_desc_base_lo, atom_byte_offset * LOAD_BLOCK_N, in_atom_byte_idx);
                                if constexpr (kIsNVFP4) {
                                    ptx::SM100_MMA_MXF4NVF4_2x1SM_SS::fma(
                                        b_desc, a_desc, accum_stage_idx * UMMA_N,
                                        k_block_idx > 0 or mma_idx > 0, runtime_instr_desc,
                                        kTmemStartColOfSFB, kTmemStartColOfSFA);
                                } else if constexpr (kIsMXFP4) {
                                    ptx::SM100_MMA_MXF4_2x1SM_SS::fma(
                                        b_desc, a_desc, accum_stage_idx * UMMA_N,
                                        k_block_idx > 0 or mma_idx > 0, runtime_instr_desc,
                                        kTmemStartColOfSFB, kTmemStartColOfSFA);
                                } else {
                                    ptx::SM100_MMA_MXF8F6F4_2x1SM_SS::fma(
                                        b_desc, a_desc, accum_stage_idx * UMMA_N,
                                        k_block_idx > 0 or mma_idx > 0, runtime_instr_desc,
                                        kTmemStartColOfSFB, kTmemStartColOfSFA);
                                }
                            }
                        }
                    }
                    __syncwarp();

                    // Commit to the mbarrier object
                    // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by `tcgen05.commit`
                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                }
            }

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0) {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                shared_storage.tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages].wait(accum_phase_idx);
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 3) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        if constexpr (kCacheExpertCounts)
            ptx::sync_unaligned(kNumDispatchThreads + 32, kExpertCountCacheBarrierIdx);

        // Do mainloop by the leader CTA
        if (is_leader_cta)
            scheduler.mainloop(num_tokens);
    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // NOTES: we also forbid two CTAs to share the same SM and its tensor memory
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&shared_storage.tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;
        DG_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                         kNumEpilogueWarps % 4 == 0, "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M` size
        //  - `STORE_BLOCK_M` in further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t ATOM_M = 8;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M / ATOM_M;
        DG_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        DG_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        DG_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");
        DG_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

        // Assist CTA 0 single-CTA dispatch with all 8 epilogue warps (384 total threads = 3x speedup!)
        if constexpr (kMultiWarpDisp) {
            const bool single_cta = kEpochDispatch && kNumRanks == 8 && num_tokens <= kSingleCtaMaxTokens;
            if (sm_idx == 0 and single_cta) {
                if constexpr (kFusedPostNormPartials) {
                    const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr();
                    const uint32_t disp_tid0 = kNumDispatchThreads + epilogue_thread_idx;
                    for (uint32_t i = disp_tid0; i < num_tokens * kNumTopk; i += (kNumDispatchThreads + kNumEpilogueThreads))
                        sum_sq_ptr[i] = 0.0f;
                }
                constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
                constexpr uint32_t kDispWarps = kNumDispatchWarps + kNumEpilogueWarps;
                const uint32_t disp_warp = kNumDispatchWarps + epilogue_warp_idx;
                for (uint32_t base = disp_warp * kNumTokensPerWarp; base < num_tokens;
                     base += kDispWarps * kNumTokensPerWarp) {
                    const uint32_t row = base + lane_idx / kNumTopk;
                    if (row < num_tokens && lane_idx < kNumActivateLanes) {
                        const uint32_t item = base * kNumTopk + lane_idx;
                        const int expert = static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[item]);
                        if (expert >= 0) {
                            const auto slot = atomicAdd_block(shared_storage.expert_token_count + expert, 1);
                            const auto dst = workspace.get_src_token_topk_idx_ptr(
                                expert % kNumExpertsPerRank, sym_buffer.rank_idx, slot);
                            *sym_buffer.map(dst, expert / kNumExpertsPerRank) = item;
                        }
                    }
                }
                ptx::sync_aligned(kNumDispatchThreads + kNumEpilogueThreads, kSingleCtaDispBarrierIdx);
                const uint32_t disp_tid = kNumDispatchThreads + epilogue_thread_idx;
                for (uint32_t i = disp_tid; i < kNumExperts; i += (kNumDispatchThreads + kNumEpilogueThreads)) {
                    const auto dst_rank_idx = i / kNumExpertsPerRank;
                    const auto dst_local_expert_idx = i % kNumExpertsPerRank;
                    *sym_buffer.map(
                        workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                        dst_rank_idx) = shared_storage.expert_token_count[i];
                }
                asm volatile("bar.sync %0, %1;" :: "r"(kSingleCtaDispBarrierIdx),
                             "r"(kNumDispatchThreads + kNumEpilogueThreads) : "memory");
            }
        }

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            // Now we can release the task
            scheduler.release_task_info(kWarpConsumerCredits);

            const auto release_tmem = [&]() {
                ptx::tcgen05_before_thread_sync();
                if constexpr (kWarpConsumerCredits) __syncwarp();
                if (not kWarpConsumerCredits or cute::elect_one_sync())
                    shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
            };

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = get_ring_block_idx(pool_block_idx);
            const uint32_t block_idx = task_info.is_shared() ? pool_block_idx : ring_block_idx;
            const uint32_t ring_m_idx = ring_block_idx * BLOCK_M;  // Ring-buffer offset for reusable data buffers
            const uint32_t m_idx = block_idx * BLOCK_M;
            const uint32_t pool_m_idx = pool_block_idx * BLOCK_M;  // Full-pool offset for non-ring metadata
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            uint32_t n_idx = n_block_idx * BLOCK_N;

            if (task_info.block_phase == sched::BlockPhase::Linear1 or task_info.block_phase == sched::BlockPhase::SharedLinear1) {
                if (not task_info.is_shared()) {
                    // Wait L2 block empty
                    if constexpr (not kRingCoversFullPool) {
                        const auto l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
                        const auto num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * get_ring_wave_idx(pool_block_idx);
                        while (ptx::ld_acq(l2_empty_ptr) != num_expected_blocks);
                    }
                }

                // Unified L1 epilogue: SwiGLU in-place using granularity 8 interleaved weights
                // With `SM100_TMEM_LOAD_16dp256b1x`, gate/up pairs are:
                float stored_cached_weight = 1.0f;
                float stored_cached_x_scale = 1.0f;

                float2 l1_alpha = {1.0f, 1.0f};
                if constexpr (kWithL1Alphas) {
                    if (not task_info.is_shared())
                        l1_alpha = __ldg(reinterpret_cast<const float2*>(l1_alphas) +
                                         task_info.local_expert_idx);
                }

                // fc2 input global scale; the caller folds the inverse into `l2_alphas`
                float l2_act_gs = 1.0f;
                if constexpr (kWithL2ActScales) {
                    if (not task_info.is_shared())
                        l2_act_gs = __ldg(l2_act_scales + task_info.local_expert_idx);
                }

                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        release_tmem();
                        break;
                    }

                    // Iterate all atoms in the store block
                    uint2 raw_values_hoisted[kEarlyTmemRelease and kNumAtomsPerStore > 1 ? kNumAtomsPerStore : 1][4];
                    if constexpr (kEarlyTmemRelease and kNumAtomsPerStore > 1) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            const uint32_t j = s * kNumAtomsPerStore + i;
                            uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                                   raw_values_hoisted[i][0].x, raw_values_hoisted[i][0].y, raw_values_hoisted[i][1].x, raw_values_hoisted[i][1].y);
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                                   raw_values_hoisted[i][2].x, raw_values_hoisted[i][2].y, raw_values_hoisted[i][3].x, raw_values_hoisted[i][3].y);
                        }
                        cutlass::arch::fence_view_async_tmem_load();
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1) {
                            release_tmem();
                        }
                    }

                    constexpr uint32_t kNumActPairs = kUseRelu2 ? 4u : 2u;
                    float2 activation_values[kNumAtomsPerStore][kNumActPairs];
                    float2 amax_values[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        // Load weights from global into register cache per 32 tokens
                        // NOTES: the post-expert norm applies the top-k weight in the combine
                        DG_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                        if (not kWithPostExpertNorm and not task_info.is_shared() and
                            (j * ATOM_M) % 32 == 0 and
                            (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                            stored_cached_weight = *buffer.l1_topk_weights_buffer
                                .get_data_buffer(ring_m_idx + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx)
                                .template get_base_ptr<float>();
                        }

                        // Per-token L1 input outer scales, cached like the topk weights.
                        // Routed rows read the ring copy made at dispatch; shared rows
                        // read the local input scales directly.
                        if constexpr (kUseXScales) {
                            if ((j * ATOM_M) % 32 == 0 and
                                (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                                const uint32_t row = epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx;
                                stored_cached_x_scale = task_info.is_shared() ?
                                    *buffer.input_x_scales_buffer.get_data_buffer(m_idx + row).template get_base_ptr<float>() :
                                    *buffer.l1_x_scales_buffer.get_data_buffer(ring_m_idx + row).template get_base_ptr<float>();
                            }
                        }
                        const float2 x_scales = kUseXScales ? float2{
                            ptx::exchange(stored_cached_x_scale, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                            ptx::exchange(stored_cached_x_scale, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)
                        } : float2{1.0f, 1.0f};
                        const float2 gate_scales = kWithL1Alphas ?
                            __fmul2_rn(x_scales, {l1_alpha.x, l1_alpha.x}) : x_scales;
                        const float2 up_scales = kWithL1Alphas ?
                            __fmul2_rn(x_scales, {l1_alpha.y, l1_alpha.y}) : x_scales;

                        // Load weights from register cache
                        float2 weights = {1.0f, 1.0f};
                        if constexpr (not kWithPostExpertNorm) {
                            weights = {
                                ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                                ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)
                            };
                        }
                        if constexpr (kWithL2ActScales)
                            weights = __fmul2_rn(weights, {l2_act_gs, l2_act_gs});

                        // Load from TMEM (or use hoisted values)
                        uint2 raw_values[4];
                        if constexpr (kEarlyTmemRelease and kNumAtomsPerStore > 1) {
                            #pragma unroll
                            for (uint32_t q = 0; q < 4; ++ q) raw_values[q] = raw_values_hoisted[i][q];
                        } else {
                            uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                                   raw_values[0].x, raw_values[0].y, raw_values[1].x, raw_values[1].y);
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                                   raw_values[2].x, raw_values[2].y, raw_values[3].x, raw_values[3].y);
                            cutlass::arch::fence_view_async_tmem_load();

                            // Signal tensor memory consumed on the last atom
                            if (j == WG_BLOCK_M / ATOM_M - 1) {
                                release_tmem();
                            }
                        }

                        // Apply the selected activation: non-gated ReLU^2, SwiGLU, OAI SwiGLU, or Kimi-K3 SiTU
                        auto fp32_values = reinterpret_cast<float2*>(raw_values);
                        if constexpr (kUseRelu2) {
                            #pragma unroll
                            for (uint32_t q = 0; q < 4; ++ q) {
                                float2 v = fp32_values[q];
                                if constexpr (kUseXScales or kWithL1Alphas)
                                    v = __fmul2_rn(v, gate_scales);
                                v.x = fmaxf(v.x, 0.0f);
                                v.y = fmaxf(v.y, 0.0f);
                                float2 sq = __fmul2_rn(v, v);
                                if constexpr (not kWithPostExpertNorm or kWithL2ActScales)
                                    sq = __fmul2_rn(sq, weights);
                                activation_values[i][q] = sq;
                            }
                        } else {
                            // TRT keeps `row ^ 8`, so up precedes gate
                            constexpr uint32_t kGateSlot = kUseTrtllmWeights ? 1u : 0u;
                            constexpr uint32_t kUpSlot = 1u - kGateSlot;
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                if constexpr (kUseXScales or kWithL1Alphas) {
                                    fp32_values[k * 2 + kGateSlot] = __fmul2_rn(fp32_values[k * 2 + kGateSlot], gate_scales);
                                    fp32_values[k * 2 + kUpSlot] = __fmul2_rn(fp32_values[k * 2 + kUpSlot], up_scales);
                                }
                                auto bf16_gate = __float22bfloat162_rn(fp32_values[k * 2 + kGateSlot]);
                                auto bf16_up =   __float22bfloat162_rn(fp32_values[k * 2 + kUpSlot]);

                                // Clamp (SwiGLU-with-limit only; SiTU soft-clips below)
                                if constexpr (not kUseSitu and kActivationClamp != cute::numeric_limits<float>::infinity()) {
                                    bf16_gate = __hmin2(bf16_gate, {kActivationClamp, kActivationClamp});
                                    bf16_up = __hmax2(bf16_up, {-kActivationClamp, -kActivationClamp});
                                    bf16_up = __hmin2(bf16_up, {kActivationClamp, kActivationClamp});
                                }

                                constexpr bool kIsOAISwiGLU = kSwiGLUAlpha != 0.0f;
                                auto gate = __bfloat1622float2(bf16_gate);
                                auto up = __bfloat1622float2(bf16_up);
                                if constexpr (kUseSitu) {
                                    // Tanh-bounded gate and soft-clipped up branch.
                                    gate = sm100_fp8_fp4_mega_moe_situ_gate<kFastMath, kSituBeta, kSituLinearBeta>(gate);
                                    up = sm100_fp8_fp4_mega_moe_situ_up<kFastMath, kSituBeta, kSituLinearBeta>(up);
                                } else {
                                    // SwiGLU: silu(gate) * up
                                    const auto sigmoid_in = kIsOAISwiGLU ?
                                        __fmul2_rn(gate, {kSwiGLUAlpha, kSwiGLUAlpha}) : gate;
                                    const auto neg_gate_exp = make_float2(
                                        kFastMath ? __expf(-sigmoid_in.x) : expf(-sigmoid_in.x),
                                        kFastMath ? __expf(-sigmoid_in.y) : expf(-sigmoid_in.y));
                                    const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                                    float2 sig;
                                    if constexpr (kFastMath) {
                                        sig = {math::fast_rcp(denom.x), math::fast_rcp(denom.y)};
                                    } else {
                                        sig = {1.0f / denom.x, 1.0f / denom.y};
                                    }
                                    gate = __fmul2_rn(gate, sig);
                                    if constexpr (kIsOAISwiGLU)
                                        up = __fadd2_rn(up, {1.0f, 1.0f});
                                }
                                activation_values[i][k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
                            }
                        }

                        // Amax reduction (thread-level)
                        float2 thread_local_amax = {0.f, 0.f};
                        #pragma unroll
                        for (uint32_t k = 0; k < kNumActPairs; ++ k) {
                            thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
                            thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
                        }

                        // Amax reduction (warp-level)
                        amax_values[i].x = math::warp_reduce<4, true>(
                            thread_local_amax.x, math::ReduceMax<float>());
                        amax_values[i].y = math::warp_reduce<4, true>(
                            thread_local_amax.y, math::ReduceMax<float>());

                        // Reduce amax (warp-pair-level; unnecessary for kUseRelu2 where 1 warp = 32 cols = 1 MXFP8 group!)
                        if constexpr (not kUseRelu2) {
                            if (not kIsNVFP4 and lane_idx < 4)
                                shared_storage.amax_reduction[epilogue_warp_idx][i * (ATOM_M / 2) + lane_idx] = amax_values[i];
                        }
                        __syncwarp();
                    }

                    // Wait shared memory release from previous TMA store
                    // And fence `shared_storage.amax_reduction`
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Cast into the L1 output dtype and store into shared memory
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // Calculate SF
                        float2 sf, sf_inv;
                        uint2 sf_bits;
                        if constexpr (kIsNVFP4) {
                            math::get_nvfp4_sf_inv_from_lut(amax_values[i], shared_storage.nvfp4_sf_inv_lut,
                                                            sf_inv, sf_bits);
                        } else {
                            if constexpr (not kUseRelu2) {
                                // Reduce amax (warp-pair-level)
                                const float2 wp_amax =
                                    shared_storage.amax_reduction[epilogue_warp_idx ^ 1][i * (ATOM_M / 2) + lane_idx % 4];
                                amax_values[i].x = cute::max(amax_values[i].x, wp_amax.x);
                                amax_values[i].y = cute::max(amax_values[i].y, wp_amax.y);
                            }
                            if constexpr (kIsMXFP4)
                                math::get_e2m1_sf_and_sf_inv(amax_values[i], sf, sf_inv);
                            else
                                math::get_e4m3_sf_and_sf_inv(amax_values[i], sf, sf_inv);
                            sf_bits = {*reinterpret_cast<const uint32_t*>(&sf.x) >> 23,
                                       *reinterpret_cast<const uint32_t*>(&sf.y) >> 23};
                        }

                        // Cast
                        const float2 first = __fmul2_rn(activation_values[i][0], sf_inv);
                        const float2 second = __fmul2_rn(activation_values[i][1], sf_inv);

                        const auto smem_base = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx])
                            + i * ATOM_M * L1_OUT_BLOCK_N_BYTES;
                        if constexpr (kUseRelu2) {
                            // Non-gated ReLU^2 MXFP8: 1 warp = 32 cols = 2 x 16B bank groups -> single hardware STSM.x2 (128B swizzle)!
                            const float2 third = __fmul2_rn(activation_values[i][2], sf_inv);
                            const float2 fourth = __fmul2_rn(activation_values[i][3], sf_inv);
                            const auto fp8_lo = __nv_fp8x4_e4m3(make_float4(first.x, first.y, second.x, second.y));
                            const auto fp8_hi = __nv_fp8x4_e4m3(make_float4(third.x, third.y, fourth.x, fourth.y));
                            const uint32_t row = lane_idx & 7u;
                            const uint32_t col = warp_idx_in_wg * 2u + ((lane_idx >> 3) & 1u);
                            const auto smem_ptr = smem_base
                                + row * L1_OUT_BLOCK_N_BYTES
                                + (col ^ row) * kNumBankGroupBytes;
                            ptx::SM100_U8x8_STSM_T<__nv_fp8x4_e4m3>::copy(fp8_lo, fp8_hi, smem_ptr);
                        } else if constexpr (kIsFP4Acts) {
                            const uint32_t packed = math::cast_into_e2m1x2_pairs(first, second);
                            const uint32_t byte_in_row = warp_idx_in_wg * (L1_OUT_BLOCK_N_BYTES / 4) + lane_idx / 4;
                            #pragma unroll
                            for (uint32_t t = 0; t < 2; ++ t) {
                                const uint32_t row = (lane_idx % 4) * 2 + t;
                                // 32B swizzle: 2 bank groups, XOR-ed by `row / 4`
                                const uint32_t swizzled_byte =
                                    ((byte_in_row / kNumBankGroupBytes) ^ ((row / 4) & 1)) * kNumBankGroupBytes +
                                    byte_in_row % kNumBankGroupBytes;
                                smem_base[row * L1_OUT_BLOCK_N_BYTES + swizzled_byte] =
                                    static_cast<uint8_t>(packed >> (t * 8));
                            }
                        } else {
                            const auto fp8x4_values = __nv_fp8x4_e4m3(make_float4(first.x, first.y, second.x, second.y));

                            // STSM
                            uint32_t row = lane_idx;
                            uint32_t col = warp_idx_in_wg;
                            const auto smem_ptr = smem_base
                                + row * L1_OUT_BLOCK_N_BYTES
                                // Use 64B swizzle for SwiGLU, so divided by 2
                                + (col ^ (row / 2)) * kNumBankGroupBytes;
                            ptx::SM100_U8x4_STSM_T<__nv_fp8x4_e4m3>::copy(fp8x4_values, smem_ptr);
                        }

                        // Store SF to `buffer.l2_sf_buffer` (MN-major layout)
                        // For kUseRelu2, stage all 4 warps' bytes in unused `amax_reduction` SMEM and emit
                        // a single coalesced 32-bit global store after the existing WG sync (4x fewer stores!).
                        if constexpr (kUseRelu2) {
                            DG_STATIC_ASSERT(kNumAtomsPerStore * 4u <= 32u, "Too many atoms for single-warp SF flush");
                            if (lane_idx < 4) {
                                auto* sf_smem = reinterpret_cast<uint8_t*>(
                                    &shared_storage.amax_reduction[epilogue_wg_idx * 4][0]);
                                const uint32_t slot = i * 4u + lane_idx;
                                sf_smem[slot * 8u + warp_idx_in_wg] = static_cast<uint8_t>(sf_bits.x);
                                sf_smem[slot * 8u + 4u + warp_idx_in_wg] = static_cast<uint8_t>(sf_bits.y);
                            }
                        } else if ((kIsNVFP4 or warp_idx_in_wg % 2 == 0) and lane_idx < 4) {
                            const uint32_t k_idx = kIsNVFP4 ? n_block_idx * 4 + warp_idx_in_wg
                                                            : n_block_idx * 2 + warp_idx_in_wg / 2;
                            const uint32_t k_uint_idx = k_idx / 4, byte_idx = k_idx % 4;
                            const uint32_t mn_stride = (task_info.is_shared() ? kNumSharedSFTokens : kNumSFRingTokens) * sizeof(uint32_t);
                            const auto sf_base_ptr = task_info.is_shared() ?
                                buffer.shared_l2_sf_buffer.get_base_ptr<uint8_t>() : buffer.l2_sf_buffer.get_base_ptr<uint8_t>();
                            const uint32_t token_base_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                            __builtin_assume(token_base_idx < BLOCK_M);
                            const auto sf_token_idx = block_idx * SF_BLOCK_M
                                + transform_sf_token_idx(token_base_idx) + (lane_idx * 2) * 4;
                            const auto sf_addr = k_uint_idx * mn_stride + sf_token_idx * static_cast<uint32_t>(sizeof(uint32_t)) + byte_idx;
                            sf_base_ptr[sf_addr] = static_cast<uint8_t>(sf_bits.x);
                            sf_base_ptr[sf_addr + 4 * static_cast<uint32_t>(sizeof(uint32_t))] =
                                static_cast<uint8_t>(sf_bits.y);
                        }
                        __syncwarp();
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Flush packed 4-byte SF words from warp 1 in parallel with warp 0's TMA store
                    if constexpr (kUseRelu2) {
                        if (warp_idx_in_wg == 1 and lane_idx < kNumAtomsPerStore * 4u) {
                            const uint32_t i_sf = lane_idx >> 2;
                            const uint32_t l_sf = lane_idx & 3u;
                            const auto* sf_u32 = reinterpret_cast<const uint32_t*>(
                                &shared_storage.amax_reduction[epilogue_wg_idx * 4][0]);
                            const uint32_t w_x = sf_u32[lane_idx * 2u + 0u];
                            const uint32_t w_y = sf_u32[lane_idx * 2u + 1u];
                            const uint32_t mn_stride_u32 = task_info.is_shared() ? kNumSharedSFTokens : kNumSFRingTokens;
                            auto* sf_base_u32 = task_info.is_shared() ?
                                buffer.shared_l2_sf_buffer.get_base_ptr<uint32_t>() : buffer.l2_sf_buffer.get_base_ptr<uint32_t>();
                            const uint32_t token_base_idx = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i_sf * ATOM_M;
                            __builtin_assume(token_base_idx < BLOCK_M);
                            const auto sf_token_idx = block_idx * SF_BLOCK_M
                                + transform_sf_token_idx(token_base_idx) + (l_sf * 2u) * 4u;
                            const auto sf_idx_u32 = n_block_idx * mn_stride_u32 + sf_token_idx;
                            sf_base_u32[sf_idx_u32] = w_x;
                            sf_base_u32[sf_idx_u32 + 4u] = w_y;
                        }
                    }

                    // Issue TMA store after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N_BYTES;
                        const auto tensor_map_l1_output_ptr = task_info.is_shared() ? &tensor_map_shared_l1_output : &tensor_map_l1_output;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            tensor_map_l1_output_ptr,
                            shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx],
                            out_n_idx,
                            m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify L2 and increment L1 empty count
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    if (task_info.is_shared()) {
                        ptx::red_add_rel(
                            workspace.get_shared_l2_full_count_ptr(pool_block_idx), 1u);
                    } else {
                        L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);

                        // Increment L1 empty count for this physical slot (only needed when ring wraps)
                        if constexpr (not kRingCoversFullPool) {
                            ptx::red_add(
                                workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                        }
                    }
                }
                __syncwarp();
            } else {
                // Increment L2 empty count for this physical slot (one per N block)
                if constexpr (not kRingCoversFullPool) {
                    if (not task_info.is_shared()) {
                        if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                            ptx::red_add(
                                workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);
                        }
                    }
                }
                __syncwarp();

                DG_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;

                float l2_alpha = 1.0f;
                if constexpr (kWithL2Alphas) {
                    if (not task_info.is_shared())
                        l2_alpha = __ldg(l2_alphas + task_info.local_expert_idx);
                }

                // Hoist invariant per-expert RMSNorm weights (8 FP32 = 2x float4) once per M-block
                // instead of reloading 4x float2 on every row (eliminates ~93% of norm weight loads at BM=240).
                float2 cached_exp_w[4];
                if constexpr (kFusedPostNormPartials and kPostNormPerExpert) {
                    if (not task_info.is_shared()) {
                        const uint32_t elem_base_hoist = n_idx + (lane_idx % 16) * 8;
                        const float4* exp_w4 = reinterpret_cast<const float4*>(
                            post_expert_norm_weight +
                            static_cast<uint64_t>(task_info.local_expert_idx) * kHidden + elem_base_hoist);
                        const float4 w_lo = __ldg(exp_w4 + 0);
                        const float4 w_hi = __ldg(exp_w4 + 1);
                        cached_exp_w[0] = {w_lo.x, w_lo.y};
                        cached_exp_w[1] = {w_lo.z, w_lo.w};
                        cached_exp_w[2] = {w_hi.x, w_hi.y};
                        cached_exp_w[3] = {w_hi.z, w_hi.w};
                    }
                }

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                #pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++ s) {
                    // Early break if the entire store block is beyond the valid token range
                    // TODO: check performance
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m) {
                        release_tmem();
                        break;
                    }

                    // Read the source metadata of this warp's rows before the TMEM loads to overlap the latency
                    layout::TokenSrcMetadata cached_src_metadata[kNumRowsPerWarp];
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        if (m_idx_in_block < valid_m)
                            cached_src_metadata[j] = task_info.is_shared() ?
                                layout::TokenSrcMetadata(sym_buffer.rank_idx, pool_m_idx + m_idx_in_block, kNumTopk) :
                                *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                    }
                    __syncwarp();

                    #pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++ i) {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0], values[1], values[2], values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4], values[5], values[6], values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        if constexpr (kWithL2Alphas) {
                            auto fp32_values = reinterpret_cast<float*>(values);
                            #pragma unroll
                            for (uint32_t v = 0; v < ATOM_M; ++ v)
                                fp32_values[v] *= l2_alpha;
                        }

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1) {
                            release_tmem();
                        }

                        // Single-stage smem_d.l2: wait for previous s-iteration's ld_shared to finish
                        // (after TMEM load of i==0 so TMEM latency overlaps with peer warps' stores).
                        if (s > 0 and i == 0) {
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                        }

                        // Store into shared memory (single stage frees 12 KB SMEM -> +1 GEMM mainloop stage)
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        uint32_t row = lane_idx % 8;
                        uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                            i * ATOM_M * kSwizzleCDMode +
                            row * (kNumBankGroupBytes * 8) +
                            (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                            math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7]),
                            smem_ptr
                        );
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Write into remote buffers
                    // Each warp writes 2 rows (lane_idx/16 splits the warp into two halves, one per row)
                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                        const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        const auto& [dst_rank_idx, dst_token_idx, dst_topk_idx] = cached_src_metadata[j];

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Write into remote
                        if constexpr (kUseFp8Combine) {
                            // BF16 (in `packed`) -> FP8 E4M3 + one UE8M0 SF per row tile.
                            // 16 lanes (lane_idx & ~15u) cover one row's BLOCK_N=128
                            // elements (8 BF16 each), so the per-row amax (and optional
                            // fused post-expert RMSNorm sum_sq) is reduced over that 16-lane group.
                            const auto bf_pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
                            float2 vf[4];
                            float local_amax = 0.0f;
                            float partial = 0.0f;
                            const bool do_post_norm = kFusedPostNormPartials and (not task_info.is_shared());
                            const uint32_t elem_base = n_idx + (lane_idx % 16) * 8;
                            #pragma unroll
                            for (uint32_t q = 0; q < 4; ++q) {
                                vf[q] = __bfloat1622float2(bf_pairs[q]);
                                if constexpr (kFusedPostNormPartials and kPostNormPerExpert) {
                                    if (do_post_norm) {
                                        partial = __fmaf_rn(vf[q].x, vf[q].x, partial);
                                        partial = __fmaf_rn(vf[q].y, vf[q].y, partial);
                                        vf[q].x *= cached_exp_w[q].x;
                                        vf[q].y *= cached_exp_w[q].y;
                                    }
                                } else if constexpr (kFusedPostNormPartials) {
                                    if (do_post_norm) {
                                        float a = vf[q].x, b = vf[q].y;
                                        if constexpr (kPostNormHasWeight and kPostNormWeightFirst) {
                                            a *= __ldg(post_expert_norm_weight + elem_base + q * 2 + 0);
                                            b *= __ldg(post_expert_norm_weight + elem_base + q * 2 + 1);
                                        }
                                        partial = __fmaf_rn(a, a, partial);
                                        partial = __fmaf_rn(b, b, partial);
                                    }
                                }
                                local_amax = cute::max(local_amax, cute::abs(vf[q].x));
                                local_amax = cute::max(local_amax, cute::abs(vf[q].y));
                            }
                            // A 16-lane mask, not `0xffffffff`: the `m_idx_in_block >= valid_m`
                            // break above can retire the other half-warp on padding rows, and a
                            // full-warp shuffle would then wait on lanes that have already exited.
                            const uint32_t row_mask = 0x0000ffffu << (16u * (lane_idx / 16));
                            local_amax = cute::max(local_amax, __shfl_xor_sync(row_mask, local_amax, 1));
                            local_amax = cute::max(local_amax, __shfl_xor_sync(row_mask, local_amax, 2));
                            local_amax = cute::max(local_amax, __shfl_xor_sync(row_mask, local_amax, 4));
                            local_amax = cute::max(local_amax, __shfl_xor_sync(row_mask, local_amax, 8));
                            if constexpr (kFusedPostNormPartials) {
                                if (do_post_norm) {
                                    #pragma unroll
                                    for (uint32_t d = 1; d < 16; d <<= 1)
                                        partial += __shfl_xor_sync(row_mask, partial, d);
                                }
                            }

                            const int log2_ceil = math::fast_log2_ceil(local_amax * (1.0f / 448.0f));
                            const float sf_inv = math::fast_pow2(-log2_ceil);
                            const uint8_t sf_byte = static_cast<uint8_t>(log2_ceil + 127);

                            float4 lo, hi;
                            lo.x = vf[0].x * sf_inv;
                            lo.y = vf[0].y * sf_inv;
                            lo.z = vf[1].x * sf_inv;
                            lo.w = vf[1].y * sf_inv;
                            hi.x = vf[2].x * sf_inv;
                            hi.y = vf[2].y * sf_inv;
                            hi.z = vf[3].x * sf_inv;
                            hi.w = vf[3].y * sf_inv;
                            const __nv_fp8x4_e4m3 fp8_lo(lo);
                            const __nv_fp8x4_e4m3 fp8_hi(hi);
                            const uint64_t fp8_uint64 =
                                (uint64_t(fp8_lo.__x)) |
                                (uint64_t(fp8_hi.__x) << 32);

                            // Write 8 FP8 bytes (uint64) to remote, replacing
                            // the BF16 16-byte write.
                            const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                   .get_data_buffer(dst_token_idx);
                            const auto dst_ptr = math::advance_ptr<uint64_t>(
                                dst_token.get_base_ptr(),
                                n_idx * static_cast<uint32_t>(sizeof(uint8_t)) +
                                (lane_idx % 16) * static_cast<uint32_t>(sizeof(uint64_t)));
                            *sym_buffer.map(dst_ptr, dst_rank_idx) = fp8_uint64;

                            // Zero-atomic, zero-false-sharing transposed [64, pool_stride] local L2 staging.
                            // Flushed once per token in 100% coalesced 64B SF bursts + 1 plain float sum_sq after L2 grid_sync.
                            if constexpr (kLocalCoalesceL2) {
                                if ((lane_idx & 15u) == 0u) {
                                    if (not task_info.is_shared()) {
                                        const uint32_t pool_tok = pool_m_idx + m_idx_in_block;
                                        ptx::st_global_cg(
                                            workspace.get_local_combine_sf_ptr(n_block_idx, pool_tok), sf_byte);
                                        if constexpr (kFusedPostNormPartials) {
                                            ptx::st_global_cg(
                                                workspace.get_local_post_norm_partial_ptr(n_block_idx, pool_tok), partial);
                                        }
                                    } else {
                                        const auto sf_token = buffer.combine_sf_buffer.get_rank_buffer(dst_topk_idx)
                                                             .get_data_buffer(dst_token_idx);
                                        const auto sf_ptr = math::advance_ptr<uint8_t>(
                                            sf_token.get_base_ptr(),
                                            n_block_idx * static_cast<uint32_t>(sizeof(uint8_t)));
                                        *sym_buffer.map(sf_ptr, dst_rank_idx) = sf_byte;
                                    }
                                }
                            } else if ((lane_idx & 15u) == 0) {
                                const auto sf_token = buffer.combine_sf_buffer.get_rank_buffer(dst_topk_idx)
                                                     .get_data_buffer(dst_token_idx);
                                const auto sf_ptr = math::advance_ptr<uint8_t>(
                                    sf_token.get_base_ptr(),
                                    n_block_idx * static_cast<uint32_t>(sizeof(uint8_t)));
                                *sym_buffer.map(sf_ptr, dst_rank_idx) = sf_byte;
                                if constexpr (kFusedPostNormPartials) {
                                    if (do_post_norm) {
                                        const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr(
                                            dst_token_idx, dst_topk_idx);
                                        if constexpr (kNumRanks == 1) {
                                            atomicAdd(sum_sq_ptr, partial);
                                        } else {
                                            ptx::red_add_sys(
                                                sym_buffer.map(sum_sq_ptr, dst_rank_idx), partial);
                                        }
                                    }
                                }
                            }
                        } else {
                            // Default BF16 path (16 bytes/lane = 8 BF16).
                            const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                   .get_data_buffer(dst_token_idx);
                            const auto dst_ptr = math::advance_ptr<float4>(
                                dst_token.get_base_ptr(),
                                n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));

                            if constexpr (kFusedPostNormPartials and kPostNormPerExpert) {
                                // Ergo per-expert RMSNorm: accumulate sum_sq on raw y FIRST, then multiply
                                // by expert_output_norm[local_expert, col] in registers before NVLink store!
                                // Zero extra HBM buffer, zero extra NVLink bytes!
                                if (not task_info.is_shared()) {
                                    const auto bf_pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
                                    float partial = 0.0f;
                                    float4 scaled_out;
                                    auto* out_pairs = reinterpret_cast<nv_bfloat162*>(&scaled_out);
                                    #pragma unroll
                                    for (uint32_t q = 0; q < 4; ++ q) {
                                        const float2 vf = __bfloat1622float2(bf_pairs[q]);
                                        partial = __fmaf_rn(vf.x, vf.x, partial);
                                        partial = __fmaf_rn(vf.y, vf.y, partial);
                                        out_pairs[q] = __float22bfloat162_rn(
                                            make_float2(vf.x * cached_exp_w[q].x, vf.y * cached_exp_w[q].y));
                                    }
                                    *sym_buffer.map(dst_ptr, dst_rank_idx) = scaled_out;
                                    const uint32_t row_mask = 0x0000ffffu << (16u * (lane_idx / 16));
                                    #pragma unroll
                                    for (uint32_t d = 1; d < 16; d <<= 1)
                                        partial += __shfl_xor_sync(row_mask, partial, d);
                                    if ((lane_idx & 15u) == 0) {
                                        if constexpr (kLocalCoalesceL2) {
                                            const uint32_t pool_tok = pool_m_idx + m_idx_in_block;
                                            ptx::st_global_cg(
                                                workspace.get_local_post_norm_partial_ptr(n_block_idx, pool_tok), partial);
                                        } else {
                                            const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr(
                                                dst_token_idx, dst_topk_idx);
                                            if constexpr (kNumRanks == 1) {
                                                atomicAdd(sum_sq_ptr, partial);
                                            } else {
                                                ptx::red_add_sys(
                                                    sym_buffer.map(sum_sq_ptr, dst_rank_idx), partial);
                                            }
                                        }
                                    }
                                } else {
                                    *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                                }
                            } else {
                                *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;

                                // Squares the values just stored, so the norm sees what the
                                // combine would have read back.
                                if constexpr (kFusedPostNormPartials) {
                                    if (not task_info.is_shared()) {
                                        const uint32_t elem_base = n_idx + (lane_idx % 16) * 8;
                                        const auto bf_pairs = reinterpret_cast<const nv_bfloat162*>(&packed);
                                        float partial = 0.0f;
                                        #pragma unroll
                                        for (uint32_t q = 0; q < 4; ++ q) {
                                            const float2 vf = __bfloat1622float2(bf_pairs[q]);
                                            float a = vf.x, b = vf.y;
                                            // Weight-first normalizes `w * x`
                                            if constexpr (kPostNormHasWeight and kPostNormWeightFirst) {
                                                a *= __ldg(post_expert_norm_weight + elem_base + q * 2 + 0);
                                                b *= __ldg(post_expert_norm_weight + elem_base + q * 2 + 1);
                                            }
                                            partial = __fmaf_rn(a, a, partial);
                                            partial = __fmaf_rn(b, b, partial);
                                        }
                                        // 16-lane mask: the `valid_m` break can retire the other half-warp
                                        const uint32_t row_mask = 0x0000ffffu << (16u * (lane_idx / 16));
                                        #pragma unroll
                                        for (uint32_t d = 1; d < 16; d <<= 1)
                                            partial += __shfl_xor_sync(row_mask, partial, d);
                                        if ((lane_idx & 15u) == 0) {
                                            const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr(
                                                dst_token_idx, dst_topk_idx);
                                            if constexpr (kNumRanks == 1) {
                                                atomicAdd(sum_sq_ptr, partial);
                                            } else {
                                                // System scope: the accumulator is in a peer's workspace
                                                ptx::red_add_sys(
                                                    sym_buffer.map(sum_sq_ptr, dst_rank_idx), partial);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
        }

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the barriers
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        // 3 slots of chunk is needed: 2 load stages and 1 store
        constexpr uint32_t kNumChunkSlots = 3;
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

        // NOTES: either 1 or 2 chunks for simplicity
        // NOTES: Restrict on both smem and register
        constexpr uint32_t kNumChunks = kCombineChunks > 0 ? kCombineChunks :
            (kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes <= kNumReusableSmemBytes and kHidden <= 32 * kNumMaxRegistersForBuffer ? 1 : 2);
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes / kNumChunks <= kNumReusableSmemBytes, "Hidden is too large");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        DG_STATIC_ASSERT(kNumTopk + (kNumSharedExperts > 0 ? 1u : 0u) <= 32u, "Top-k + shared must fit in a single warp");

        constexpr uint32_t kNumElemsPerLoadUint4 = kUseFp8Combine ? 16u : 8u;
        constexpr uint32_t kNumRowLoadBytes = kUseFp8Combine ? kNumHiddenBytes / 2 : kNumHiddenBytes;
        constexpr uint32_t kNumRowLoadUint4PerLane = kNumRowLoadBytes / sizeof(uint4) / 32;
        DG_STATIC_ASSERT(not kWithPostExpertNorm or
                         kNumRowLoadUint4PerLane * 32 * sizeof(uint4) == kNumRowLoadBytes,
                         "Hidden is not a whole number of 16-byte vectors per lane");

        // Verify combined shared memory budget at runtime
        DG_DEVICE_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumChunkBytes <= kNumReusableSmemBytes);

        // Per-warp buffer: 2 stage load buffers + 1 store buffer
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto combine_store_buffer  = math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + kNumEpilogueWarps * 2) * kNumChunkBytes);

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        // Peers' grid indices for tagging their combine readiness; the load overlaps with the grid sync
        DG_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");
        uint64_t peer_grid_idx = kEpochDispatch ? shared_storage.launch_epoch : 0;
        if (not kEpochDispatch and sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            peer_grid_idx = *workspace.get_peer_grid_idx_ptr(epilogue_thread_idx);

        // All local L2 writes are done after this grid sync
        comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
            workspace, sm_idx, epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
        );

        // Zero-atomic, zero-false-sharing coalesced warp flush from transposed [64, pool_stride] local L2
        // staging into remote 64B uint4 combine SF bursts and single non-atomic float post-norm sum_sq stores.
        if constexpr (kLocalCoalesceL2) {
            const uint32_t my_cnt = lane_idx < kNumExpertsPerRank ? shared_storage.expert_token_count[lane_idx] : 0u;
            const uint32_t my_mblks = math::ceil_div(my_cnt, BLOCK_M);
            const uint32_t my_pool_base = (math::warp_inclusive_sum(my_mblks, lane_idx) - my_mblks) * BLOCK_M;
            const uint32_t my_tok_incl = math::warp_inclusive_sum(my_cnt, lane_idx);
            const uint32_t total_pool_toks = __shfl_sync(0xffffffffu, my_tok_incl, 31);
            const uint32_t global_warp = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
            const uint32_t total_warps = kNumSMs * kNumEpilogueWarps;
            const uint64_t pool_stride = static_cast<uint64_t>(workspace.num_max_pool_tokens);
            const float* partials_base = workspace.get_local_post_norm_partial_base();
            const uint8_t* sf_base = workspace.get_local_combine_sf_base();
            constexpr uint32_t kSfVecs = kNumL2BlockNs / 16u;

            for (uint32_t g_base = global_warp * 32u; g_base < total_pool_toks; g_base += total_warps * 32u) {
                const uint32_t g_tok = g_base + lane_idx;
                const uint32_t key = (g_tok < total_pool_toks) ? g_tok : 0u;
                uint32_t lo = 0u, hi = 31u;
                #pragma unroll
                for (int step = 0; step < 5; ++step) {
                    const uint32_t mid = (lo + hi) >> 1;
                    const uint32_t v = __shfl_sync(0xffffffffu, my_tok_incl, mid);
                    if (key < v) hi = mid; else lo = mid + 1u;
                }
                const uint32_t prev_lane = (lo > 0u) ? (lo - 1u) : 0u;
                const uint32_t prev_incl_raw = __shfl_sync(0xffffffffu, my_tok_incl, prev_lane);
                const uint32_t prev_incl = (lo > 0u) ? prev_incl_raw : 0u;
                const uint32_t p_base = __shfl_sync(0xffffffffu, my_pool_base, lo);
                if (g_tok < total_pool_toks) {
                    const uint32_t pool_tok = p_base + (g_tok - prev_incl);
                    const auto meta = *workspace.get_token_src_metadata_ptr(pool_tok);
                    float tsq = 0.0f;
                    uint4* dst_sf_v = nullptr;
                    if constexpr (kUseFp8Combine) {
                        const auto sf_token = buffer.combine_sf_buffer.get_rank_buffer(meta.topk_idx)
                                             .get_data_buffer(meta.token_idx);
                        dst_sf_v = reinterpret_cast<uint4*>(sym_buffer.map(sf_token.get_base_ptr(), meta.rank_idx));
                    }
                    #pragma unroll
                    for (uint32_t c = 0u; c < kSfVecs; ++c) {
                        uint4 sf_v;
                        uint32_t* w = reinterpret_cast<uint32_t*>(&sf_v);
                        #pragma unroll
                        for (uint32_t u = 0u; u < 4u; ++u) {
                            uint32_t packed = 0u;
                            #pragma unroll
                            for (uint32_t b = 0u; b < 4u; ++b) {
                                const uint32_t n = c * 16u + u * 4u + b;
                                if constexpr (kFusedPostNormPartials) {
                                    tsq += ptx::ld_global_cg(partials_base + static_cast<uint64_t>(n) * pool_stride + pool_tok);
                                }
                                if constexpr (kUseFp8Combine) {
                                    const uint32_t sb = ptx::ld_global_cg(sf_base + static_cast<uint64_t>(n) * pool_stride + pool_tok);
                                    packed |= (sb << (b * 8u));
                                }
                            }
                            if constexpr (kUseFp8Combine) {
                                w[u] = packed;
                            }
                        }
                        if constexpr (kUseFp8Combine) {
                            dst_sf_v[c] = sf_v;
                        }
                    }
                    if constexpr (kFusedPostNormPartials) {
                        const auto sum_sq_ptr = workspace.get_post_norm_sum_sq_ptr(meta.token_idx, meta.topk_idx);
                        *sym_buffer.map(sum_sq_ptr, meta.rank_idx) = tsq;
                    }
                }
            }
            comm::grid_sync<kNumSMs, kCoalesceFlushGridSyncIndex>(
                workspace, sm_idx, epilogue_thread_idx,
                [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
            );
        }

        // Every CTA has read this launch's epoch before reaching the grid fence.
        // Commit once; the next launch cannot observe a partially advanced grid.
        if constexpr (kEpochDispatch) {
            if (sm_idx == 0 and epilogue_thread_idx == 0) {
                ptx::st_rel(&workspace.signals->launch_epoch, shared_storage.launch_epoch);
                if (shared_ready != nullptr)
                    ptx::st_rel(&workspace.signals->shared_epoch, shared_storage.shared_epoch);
            }
        }

        // Notify remote ranks; ordered before the cleanup barrier by the dispatch/epilogue sync below
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            ptx::st_rel_sys(sym_buffer.map(workspace.get_combine_ready_grid_idx_ptr(sym_buffer.rank_idx), epilogue_thread_idx), peer_grid_idx);

        // Barrier with dispatch warps, so that they can do clean workspace
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // When kSkipCombine is set, a downstream fused combine+rn2 kernel consumes
        // combine_token_buffer, combine_sf_buffer, and post_norm_sum_sq directly after
        // waiting on combine_ready_grid_idx[0..world-1] >= launch_epoch.
        if constexpr (not kSkipCombine) {
        // Iterate over all token chunks, 1 token 1 topk latency: ~3 us
        const auto grid_idx = kEpochDispatch ? shared_storage.launch_epoch : ptx::get_grid_idx() + 1;
        for (uint32_t token_chunk_idx = epilogue_warp_idx * kNumSMs + sm_idx; token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumSMs * kNumEpilogueWarps) {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;
            const uint32_t chunk_idx = token_chunk_idx % kNumChunks;

            // Prefetch cold-HBM fp32_res lines into L2 BEFORE peer wait & TMA combine reduction!
            if constexpr (kPrefetchRes) {
                if (fp32_res != nullptr) {
                    constexpr uint32_t kResChunkBytes = (kHidden / kNumChunks) * sizeof(float);
                    constexpr uint32_t kResLines = kResChunkBytes / 128u;
                    const auto* res_base = reinterpret_cast<const uint8_t*>(
                        fp32_res + static_cast<uint64_t>(token_idx) * kHidden + chunk_idx * (kHidden / kNumChunks));
                    #pragma unroll
                    for (uint32_t li = lane_idx; li < kResLines; li += 32u) {
                        asm volatile("prefetch.global.L2 [%0];" :: "l"(res_base + li * 128u));
                    }
                }
            }

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Wait for the ranks of the selected experts to finish their L2 writes.
            // For the fast streaming path (kFusedPostNormPartials or !kWithPostExpertNorm), overlap
            // peer arrival directly with double-buffered TMA combine loads via `select_ready_slot`!
            const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
            const auto peer_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(
                is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);
            constexpr bool kStreamPeerCombine = kFusedPostNormPartials or (not kWithPostExpertNorm);
            if constexpr (not kStreamPeerCombine) {
                comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },
                                 [&]() { printf("DeepGEMM combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
            }

            // The RMS spans the full hidden dim, of which the L2 epilogue holds only
            // `BLOCK_N`, so it lands here -- and so must the top-k weight, which the
            // scale-invariant norm would otherwise erase.
            float slot_norm_scale = 1.0f;
            const float my_topk_weight_stream = (kFusedPostNormPartials and lane_idx < kNumTopk) ?
                __ldg(buffer.input_topk_weights_buffer.get_base_ptr<float>() +
                      token_idx * kNumTopk + lane_idx) : 0.0f;
            if constexpr (kFusedPostNormPartials) {
                // Deferred per-slot until each peer rank arrives in the streaming combine loop below.
            } else if constexpr (kWithPostExpertNorm) {
                const float my_topk_weight = lane_idx < kNumTopk ?
                    __ldg(buffer.input_topk_weights_buffer.get_base_ptr<float>() +
                          token_idx * kNumTopk + lane_idx) : 0.0f;
                #pragma unroll 1
                for (uint32_t slot_idx = 0; slot_idx < kNumTopk; ++ slot_idx) {
                    // Warp-uniform: `total_mask` is a ballot result
                    if (not (total_mask >> slot_idx & 1))
                        continue;
                    const auto row_ptr = buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                         .get_data_buffer(token_idx).get_base_ptr<uint4>();
                    const uint8_t* sf_row_ptr = nullptr;
                    if constexpr (kUseFp8Combine)
                        sf_row_ptr = buffer.combine_sf_buffer.get_rank_buffer(slot_idx)
                                           .get_data_buffer(token_idx).get_base_ptr<uint8_t>();

                    float sum_sq = 0.0f;
                    #pragma unroll 4
                    for (uint32_t j = 0; j < kNumRowLoadUint4PerLane; ++ j) {
                        const uint32_t elem_idx = (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
                        const uint4 raw = __ldg(row_ptr + j * 32 + lane_idx);
                        float values[kNumElemsPerLoadUint4];
                        if constexpr (kUseFp8Combine) {
                            const auto bytes = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
                            #pragma unroll
                            for (uint32_t k = 0; k < kNumElemsPerLoadUint4; ++ k)
                                values[k] = static_cast<float>(bytes[k]);
                        } else {
                            const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&raw);
                            #pragma unroll
                            for (uint32_t k = 0; k < kNumElemsPerLoadUint4 / 2; ++ k) {
                                const float2 pair = __bfloat1622float2(bf16_values[k]);
                                values[k * 2 + 0] = pair.x;
                                values[k * 2 + 1] = pair.y;
                            }
                        }

                        float partial = 0.0f;
                        #pragma unroll
                        for (uint32_t k = 0; k < kNumElemsPerLoadUint4; ++ k) {
                            float value = values[k];
                            // Weight-first normalizes `w * x`, so `w` is inside the RMS
                            if constexpr (kPostNormHasWeight and kPostNormWeightFirst)
                                value *= __ldg(post_expert_norm_weight + elem_idx + k);
                            partial = __fmaf_rn(value, value, partial);
                        }
                        if constexpr (kUseFp8Combine) {
                            // All 16 elements share one SF, so it factors out of the square
                            const float sf = math::fast_pow2(
                                static_cast<int>(__ldg(sf_row_ptr + elem_idx / kCombineGranK)) - 127);
                            partial *= sf * sf;
                        }
                        sum_sq += partial;
                    }

                    const float inv_rms = rsqrtf(
                        math::warp_reduce_sum(sum_sq) / static_cast<float>(kHidden) + kPostNormEps);
                    if (lane_idx == slot_idx)
                        slot_norm_scale = my_topk_weight * inv_rms;
                }
            }

            // Stream B: FP8 path loads kNumChunkBytes / 2 per slot (FP8 = 1 byte/elem)
            // and reads a per-(slot, token, n_block) UE8M0 SF byte to dequant
            // on the fly. Output is BF16 either way → store byte count is
            // kNumChunkBytes regardless.
            constexpr uint32_t kNumLoadBytesPerChunk =
                kUseFp8Combine ? (kNumChunkBytes / 2) : kNumChunkBytes;
            constexpr uint32_t kNumLoadUint4PerLane =
                kUseFp8Combine ? (kNumUint4PerLane / 2) : kNumUint4PerLane;
            // Per-uint4 load: BF16 → 8 BF16 = 4 float2 pairs.
            //                 FP8  → 16 FP8 = 8 float2 pairs (dequant'd).
            constexpr uint32_t kNumF32PairsPerLoadUint4 =
            kUseFp8Combine ? 8u : 4u;
            // Per-element offset in the chunk for SF lookup:
            //   sf_idx = (chunk * kNumLoadElemsPerChunk + elem_in_chunk) / 128
            constexpr uint32_t kNumLoadElemsPerChunk = kHidden / kNumChunks;

            // Process the chunk assigned by the upstream token-chunk scheduler.
            {
                const uint32_t chunk = chunk_idx;
                const uint32_t chunk_byte_offset = chunk * kNumLoadBytesPerChunk;

                // Issue 1D TMA load for a specific ready slot into double-buffered SMEM stage `stage`.
                const auto issue_slot_tma_load = [&](const uint32_t& slot_idx, const uint32_t& stage) {
                    if (cute::elect_one_sync()) {
                        const auto src_ptr = math::advance_ptr<uint8_t>(
                            buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                .get_data_buffer(token_idx).get_base_ptr(),
                            chunk_byte_offset);
                        ptx::tma_load_1d(combine_load_buffer[stage], src_ptr, combine_load_barriers[stage], kNumLoadBytesPerChunk);
                        ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[stage], kNumLoadBytesPerChunk);
                    }
                    __syncwarp();
                };

                // Zero-overhead peer-arrival streaming slot selector (shrinking pending_mask 8->...->1).
                const auto select_ready_slot = [&](uint32_t pending_mask) -> int {
                    if constexpr (kStreamPeerCombine) {
                        bool ready = false;
                        if ((pending_mask >> lane_idx) & 1u) {
                            ready = (not is_routed) or (ptx::ld_acq_sys(peer_ready_ptr) == grid_idx);
                        }
                        const uint32_t ready_mask = __ballot_sync(0xffffffffu, ready);
                        return ready_mask ? (__ffs(ready_mask) - 1) : -1;
                    } else {
                        return pending_mask ? (__ffs(pending_mask) - 1) : -1;
                    }
                };

                // Accumulate all top-k contributions for this chunk in float registers
                float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                uint32_t remaining_mask = total_mask;
                int active_slot = -1;
                #pragma unroll 1
                while (active_slot >= 0 or remaining_mask != 0u) {
                    if (active_slot < 0) {
                        do {
                            active_slot = select_ready_slot(remaining_mask);
                        } while (active_slot < 0);
                        remaining_mask ^= (1u << active_slot);
                        issue_slot_tma_load(static_cast<uint32_t>(active_slot), load_stage_idx);
                    }

                    // Prefetch next ready top-k into the alternate stage while current is being accumulated.
                    int next_slot = -1;
                    if (remaining_mask != 0u) {
                        next_slot = select_ready_slot(remaining_mask);
                        if (next_slot >= 0) {
                            remaining_mask ^= (1u << next_slot);
                            issue_slot_tma_load(static_cast<uint32_t>(next_slot), load_stage_idx ^ 1);
                        }
                    }

                    // Wait for current slot's load.
                    combine_load_barriers[load_stage_idx]->wait(combine_phase);

                    float slot_scale = 1.0f;
                    if constexpr (kFusedPostNormPartials) {
                        if (static_cast<uint32_t>(active_slot) < kNumTopk) {
                            float w_slot = __shfl_sync(0xffffffffu, my_topk_weight_stream, static_cast<uint32_t>(active_slot));
                            float s_sq = 0.0f;
                            if (lane_idx == 0)
                                s_sq = *workspace.get_post_norm_sum_sq_ptr(token_idx, static_cast<uint32_t>(active_slot));
                            s_sq = __shfl_sync(0xffffffffu, s_sq, 0);
                            slot_scale = w_slot * rsqrtf(s_sq / static_cast<float>(kHidden) + kPostNormEps);
                        }
                    } else if constexpr (kWithPostExpertNorm) {
                        slot_scale = __shfl_sync(0xffffffff, slot_norm_scale,
                                                 static_cast<uint32_t>(active_slot));
                    }

                    if constexpr (kUseFp8Combine) {
                        // Per-slot SF base for this token.
                        const uint8_t* sf_token_ptr =
                            buffer.combine_sf_buffer.get_rank_buffer(static_cast<uint32_t>(active_slot))
                                              .get_data_buffer(token_idx).get_base_ptr<uint8_t>();
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                            const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                            // SF for the 16 elements at offset (chunk_elem_offset + (j*32 + lane)*16);
                            // since 16 < 128, all 16 elements share a single SF byte.
                            const uint32_t sf_idx =
                                (chunk * kNumLoadElemsPerChunk + (j * 32 + lane_idx) * 16) / kCombineGranK;
                            const uint8_t sf_byte = __ldg(sf_token_ptr + sf_idx);
                            float sf = math::fast_pow2(static_cast<int>(sf_byte) - 127);
                            if constexpr (kWithPostExpertNorm)
                                sf *= slot_scale;
                            const float2 sf2 = make_float2(sf, sf);
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(&uint4_values);
                            #pragma unroll
                            for (uint32_t l = 0; l < 4; ++ l) {
                                // Each uint32 = 4 FP8 = 2 FP8x2 — convert via FP16x2 + dual-issue FFMA2.
                                uint32_t f16_lo, f16_hi;
                                asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;"
                                             : "=r"(f16_lo) : "h"(uint16_t(w[l] & 0xFFFFu)));
                                asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;"
                                             : "=r"(f16_hi) : "h"(uint16_t(w[l] >> 16)));
                                const float2 vlo = __half22float2(*reinterpret_cast<const __half2*>(&f16_lo));
                                const float2 vhi = __half22float2(*reinterpret_cast<const __half2*>(&f16_hi));
                                auto& acc_lo = reduced[j * kNumF32PairsPerLoadUint4 + l * 2 + 0];
                                auto& acc_hi = reduced[j * kNumF32PairsPerLoadUint4 + l * 2 + 1];
                                acc_lo = __ffma2_rn(vlo, sf2, acc_lo);
                                acc_hi = __ffma2_rn(vhi, sf2, acc_hi);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                            const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                            const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l) {
                                auto& acc = reduced[j * kNumElemsPerUint4 + l];
                                if constexpr (kWithPostExpertNorm) {
                                    const float2 pair = __bfloat1622float2(bf16_values[l]);
                                    acc.x = __fmaf_rn(pair.x, slot_scale, acc.x);
                                    acc.y = __fmaf_rn(pair.y, slot_scale, acc.y);
                                } else {
                                    ptx::accumulate(acc, bf16_values[l]);
                                }
                            }
                        }
                    }
                    cutlass::arch::fence_view_async_shared();
                    combine_phase ^= load_stage_idx;
                    load_stage_idx ^= 1;
                    active_slot = next_slot;
                }

                // Both norm forms reduce to `w * sum_k(inv_rms_k * topk_weight_k * x_k)`.
                // When kPostNormPerExpert is set, per-expert weights were already folded in the L2 epilogue.
                if constexpr (kPostNormHasWeight and not kPostNormPerExpert) {
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                        const uint32_t base_elem_idx = chunk * kNumLoadElemsPerChunk +
                                                       (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumF32PairsPerLoadUint4; ++ l) {
                            auto& acc = reduced[j * kNumF32PairsPerLoadUint4 + l];
                            acc = __fmul2_rn(acc, __ldg(reinterpret_cast<const float2*>(
                                post_expert_norm_weight + base_elem_idx + l * 2)));
                        }
                    }
                }

                // Fused concurrent BF16 shared expert + valid_mask + exact FP32 residual add
                if (shared_output != nullptr) {
                    const bool valid = valid_mask[token_idx];
                    if (valid and shared_ready != nullptr) {
                        const int32_t expected_sh = kEpochDispatch ? static_cast<int32_t>(shared_storage.shared_epoch) : 1;
                        if (lane_idx == 0) {
                            comm::wait_until([&]() {
                                int32_t v;
                                asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(shared_ready + token_idx) : "memory");
                                return v == expected_sh;
                            }, [&]() { printf("Shared expert timeout: rank=%u, token=%u, exp=%d\n", sym_buffer.rank_idx, token_idx, expected_sh); });
                        }
                        __syncwarp();
                    }
                    constexpr uint32_t kNumSharedVec8 = kNumElemsPerLoadUint4 / 8u;
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++j) {
                        const uint64_t base_elem = static_cast<uint64_t>(token_idx) * kHidden +
                                                   chunk * kNumLoadElemsPerChunk +
                                                   (j * 32 + lane_idx) * kNumElemsPerLoadUint4;
                        #pragma unroll
                        for (uint32_t v = 0; v < kNumSharedVec8; ++v) {
                            const uint64_t elem = base_elem + v * 8u;
                            if (valid) {
                                const uint4 s_raw = *reinterpret_cast<const uint4*>(shared_output + elem);
                                const auto* s_bf2 = reinterpret_cast<const nv_bfloat162*>(&s_raw);
                                uint4 obf_u4;
                                auto* obf_arr = reinterpret_cast<nv_bfloat162*>(&obf_u4);
                                float2 out_f[4];
                                #pragma unroll
                                for (uint32_t l = 0; l < 4; ++l) {
                                    auto& acc = reduced[j * kNumF32PairsPerLoadUint4 + v * 4 + l];
                                    const float2 sh = __bfloat1622float2(s_bf2[l]);
                                    acc = make_float2(acc.x + sh.x, acc.y + sh.y);
                                    if (kDirectYStore or fp32_res != nullptr) {
                                        obf_arr[l] = __float22bfloat162_rn(acc);
                                        if (fp32_res != nullptr)
                                            out_f[l] = __bfloat1622float2(obf_arr[l]);
                                    }
                                }
                                if constexpr (kDirectYStore) {
                                    *reinterpret_cast<uint4*>(reinterpret_cast<nv_bfloat16*>(y) + elem) = obf_u4;
                                }
                                if (fp32_res != nullptr) {
                                    float4 r0 = *reinterpret_cast<const float4*>(fp32_res + elem);
                                    float4 r1 = *reinterpret_cast<const float4*>(fp32_res + elem + 4);
                                    r0.x += out_f[0].x; r0.y += out_f[0].y;
                                    r0.z += out_f[1].x; r0.w += out_f[1].y;
                                    r1.x += out_f[2].x; r1.y += out_f[2].y;
                                    r1.z += out_f[3].x; r1.w += out_f[3].y;
                                    *reinterpret_cast<float4*>(res_out + elem)     = r0;
                                    *reinterpret_cast<float4*>(res_out + elem + 4) = r1;
                                }
                            } else {
                                if constexpr (kDirectYStore) {
                                    *reinterpret_cast<uint4*>(reinterpret_cast<nv_bfloat16*>(y) + elem) = make_uint4(0, 0, 0, 0);
                                } else {
                                    #pragma unroll
                                    for (uint32_t l = 0; l < 4; ++l)
                                        reduced[j * kNumF32PairsPerLoadUint4 + v * 4 + l] = make_float2(0.0f, 0.0f);
                                }
                                if (fp32_res != nullptr) {
                                    *reinterpret_cast<float4*>(res_out + elem)     = *reinterpret_cast<const float4*>(fp32_res + elem);
                                    *reinterpret_cast<float4*>(res_out + elem + 4) = *reinterpret_cast<const float4*>(fp32_res + elem + 4);
                                }
                            }
                        }
                    }
                }

                if constexpr (kBroadcastY) {
                    const uint32_t global_tok = y_tok_offset + token_idx;
                    if (global_tok < y_total_tokens) {
                        auto emit_bcast = [&](const uint4& val, uint32_t u4_idx) {
                            const uint64_t byte_off =
                                static_cast<uint64_t>(global_tok) * kNumHiddenBytes +
                                static_cast<uint64_t>(chunk) * kNumChunkBytes +
                                static_cast<uint64_t>(u4_idx) * sizeof(uint4);
                            if (y_multicast != nullptr) {
                                const uint64_t mc_addr = reinterpret_cast<uint64_t>(y_multicast) + byte_off;
                                const float4 f4 = *reinterpret_cast<const float4*>(&val);
                                asm volatile("multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};"
                                             :: "l"(mc_addr), "f"(f4.x), "f"(f4.y), "f"(f4.z), "f"(f4.w) : "memory");
                            } else {
                                auto* local_dst = reinterpret_cast<uint4*>(
                                    reinterpret_cast<uint8_t*>(y_peer_buffer.base) + byte_off);
                                #pragma unroll
                                for (uint32_t d = 0; d < kNumRanks; ++ d) {
                                    const uint32_t dst_r = (sym_buffer.rank_idx + d) % kNumRanks;
                                    *y_peer_buffer.map(local_dst, dst_r) = val;
                                }
                            }
                        };
                        if constexpr (kUseFp8Combine) {
                            #pragma unroll
                            for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                                uint4 lo, hi;
                                auto lo_bf = reinterpret_cast<nv_bfloat162*>(&lo);
                                auto hi_bf = reinterpret_cast<nv_bfloat162*>(&hi);
                                #pragma unroll
                                for (uint32_t l = 0; l < 4; ++ l) {
                                    lo_bf[l] = __float22bfloat162_rn(reduced[j * kNumF32PairsPerLoadUint4 + l]);
                                    hi_bf[l] = __float22bfloat162_rn(reduced[j * kNumF32PairsPerLoadUint4 + 4 + l]);
                                }
                                emit_bcast(lo, (j * 32 + lane_idx) * 2 + 0);
                                emit_bcast(hi, (j * 32 + lane_idx) * 2 + 1);
                            }
                        } else {
                            #pragma unroll
                            for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                                uint4 casted;
                                auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                                #pragma unroll
                                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                                    casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);
                                emit_bcast(casted, j * 32 + lane_idx);
                            }
                        }
                    }
                } else if (not (kDirectYStore and shared_output != nullptr)) {
                // Cast & write to smem store-buffer.
                // BF16 path: kNumUint4PerLane stores, mapping accumulator[j*4+l] → store-uint4 j.
                // FP8 path: kNumLoadUint4PerLane * 2 stores, mapping accumulator[j*8+l] → store-uint4 (j*2 + (l/4)).
                if constexpr (kUseFp8Combine) {
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumLoadUint4PerLane; ++ j) {
                        // Lower BF16 uint4 (8 elements: pairs 0..3 of this input uint4).
                        uint4 lo, hi;
                        auto lo_bf = reinterpret_cast<nv_bfloat162*>(&lo);
                        auto hi_bf = reinterpret_cast<nv_bfloat162*>(&hi);
                        #pragma unroll
                        for (uint32_t l = 0; l < 4; ++ l) {
                            lo_bf[l] = __float22bfloat162_rn(reduced[j * kNumF32PairsPerLoadUint4 + l]);
                            hi_bf[l] = __float22bfloat162_rn(reduced[j * kNumF32PairsPerLoadUint4 + 4 + l]);
                        }
                        if (j == 0) {
                            ptx::tma_store_wait<0>();
                            __syncwarp();
                        }
                        // Layout: each input uint4 j (16 elements) → 2 BF16 uint4 at
                        //   indices (j * 32 + lane_idx) * 2 + {0, 1}.
                        ptx::st_shared(combine_store_buffer + (j * 32 + lane_idx) * 2 + 0,
                                       lo.x, lo.y, lo.z, lo.w);
                        ptx::st_shared(combine_store_buffer + (j * 32 + lane_idx) * 2 + 1,
                                       hi.x, hi.y, hi.z, hi.w);
                    }
                } else {
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                        uint4 casted;
                        auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                            casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);
                        if (j == 0) {
                            ptx::tma_store_wait<0>();
                            __syncwarp();
                        }
                        ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                       casted.x, casted.y, casted.z, casted.w);
                    }
                }
                __syncwarp();

                // TMA store the BF16 chunk to gmem y. Output byte offset still
                // tracks BF16 chunks (= kNumChunkBytes).
                if (cute::elect_one_sync()) {
                    cute::tma_store_fence();
                    ptx::tma_store_1d(
                        math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk * kNumChunkBytes),
                        combine_store_buffer, kNumChunkBytes);
                    cute::tma_store_arrive();
                }
                __syncwarp();
                }
            }
        }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace deep_gemm

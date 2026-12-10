"""Instance-scoped SM100/SM103 CUTLASS 3.x 1-SM/2-SM tcgen05 FP8 row-wise GEMM with PDL.
Adapted with NVIDIA CUTLASS 3.x epilogue patterns (see LICENSE.nvidia-cutlass).

Provides four specialized SM103 FP8 primitives:
- ``project_lm``: ``[M, 8192] x [32768, 8192]^T -> BF16`` (DSpark FP8 LM-head)
- ``project_wqkv``: ``[M, 8192] x [1280, 8192]^T -> BF16`` (Ergo FP8 QKV)
- ``project_wo``: fused PDL ``K=1024`` quant + ``[M, 1024] x [8192, 1024]^T -> BF16``
- ``project_shared``: fused PDL ``K=8192`` quant + SM103 CUTLASS ``up`` GEMM with fused ``ReLU^2``
  EVT epilogue + PDL ``K=4096`` quant + SM103 CUTLASS ``down`` GEMM (62 MoE DP Shared Experts)

Zero module-level mutable globals; all buffers and handles are owned by ``ErgoCutlassFp8Runtime`` and
released in ``close()``.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist


_BINDING_CPP = r"""
#include <pybind11/pybind11.h>
#include <cstdint>
int project_lm(int m, uintptr_t x, uintptr_t w, uintptr_t sx, uintptr_t sw,
               uintptr_t out, int sms, uintptr_t workspace, uintptr_t stream);
int project_wqkv(int m, uintptr_t x, uintptr_t w, uintptr_t sx, uintptr_t sw,
                 uintptr_t out, int sms, uintptr_t workspace, uintptr_t stream);
int project_wo(int m, int stride, uintptr_t x_bf16, uintptr_t xq_buf, uintptr_t sx_buf,
               uintptr_t w, uintptr_t sw, uintptr_t out, int sms,
               uintptr_t workspace, uintptr_t stream);
int project_wo_mxfp8(int m, int stride, uintptr_t x_bf16, uintptr_t xq_buf, uintptr_t sx_buf,
                     uintptr_t w, uintptr_t sw, uintptr_t out_fp8, uintptr_t out_sfd,
                     uintptr_t norm_const, int sms, uintptr_t workspace, uintptr_t stream);
int project_shared(int m, int inter, int stride, uintptr_t x_bf16,
                   uintptr_t xq_buf, uintptr_t sx_buf, uintptr_t h_buf,
                   uintptr_t hq_buf, uintptr_t sh_buf,
                   uintptr_t w_up, uintptr_t sw_up, uintptr_t w_dn, uintptr_t sw_dn,
                   uintptr_t out, int sms, uintptr_t stream);
int project_shared_mxfp8(int m, int stride, uintptr_t x_bf16,
                         uintptr_t xq_buf, uintptr_t sx_buf,
                         uintptr_t hq_buf, uintptr_t hsf_buf, uintptr_t norm_const,
                         uintptr_t w_up, uintptr_t sw_up, uintptr_t w_dn, uintptr_t w_dn_sf,
                         uintptr_t out, int sms, uintptr_t stream);
int project_dspark_swiglu(int m, int prequant, int stride, uintptr_t x_in,
                          uintptr_t sx_in, uintptr_t xq_buf, uintptr_t sx_buf,
                          uintptr_t h_buf, uintptr_t hq_buf, uintptr_t sh_buf,
                          uintptr_t w_gu, uintptr_t sw_gu, uintptr_t w_dn, uintptr_t sw_dn,
                          uintptr_t out, int sms, uintptr_t stream);
int project_fc(int m, int stride, uintptr_t x_bf16,
               uintptr_t xq_buf, uintptr_t sx_buf,
               uintptr_t w_fc, uintptr_t sw_fc,
               uintptr_t out, int sms, uintptr_t stream);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("project_lm", &project_lm);
    m.def("project_wqkv", &project_wqkv);
    m.def("project_wo", &project_wo);
    m.def("project_wo_mxfp8", &project_wo_mxfp8);
    m.def("project_shared", &project_shared);
    m.def("project_shared_mxfp8", &project_shared_mxfp8);
    m.def("project_dspark_swiglu", &project_dspark_swiglu);
    m.def("project_fc", &project_fc);
}
"""

_KERNEL_CU = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
// Some CUTLASS releases recognize only SM100a in automatic GDC selection; enable explicitly on SM103a.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1030
#define CUTLASS_GDC_ENABLED 1
#endif
#include <cutlass/cutlass.h>
#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm100_visitor_store_tma_warpspecialized.hpp>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/util/packed_stride.hpp>
#include <cstdint>

using namespace cute;
namespace fusion = cutlass::epilogue::fusion;
namespace epi = cutlass::epilogue::collective;
namespace mainloop = cutlass::gemm::collective;
using Fp8 = cutlass::float_e4m3_t;
using MxFp8 = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using Ue8m0 = cutlass::float_ue8m0_t;
using Half = cutlass::half_t;
using Bf16 = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;

template<class T>
struct ReluSquaredOp {
    CUTLASS_HOST_DEVICE T operator()(T const& x) const {
        T pos = cutlass::epilogue::thread::ReLu<T>{}(x);
        return cutlass::multiplies<T>{}(pos, pos);
    }
};

struct Projection {
    int batch;
    int out_n;
    const Fp8 *x, *w;
    const float *sx, *sw;
    Bf16 *out;
    int sms;
    void *workspace;
    cudaStream_t stream;
};

template<int TileM, int TileN, int TileK, int CM, int CN, bool Swap>
int launch_fp8_k8192(const Projection &p, int swizzle, bool raster_n) {
    constexpr bool Two = (CM == 2);
    using Tile = Shape<Int<TileM>, Int<TileN>, Int<TileK>>;
    using Cluster = Shape<Int<CM>, Int<CN>, _1>;
    using Cta = Shape<Int<Two ? TileM / 2 : TileM>, Int<TileN>, Int<TileK>>;
    using OutputLayout = conditional_t<Swap, Col, Row>;
    constexpr auto rn = cutlass::FloatRoundStyle::round_to_nearest;
    using ScaleProduct = fusion::Sm90EVT<
        fusion::Sm90Compute<cutlass::multiplies, float, float, rn>,
        fusion::Sm90RowBroadcast<0, Cta, float>,
        fusion::Sm90ColBroadcast<0, Cta, float>>;
    using WriteScaled = fusion::Sm90EVT<
        fusion::Sm90Compute<cutlass::multiplies, Bf16, float, rn>,
        ScaleProduct, fusion::Sm90AccFetch>;
    using EpiSchedule = conditional_t<Two, cutlass::epilogue::TmaWarpSpecialized2Sm,
                                           cutlass::epilogue::TmaWarpSpecialized1Sm>;
    using MainSchedule = conditional_t<Two, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100,
                                            cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;

    using Epilogue = typename epi::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        epi::EpilogueTileAuto, float, float, void, OutputLayout, 8,
        Bf16, OutputLayout, 8, EpiSchedule, WriteScaled>::CollectiveOp;
    using Mainloop = typename mainloop::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Fp8, Row, 16,
        Fp8, Col, 16, float, Tile, Cluster,
        mainloop::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        MainSchedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    int m = Swap ? p.out_n : p.batch;
    int n = Swap ? p.batch : p.out_n;
    auto da = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {m, 8192, 1});
    auto db = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {n, 8192, 1});
    auto dd = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {m, n, 1});
    cutlass::KernelHardwareInfo hw{};
    hw.sm_count = p.sms;
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm, {m, n, 8192, 1},
        {Swap ? p.w : p.x, da, Swap ? p.x : p.w, db},
        {{}, nullptr, dd, p.out, dd}, hw
    };
    args.epilogue.thread = {{{Swap ? p.sx : p.sw}, {Swap ? p.sw : p.sx}, {}}, {}, {}};
    args.scheduler.max_swizzle_size = swizzle;
    args.scheduler.raster_order = static_cast<decltype(args.scheduler.raster_order)>(raster_n);
    Gemm op;
    auto status = op.can_implement(args);
    if (status != cutlass::Status::kSuccess) return int(status);
    if (op.get_workspace_size(args) > (32ul << 20)) return -1;
    status = op.initialize(args, p.workspace, p.stream);
    if (status != cutlass::Status::kSuccess) return int(status);
    return int(op.run(p.stream, nullptr, p.batch <= 1152));
}

// 1-warp-per-row K=1024 BF16 -> E4M3 row-wise quantizer with PDL launch_dependents.
template<int Rows>
__global__ void quantize_k1024_kernel(int m, int stride, const __nv_bfloat16* __restrict__ x,
                                      uint8_t* __restrict__ q, float* __restrict__ sx) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * Rows + (threadIdx.x >> 5);
    asm volatile("griddepcontrol.launch_dependents;");
    if (row >= m) return;
    uint4 values[4];
    unsigned peak = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * stride)[i * 32 + lane];
        auto bits = reinterpret_cast<const unsigned short*>(&values[i]);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            peak = max(peak, unsigned(bits[j] & 0x7fff));
    }
    peak = __reduce_max_sync(0xffffffffu, peak);
    float amax = fmaxf(__uint_as_float(peak << 16), 1.e-6f);
    float inv;
    asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(448.f), "f"(amax));
    if (!lane) sx[row] = amax * (1.f / 448.f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto pairs = reinterpret_cast<const __nv_bfloat162*>(&values[i]);
        uint2 packed;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v = __bfloat1622float2(pairs[j]);
            reinterpret_cast<uint16_t*>(&packed)[j] = __nv_cvt_float2_to_fp8x2(
                make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
        }
        reinterpret_cast<uint2*>(q + static_cast<int64_t>(row) * 1024)[i * 32 + lane] = packed;
    }
}

template<int TM, int TN, int TK, int CM, int CN, bool Dual, bool Swap, int EpiN = 0>
struct WoProjection {
    using Tile = Shape<Int<TM>, Int<TN>, Int<TK>>;
    using Cluster = Shape<Int<CM>, Int<CN>, _1>;
    using CtaTile = Shape<Int<Dual ? TM / 2 : TM>, Int<TN>, Int<TK>>;
    using DLayout = std::conditional_t<Swap, Col, Row>;
    using RowScale = fusion::Sm90RowBroadcast<0, CtaTile, float, float, Stride<_0, _1, _0>, Swap ? 1 : 4, false>;
    using ColScale = fusion::Sm90ColBroadcast<0, CtaTile, float, float, Stride<_1, _0, _0>, Swap ? 4 : 1, false>;
    using Scale = fusion::Sm90EVT<fusion::Sm90Compute<cutlass::multiplies, float, float,
                                  cutlass::FloatRoundStyle::round_to_nearest>, ColScale, RowScale>;
    using Fusion = fusion::Sm90EVT<fusion::Sm90Compute<cutlass::multiplies, Bf16, float,
                                   cutlass::FloatRoundStyle::round_to_nearest>, Scale, fusion::Sm90AccFetch>;
    using EpiSchedule = std::conditional_t<Dual, cutlass::epilogue::TmaWarpSpecialized2Sm,
                                                 cutlass::epilogue::TmaWarpSpecialized1Sm>;
    using EpiTile = std::conditional_t<EpiN == 0, epi::EpilogueTileAuto,
                                       Shape<Int<Dual ? TM / 2 : TM>, Int<EpiN>>>;
    using Epilogue = typename epi::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        EpiTile, float, float, void, DLayout, 8,
        Bf16, DLayout, 8, EpiSchedule, Fusion>::CollectiveOp;
    using MainSchedule = std::conditional_t<Dual, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100,
                                                  cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;
    using Mainloop = typename mainloop::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Fp8, Row, 16,
        Fp8, Col, 16, float, Tile, Cluster,
        mainloop::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        MainSchedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
    using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    static int launch(int m, int sms, int raster, int swizzle, bool pdl,
                      const Fp8* x, const float* sx, const Fp8* w, const float* sw,
                      Bf16* out, void* workspace, cudaStream_t stream) {
        const int a = Swap ? 8192 : m;
        const int b = Swap ? m : 8192;
        auto sa = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, make_shape(a, 1024, 1));
        auto sb = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, make_shape(b, 1024, 1));
        auto sd = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, make_shape(a, b, 1));
        typename Device::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm, {a, b, 1024, 1},
            {Swap ? w : x, sa, Swap ? x : w, sb},
            {{{{Swap ? sw : sx}, {Swap ? sx : sw}, {}}, {}, {}}, nullptr, sd, out, sd}
        };
        args.hw_info.sm_count = sms;
        using Raster = decltype(args.scheduler.raster_order);
        args.scheduler.raster_order = raster ? Raster::AlongN : Raster::AlongM;
        args.scheduler.max_swizzle_size = swizzle;
        Device op;
        auto status = op.can_implement(args);
        if (status != cutlass::Status::kSuccess) return int(status);
        if (op.get_workspace_size(args) > (32ul << 20)) return -1;
        return int(op.run(args, workspace, stream, nullptr, pdl));
    }
};

// Flat row-major [M, N/32] UE8M0 BlockScaleFactorRowStore EVT for SM100.
// Unlike CUTLASS's swizzled Sm1xxBlockScaledOutputConfig (64 strided 512B tiles/row = 64 NVLink cache lines),
// flat row-major [M, 256] packs all 256 UE8M0 scales per row into 2 contiguous 128B cache lines (32x less P2P SFD traffic!).
template <
    int SFVecSize,
    class EpilogueTile,
    class ElementOutput,
    class ElementCompute,
    class ElementBlockScaleFactor,
    cutlass::FloatRoundStyle RoundStyle = cutlass::FloatRoundStyle::round_to_nearest
>
struct ErgoRowMajorSfdStore {
    static_assert(size<1>(EpilogueTile{}) % SFVecSize == 0);
    using NormalConstStrideMNL = Stride<_0, _0, int64_t>;
    struct SharedStorage {};

    struct Arguments {
        ElementBlockScaleFactor* ptr_scale_factor = nullptr;
        ElementCompute const* norm_constant_ptr = nullptr;
        NormalConstStrideMNL norm_constant_stride = {};
    };
    using Params = Arguments;
    using UnderlyingElementBlockScaleFactor = cute::remove_pointer_t<ElementBlockScaleFactor>;

    template <class ProblemShape>
    static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) {
        return args;
    }
    template <class ProblemShape>
    static bool can_implement(ProblemShape const& problem_shape, Arguments const&) {
        auto [M, N, K, L] = append<4>(problem_shape, 1);
        return (N % SFVecSize == 0);
    }
    template <class ProblemShape>
    static size_t get_workspace_size(ProblemShape const&, Arguments const&) { return 0; }
    template <class ProblemShape>
    static cutlass::Status initialize_workspace(ProblemShape const&, Arguments const&, void*, cudaStream_t,
                                                cutlass::CudaHostAdapter* = nullptr) {
        return cutlass::Status::kSuccess;
    }

    CUTLASS_HOST_DEVICE ErgoRowMajorSfdStore() {}
    CUTLASS_HOST_DEVICE ErgoRowMajorSfdStore(Params const& params, SharedStorage const&) : params_ptr(&params) {}
    Params const* params_ptr = nullptr;

    CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }
    CUTLASS_DEVICE bool is_C_load_needed() const { return false; }
    template <class... Args>
    CUTLASS_DEVICE auto get_producer_load_callbacks(fusion::ProducerLoadArgs<Args...> const&) {
        return fusion::EmptyProducerLoadCallbacks{};
    }

    template <class RTensor, class GTensor, class CoordGTensor, class ThrResidue, class EpiTileCoordMN, class ElementType>
    struct ConsumerStoreCallbacks : fusion::EmptyConsumerStoreCallbacks {
        CUTLASS_DEVICE ConsumerStoreCallbacks(
            RTensor&& tC_rSFD_, GTensor&& tC_gSFD_, CoordGTensor tC_cSFD_, ThrResidue residue_tC_cSFD_,
            Params const* params_ptr_, EpiTileCoordMN epi_tile_coord_mn_,
            ElementType norm_constant_, ElementType norm_constant_scaled_down_)
            : tC_rSFD(cute::forward<RTensor>(tC_rSFD_)), tC_gSFD(cute::forward<GTensor>(tC_gSFD_)),
              tC_cSFD(tC_cSFD_), residue_tC_cSFD(residue_tC_cSFD_), params_ptr(params_ptr_),
              norm_constant(norm_constant_), norm_constant_scaled_down(norm_constant_scaled_down_),
              epi_tile_coord_mn(epi_tile_coord_mn_) {}

        RTensor tC_rSFD;
        GTensor tC_gSFD;
        CoordGTensor tC_cSFD;
        ThrResidue residue_tC_cSFD;
        Params const* params_ptr;
        ElementCompute norm_constant;
        ElementCompute norm_constant_scaled_down;
        EpiTileCoordMN epi_tile_coord_mn;

        template <class ElementAccumulator, class ElementInput, int FragmentSize>
        CUTLASS_DEVICE auto visit(
            cutlass::Array<ElementAccumulator, FragmentSize> const&,
            int, int epi_m, int epi_n,
            cutlass::Array<ElementInput, FragmentSize> const& frg_input) {
            static_assert(FragmentSize % SFVecSize == 0);
            constexpr int NumVecs = FragmentSize / SFVecSize;
            cutlass::Array<ElementCompute, FragmentSize> frg_compute;
            auto input_frgs = reinterpret_cast<cutlass::Array<ElementInput, SFVecSize> const*>(frg_input.data());
            auto compute_frgs = reinterpret_cast<cutlass::Array<ElementCompute, SFVecSize>*>(frg_compute.data());
            Tensor tC_rSFD_frg = recast<cutlass::Array<UnderlyingElementBlockScaleFactor, NumVecs>>(coalesce(filter(tC_rSFD)));
            cutlass::maximum_absolute_value_reduction<cutlass::Array<ElementCompute, SFVecSize>, true> amax_reduction;
            cutlass::Array<ElementCompute, NumVecs> inv_scales;
            CUTLASS_PRAGMA_UNROLL
            for (int sf_v = 0; sf_v < NumVecs; ++sf_v) {
                compute_frgs[sf_v] = cutlass::NumericArrayConverter<ElementCompute, ElementInput, SFVecSize>{}(input_frgs[sf_v]);
                float amax = amax_reduction(ElementCompute(0), compute_frgs[sf_v]);
                // Exact FP16 block-32 scale with +0.2% headroom: zero outlier clipping & 2.5x lower MSE vs UE8M0.
                float s_f32 = fminf(fmaxf(amax * (1.002f / 448.0f), 1.0e-4f), 65504.0f);
                UnderlyingElementBlockScaleFactor s_h(s_f32);
                tC_rSFD_frg(_0{})[sf_v] = s_h;
                inv_scales[sf_v] = __frcp_rn(static_cast<float>(s_h));
            }
            Tensor tCgSFD_flt = filter_zeros(tC_gSFD(_, _, _, _0{}, _0{}, get<0>(epi_tile_coord_mn) + epi_m, get<1>(epi_tile_coord_mn) + epi_n));
            Tensor tCrSFD_flt = filter_zeros(tC_rSFD);
            constexpr auto MCL = decltype(max_common_layout(tCgSFD_flt, tCrSFD_flt)){};
            constexpr int V = cute::min(4, size(MCL));
            using VecType = cute::uint_bit_t<V * cute::sizeof_bits_v<UnderlyingElementBlockScaleFactor>>;
            Tensor tCgSFD_vec = recast<VecType>(coalesce(tCgSFD_flt));
            Tensor tCrSFD_vec = recast<VecType>(coalesce(tCrSFD_flt));
            Tensor tCcSFD_pred = tC_cSFD(_, _, _, epi_m, epi_n);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < size(tCrSFD_vec); ++i) {
                if (elem_less(tCcSFD_pred(i * SFVecSize * V), residue_tC_cSFD)) {
                    tCgSFD_vec(i) = tCrSFD_vec(i);
                }
            }
            cutlass::Array<ElementOutput, FragmentSize> frg_output;
            auto output_frgs = reinterpret_cast<cutlass::Array<ElementOutput, SFVecSize>*>(frg_output.data());
            cutlass::multiplies<cutlass::Array<ElementCompute, SFVecSize>> mul_array;
            CUTLASS_PRAGMA_UNROLL
            for (int sf_v = 0; sf_v < NumVecs; ++sf_v) {
                output_frgs[sf_v] = cutlass::NumericArrayConverter<ElementOutput, ElementCompute, SFVecSize>{}(
                    mul_array(compute_frgs[sf_v], inv_scales[sf_v]));
            }
            return frg_output;
        }
    };

    template <bool ReferenceSrc, class... Args>
    CUTLASS_DEVICE auto get_consumer_store_callbacks(fusion::ConsumerStoreArgs<Args...> const& args) {
        auto [M, N, K, L] = args.problem_shape_mnkl;
        auto [tile_coord_m, tile_coord_n, tile_coord_k, tile_coord_l] = args.tile_coord_mnkl;
        UnderlyingElementBlockScaleFactor* ptr_scale_factor = params_ptr->ptr_scale_factor;
        auto epi_tile_mn = shape<1>(zipped_divide(make_layout(take<0, 2>(args.tile_shape_mnk)), args.epi_tile));
        // Flat row-major [M, N/SFVecSize] layout: every row's 256 UE8M0 scales are contiguous in 2 cache lines.
        const int64_t sf_cols = N / SFVecSize;
        auto flat_sfd_layout = make_layout(
            make_shape(M, make_shape(Int<SFVecSize>{}, sf_cols), L),
            make_stride(sf_cols, make_stride(_0{}, _1{}), int64_t(M) * sf_cols));
        Tensor mSFD = make_tensor(make_gmem_ptr(ptr_scale_factor), flat_sfd_layout);
        Tensor gSFD = local_tile(mSFD, args.epi_tile, make_coord(_, _, tile_coord_l));
        Tensor tCgSFD = fusion::sm90_partition_for_epilogue<ReferenceSrc>(
            gSFD, args.epi_tile, args.tiled_copy, args.thread_idx);
        Tensor tCrSFD = make_tensor_like<UnderlyingElementBlockScaleFactor>(take<0, 3>(cute::layout(tCgSFD)));
        auto epi_tile_coord_mn = make_coord(tile_coord_m * size<0>(epi_tile_mn), tile_coord_n * size<1>(epi_tile_mn));
        Tensor mNormConst = make_tensor(make_gmem_ptr(params_ptr->norm_constant_ptr),
                                        make_layout(make_shape(M, N, L), params_ptr->norm_constant_stride));
        ElementCompute norm_constant = mNormConst(_0{}, _0{}, tile_coord_l);
        ElementCompute fp_max = ElementCompute(cutlass::platform::numeric_limits<ElementOutput>::max());
        ElementCompute scale_down_factor = cutlass::reciprocal_approximate_ftz<ElementCompute>{}(fp_max);
        ElementCompute norm_constant_scaled_down = cutlass::multiplies<ElementCompute>{}(norm_constant, scale_down_factor);
        return ConsumerStoreCallbacks(
            cute::move(tCrSFD), cute::move(tCgSFD), args.tCcD, args.residue_tCcD,
            params_ptr, epi_tile_coord_mn, norm_constant, norm_constant_scaled_down);
    }
};

// Fused SM100 CUTLASS MXFP8 (SFVecSize=32 flat row-major UE8M0) Wo epilogue for 2x-compressed P2P Reduce-Scatter.
template<int TM, int TN, int TK, int CM, int CN, bool Dual, int EpiN>
struct WoMxFp8Projection {
    using Tile = Shape<Int<TM>, Int<TN>, Int<TK>>;
    using Cluster = Shape<Int<CM>, Int<CN>, _1>;
    using CtaTile = Shape<Int<Dual ? TM / 2 : TM>, Int<TN>, Int<TK>>;
    using EpiTile = Shape<Int<Dual ? TM / 2 : TM>, Int<EpiN>>;
    static constexpr auto rn = cutlass::FloatRoundStyle::round_to_nearest;
    using RowScale = fusion::Sm90RowBroadcast<0, CtaTile, float, float, Stride<_0, _1, _0>, 4, false>;
    using ColScale = fusion::Sm90ColBroadcast<0, CtaTile, float, float, Stride<_1, _0, _0>, 1, false>;
    using Scale = fusion::Sm90EVT<fusion::Sm90Compute<cutlass::multiplies, float, float, rn>, ColScale, RowScale>;
    using Scaled = fusion::Sm90EVT<fusion::Sm90Compute<cutlass::multiplies, float, float, rn>, Scale, fusion::Sm90AccFetch>;
    using Fusion = fusion::Sm90EVT<
        ErgoRowMajorSfdStore<32, EpiTile, Fp8, float, Half, rn>,
        Scaled>;
    using EpiSchedule = std::conditional_t<Dual, cutlass::epilogue::TmaWarpSpecialized2Sm,
                                                 cutlass::epilogue::TmaWarpSpecialized1Sm>;
    using Epilogue = typename epi::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        EpiTile, float, float, void, Row, 16,
        Fp8, Row, 16, EpiSchedule, Fusion>::CollectiveOp;
    using MainSchedule = std::conditional_t<Dual, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100,
                                                  cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;
    using Mainloop = typename mainloop::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Fp8, Row, 16,
        Fp8, Col, 16, float, Tile, Cluster,
        mainloop::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        MainSchedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
    using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    static int launch(int m, int sms, int raster, int swizzle, bool pdl,
                      const Fp8* x, const float* sx, const Fp8* w, const float* sw,
                      Fp8* out_fp8, Half* out_sfd, const float* norm_const,
                      void* workspace, cudaStream_t stream) {
        auto sa = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, make_shape(m, 1024, 1));
        auto sb = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, make_shape(8192, 1024, 1));
        auto sd = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, make_shape(m, 8192, 1));
        typename Scaled::Arguments scaled_args{{{sx}, {sw}, {}}, {}, {}};
        typename Fusion::Arguments epi_args{scaled_args, {out_sfd, norm_const, {}}};
        typename Device::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm, {m, 8192, 1024, 1},
            {x, sa, w, sb},
            {epi_args, nullptr, sd, out_fp8, sd}
        };
        args.hw_info.sm_count = sms;
        using Raster = decltype(args.scheduler.raster_order);
        args.scheduler.raster_order = raster ? Raster::AlongN : Raster::AlongM;
        args.scheduler.max_swizzle_size = swizzle;
        Device op;
        auto status = op.can_implement(args);
        if (status != cutlass::Status::kSuccess) return int(status);
        if (op.get_workspace_size(args) > (32ul << 20)) return -1;
        return int(op.run(args, workspace, stream, nullptr, pdl));
    }
};

// Vectorized SM103 BF16 -> E4M3 row-wise quantizer for Shared Expert (Width=8192 or 4096) with safe PDL.
template<int Width, int Threads, bool WaitPrev>
__global__ void row_quant_shared_kernel(int stride, const __nv_bfloat16* __restrict__ x,
                                        uint8_t* __restrict__ q, float* __restrict__ scale) {
    constexpr int chunks = Width / (8 * Threads);
    static_assert(chunks > 0);
    const int64_t row = blockIdx.x;
    x += row * stride;
    q += row * Width;
    if constexpr (WaitPrev) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    uint4 values[chunks];
    unsigned int maximum = 0u;
    #pragma unroll
    for (int i = 0; i < chunks; ++i) {
        values[i] = reinterpret_cast<const uint4*>(x)[i * Threads + threadIdx.x];
        const auto* pairs = reinterpret_cast<const unsigned int*>(&values[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            maximum = __vmaxu2(maximum, pairs[j] & 0x7fff7fffu);
    }
    asm volatile("griddepcontrol.launch_dependents;");
    maximum = max(maximum >> 16, maximum & 0xffffu);
    maximum = __reduce_max_sync(0xffffffffu, maximum);
    __shared__ unsigned int maxima[32];
    const int lane = threadIdx.x & 31;
    if (lane == 0) maxima[threadIdx.x >> 5] = maximum;
    __syncthreads();
    maximum = (lane < (Threads >> 5)) ? maxima[lane] : 0u;
    maximum = __reduce_max_sync(0xffffffffu, maximum);
    const float amax = fmaxf(__uint_as_float(maximum << 16), 1.e-6f);
    float inv;
    asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(448.f), "f"(amax));
    if (threadIdx.x == 0) scale[row] = amax * (1.f / 448.f);
    #pragma unroll
    for (int i = 0; i < chunks; ++i) {
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&values[i]);
        uint2 packed;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v = __bfloat1622float2(pairs[j]);
            reinterpret_cast<uint16_t*>(&packed)[j] = __nv_cvt_float2_to_fp8x2(
                make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
        }
        reinterpret_cast<uint2*>(q)[i * Threads + threadIdx.x] = packed;
    }
}

// Generalized arbitrary-M SM103 CUTLASS 3.x tcgen05 FP8 Shared Expert (fused ReLU^2 EVT for Up, PDL).
template<int TM, int TN, int TK, int CM, bool Swap, bool Up>
struct SharedProjection {
    static constexpr bool Two = (CM == 2);
    using Tile = Shape<Int<TM>, Int<TN>, Int<TK>>;
    using Cluster = Shape<Int<CM>, _1, _1>;
    using CtaTile = Shape<Int<Two ? TM / 2 : TM>, Int<TN>, Int<TK>>;
    using DLayout = std::conditional_t<Swap, Col, Row>;
    static constexpr auto rn = cutlass::FloatRoundStyle::round_to_nearest;
    using ColScale = fusion::Sm90ColBroadcast<0, CtaTile, float, float, Stride<_1, _0, _0>, 4, false>;
    using RowScale = fusion::Sm90RowBroadcast<0, CtaTile, float, float, Stride<_0, _1, _0>, 4, false>;
    using ScaleProd = fusion::Sm90EVT<fusion::Sm90Compute<cutlass::multiplies, float, float, rn>,
                                      ColScale, RowScale>;
    using ScaledOut = fusion::Sm90EVT<
        fusion::Sm90Compute<cutlass::multiplies, std::conditional_t<Up, float, Bf16>, float, rn>,
        ScaleProd, fusion::Sm90AccFetch>;
    using Fusion = std::conditional_t<
        Up,
        fusion::Sm90EVT<fusion::Sm90Compute<ReluSquaredOp, Bf16, float, rn>, ScaledOut>,
        ScaledOut>;
    using EpiSchedule = std::conditional_t<Two, cutlass::epilogue::TmaWarpSpecialized2Sm,
                                                cutlass::epilogue::TmaWarpSpecialized1Sm>;
    using MainSchedule = std::conditional_t<Two, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100,
                                                 cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;
    using Epilogue = typename epi::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        epi::EpilogueTileAuto, float, float, void, DLayout, 8,
        Bf16, DLayout, 8, EpiSchedule, Fusion>::CollectiveOp;
    using Mainloop = typename mainloop::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Fp8, Row, 16,
        Fp8, Col, 16, float, Tile, Cluster,
        mainloop::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        MainSchedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
    using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    static int launch(int m_in, int n_out, int k_in, int sms,
                      const Fp8* x, const float* sx, const Fp8* w, const float* sw,
                      Bf16* out, cudaStream_t stream) {
        const int a = Swap ? n_out : m_in;
        const int b = Swap ? m_in : n_out;
        auto sa = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, make_shape(a, k_in, 1));
        auto sb = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, make_shape(b, k_in, 1));
        auto sd = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, make_shape(a, b, 1));
        typename ScaledOut::Arguments scaled{{{Swap ? sw : sx}, {Swap ? sx : sw}, {}}, {}, {}};
        typename Fusion::Arguments ep{};
        if constexpr (Up) {
            ep = {scaled, {}};
        } else {
            ep = scaled;
        }
        typename Device::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm, {a, b, k_in, 1},
            {Swap ? w : x, sa, Swap ? x : w, sb},
            {ep, nullptr, sd, out, sd}
        };
        args.hw_info.sm_count = sms;
        Device op;
        auto status = op.can_implement(args);
        if (status != cutlass::Status::kSuccess) return int(status);
        if (op.get_workspace_size(args) != 0) return -1;
        return int(op.run(args, nullptr, stream, nullptr, true));
    }
};

// Fused ReLU^2 -> 1x32 UE8M0 MXFP8 Up GEMM + native SM103 MXFP8xMXFP8 Down GEMM.
// Eliminates intermediate [M, 8192] BF16 roundtrip + row_quant_shared_kernel launch while providing 256x
// finer 1x32 block-scale granularity across squared ReLU^2 activations.
template<int TM, int TN, int TK, int CM, bool Swap, int EpiM, int EpiN>
struct SharedUpMxFp8 {
    static constexpr bool Two = (CM == 2);
    using Tile = Shape<Int<TM>, Int<TN>, Int<TK>>;
    using Cluster = Shape<Int<CM>, _1, _1>;
    using CtaTile = Shape<Int<Two ? TM / 2 : TM>, Int<TN>, Int<TK>>;
    using EpiTile = Shape<Int<EpiM>, Int<EpiN>>;
    using DLayout = std::conditional_t<Swap, Col, Row>;
    static constexpr auto rn = cutlass::FloatRoundStyle::round_to_nearest;
    using ColScale = fusion::Sm90ColBroadcast<0, CtaTile, float, float, Stride<_1, _0, _0>, 4, false>;
    using RowScale = fusion::Sm90RowBroadcast<0, CtaTile, float, float, Stride<_0, _1, _0>, 4, false>;
    using ScaleProd = fusion::Sm90EVT<fusion::Sm90Compute<cutlass::multiplies, float, float, rn>,
                                      ColScale, RowScale>;
    using ScaledOut = fusion::Sm90EVT<fusion::Sm90Compute<cutlass::multiplies, float, float, rn>,
                                      ScaleProd, fusion::Sm90AccFetch>;
    using Relu2Out = fusion::Sm90EVT<fusion::Sm90Compute<ReluSquaredOp, float, float, rn>, ScaledOut>;
    using BlockStore = std::conditional_t<
        Swap,
        fusion::Sm100BlockScaleFactorColStore<32, EpiTile, Fp8, float, Ue8m0, rn>,
        fusion::Sm100BlockScaleFactorRowStore<32, EpiTile, Fp8, float, Ue8m0, rn>>;
    using Fusion = fusion::Sm90EVT<BlockStore, Relu2Out>;
    using EpiSchedule = std::conditional_t<Two, cutlass::epilogue::TmaWarpSpecialized2Sm,
                                                cutlass::epilogue::TmaWarpSpecialized1Sm>;
    using MainSchedule = std::conditional_t<Two, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100,
                                                 cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>;
    using Epilogue = typename epi::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Tile, Cluster,
        EpiTile, float, float, void, DLayout, 16,
        Fp8, DLayout, 16, EpiSchedule, Fusion>::CollectiveOp;
    using Mainloop = typename mainloop::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassTensorOp, Fp8, Row, 16,
        Fp8, Col, 16, float, Tile, Cluster,
        mainloop::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        MainSchedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
    using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

    static int launch(int m_in, int inter, int sms,
                      const Fp8* x, const float* sx, const Fp8* w, const float* sw,
                      Fp8* out_q, Ue8m0* out_sf, const float* norm_const, cudaStream_t stream) {
        const int a = Swap ? inter : m_in;
        const int b = Swap ? m_in : inter;
        auto sa = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, make_shape(a, 8192, 1));
        auto sb = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, make_shape(b, 8192, 1));
        auto sd = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, make_shape(a, b, 1));
        typename ScaledOut::Arguments scaled{{{Swap ? sw : sx}, {Swap ? sx : sw}, {}}, {}, {}};
        typename Relu2Out::Arguments relu2{scaled, {}};
        typename Fusion::Arguments ep{relu2, {out_sf, norm_const, {}}};
        typename Device::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm, {a, b, 8192, 1},
            {Swap ? w : x, sa, Swap ? x : w, sb},
            {ep, nullptr, sd, out_q, sd}
        };
        args.hw_info.sm_count = sms;
        Device op;
        auto status = op.can_implement(args);
        if (status != cutlass::Status::kSuccess) return int(status);
        if (op.get_workspace_size(args) != 0) return -1;
        return int(op.run(args, nullptr, stream, nullptr, true));
    }
};

template<int TM, int TN, int TK, int CM, bool Swap>
struct SharedDownMxFp8 {
    static constexpr bool Two = (CM == 2);
    using Tile = Shape<Int<TM>, Int<TN>, Int<TK>>;
    using Cluster = Shape<Int<CM>, _1, _1>;
    using DLayout = std::conditional_t<Swap, Col, Row>;
    using EpiSchedule = std::conditional_t<Two, cutlass::epilogue::TmaWarpSpecialized2Sm,
                                                cutlass::epilogue::TmaWarpSpecialized1Sm>;
    using MainSchedule = std::conditional_t<Two, cutlass::gemm::KernelTmaWarpSpecialized2SmMxf8f6f4Sm100,
                                                 cutlass::gemm::KernelTmaWarpSpecialized1SmMxf8f6f4Sm100>;
    using Epilogue = typename epi::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, Tile, Cluster,
        epi::EpilogueTileAuto, float, float, void, DLayout, 8,
        Bf16, DLayout, 8, EpiSchedule>::CollectiveOp;
    using Mainloop = typename mainloop::CollectiveBuilder<
        cutlass::arch::Sm100, cutlass::arch::OpClassBlockScaledTensorOp, MxFp8, Row, 16,
        MxFp8, Col, 16, float, Tile, Cluster,
        mainloop::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        MainSchedule>::CollectiveOp;
    using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue>;
    using Device = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    using SfCfg = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    static int launch(int m_in, int inter, int sms,
                      const Fp8* hq, const Ue8m0* hsf, const Fp8* wd, const Ue8m0* wsf,
                      Bf16* out, cudaStream_t stream) {
        const int a = Swap ? 8192 : m_in;
        const int b = Swap ? m_in : 8192;
        auto sa = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, make_shape(a, inter, 1));
        auto sb = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, make_shape(b, inter, 1));
        auto sd = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, make_shape(a, b, 1));
        auto sfa = SfCfg::tile_atom_to_shape_SFA(make_shape(a, b, inter, 1));
        auto sfb = SfCfg::tile_atom_to_shape_SFB(make_shape(a, b, inter, 1));
        typename Device::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm, {a, b, inter, 1},
            {Swap ? wd : hq, sa, Swap ? hq : wd, sb, Swap ? wsf : hsf, sfa, Swap ? hsf : wsf, sfb},
            {{1.0f, 0.0f}, nullptr, sd, out, sd}
        };
        args.hw_info.sm_count = sms;
        Device op;
        auto status = op.can_implement(args);
        if (status != cutlass::Status::kSuccess) return int(status);
        if (op.get_workspace_size(args) != 0) return -1;
        return int(op.run(args, nullptr, stream, nullptr, true));
    }
};

int project_lm(int m, uintptr_t x, uintptr_t w, uintptr_t sx, uintptr_t sw,
               uintptr_t out, int sms, uintptr_t workspace, uintptr_t stream) {
    Projection p{m, 32768, reinterpret_cast<const Fp8*>(x), reinterpret_cast<const Fp8*>(w),
        reinterpret_cast<const float*>(sx), reinterpret_cast<const float*>(sw),
        reinterpret_cast<Bf16*>(out), sms, reinterpret_cast<void*>(workspace),
        reinterpret_cast<cudaStream_t>(stream)};
    if (m <= 8) return launch_fp8_k8192<128, 16, 128, 1, 1, true>(p, 1, false);
    if (m <= 128) return launch_fp8_k8192<256, 128, 128, 2, 1, true>(p, 1, true);
    if (m <= 512) return launch_fp8_k8192<256, 256, 128, 2, 1, true>(p, 4, false);
    return launch_fp8_k8192<256, 256, 128, 2, 1, false>(p, m <= 1024 ? 8 : 1, m > 1024);
}

int project_wqkv(int m, uintptr_t x, uintptr_t w, uintptr_t sx, uintptr_t sw,
                 uintptr_t out, int sms, uintptr_t workspace, uintptr_t stream) {
    Projection p{m, 1280, reinterpret_cast<const Fp8*>(x), reinterpret_cast<const Fp8*>(w),
        reinterpret_cast<const float*>(sx), reinterpret_cast<const float*>(sw),
        reinterpret_cast<Bf16*>(out), sms, reinterpret_cast<void*>(workspace),
        reinterpret_cast<cudaStream_t>(stream)};
    // SM103 schedules: N=1280 divides evenly by 32/80/160/256.
    // Use <64, 80, 128, 1, 1> starting at m > 192 so m=288 stays single-wave (80 tiles) instead of 2-wave (200 tiles).
    if (m <= 192) return launch_fp8_k8192<64, 32, 256, 1, 2, false>(p, 1, false);
    if (m <= 768) return launch_fp8_k8192<64, 80, 128, 1, 1, false>(p, 1, false);
    if (m <= 1536) return launch_fp8_k8192<128, 80, 128, 1, 1, false>(p, 1, m > 1088);
    if (m <= 3072) return launch_fp8_k8192<128, 160, 128, 1, 1, false>(p, 1, false);
    // <256, 160, 128, 2, 1, false> eliminates M=4352..8192 wave cliff (41.2->28.8us at 4352, 88.1->86.1us at 16384).
    return launch_fp8_k8192<256, 160, 128, 2, 1, false>(p, 1, false);
}

int project_wo(int m, int stride, uintptr_t x_bf16, uintptr_t xq_buf, uintptr_t sx_buf,
               uintptr_t w, uintptr_t sw, uintptr_t out, int sms,
               uintptr_t workspace, uintptr_t stream) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* xq = reinterpret_cast<uint8_t*>(xq_buf);
    auto* sx = reinterpret_cast<float*>(sx_buf);
    if (m < 256) {
        quantize_k1024_kernel<1><<<m, 32, 0, st>>>(m, stride, x, xq, sx);
    } else {
        quantize_k1024_kernel<4><<<(m + 3) / 4, 128, 0, st>>>(m, stride, x, xq, sx);
    }
    if (cudaGetLastError() != cudaSuccess) return -3;
    const auto* xqf = reinterpret_cast<const Fp8*>(xq_buf);
    const auto* wf = reinterpret_cast<const Fp8*>(w);
    const auto* swf = reinterpret_cast<const float*>(sw);
    auto* outf = reinterpret_cast<Bf16*>(out);
    void* ws = reinterpret_cast<void*>(workspace);
    const int along_n = (144 < m && m < 16384) ? 1 : 0;
    if (m <= 576 && (m % 8) == 0) {
        return WoProjection<128, 96, 128, 1, 1, false, true, 0>::launch(
            m, sms, along_n, 1, true, xqf, sx, wf, swf, outf, ws, st);
    }
    if (m <= 1536) {
        return WoProjection<128, 256, 128, 1, 1, false, false, 64>::launch(
            m, sms, 0, 4, true, xqf, sx, wf, swf, outf, ws, st);
    }
    if (m < 2304) {
        return WoProjection<128, 128, 128, 1, 1, false, false, 64>::launch(
            m, sms, along_n, 1, true, xqf, sx, wf, swf, outf, ws, st);
    }
    return WoProjection<256, 256, 128, 2, 1, true, false, 0>::launch(
        m, sms, along_n, 1, true, xqf, sx, wf, swf, outf, ws, st);
}

int project_wo_mxfp8(int m, int stride, uintptr_t x_bf16, uintptr_t xq_buf, uintptr_t sx_buf,
                     uintptr_t w, uintptr_t sw, uintptr_t out_fp8, uintptr_t out_sfd,
                     uintptr_t norm_const, int sms, uintptr_t workspace, uintptr_t stream) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* xq = reinterpret_cast<uint8_t*>(xq_buf);
    auto* sx = reinterpret_cast<float*>(sx_buf);
    if (m < 256) {
        quantize_k1024_kernel<1><<<m, 32, 0, st>>>(m, stride, x, xq, sx);
    } else {
        quantize_k1024_kernel<4><<<(m + 3) / 4, 128, 0, st>>>(m, stride, x, xq, sx);
    }
    if (cudaGetLastError() != cudaSuccess) return -3;
    const auto* xqf = reinterpret_cast<const Fp8*>(xq_buf);
    const auto* wf = reinterpret_cast<const Fp8*>(w);
    const auto* swf = reinterpret_cast<const float*>(sw);
    auto* outf = reinterpret_cast<Fp8*>(out_fp8);
    auto* sfd = reinterpret_cast<Half*>(out_sfd);
    const auto* ncp = reinterpret_cast<const float*>(norm_const);
    void* ws = reinterpret_cast<void*>(workspace);
    if (m <= 768) {
        return WoMxFp8Projection<256, 128, 128, 2, 1, true, 64>::launch(
            m, sms, 0, 1, true, xqf, sx, wf, swf, outf, sfd, ncp, ws, st);
    }
    if (m <= 1536) {
        return WoMxFp8Projection<128, 256, 128, 1, 1, false, 64>::launch(
            m, sms, 0, 1, true, xqf, sx, wf, swf, outf, sfd, ncp, ws, st);
    }
    if (m <= 2304) {
        return WoMxFp8Projection<256, 256, 128, 2, 1, true, 64>::launch(
            m, sms, 1, 4, true, xqf, sx, wf, swf, outf, sfd, ncp, ws, st);
    }
    return WoMxFp8Projection<256, 256, 128, 2, 1, true, 64>::launch(
        m, sms, 0, m <= 12288 ? 4 : 1, true, xqf, sx, wf, swf, outf, sfd, ncp, ws, st);
}

int project_shared(int m, int inter, int stride, uintptr_t x_bf16,
                   uintptr_t xq_buf, uintptr_t sx_buf, uintptr_t h_buf,
                   uintptr_t hq_buf, uintptr_t sh_buf,
                   uintptr_t w_up, uintptr_t sw_up, uintptr_t w_dn, uintptr_t sw_dn,
                   uintptr_t out, int sms, uintptr_t stream) {
    if (inter != 4096 && inter != 8192) return -2;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* xq = reinterpret_cast<uint8_t*>(xq_buf);
    auto* sx = reinterpret_cast<float*>(sx_buf);
    auto* hb = reinterpret_cast<Bf16*>(h_buf);
    auto* hq = reinterpret_cast<uint8_t*>(hq_buf);
    auto* sh = reinterpret_cast<float*>(sh_buf);

    // 1. Vectorized K=8192 BF16 -> E4M3 quant (skipped when x_bf16 == 0, i.e., pre-quantized by rn1_mega!).
    if (x_bf16 != 0) {
        if (m <= 32 || m > 1024) {
            row_quant_shared_kernel<8192, 128, false><<<m, 128, 0, st>>>(stride, xb, xq, sx);
        } else {
            row_quant_shared_kernel<8192, 256, false><<<m, 256, 0, st>>>(stride, xb, xq, sx);
        }
        if (cudaGetLastError() != cudaSuccess) return -3;
    }

    // 2. SM103 CUTLASS tcgen05 Up GEMM [M, 8192] x [inter, 8192]^T with fused ReLU^2 EVT + PDL.
    // Cold-HBM 8192x8192 tile winners eliminate M=72/144 2-wave cliffs & speed up all M=18..2048.
    const auto* xqf = reinterpret_cast<const Fp8*>(xq_buf);
    const auto* wuf = reinterpret_cast<const Fp8*>(w_up);
    const auto* swuf = reinterpret_cast<const float*>(sw_up);
    int st_up = 0;
    if (m <= 32) {
        st_up = SharedProjection<64, 32, 256, 1, true, true>::launch(m, inter, 8192, sms, xqf, sx, wuf, swuf, hb, st);
    } else if (m <= 80) {
        st_up = SharedProjection<64, 80, 128, 1, true, true>::launch(m, inter, 8192, sms, xqf, sx, wuf, swuf, hb, st);
    } else if (m <= 192) {
        st_up = SharedProjection<256, 128, 128, 2, false, true>::launch(m, inter, 8192, sms, xqf, sx, wuf, swuf, hb, st);
    } else if (m <= 640) {
        st_up = SharedProjection<256, 160, 128, 2, true, true>::launch(m, inter, 8192, sms, xqf, sx, wuf, swuf, hb, st);
    } else if (m <= 1280) {
        st_up = SharedProjection<256, 128, 128, 2, false, true>::launch(m, inter, 8192, sms, xqf, sx, wuf, swuf, hb, st);
    } else {
        st_up = SharedProjection<256, 192, 128, 2, false, true>::launch(m, inter, 8192, sms, xqf, sx, wuf, swuf, hb, st);
    }
    if (st_up != 0) return st_up;

    // 3. Vectorized K=inter (4096 or 8192) BF16 -> E4M3 quant with safe PDL (waits on Up GEMM, signals Down GEMM).
    const bool q256 = (inter == 8192 && m > 32 && m <= 1024);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(m);
    cfg.blockDim = dim3(q256 ? 256 : 128);
    cfg.stream = st;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaSuccess;
    if (inter == 8192) {
        if (q256) {
            err = cudaLaunchKernelEx(
                &cfg, row_quant_shared_kernel<8192, 256, true>,
                8192, reinterpret_cast<const __nv_bfloat16*>(h_buf), hq, sh);
        } else {
            err = cudaLaunchKernelEx(
                &cfg, row_quant_shared_kernel<8192, 128, true>,
                8192, reinterpret_cast<const __nv_bfloat16*>(h_buf), hq, sh);
        }
    } else {
        err = cudaLaunchKernelEx(
            &cfg, row_quant_shared_kernel<4096, 128, true>,
            4096, reinterpret_cast<const __nv_bfloat16*>(h_buf), hq, sh);
    }
    if (err != cudaSuccess) return -4;

    // 4. SM103 CUTLASS tcgen05 Down GEMM [M, inter] x [8192, inter]^T with fused scale EVT + PDL.
    const auto* hqf = reinterpret_cast<const Fp8*>(hq_buf);
    const auto* wdf = reinterpret_cast<const Fp8*>(w_dn);
    const auto* swdf = reinterpret_cast<const float*>(sw_dn);
    auto* outf = reinterpret_cast<Bf16*>(out);
    if (m <= 32) {
        return SharedProjection<64, 32, 256, 1, true, false>::launch(m, 8192, inter, sms, hqf, sh, wdf, swdf, outf, st);
    }
    if (m <= 80) {
        return SharedProjection<64, 80, 128, 1, true, false>::launch(m, 8192, inter, sms, hqf, sh, wdf, swdf, outf, st);
    }
    if (m <= 192) {
        return SharedProjection<256, 128, 128, 2, false, false>::launch(m, 8192, inter, sms, hqf, sh, wdf, swdf, outf, st);
    }
    if (m <= 640) {
        return SharedProjection<256, 160, 128, 2, true, false>::launch(m, 8192, inter, sms, hqf, sh, wdf, swdf, outf, st);
    }
    if (m <= 1280) {
        return SharedProjection<256, 128, 128, 2, false, false>::launch(m, 8192, inter, sms, hqf, sh, wdf, swdf, outf, st);
    }
    return SharedProjection<256, 192, 128, 2, false, false>::launch(m, 8192, inter, sms, hqf, sh, wdf, swdf, outf, st);
}

int project_shared_mxfp8(int m, int stride, uintptr_t x_bf16,
                         uintptr_t xq_buf, uintptr_t sx_buf,
                         uintptr_t hq_buf, uintptr_t hsf_buf, uintptr_t norm_const,
                         uintptr_t w_up, uintptr_t sw_up, uintptr_t w_dn, uintptr_t w_dn_sf,
                         uintptr_t out, int sms, uintptr_t stream) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* xq = reinterpret_cast<uint8_t*>(xq_buf);
    auto* sx = reinterpret_cast<float*>(sx_buf);

    // 1. Vectorized K=8192 BF16 -> E4M3 quant (skipped when x_bf16 == 0, i.e., pre-quantized by rn1_mega!).
    if (x_bf16 != 0) {
        if (m <= 32 || m > 1024) {
            row_quant_shared_kernel<8192, 128, false><<<m, 128, 0, st>>>(stride, xb, xq, sx);
        } else {
            row_quant_shared_kernel<8192, 256, false><<<m, 256, 0, st>>>(stride, xb, xq, sx);
        }
        if (cudaGetLastError() != cudaSuccess) return -3;
    }

    // 2. SM103 CUTLASS Up GEMM with fused ReLU^2 -> 1x32 UE8M0 MXFP8 + swizzled SFD store (ZERO BF16 roundtrip!).
    const auto* xqf = reinterpret_cast<const Fp8*>(xq_buf);
    const auto* wuf = reinterpret_cast<const Fp8*>(w_up);
    const auto* swuf = reinterpret_cast<const float*>(sw_up);
    auto* hqf = reinterpret_cast<Fp8*>(hq_buf);
    auto* hsff = reinterpret_cast<Ue8m0*>(hsf_buf);
    const auto* ncp = reinterpret_cast<const float*>(norm_const);
    int st_up = 0;
    if (m <= 256) {
        st_up = SharedUpMxFp8<256, 128, 128, 2, false, 128, 64>::launch(m, 8192, sms, xqf, sx, wuf, swuf, hqf, hsff, ncp, st);
    } else if (m <= 384 || m > 1280) {
        st_up = SharedUpMxFp8<256, 160, 128, 2, true, 128, 32>::launch(m, 8192, sms, xqf, sx, wuf, swuf, hqf, hsff, ncp, st);
    } else {
        st_up = SharedUpMxFp8<256, 256, 128, 2, false, 128, 64>::launch(m, 8192, sms, xqf, sx, wuf, swuf, hqf, hsff, ncp, st);
    }
    if (st_up != 0) return st_up;

    // 3. Native SM103 MXFP8 x MXFP8 tcgen05 Down GEMM -> BF16 (ZERO mid-quant launch, ZERO EVT scale broadcast!).
    // Swap=true <256,128,128,2> eliminates the 89.9us non-128-multiple wave cliff at M=144 (C=128 -> 17.2us!)
    // and speeds up M=256 (19.65->17.63us) & M=512 (31.76->26.17us).
    const auto* wdf = reinterpret_cast<const Fp8*>(w_dn);
    const auto* wdsf = reinterpret_cast<const Ue8m0*>(w_dn_sf);
    auto* outf = reinterpret_cast<Bf16*>(out);
    if (m <= 256 || (m > 384 && m <= 640)) {
        return SharedDownMxFp8<256, 128, 128, 2, true>::launch(m, 8192, sms, hqf, hsff, wdf, wdsf, outf, st);
    }
    return SharedDownMxFp8<256, 192, 128, 2, true>::launch(m, 8192, sms, hqf, hsff, wdf, wdsf, outf, st);
}

// Fused PDL silu(gate) * up + row-wise E4M3 quantization for DSpark SwiGLU (K=2048).
// Eliminates the intermediate [M, 2048] BF16 HBM roundtrip and overlaps with both gate_up and down GEMMs.
__global__ void silu_and_mul_quant_k2048_kernel(const __nv_bfloat16* __restrict__ h,
                                                uint8_t* __restrict__ q,
                                                float* __restrict__ scale) {
    const int64_t row = blockIdx.x;
    const __nv_bfloat16* gate = h + row * 4096;
    const __nv_bfloat16* up = gate + 2048;
    uint8_t* dst = q + row * 2048;
    asm volatile("griddepcontrol.wait;" ::: "memory");

    uint4 gvec[2], uvec[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = i * 128 + threadIdx.x;
        gvec[i] = reinterpret_cast<const uint4*>(gate)[idx];
        uvec[i] = reinterpret_cast<const uint4*>(up)[idx];
    }
    asm volatile("griddepcontrol.launch_dependents;");

    float y[16];
    float amax = 1.0e-6f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gvec[i]);
        const auto* up2 = reinterpret_cast<const __nv_bfloat162*>(&uvec[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gv = __bfloat1622float2(gp[j]);
            const float2 uv = __bfloat1622float2(up2[j]);
            const float y0 = __fdividef(gv.x, 1.0f + __expf(-gv.x)) * uv.x;
            const float y1 = __fdividef(gv.y, 1.0f + __expf(-gv.y)) * uv.y;
            y[i * 8 + j * 2 + 0] = y0;
            y[i * 8 + j * 2 + 1] = y1;
            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    __shared__ float smem[4];
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[threadIdx.x >> 5] = amax;
    __syncthreads();
    float row_amax = (lane < 4) ? smem[lane] : 1.0e-6f;
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, 2));
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, 1));
    row_amax = fmaxf(__shfl_sync(0xffffffffu, row_amax, 0), 1.0e-6f);
    if (threadIdx.x == 0) scale[row] = row_amax * (1.0f / 448.0f);
    float inv;
    asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(448.f), "f"(row_amax));

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint2 packed;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            reinterpret_cast<uint16_t*>(&packed)[j] = __nv_cvt_float2_to_fp8x2(
                make_float2(y[i * 8 + j * 2 + 0] * inv, y[i * 8 + j * 2 + 1] * inv),
                __NV_SATFINITE, __NV_E4M3);
        }
        reinterpret_cast<uint2*>(dst)[i * 128 + threadIdx.x] = packed;
    }
}

int project_dspark_swiglu(int m, int prequant, int stride, uintptr_t x_in,
                          uintptr_t sx_in, uintptr_t xq_buf, uintptr_t sx_buf,
                          uintptr_t h_buf, uintptr_t hq_buf, uintptr_t sh_buf,
                          uintptr_t w_gu, uintptr_t sw_gu, uintptr_t w_dn, uintptr_t sw_dn,
                          uintptr_t out, int sms, uintptr_t stream) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const Fp8* xqf = nullptr;
    const float* sxf = nullptr;
    if (prequant) {
        xqf = reinterpret_cast<const Fp8*>(x_in);
        sxf = reinterpret_cast<const float*>(sx_in);
    } else {
        const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x_in);
        auto* xq = reinterpret_cast<uint8_t*>(xq_buf);
        auto* sx = reinterpret_cast<float*>(sx_buf);
        if (m <= 32 || m > 1024) {
            row_quant_shared_kernel<8192, 128, false><<<m, 128, 0, st>>>(stride, xb, xq, sx);
        } else {
            row_quant_shared_kernel<8192, 256, false><<<m, 256, 0, st>>>(stride, xb, xq, sx);
        }
        if (cudaGetLastError() != cudaSuccess) return -3;
        xqf = reinterpret_cast<const Fp8*>(xq_buf);
        sxf = reinterpret_cast<const float*>(sx_buf);
    }

    auto* hb = reinterpret_cast<Bf16*>(h_buf);
    const auto* wguf = reinterpret_cast<const Fp8*>(w_gu);
    const auto* swguf = reinterpret_cast<const float*>(sw_gu);
    int st_gu = 0;
    if (m <= 32) {
        st_gu = SharedProjection<64, 16, 256, 1, true, false>::launch(m, 4096, 8192, sms, xqf, sxf, wguf, swguf, hb, st);
    } else if (m <= 96) {
        st_gu = SharedProjection<64, 64, 128, 1, true, false>::launch(m, 4096, 8192, sms, xqf, sxf, wguf, swguf, hb, st);
    } else if (m <= 192) {
        st_gu = SharedProjection<64, 128, 128, 1, true, false>::launch(m, 4096, 8192, sms, xqf, sxf, wguf, swguf, hb, st);
    } else if (m <= 384) {
        st_gu = SharedProjection<128, 144, 128, 1, true, false>::launch(m, 4096, 8192, sms, xqf, sxf, wguf, swguf, hb, st);
    } else if (m <= 1024) {
        st_gu = SharedProjection<256, 192, 128, 2, false, false>::launch(m, 4096, 8192, sms, xqf, sxf, wguf, swguf, hb, st);
    } else {
        st_gu = SharedProjection<256, 256, 128, 2, false, false>::launch(m, 4096, 8192, sms, xqf, sxf, wguf, swguf, hb, st);
    }
    if (st_gu != 0) return st_gu;

    auto* hq = reinterpret_cast<uint8_t*>(hq_buf);
    auto* sh = reinterpret_cast<float*>(sh_buf);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(m);
    cfg.blockDim = dim3(128);
    cfg.stream = st;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    auto err = cudaLaunchKernelEx(
        &cfg, silu_and_mul_quant_k2048_kernel,
        reinterpret_cast<const __nv_bfloat16*>(h_buf), hq, sh);
    if (err != cudaSuccess) return -4;

    const auto* hqf = reinterpret_cast<const Fp8*>(hq_buf);
    const auto* wdf = reinterpret_cast<const Fp8*>(w_dn);
    const auto* swdf = reinterpret_cast<const float*>(sw_dn);
    auto* outf = reinterpret_cast<Bf16*>(out);
    if (m <= 32) {
        return SharedProjection<64, 16, 256, 1, true, false>::launch(m, 8192, 2048, sms, hqf, sh, wdf, swdf, outf, st);
    }
    if (m <= 96) {
        return SharedProjection<64, 64, 128, 1, true, false>::launch(m, 8192, 2048, sms, hqf, sh, wdf, swdf, outf, st);
    }
    if (m <= 192) {
        return SharedProjection<128, 128, 128, 1, true, false>::launch(m, 8192, 2048, sms, hqf, sh, wdf, swdf, outf, st);
    }
    if (m <= 384) {
        return SharedProjection<128, 144, 128, 1, true, false>::launch(m, 8192, 2048, sms, hqf, sh, wdf, swdf, outf, st);
    }
    if (m <= 1024) {
        return SharedProjection<256, 192, 128, 2, false, false>::launch(m, 8192, 2048, sms, hqf, sh, wdf, swdf, outf, st);
    }
    return SharedProjection<256, 128, 128, 2, false, false>::launch(m, 8192, 2048, sms, hqf, sh, wdf, swdf, outf, st);
}

int project_fc(int m, int stride, uintptr_t x_bf16,
               uintptr_t xq_buf, uintptr_t sx_buf,
               uintptr_t w_fc, uintptr_t sw_fc,
               uintptr_t out, int sms, uintptr_t stream) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* xq = reinterpret_cast<uint8_t*>(xq_buf);
    auto* sx = reinterpret_cast<float*>(sx_buf);
    row_quant_shared_kernel<5120, 128, false><<<m, 128, 0, st>>>(stride, xb, xq, sx);
    if (cudaGetLastError() != cudaSuccess) return -3;

    const auto* xqf = reinterpret_cast<const Fp8*>(xq_buf);
    const auto* wff = reinterpret_cast<const Fp8*>(w_fc);
    const auto* swff = reinterpret_cast<const float*>(sw_fc);
    auto* outf = reinterpret_cast<Bf16*>(out);
    if (m <= 32) {
        return SharedProjection<64, 16, 256, 1, true, false>::launch(m, 8192, 5120, sms, xqf, sx, wff, swff, outf, st);
    }
    if (m <= 96) {
        return SharedProjection<64, 64, 128, 1, true, false>::launch(m, 8192, 5120, sms, xqf, sx, wff, swff, outf, st);
    }
    if (m <= 192) {
        return SharedProjection<128, 128, 128, 1, true, false>::launch(m, 8192, 5120, sms, xqf, sx, wff, swff, outf, st);
    }
    if (m <= 384) {
        return SharedProjection<128, 144, 128, 1, true, false>::launch(m, 8192, 5120, sms, xqf, sx, wff, swff, outf, st);
    }
    if (m <= 1024) {
        return SharedProjection<256, 192, 128, 2, false, false>::launch(m, 8192, 5120, sms, xqf, sx, wff, swff, outf, st);
    }
    return SharedProjection<256, 256, 128, 2, false, false>::launch(m, 8192, 5120, sms, xqf, sx, wff, swff, outf, st);
}
"""


def _find_cutlass_includes() -> list[str] | None:
    candidates: list[Path] = [Path("/usr/local/cutlass")]
    try:
        import flashinfer  # type: ignore[import-not-found]

        fi_file = getattr(flashinfer, "__file__", None)
        if fi_file:
            candidates.append(Path(fi_file).resolve().parent / "data" / "cutlass")
    except Exception:
        pass
    for root in candidates:
        inc = root / "include"
        if (inc / "cutlass" / "cutlass.h").is_file():
            paths = [str(inc)]
            util_inc = root / "tools" / "util" / "include"
            if util_inc.is_dir():
                paths.append(str(util_inc))
            return paths
    return None


class ErgoCutlassFp8Runtime:
    """Instance-scoped SM100/SM103 CUTLASS 3.x FP8 row-wise GEMM runtime."""

    def __init__(self, *, max_wo_m: int = 16384, max_shared_m: int = 2048, max_fc_m: int = 16384) -> None:
        self.mod: Any = None
        self.workspace: torch.Tensor | None = None
        self.wo_xq: torch.Tensor | None = None
        self.wo_sx: torch.Tensor | None = None
        self.sh_xq: torch.Tensor | None = None
        self.sh_sx: torch.Tensor | None = None
        self.sh_h: torch.Tensor | None = None
        self.sh_hq: torch.Tensor | None = None
        self.sh_sh: torch.Tensor | None = None
        self.sh_hsf: torch.Tensor | None = None
        self.fc_xq: torch.Tensor | None = None
        self.fc_sx: torch.Tensor | None = None
        self.mxfp8_norm_const: torch.Tensor | None = None
        self.max_wo_m: int = int(max_wo_m)
        self.max_shared_m: int = int(max_shared_m)
        self.max_fc_m: int = int(max_fc_m)
        self.device: torch.device | None = None
        self.sms: int = 0
        self.attempted: bool = False

    def _build_cached(self, device: torch.device, inc_paths: list[str]) -> Any:
        import importlib.util
        from torch.utils.cpp_extension import load_inline

        major, minor = torch.cuda.get_device_capability(device)
        arch = f"sm_{major}{minor}a" if minor >= 0 else "sm_100a"
        arch_str = f"{major}.{minor}a" if major >= 9 else f"{major}.{minor}"
        digest = hashlib.sha256((_KERNEL_CU + _BINDING_CPP + arch).encode())
        digest.update(repr((torch.__version__, torch.version.cuda, torch.compiled_with_cxx11_abi())).encode())
        key = digest.hexdigest()[:16]
        mod_name = f"ergo_cutlass_fp8_{key}"
        existing = sys.modules.get(mod_name)
        if existing is not None:
            return existing
        cache_root = Path(os.environ.get("ERGO_CUTLASS_FP8_CACHE_DIR", Path.home() / ".cache" / "rsinfer_ergo_cutlass_fp8"))
        cache = cache_root / key
        cache.mkdir(parents=True, exist_ok=True)
        cached_so = cache / f"{mod_name}.so"
        if cached_so.is_file():
            try:
                spec = importlib.util.spec_from_file_location(mod_name, cached_so)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    sys.modules[mod_name] = mod
                    return mod
            except Exception:
                pass
        prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch_str
        try:
            return load_inline(
                name=mod_name,
                cpp_sources=_BINDING_CPP,
                cuda_sources=_KERNEL_CU,
                no_implicit_headers=True,
                extra_include_paths=inc_paths,
                extra_cflags=["-O3", "-std=c++17"],
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++17",
                    f"-arch={arch}",
                    "--expt-relaxed-constexpr",
                    "-DCUTLASS_ENABLE_GDC_FOR_SM100",
                    "-diag-suppress=20012",
                ],
                build_directory=str(cache),
                verbose=False,
            )
        finally:
            if prev_arch is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch

    def init(self, group: Any, device: torch.device) -> bool:
        if self.mod is not None:
            return True
        if self.attempted:
            return False
        self.attempted = True
        if os.environ.get("RSINFER_DISABLE_CUTLASS_FP8", "0") == "1":
            return False
        if device.type != "cuda" or not torch.cuda.is_available():
            return False
        major, _minor = torch.cuda.get_device_capability(device)
        if major < 10:
            return False
        inc_paths = _find_cutlass_includes()
        if not inc_paths:
            return False
        dg = getattr(group, "device_group", None) if group is not None else None
        tp_size = int(getattr(group, "size", 1)) if group is not None else 1
        tp_rank = int(getattr(group, "rank", 0)) if group is not None else 0
        if tp_size > 1 and dg is not None:
            ok = torch.zeros(1, device=device, dtype=torch.int32)
            if tp_rank == 0:
                try:
                    self.mod = self._build_cached(device, inc_paths)
                    if self.mod is not None:
                        ok.fill_(1)
                except Exception:
                    self.mod = None
            dist.all_reduce(ok, op=dist.ReduceOp.SUM, group=dg)
            if tp_rank != 0 and int(ok.item()) > 0:
                try:
                    self.mod = self._build_cached(device, inc_paths)
                except Exception:
                    self.mod = None
            dist.barrier(group=dg)
        else:
            try:
                self.mod = self._build_cached(device, inc_paths)
            except Exception:
                self.mod = None
        try:
            if self.mod is None:
                return False
            with torch.inference_mode(False):
                self.workspace = torch.empty(32 << 20, dtype=torch.uint8, device=device)
                self.wo_xq = torch.empty((self.max_wo_m, 1024), dtype=torch.float8_e4m3fn, device=device)
                self.wo_sx = torch.empty((self.max_wo_m,), dtype=torch.float32, device=device)
                self.sh_xq = torch.empty((self.max_shared_m, 8192), dtype=torch.float8_e4m3fn, device=device)
                self.sh_sx = torch.empty((self.max_shared_m,), dtype=torch.float32, device=device)
                self.sh_h = torch.empty((self.max_shared_m, 8192), dtype=torch.bfloat16, device=device)
                self.sh_hq = torch.empty((self.max_shared_m, 8192), dtype=torch.float8_e4m3fn, device=device)
                self.sh_sh = torch.empty((self.max_shared_m,), dtype=torch.float32, device=device)
                sh_m_pad = ((self.max_shared_m + 127) // 128) * 128
                self.sh_hsf = torch.zeros((sh_m_pad * 256,), dtype=torch.uint8, device=device)
                self.fc_xq = torch.empty((self.max_fc_m, 5120), dtype=torch.float8_e4m3fn, device=device)
                self.fc_sx = torch.empty((self.max_fc_m,), dtype=torch.float32, device=device)
                self.mxfp8_norm_const = torch.ones((1,), dtype=torch.float32, device=device)
            self.device = torch.device(device)
            self.sms = int(torch.cuda.get_device_properties(self.device).multi_processor_count)
            return True
        except Exception:
            self.close()
            return False

    def run(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_x: torch.Tensor,
        scale_w: torch.Tensor,
        out: torch.Tensor,
    ) -> bool:
        if self.mod is None or self.workspace is None or self.device is None:
            return False
        m = int(x_fp8.shape[0])
        k = int(x_fp8.shape[1])
        n = int(w_fp8.shape[0])
        if k != 8192 or m <= 0:
            return False
        fn = None
        if n == 32768:
            if (m % 8) != 0:
                return False
            fn = self.mod.project_lm
        elif n == 1280 and os.environ.get("RSINFER_ENABLE_CUTLASS_FP8_WQKV", "1") == "1":
            fn = self.mod.project_wqkv
        else:
            return False
        stream_ptr = int(torch.cuda.current_stream(x_fp8.device).cuda_stream)
        st = int(
            fn(
                m,
                int(x_fp8.data_ptr()),
                int(w_fp8.data_ptr()),
                int(scale_x.data_ptr()),
                int(scale_w.data_ptr()),
                int(out.data_ptr()),
                self.sms,
                int(self.workspace.data_ptr()),
                stream_ptr,
            )
        )
        return st == 0

    def run_wo(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_w: torch.Tensor,
        out: torch.Tensor,
    ) -> bool:
        """Fused PDL K=1024 quant + SM103 CUTLASS FP8 ``wo`` projection ``[M, 1024] -> [M, 8192]``."""
        if (
            self.mod is None
            or self.workspace is None
            or self.wo_xq is None
            or self.wo_sx is None
            or self.device is None
        ):
            return False
        if not hasattr(self.mod, "project_wo"):
            return False
        m = int(x_bf16.shape[0])
        k = int(x_bf16.shape[1])
        n = int(w_fp8.shape[0])
        if (
            k != 1024
            or n != 8192
            or m <= 0
            or m > self.max_wo_m
            or x_bf16.dtype != torch.bfloat16
            or int(x_bf16.stride(1)) != 1
            or (int(x_bf16.stride(0)) % 8) != 0
            or not out.is_contiguous()
        ):
            return False
        stream_ptr = int(torch.cuda.current_stream(x_bf16.device).cuda_stream)
        st = int(
            self.mod.project_wo(
                m,
                int(x_bf16.stride(0)),
                int(x_bf16.data_ptr()),
                int(self.wo_xq.data_ptr()),
                int(self.wo_sx.data_ptr()),
                int(w_fp8.data_ptr()),
                int(scale_w.data_ptr()),
                int(out.data_ptr()),
                self.sms,
                int(self.workspace.data_ptr()),
                stream_ptr,
            )
        )
        return st == 0

    def run_wo_mxfp8(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_w: torch.Tensor,
        out_fp8: torch.Tensor,
        out_sfd: torch.Tensor,
    ) -> bool:
        """Fused PDL K=1024 quant + SM103 CUTLASS FP8 ``wo`` with MXFP8 (VS=32 UE8M0) epilogue."""
        if (
            self.mod is None
            or self.workspace is None
            or self.wo_xq is None
            or self.wo_sx is None
            or self.mxfp8_norm_const is None
            or self.device is None
        ):
            return False
        if not hasattr(self.mod, "project_wo_mxfp8"):
            return False
        m = int(x_bf16.shape[0])
        k = int(x_bf16.shape[1])
        n = int(w_fp8.shape[0])
        need_sfd = m * 512
        if (
            k != 1024
            or n != 8192
            or m <= 0
            or m > self.max_wo_m
            or x_bf16.dtype != torch.bfloat16
            or int(x_bf16.stride(1)) != 1
            or (int(x_bf16.stride(0)) % 8) != 0
            or out_fp8.dtype != torch.uint8
            or not out_fp8.is_contiguous()
            or out_sfd.dtype != torch.uint8
            or not out_sfd.is_contiguous()
            or out_sfd.numel() < need_sfd
        ):
            return False
        stream_ptr = int(torch.cuda.current_stream(x_bf16.device).cuda_stream)
        st = int(
            self.mod.project_wo_mxfp8(
                m,
                int(x_bf16.stride(0)),
                int(x_bf16.data_ptr()),
                int(self.wo_xq.data_ptr()),
                int(self.wo_sx.data_ptr()),
                int(w_fp8.data_ptr()),
                int(scale_w.data_ptr()),
                int(out_fp8.data_ptr()),
                int(out_sfd.data_ptr()),
                int(self.mxfp8_norm_const.data_ptr()),
                self.sms,
                int(self.workspace.data_ptr()),
                stream_ptr,
            )
        )
        return st == 0

    def run_shared(
        self,
        x_bf16: torch.Tensor,
        w_up_fp8: torch.Tensor,
        w_up_scale: torch.Tensor,
        w_dn_fp8: torch.Tensor,
        w_dn_scale: torch.Tensor,
        out: torch.Tensor,
        *,
        sms: int | None = None,
        scale_x: torch.Tensor | None = None,
    ) -> bool:
        """Fused PDL FP8 ReLU^2 Shared Expert ``[M, 8192] -> [M, 4096/8192] -> [M, 8192]`` (BF16 or pre-quantized FP8)."""
        if (
            self.mod is None
            or self.sh_xq is None
            or self.sh_sx is None
            or self.sh_h is None
            or self.sh_hq is None
            or self.sh_sh is None
            or self.device is None
        ):
            return False
        if not hasattr(self.mod, "project_shared"):
            return False
        m = int(x_bf16.shape[0])
        inter = int(w_up_fp8.shape[0])
        prequant = scale_x is not None and x_bf16.dtype == torch.float8_e4m3fn
        if (
            m <= 0
            or int(x_bf16.shape[1]) != 8192
            or inter not in (4096, 8192)
            or tuple(w_up_fp8.shape) != (inter, 8192)
            or tuple(w_dn_fp8.shape) != (8192, inter)
            or not out.is_contiguous()
        ):
            return False
        if prequant:
            assert scale_x is not None
            if not x_bf16.is_contiguous() or not scale_x.is_contiguous():
                return False
            stride0 = 8192
        else:
            if x_bf16.dtype != torch.bfloat16 or int(x_bf16.stride(1)) != 1 or (int(x_bf16.stride(0)) % 8) != 0:
                return False
            stride0 = int(x_bf16.stride(0))
        stream_ptr = int(torch.cuda.current_stream(x_bf16.device).cuda_stream)
        sh_xq_ptr = int(self.sh_xq.data_ptr())
        sh_sx_ptr = int(self.sh_sx.data_ptr())
        sh_h_ptr = int(self.sh_h.data_ptr())
        sh_hq_ptr = int(self.sh_hq.data_ptr())
        sh_sh_ptr = int(self.sh_sh.data_ptr())
        wu_ptr = int(w_up_fp8.data_ptr())
        wus_ptr = int(w_up_scale.data_ptr())
        wd_ptr = int(w_dn_fp8.data_ptr())
        wds_ptr = int(w_dn_scale.data_ptr())
        chunk = self.max_shared_m
        use_sms = self.sms if (sms is None or sms <= 0) else min(int(sms), self.sms)
        use_mxfp8 = (
            inter == 8192
            and w_dn_scale.dtype != torch.float32
            and self.sh_hsf is not None
            and self.mxfp8_norm_const is not None
            and hasattr(self.mod, "project_shared_mxfp8")
        )
        if use_mxfp8:
            assert self.sh_hsf is not None and self.mxfp8_norm_const is not None
            sh_hsf_ptr = int(self.sh_hsf.data_ptr())
            nc_ptr = int(self.mxfp8_norm_const.data_ptr())
            for s0 in range(0, m, chunk):
                e0 = min(s0 + chunk, m)
                if prequant:
                    assert scale_x is not None
                    x_ptr = 0
                    xq_p = int(x_bf16[s0:e0].data_ptr())
                    sx_p = int(scale_x[s0:e0].data_ptr())
                else:
                    x_ptr = int(x_bf16[s0:e0].data_ptr())
                    xq_p = sh_xq_ptr
                    sx_p = sh_sx_ptr
                st = int(
                    self.mod.project_shared_mxfp8(
                        e0 - s0,
                        stride0,
                        x_ptr,
                        xq_p,
                        sx_p,
                        sh_hq_ptr,
                        sh_hsf_ptr,
                        nc_ptr,
                        wu_ptr,
                        wus_ptr,
                        wd_ptr,
                        wds_ptr,
                        int(out[s0:e0].data_ptr()),
                        use_sms,
                        stream_ptr,
                    )
                )
                if st != 0:
                    return False
            return True
        if w_dn_scale.dtype != torch.float32:
            return False
        for s0 in range(0, m, chunk):
            e0 = min(s0 + chunk, m)
            if prequant:
                assert scale_x is not None
                x_ptr = 0
                xq_p = int(x_bf16[s0:e0].data_ptr())
                sx_p = int(scale_x[s0:e0].data_ptr())
            else:
                x_ptr = int(x_bf16[s0:e0].data_ptr())
                xq_p = sh_xq_ptr
                sx_p = sh_sx_ptr
            st = int(
                self.mod.project_shared(
                    e0 - s0,
                    inter,
                    stride0,
                    x_ptr,
                    xq_p,
                    sx_p,
                    sh_h_ptr,
                    sh_hq_ptr,
                    sh_sh_ptr,
                    wu_ptr,
                    wus_ptr,
                    wd_ptr,
                    wds_ptr,
                    int(out[s0:e0].data_ptr()),
                    use_sms,
                    stream_ptr,
                )
            )
            if st != 0:
                return False
        return True

    def run_dspark_swiglu(
        self,
        x_in: torch.Tensor,
        w_gu_fp8: torch.Tensor,
        w_gu_scale: torch.Tensor,
        w_dn_fp8: torch.Tensor,
        w_dn_scale: torch.Tensor,
        out: torch.Tensor,
        *,
        scale_x: torch.Tensor | None = None,
    ) -> bool:
        """SM103 CUTLASS tcgen05 FP8 DSpark SwiGLU (pre-quantized FP8 or BF16 input) + fused PDL silu_and_mul_quant."""
        if (
            self.mod is None
            or self.sh_xq is None
            or self.sh_sx is None
            or self.sh_h is None
            or self.sh_hq is None
            or self.sh_sh is None
            or self.device is None
        ):
            return False
        if not hasattr(self.mod, "project_dspark_swiglu"):
            return False
        m = int(x_in.shape[0])
        prequant = scale_x is not None and x_in.dtype == torch.float8_e4m3fn
        if (
            m <= 0
            or m > self.max_shared_m
            or int(x_in.shape[1]) != 8192
            or tuple(w_gu_fp8.shape) != (4096, 8192)
            or tuple(w_dn_fp8.shape) != (8192, 2048)
            or not out.is_contiguous()
        ):
            return False
        if prequant:
            assert scale_x is not None
            if not x_in.is_contiguous() or not scale_x.is_contiguous():
                return False
            stride = 8192
            sx_ptr = int(scale_x.data_ptr())
        else:
            if x_in.dtype != torch.bfloat16 or int(x_in.stride(1)) != 1 or (int(x_in.stride(0)) % 8) != 0:
                return False
            stride = int(x_in.stride(0))
            sx_ptr = 0
        stream_ptr = int(torch.cuda.current_stream(x_in.device).cuda_stream)
        st = int(
            self.mod.project_dspark_swiglu(
                m,
                1 if prequant else 0,
                stride,
                int(x_in.data_ptr()),
                sx_ptr,
                int(self.sh_xq.data_ptr()),
                int(self.sh_sx.data_ptr()),
                int(self.sh_h.data_ptr()),
                int(self.sh_hq.data_ptr()),
                int(self.sh_sh.data_ptr()),
                int(w_gu_fp8.data_ptr()),
                int(w_gu_scale.data_ptr()),
                int(w_dn_fp8.data_ptr()),
                int(w_dn_scale.data_ptr()),
                int(out.data_ptr()),
                self.sms,
                stream_ptr,
            )
        )
        return st == 0

    def run_fc(
        self,
        x_bf16: torch.Tensor,
        w_fc_fp8: torch.Tensor,
        w_fc_scale: torch.Tensor,
        out: torch.Tensor,
    ) -> bool:
        """Fused PDL K=5120 quant + SM103 CUTLASS tcgen05 FP8 DSpark ``fc_shard`` ``[M, 5120] -> [M, 8192]``."""
        if (
            self.mod is None
            or self.fc_xq is None
            or self.fc_sx is None
            or self.device is None
        ):
            return False
        if not hasattr(self.mod, "project_fc"):
            return False
        m = int(x_bf16.shape[0])
        if (
            m <= 0
            or m > self.max_fc_m
            or int(x_bf16.shape[1]) != 5120
            or tuple(w_fc_fp8.shape) != (8192, 5120)
            or x_bf16.dtype != torch.bfloat16
            or int(x_bf16.stride(1)) != 1
            or (int(x_bf16.stride(0)) % 8) != 0
            or not out.is_contiguous()
        ):
            return False
        stream_ptr = int(torch.cuda.current_stream(x_bf16.device).cuda_stream)
        st = int(
            self.mod.project_fc(
                m,
                int(x_bf16.stride(0)),
                int(x_bf16.data_ptr()),
                int(self.fc_xq.data_ptr()),
                int(self.fc_sx.data_ptr()),
                int(w_fc_fp8.data_ptr()),
                int(w_fc_scale.data_ptr()),
                int(out.data_ptr()),
                self.sms,
                stream_ptr,
            )
        )
        return st == 0

    def close(self) -> None:
        self.mod = None
        self.workspace = None
        self.wo_xq = None
        self.wo_sx = None
        self.sh_xq = None
        self.sh_sx = None
        self.sh_h = None
        self.sh_hq = None
        self.sh_sh = None
        self.sh_hsf = None
        self.fc_xq = None
        self.fc_sx = None
        self.mxfp8_norm_const = None
        self.device = None
        self.sms = 0

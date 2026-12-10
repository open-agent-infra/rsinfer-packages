#pragma once

#include <optional>
#include <tuple>

#include <cute/arch/mma_sm100_umma.hpp>
#include <torch/python.h>

#include <deep_gemm/common/types.cuh>

#include "math.hpp"
#include "exception.hpp"
#include "../runtime/jit.hpp"
#include "../runtime/runtime.hpp"

namespace deep_gemm {

template <int N>
static auto get_shape(const torch::Tensor& t) {
    DG_HOST_ASSERT(t.is_cuda());
    DG_HOST_ASSERT(t.dim() == N);
    return [&t] <size_t... Is> (std::index_sequence<Is...>) {
        return std::make_tuple(static_cast<int>(t.sizes()[Is])...);
    }(std::make_index_sequence<N>());
}

template <int N>
static auto get_logical_shape(const torch::Tensor& t) {
    auto shape = get_shape<N>(t);
    if (t.scalar_type() == kPackedFP4)
        std::get<N - 1>(shape) *= 2;
    return shape;
}

static torch::Tensor check_sf_layout(const torch::Tensor& sf,
                                     const int& mn, const int& k,
                                     const int& gran_mn, const int& gran_k,
                                     const std::optional<int>& num_groups,
                                     const bool& tma_stride_check = false,
                                     const bool& sm90_sfb_check = false,
                                     const std::optional<torch::ScalarType>& type_check = std::nullopt) {
    if (type_check.has_value())
        DG_HOST_ASSERT(sf.scalar_type() == type_check.value());

    const auto sf_dtype = sf.scalar_type();
    DG_HOST_ASSERT(sf_dtype == torch::kFloat or sf_dtype == torch::kInt);
    DG_HOST_ASSERT(sf.dim() == static_cast<int>(num_groups.has_value()) + 2);
    if (num_groups.has_value())
        DG_HOST_ASSERT(sf.size(-3) == num_groups.value());
    DG_HOST_ASSERT(sf.size(-2) == ceil_div(mn, gran_mn));
    DG_HOST_ASSERT(sf.size(-1) == ceil_div(k, gran_k * (sf_dtype == torch::kFloat ? 1 : 4)));

    if (tma_stride_check) {
        if (num_groups.has_value())
            DG_HOST_ASSERT(sf.stride(-3) == sf.stride(-1) * sf.size(-1));
        DG_HOST_ASSERT(sf.stride(-2) == 1 or mn == 1);
        const auto compact_stride = get_tma_aligned_size(mn, sf.element_size());
        DG_HOST_ASSERT(sf.stride(-1) >= compact_stride);
        DG_HOST_ASSERT(sf.stride(-1) % 4 == 0);
    }

    if (sm90_sfb_check) {
        if (num_groups.has_value())
            DG_HOST_ASSERT(sf.stride(-3) == sf.size(-2) * sf.size(-1));
        DG_HOST_ASSERT((sf.stride(-1) == 1 and sf.stride(-2) == sf.size(-1)) or
                       (sf.stride(-1) == sf.size(-2) and sf.stride(-2) == 1));
    }
    return sf;
}

static std::tuple<int, int> check_weights_layout_2d(const torch::Tensor& t) {
    DG_HOST_ASSERT(t.is_contiguous());
    return get_logical_shape<2>(t);
}

static std::tuple<int, int, int> check_weights_layout_3d(const torch::Tensor& t) {
    DG_HOST_ASSERT(t.is_contiguous());
    return get_logical_shape<3>(t);
}

}  // namespace deep_gemm

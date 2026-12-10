#pragma once

#include <cstddef>
#include <memory>
#include <unordered_map>

#include <ATen/cuda/CUDAContext.h>
#include <torch/python.h>

#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/lazy.hpp>

#include "../utils/exception.hpp"
#include "jit.hpp"

namespace deep_gemm {

class Runtime {
public:
    int num_sms = 0, tc_util = 0;

    explicit Runtime() = default;
    ~Runtime() = default;

    void set_num_sms(const int& new_num_sms) {
        DG_HOST_ASSERT(0 < new_num_sms and new_num_sms <= jit->device.get_num_sms());
        num_sms = new_num_sms;
    }

    int get_num_sms() {
        if (num_sms == 0)
            num_sms = jit->device.get_num_sms();
        return num_sms;
    }

    void set_tc_util(const int& new_tc_util) {
        DG_HOST_ASSERT(0 <= new_tc_util and new_tc_util <= 100);
        tc_util = new_tc_util;
    }

    int get_tc_util() const {
        return tc_util == 0 ? 100 : tc_util;
    }
};

inline auto runtime = deep_jit::LazyInit<Runtime>([]() { return std::make_shared<Runtime>(); });

}  // namespace deep_gemm

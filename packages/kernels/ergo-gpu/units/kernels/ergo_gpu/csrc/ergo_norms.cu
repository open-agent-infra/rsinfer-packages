#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>
#include <tuple>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <int THREADS>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    v = warp_sum(v);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < (THREADS >> 5)) ? smem[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

template <int THREADS>
__device__ __forceinline__ float block_max(float v, float* smem) {
    v = warp_max(v);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = (lane < (THREADS >> 5)) ? smem[lane] : 0.0f;
        x = warp_max(x);
        if (lane == 0) smem[0] = x;
    }
    __syncthreads();
    return smem[0];
}

// ============================================================================
// Standard single-GPU warp-coalesced H=8192 residual-norm kernels
// ============================================================================
template <bool DO_QUANT, bool MEGA_SLICE>
__global__ void ergo_rn1_h8192_kernel(
    const float* __restrict__ res_ptr,
    const __nv_bfloat16* __restrict__ br_ptr,
    const float* __restrict__ post_w,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ next_w,
    float* __restrict__ out_res,
    __nv_bfloat16* __restrict__ out_x,
    __nv_fp8_e4m3* __restrict__ out_xq,
    uint8_t* __restrict__ out_xsf,
    int64_t tok_lo,
    int64_t tok_hi,
    float eps
) {
    constexpr int THREADS = 512;
    __shared__ float smem[32];
    const int64_t row = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = wid * 512 + lane * 8;
    const int c1 = wid * 512 + 256 + lane * 8;
    const int64_t rbase = row * 8192;

    float v0[8], v1[8];
    uint4 b0 = *reinterpret_cast<const uint4*>(br_ptr + rbase + c0);
    uint4 b1 = *reinterpret_cast<const uint4*>(br_ptr + rbase + c1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
    float ss_br = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        v0[j * 2] = f0.x;
        v0[j * 2 + 1] = f0.y;
        v1[j * 2] = f1.x;
        v1[j * 2 + 1] = f1.y;
        ss_br += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    const float br_rrms = rsqrtf(block_sum<THREADS>(ss_br, smem) * (1.0f / 8192.0f) + eps);

    float ss_res = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int col = (sub == 0) ? c0 : c1;
        float* v = (sub == 0) ? v0 : v1;
        const float4* pw4 = reinterpret_cast<const float4*>(post_w + col);
        const float4* av4 = reinterpret_cast<const float4*>(alpha + col);
        const float4* bv4 = reinterpret_cast<const float4*>(beta + col);
        const float4* r4  = reinterpret_cast<const float4*>(res_ptr + rbase + col);
        float4* or4       = reinterpret_cast<float4*>(out_res + rbase + col);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float4 pw = pw4[k], av = av4[k], bv = bv4[k], rv = r4[k];
            float4 nr;
            nr.x = (v[k * 4 + 0] * br_rrms * pw.x) * bv.x + rv.x * av.x;
            nr.y = (v[k * 4 + 1] * br_rrms * pw.y) * bv.y + rv.y * av.y;
            nr.z = (v[k * 4 + 2] * br_rrms * pw.z) * bv.z + rv.z * av.z;
            nr.w = (v[k * 4 + 3] * br_rrms * pw.w) * bv.w + rv.w * av.w;
            or4[k] = nr;
            v[k * 4 + 0] = nr.x;
            v[k * 4 + 1] = nr.y;
            v[k * 4 + 2] = nr.z;
            v[k * 4 + 3] = nr.w;
            ss_res += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
        }
    }
    const float res_rrms = rsqrtf(block_sum<THREADS>(ss_res, smem) * (1.0f / 8192.0f) + eps);

    const bool do_q = DO_QUANT && (!MEGA_SLICE || (row >= tok_lo && row < tok_hi));
    const int64_t loc_r = MEGA_SLICE ? (row - tok_lo) : row;

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int col = (sub == 0) ? c0 : c1;
        float* v = (sub == 0) ? v0 : v1;
        const float4* nw4 = reinterpret_cast<const float4*>(next_w + col);
        float4 nw0 = nw4[0], nw1 = nw4[1];
        uint4 outv;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
        o2[0] = __floats2bfloat162_rn(v[0] * res_rrms * nw0.x, v[1] * res_rrms * nw0.y);
        o2[1] = __floats2bfloat162_rn(v[2] * res_rrms * nw0.z, v[3] * res_rrms * nw0.w);
        o2[2] = __floats2bfloat162_rn(v[4] * res_rrms * nw1.x, v[5] * res_rrms * nw1.y);
        o2[3] = __floats2bfloat162_rn(v[6] * res_rrms * nw1.z, v[7] * res_rrms * nw1.w);
        *reinterpret_cast<uint4*>(out_x + rbase + col) = outv;

        if (do_q) {
            float amax = MEGA_SLICE ? 1.0e-4f : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(o2[j]);
                v[j * 2] = f.x;
                v[j * 2 + 1] = f.y;
                amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float scaled = amax / 448.0f;
            const uint32_t bits = __float_as_uint(scaled);
            int bexp = static_cast<int>((bits + 0x7FFFFFu) >> 23);
            if (MEGA_SLICE && bexp < 1) bexp = 1;
            if (bexp > 254) bexp = 254;
            const float inv = (bexp == 254)
                ? 5.877471754111438e-39f
                : __uint_as_float(static_cast<uint32_t>(254 - bexp) << 23);
            uint2 qv;
            uint8_t* qp = reinterpret_cast<uint8_t*>(&qv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float val = fminf(448.0f, fmaxf(-448.0f, v[j] * inv));
                __nv_fp8_e4m3 f8(val);
                qp[j] = *reinterpret_cast<uint8_t*>(&f8);
            }
            *reinterpret_cast<uint2*>(out_xq + loc_r * 8192 + col) = qv;
            if ((lane & 3) == 0) {
                out_xsf[loc_r * 256 + (col >> 5)] = static_cast<uint8_t>(bexp);
            }
        }
    }
}

__global__ void ergo_rn2_h8192_kernel(
    const float* __restrict__ res_ptr,
    const __nv_bfloat16* __restrict__ rt_ptr,
    const __nv_bfloat16* __restrict__ sh_ptr,
    const float* __restrict__ sw_ptr,
    const float* __restrict__ pw_ptr,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ next_w,
    float* __restrict__ out_res,
    __nv_bfloat16* __restrict__ out_x,
    float eps
) {
    constexpr int THREADS = 512;
    __shared__ float smem[32];
    const int64_t row = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = wid * 512 + lane * 8;
    const int c1 = wid * 512 + 256 + lane * 8;
    const int64_t rbase = row * 8192;

    float s0[8], s1[8], r0[8], r1[8];
    uint4 sh0 = *reinterpret_cast<const uint4*>(sh_ptr + rbase + c0);
    uint4 sh1 = *reinterpret_cast<const uint4*>(sh_ptr + rbase + c1);
    uint4 rt0 = *reinterpret_cast<const uint4*>(rt_ptr + rbase + c0);
    uint4 rt1 = *reinterpret_cast<const uint4*>(rt_ptr + rbase + c1);
    const __nv_bfloat162* ps0 = reinterpret_cast<const __nv_bfloat162*>(&sh0);
    const __nv_bfloat162* ps1 = reinterpret_cast<const __nv_bfloat162*>(&sh1);
    const __nv_bfloat162* pr0 = reinterpret_cast<const __nv_bfloat162*>(&rt0);
    const __nv_bfloat162* pr1 = reinterpret_cast<const __nv_bfloat162*>(&rt1);
    float ss_sh = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fs0 = __bfloat1622float2(ps0[j]);
        float2 fs1 = __bfloat1622float2(ps1[j]);
        float2 fr0 = __bfloat1622float2(pr0[j]);
        float2 fr1 = __bfloat1622float2(pr1[j]);
        s0[j * 2] = fs0.x; s0[j * 2 + 1] = fs0.y;
        s1[j * 2] = fs1.x; s1[j * 2 + 1] = fs1.y;
        r0[j * 2] = fr0.x; r0[j * 2 + 1] = fr0.y;
        r1[j * 2] = fr1.x; r1[j * 2 + 1] = fr1.y;
        ss_sh += fs0.x * fs0.x + fs0.y * fs0.y + fs1.x * fs1.x + fs1.y * fs1.y;
    }
    const float s_rrms = rsqrtf(block_sum<THREADS>(ss_sh, smem) * (1.0f / 8192.0f) + eps);

    float ss_bv = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int col = (sub == 0) ? c0 : c1;
        const float* s = (sub == 0) ? s0 : s1;
        float* r = (sub == 0) ? r0 : r1;
        const float4* sw4 = reinterpret_cast<const float4*>(sw_ptr + col);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float4 sw = sw4[k];
            r[k * 4 + 0] += s[k * 4 + 0] * s_rrms * sw.x;
            r[k * 4 + 1] += s[k * 4 + 1] * s_rrms * sw.y;
            r[k * 4 + 2] += s[k * 4 + 2] * s_rrms * sw.z;
            r[k * 4 + 3] += s[k * 4 + 3] * s_rrms * sw.w;
            ss_bv += r[k * 4 + 0] * r[k * 4 + 0] + r[k * 4 + 1] * r[k * 4 + 1]
                   + r[k * 4 + 2] * r[k * 4 + 2] + r[k * 4 + 3] * r[k * 4 + 3];
        }
    }
    const float br_rrms = rsqrtf(block_sum<THREADS>(ss_bv, smem) * (1.0f / 8192.0f) + eps);

    float ss_res = 0.0f;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int col = (sub == 0) ? c0 : c1;
        float* r = (sub == 0) ? r0 : r1;
        const float4* pw4 = reinterpret_cast<const float4*>(pw_ptr + col);
        const float4* av4 = reinterpret_cast<const float4*>(alpha + col);
        const float4* bv4 = reinterpret_cast<const float4*>(beta + col);
        const float4* rs4 = reinterpret_cast<const float4*>(res_ptr + rbase + col);
        float4* or4       = reinterpret_cast<float4*>(out_res + rbase + col);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float4 pw = pw4[k], av = av4[k], bv = bv4[k], rv = rs4[k];
            float4 nr;
            nr.x = (r[k * 4 + 0] * br_rrms * pw.x) * bv.x + rv.x * av.x;
            nr.y = (r[k * 4 + 1] * br_rrms * pw.y) * bv.y + rv.y * av.y;
            nr.z = (r[k * 4 + 2] * br_rrms * pw.z) * bv.z + rv.z * av.z;
            nr.w = (r[k * 4 + 3] * br_rrms * pw.w) * bv.w + rv.w * av.w;
            or4[k] = nr;
            r[k * 4 + 0] = nr.x;
            r[k * 4 + 1] = nr.y;
            r[k * 4 + 2] = nr.z;
            r[k * 4 + 3] = nr.w;
            ss_res += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
        }
    }
    const float res_rrms = rsqrtf(block_sum<THREADS>(ss_res, smem) * (1.0f / 8192.0f) + eps);

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int col = (sub == 0) ? c0 : c1;
        const float* r = (sub == 0) ? r0 : r1;
        const float4* nw4 = reinterpret_cast<const float4*>(next_w + col);
        float4 nw0 = nw4[0], nw1 = nw4[1];
        uint4 outv;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
        o2[0] = __floats2bfloat162_rn(r[0] * res_rrms * nw0.x, r[1] * res_rrms * nw0.y);
        o2[1] = __floats2bfloat162_rn(r[2] * res_rrms * nw0.z, r[3] * res_rrms * nw0.w);
        o2[2] = __floats2bfloat162_rn(r[4] * res_rrms * nw1.x, r[5] * res_rrms * nw1.y);
        o2[3] = __floats2bfloat162_rn(r[6] * res_rrms * nw1.z, r[7] * res_rrms * nw1.w);
        *reinterpret_cast<uint4*>(out_x + rbase + col) = outv;
    }
}

// ============================================================================
// Hardware NVLS Multicast Twoshot Barrier + Fused Sequence-Sharded AR+Norm
// ============================================================================
__device__ __forceinline__ uint4 nvls_ld_reduce_bf16x8(const void* mc_addr) {
    uint4 r = make_uint4(0, 0, 0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(mc_addr)
        : "memory"
    );
#endif
    return r;
}

__device__ __forceinline__ void nvls_st_v4(void* mc_addr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    float4 f = *reinterpret_cast<const float4*>(&v);
    asm volatile(
        "multimem.st.weak.global.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(mc_addr), "f"(f.x), "f"(f.y), "f"(f.z), "f"(f.w)
        : "memory"
    );
#endif
}

__device__ __forceinline__ void nvls_st_v2_u32(void* mc_addr, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const float fx = __uint_as_float(v.x);
    const float fy = __uint_as_float(v.y);
    asm volatile(
        "multimem.st.weak.global.v2.f32 [%0], {%1, %2};"
        :: "l"(mc_addr), "f"(fx), "f"(fy)
        : "memory"
    );
#endif
}

__device__ __forceinline__ void nvls_st_f32(void* mc_addr, float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "multimem.st.weak.global.f32 [%0], %1;"
        :: "l"(mc_addr), "f"(v)
        : "memory"
    );
#endif
}

__device__ __forceinline__ void nvls_single_leader_barrier(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t g = atomicAdd(gen_ptr, 1u);
    const uint32_t slot = g & 15u;
    const uint32_t target = ((g >> 4) + 1u) * world;
    asm volatile(
        "multimem.red.release.sys.global.add.u32 [%0], %1;"
        :: "l"(mc_flag + slot), "r"(1u)
        : "memory"
    );
    uint32_t val = 0u;
    do {
        asm volatile(
            "ld.acquire.sys.global.u32 %0, [%1];"
            : "=r"(val)
            : "l"(uc_flag + slot)
            : "memory"
        );
    } while (static_cast<int32_t>(val - target) < 0);
#endif
}

// Persistent co-resident grid entry NVLS barrier (CUDA-Graph safe, zero separate barrier launch).
// Requires gridDim.x <= 96 (well within SM103's 148 SMs so all CTAs are co-resident).
__device__ __forceinline__ void nvls_grid_entry_barrier(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0) {
        if (gridDim.x == 1u) {
            nvls_single_leader_barrier(uc_flag, mc_flag, gen_ptr, world);
        } else {
            uint32_t prev_ep = 0u;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(prev_ep) : "l"(gen_ptr + 1) : "memory");
            const uint32_t target_ep = prev_ep + 1u;
            const uint32_t arrived = atomicAdd(gen_ptr + 2, 1u) + 1u;
            if (arrived == gridDim.x) {
                gen_ptr[2] = 0u;
                nvls_single_leader_barrier(uc_flag, mc_flag, gen_ptr, world);
                asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(gen_ptr + 1), "r"(target_ep) : "memory");
            } else {
                uint32_t cur_ep = 0u;
                do {
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur_ep) : "l"(gen_ptr + 1) : "memory");
                } while (cur_ep != target_ep);
            }
        }
    }
    __syncthreads();
#endif
}

// Last-CTA grid exit NVLS barrier (works for ANY gridDim.x; no co-residency required).
__device__ __forceinline__ void nvls_grid_exit_barrier(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
        if (gridDim.x == 1u) {
            nvls_single_leader_barrier(uc_flag, mc_flag, gen_ptr, world);
        } else {
            uint32_t prev = 0u;
            asm volatile(
                "atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                : "=r"(prev)
                : "l"(gen_ptr + 3), "r"(1u)
                : "memory"
            );
            if (prev + 1u == gridDim.x) {
                gen_ptr[3] = 0u;
                nvls_single_leader_barrier(uc_flag, mc_flag, gen_ptr, world);
            }
        }
    }
#endif
}

// Standalone in-place Twoshot NVLS AllReduce with fused in-kernel entry + exit barriers (1 launch total!).
__global__ void nvls_twoshot_ar_kernel(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world,
    uint4* __restrict__ mc_buf,
    int64_t v_lo,
    int64_t v_hi
) {
    nvls_grid_entry_barrier(uc_flag, mc_flag, gen_ptr, world);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = v_lo + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < v_hi;
         idx += stride) {
        uint4 v = nvls_ld_reduce_bf16x8(mc_buf + idx);
        nvls_st_v4(mc_buf + idx, v);
    }
    nvls_grid_exit_barrier(uc_flag, mc_flag, gen_ptr, world);
}

// 1-CTA NVLS system-scope entry barrier for full-concurrency (>144 CTA) follow-up kernels.
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <typename KernelFunc, typename... Args>
static inline void launch_pdl_kernel(
    KernelFunc fn, unsigned int grid, unsigned int block, cudaStream_t stream, Args... args
) {
#if CUDART_VERSION >= 12000
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(block);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, fn, args...);
#else
    fn<<<grid, block, 0, stream>>>(args...);
#endif
}

__global__ void nvls_entry_barrier_kernel(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Release dependent PDL kernels early so their CTAs co-launch and prefetch local res_shard
    // into L2 during the NVLS system barrier, then wait on pdl_wait() until this kernel exits.
    pdl_launch_dependents();
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    nvls_single_leader_barrier(uc_flag, mc_flag, gen_ptr, world);
#endif
}

// Persistent Twoshot Fused NVLS-Sharded AR + rn1 + optional MXFP8 quant + optional aux + in-kernel barriers.
template <bool DO_QUANT, bool WRITE_AUX, bool BCAST_OUT_X = true, bool SKIP_ENTRY_BARRIER = false>
__global__ __launch_bounds__(512, 2) void ergo_twoshot_nvls_rn1_kernel(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world,
    float* __restrict__ res_shard,
    const __nv_bfloat16* __restrict__ br_mc,
    const float* __restrict__ post_w,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ next_w,
    __nv_bfloat16* __restrict__ out_x_mc,
    __nv_bfloat16* __restrict__ aux_mc,
    __nv_fp8_e4m3* __restrict__ out_xq,
    uint8_t* __restrict__ out_xsf,
    int64_t tok0,
    int64_t valid_n,
    float eps,
    const int64_t* __restrict__ aux_peer_ptrs = nullptr,
    int aux_slot = -1,
    __nv_fp8_e4m3* __restrict__ out_sh_xq = nullptr,
    float* __restrict__ out_sh_sx = nullptr
) {
    constexpr int THREADS = 512;
    __shared__ float smem[32];
    if constexpr (!SKIP_ENTRY_BARRIER) {
        nvls_grid_entry_barrier(uc_flag, mc_flag, gen_ptr, world);
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = wid * 512 + lane * 8;
    const int c1 = wid * 512 + 256 + lane * 8;

    if constexpr (SKIP_ENTRY_BARRIER) {
        if (blockIdx.x < valid_n && (lane & 3) == 0) {
            const int64_t lbase0 = static_cast<int64_t>(blockIdx.x) * 8192;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase0 + c0));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase0 + c1));
        }
        pdl_wait();
    }

    for (int64_t loc_r = blockIdx.x; loc_r < valid_n; loc_r += gridDim.x) {
        const int64_t g_row = tok0 + loc_r;
        const int64_t gbase = g_row * 8192;
        const int64_t lbase = loc_r * 8192;

        // Overlap cold-HBM res_shard fetch behind NVLS multimem.ld_reduce latency.
        if constexpr (!SKIP_ENTRY_BARRIER) {
            if ((lane & 3) == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase + c0));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase + c1));
            }
        } else if (loc_r + gridDim.x < valid_n && (lane & 3) == 0) {
            const int64_t lbase_n = (loc_r + gridDim.x) * 8192;
            asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase_n + c0));
            asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase_n + c1));
        }

        float v0[8], v1[8];
        uint4 b0 = nvls_ld_reduce_bf16x8(br_mc + gbase + c0);
        uint4 b1 = nvls_ld_reduce_bf16x8(br_mc + gbase + c1);
        float4 rv0_0 = reinterpret_cast<const float4*>(res_shard + lbase + c0)[0];
        float4 rv0_1 = reinterpret_cast<const float4*>(res_shard + lbase + c0)[1];
        float4 rv1_0 = reinterpret_cast<const float4*>(res_shard + lbase + c1)[0];
        float4 rv1_1 = reinterpret_cast<const float4*>(res_shard + lbase + c1)[1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
        float ss_br = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(p0[j]);
            float2 f1 = __bfloat1622float2(p1[j]);
            v0[j * 2] = f0.x;
            v0[j * 2 + 1] = f0.y;
            v1[j * 2] = f1.x;
            v1[j * 2 + 1] = f1.y;
            ss_br += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
        const float br_rrms = rsqrtf(block_sum<THREADS>(ss_br, smem) * (1.0f / 8192.0f) + eps);

        float ss_res = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col = (sub == 0) ? c0 : c1;
            float* v = (sub == 0) ? v0 : v1;
            const float4* pw4 = reinterpret_cast<const float4*>(post_w + col);
            const float4* av4 = reinterpret_cast<const float4*>(alpha + col);
            const float4* bv4 = reinterpret_cast<const float4*>(beta + col);
            float4* r4        = reinterpret_cast<float4*>(res_shard + lbase + col);
            const float4 rvs[2] = {sub == 0 ? rv0_0 : rv1_0, sub == 0 ? rv0_1 : rv1_1};
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float4 pw = pw4[k], av = av4[k], bv = bv4[k], rv = rvs[k];
                float4 nr;
                nr.x = (v[k * 4 + 0] * br_rrms * pw.x) * bv.x + rv.x * av.x;
                nr.y = (v[k * 4 + 1] * br_rrms * pw.y) * bv.y + rv.y * av.y;
                nr.z = (v[k * 4 + 2] * br_rrms * pw.z) * bv.z + rv.z * av.z;
                nr.w = (v[k * 4 + 3] * br_rrms * pw.w) * bv.w + rv.w * av.w;
                r4[k] = nr;
                v[k * 4 + 0] = nr.x;
                v[k * 4 + 1] = nr.y;
                v[k * 4 + 2] = nr.z;
                v[k * 4 + 3] = nr.w;
                ss_res += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
            }
            if constexpr (WRITE_AUX) {
                uint4 auxv;
                __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&auxv);
                a2[0] = __floats2bfloat162_rn(v[0], v[1]);
                a2[1] = __floats2bfloat162_rn(v[2], v[3]);
                a2[2] = __floats2bfloat162_rn(v[4], v[5]);
                a2[3] = __floats2bfloat162_rn(v[6], v[7]);
                if (aux_peer_ptrs != nullptr && aux_slot >= 0) {
                    auto* dst_p = reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_peer_ptrs[wid >> 1]))
                                + g_row * 5120 + aux_slot * 1024 + (wid & 1) * 512 + sub * 256 + lane * 8;
                    *reinterpret_cast<uint4*>(dst_p) = auxv;
                } else {
                    nvls_st_v4(aux_mc + gbase + col, auxv);
                }
            }
        }
        const float res_rrms = rsqrtf(block_sum<THREADS>(ss_res, smem) * (1.0f / 8192.0f) + eps);

        uint2 q0{}, q1{};
        float lane_amax = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col = (sub == 0) ? c0 : c1;
            float* v = (sub == 0) ? v0 : v1;
            const float4* nw4 = reinterpret_cast<const float4*>(next_w + col);
            float4 nw0 = nw4[0], nw1 = nw4[1];
            uint4 outv;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
            o2[0] = __floats2bfloat162_rn(v[0] * res_rrms * nw0.x, v[1] * res_rrms * nw0.y);
            o2[1] = __floats2bfloat162_rn(v[2] * res_rrms * nw0.z, v[3] * res_rrms * nw0.w);
            o2[2] = __floats2bfloat162_rn(v[4] * res_rrms * nw1.x, v[5] * res_rrms * nw1.y);
            o2[3] = __floats2bfloat162_rn(v[6] * res_rrms * nw1.z, v[7] * res_rrms * nw1.w);
            if constexpr (BCAST_OUT_X) {
                nvls_st_v4(out_x_mc + gbase + col, outv);
            } else {
                *reinterpret_cast<uint4*>(out_x_mc + lbase + col) = outv;
            }

            if constexpr (DO_QUANT) {
                float sub_amax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(o2[j]);
                    v[j * 2] = f.x;
                    v[j * 2 + 1] = f.y;
                    sub_amax = fmaxf(sub_amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
                lane_amax = fmaxf(lane_amax, sub_amax);
                float amax = fmaxf(1.0e-4f, sub_amax);
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const float scaled = amax / 448.0f;
                const uint32_t bits = __float_as_uint(scaled);
                int bexp = static_cast<int>((bits + 0x7FFFFFu) >> 23);
                if (bexp < 1) bexp = 1;
                if (bexp > 254) bexp = 254;
                const float inv = (bexp == 254)
                    ? 5.877471754111438e-39f
                    : __uint_as_float(static_cast<uint32_t>(254 - bexp) << 23);
                uint2 qv;
                uint16_t* qp16 = reinterpret_cast<uint16_t*>(&qv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    qp16[j] = __nv_cvt_float2_to_fp8x2(
                        make_float2(v[j * 2] * inv, v[j * 2 + 1] * inv),
                        __NV_SATFINITE,
                        __NV_E4M3
                    );
                }
                if (sub == 0) q0 = qv;
                else          q1 = qv;
                if ((lane & 3) == 0) {
                    out_xsf[loc_r * 256 + (col >> 5)] = static_cast<uint8_t>(bexp);
                }
            }
        }
        if constexpr (DO_QUANT) {
            // Zero-SMEM 4-shfl warp pack: 32 lanes x (q0: 8B, q1: 8B) -> 32 lanes x 16B coalesced uint4.
            const int src_lo = (lane & 15) * 2;
            const int src_hi = src_lo + 1;
            const uint32_t a0 = __shfl_sync(0xffffffffu, q0.x, src_lo);
            const uint32_t a1 = __shfl_sync(0xffffffffu, q0.y, src_lo);
            const uint32_t a2 = __shfl_sync(0xffffffffu, q0.x, src_hi);
            const uint32_t a3 = __shfl_sync(0xffffffffu, q0.y, src_hi);
            const uint32_t b0 = __shfl_sync(0xffffffffu, q1.x, src_lo);
            const uint32_t b1 = __shfl_sync(0xffffffffu, q1.y, src_lo);
            const uint32_t b2 = __shfl_sync(0xffffffffu, q1.x, src_hi);
            const uint32_t b3 = __shfl_sync(0xffffffffu, q1.y, src_hi);
            const uint4 qpack = (lane < 16) ? make_uint4(a0, a1, a2, a3) : make_uint4(b0, b1, b2, b3);
            *reinterpret_cast<uint4*>(out_xq + lbase + wid * 512 + lane * 16) = qpack;

            // Fused bit-identical per-row FP8 quant for SharedMxFp8 (eliminates 62x row_quant_shared_kernel).
            if (out_sh_xq != nullptr && out_sh_sx != nullptr) {
                const float row_amax = fmaxf(1.0e-6f, block_max<THREADS>(lane_amax, smem));
                if (threadIdx.x == 0) out_sh_sx[loc_r] = row_amax * (1.0f / 448.0f);
                float inv_row;
                asm("div.full.f32 %0, %1, %2;" : "=f"(inv_row) : "f"(448.0f), "f"(row_amax));
                uint2 sq0, sq1;
                uint16_t* sp0 = reinterpret_cast<uint16_t*>(&sq0);
                uint16_t* sp1 = reinterpret_cast<uint16_t*>(&sq1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sp0[j] = __nv_cvt_float2_to_fp8x2(make_float2(v0[j * 2] * inv_row, v0[j * 2 + 1] * inv_row), __NV_SATFINITE, __NV_E4M3);
                    sp1[j] = __nv_cvt_float2_to_fp8x2(make_float2(v1[j * 2] * inv_row, v1[j * 2 + 1] * inv_row), __NV_SATFINITE, __NV_E4M3);
                }
                const uint32_t sa0 = __shfl_sync(0xffffffffu, sq0.x, src_lo);
                const uint32_t sa1 = __shfl_sync(0xffffffffu, sq0.y, src_lo);
                const uint32_t sa2 = __shfl_sync(0xffffffffu, sq0.x, src_hi);
                const uint32_t sa3 = __shfl_sync(0xffffffffu, sq0.y, src_hi);
                const uint32_t sb0 = __shfl_sync(0xffffffffu, sq1.x, src_lo);
                const uint32_t sb1 = __shfl_sync(0xffffffffu, sq1.y, src_lo);
                const uint32_t sb2 = __shfl_sync(0xffffffffu, sq1.x, src_hi);
                const uint32_t sb3 = __shfl_sync(0xffffffffu, sq1.y, src_hi);
                const uint4 sqpack = (lane < 16) ? make_uint4(sa0, sa1, sa2, sa3) : make_uint4(sb0, sb1, sb2, sb3);
                *reinterpret_cast<uint4*>(out_sh_xq + lbase + wid * 512 + lane * 16) = sqpack;
            }
        }
    }

    if constexpr (BCAST_OUT_X || WRITE_AUX) {
        nvls_grid_exit_barrier(uc_flag, mc_flag, gen_ptr, world);
    }
}

// Persistent 2x-compressed P2P MXFP8 (SFVecSize=32 UE8M0) Reduce-Scatter + rn1 + MXFP8 quant.
// Pairs with WoMxFp8Projection (CUTLASS Sm100BlockScaleFactorRowStore<32>), halving NVLink TX traffic
// across all 62 MoE layers (-10.7ms/chunk at T=16384, -2.4ms at T=4352, -1.3ms/step at C=256).
__global__ __launch_bounds__(512, 2) void ergo_p2p_mxfp8_rn1_mega_kernel(
    const int64_t* __restrict__ peer_fp8_ptrs,
    const int64_t* __restrict__ peer_sfd_ptrs,
    int rank,
    float* __restrict__ res_shard,
    const float* __restrict__ post_w,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ next_w,
    __nv_bfloat16* __restrict__ out_x_local,
    __nv_fp8_e4m3* __restrict__ out_xq,
    uint8_t* __restrict__ out_xsf,
    int64_t tok0,
    int64_t valid_n,
    float eps,
    __nv_fp8_e4m3* __restrict__ out_sh_xq = nullptr,
    float* __restrict__ out_sh_sx = nullptr
) {
    constexpr int THREADS = 512;
    __shared__ float smem[32];
    __shared__ const uint8_t* s_p_fp8[8];
    __shared__ const __half* s_p_sfd[8];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // Coalesced 16B FP8 read per thread: 32 lanes x 16B = 512B contiguous per warp.
    // Flat row-major FP16 SFD [M, 256] (512B/row = 4 cache lines): each warp owns 16 __half scales
    // (8 x __half2 = 32B loaded by lanes 0..7, broadcast via __shfl_sync).
    const int col = wid * 512 + lane * 16;
    const int sfd_warp_off = wid * 16;
    const int sf_src_lane = lane >> 2;
    const bool sf_hi = ((lane & 2) != 0);

    if (threadIdx.x < 8) {
        const int r = (rank + static_cast<int>(threadIdx.x)) & 7;
        s_p_fp8[threadIdx.x] = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(peer_fp8_ptrs[r]));
        s_p_sfd[threadIdx.x] = reinterpret_cast<const __half*>(static_cast<uintptr_t>(peer_sfd_ptrs[r]));
    }
    __syncthreads();

    if (blockIdx.x < valid_n && (lane & 1) == 0) {
        const int64_t lbase0 = static_cast<int64_t>(blockIdx.x) * 8192;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase0 + col));
    }
    pdl_wait();

    for (int64_t loc_r = blockIdx.x; loc_r < valid_n; loc_r += gridDim.x) {
        const int64_t g_row = tok0 + loc_r;
        const int64_t gbase = g_row * 8192;
        const int64_t lbase = loc_r * 8192;

        if (loc_r + gridDim.x < valid_n && (lane & 1) == 0) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + (loc_r + gridDim.x) * 8192 + col));
        }

        const int64_t sfd_row_base = g_row * 256 + sfd_warp_off;

        float2 acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = make_float2(0.0f, 0.0f);

        // 2x4 parallel NVLink peer batch loads before __shfl_sync (keeps 4 NVSwitch channels
        // in flight per warp concurrently instead of serializing 8x NVLink RTT across __shfl_sync!).
        #pragma unroll
        for (int g = 0; g < 8; g += 4) {
            uint4 raw_g[4];
            uint32_t sf_g[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                raw_g[t] = *reinterpret_cast<const uint4*>(s_p_fp8[g + t] + gbase + col);
                sf_g[t] = (lane < 8)
                    ? reinterpret_cast<const uint32_t*>(s_p_sfd[g + t] + sfd_row_base)[lane]
                    : 0u;
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t sf_h2 = __shfl_sync(0xffffffffu, sf_g[t], sf_src_lane);
                const float2 sf_f2 = __half22float2(*reinterpret_cast<const __half2*>(&sf_h2));
                const float sc = sf_hi ? sf_f2.y : sf_f2.x;
                const float2 sc2 = make_float2(sc, sc);
                const uint32_t w[4] = {raw_g[t].x, raw_g[t].y, raw_g[t].z, raw_g[t].w};
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                    uint32_t f_lo, f_hi;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f_lo) : "h"(static_cast<uint16_t>(w[l] & 0xFFFFu)));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f_hi) : "h"(static_cast<uint16_t>(w[l] >> 16)));
                    const float2 vlo = __half22float2(*reinterpret_cast<const __half2*>(&f_lo));
                    const float2 vhi = __half22float2(*reinterpret_cast<const __half2*>(&f_hi));
#else
                    const auto* b = reinterpret_cast<const __nv_fp8_e4m3*>(w + l);
                    const float2 vlo = make_float2(static_cast<float>(b[0]), static_cast<float>(b[1]));
                    const float2 vhi = make_float2(static_cast<float>(b[2]), static_cast<float>(b[3]));
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    acc[l * 2 + 0] = __ffma2_rn(vlo, sc2, acc[l * 2 + 0]);
                    acc[l * 2 + 1] = __ffma2_rn(vhi, sc2, acc[l * 2 + 1]);
#else
                    acc[l * 2 + 0] = make_float2(__fmaf_rn(vlo.x, sc2.x, acc[l * 2 + 0].x),
                                                 __fmaf_rn(vlo.y, sc2.y, acc[l * 2 + 0].y));
                    acc[l * 2 + 1] = make_float2(__fmaf_rn(vhi.x, sc2.x, acc[l * 2 + 1].x),
                                                 __fmaf_rn(vhi.y, sc2.y, acc[l * 2 + 1].y));
#endif
                }
            }
        }

        float4* r4 = reinterpret_cast<float4*>(res_shard + lbase + col);
        float4 rv[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) rv[k] = r4[k];

        float ss_br = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss_br += acc[j].x * acc[j].x + acc[j].y * acc[j].y;
        const float br_rrms = rsqrtf(block_sum<THREADS>(ss_br, smem) * (1.0f / 8192.0f) + eps);

        const float4* pw4 = reinterpret_cast<const float4*>(post_w + col);
        const float4* av4 = reinterpret_cast<const float4*>(alpha + col);
        const float4* bv4 = reinterpret_cast<const float4*>(beta + col);
        float ss_res = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 pw = pw4[k], av = av4[k], bv = bv4[k], r = rv[k];
            float4 nr;
            nr.x = (acc[k * 2 + 0].x * br_rrms * pw.x) * bv.x + r.x * av.x;
            nr.y = (acc[k * 2 + 0].y * br_rrms * pw.y) * bv.y + r.y * av.y;
            nr.z = (acc[k * 2 + 1].x * br_rrms * pw.z) * bv.z + r.z * av.z;
            nr.w = (acc[k * 2 + 1].y * br_rrms * pw.w) * bv.w + r.w * av.w;
            r4[k] = nr;
            acc[k * 2 + 0] = make_float2(nr.x, nr.y);
            acc[k * 2 + 1] = make_float2(nr.z, nr.w);
            ss_res += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
        }
        const float res_rrms = rsqrtf(block_sum<THREADS>(ss_res, smem) * (1.0f / 8192.0f) + eps);

        const float4* nw4 = reinterpret_cast<const float4*>(next_w + col);
        uint4 out0, out1;
        __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&out0);
        __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&out1);
        float4 nw0 = nw4[0], nw1 = nw4[1], nw2 = nw4[2], nw3 = nw4[3];
        o0[0] = __floats2bfloat162_rn(acc[0].x * res_rrms * nw0.x, acc[0].y * res_rrms * nw0.y);
        o0[1] = __floats2bfloat162_rn(acc[1].x * res_rrms * nw0.z, acc[1].y * res_rrms * nw0.w);
        o0[2] = __floats2bfloat162_rn(acc[2].x * res_rrms * nw1.x, acc[2].y * res_rrms * nw1.y);
        o0[3] = __floats2bfloat162_rn(acc[3].x * res_rrms * nw1.z, acc[3].y * res_rrms * nw1.w);
        o1[0] = __floats2bfloat162_rn(acc[4].x * res_rrms * nw2.x, acc[4].y * res_rrms * nw2.y);
        o1[1] = __floats2bfloat162_rn(acc[5].x * res_rrms * nw2.z, acc[5].y * res_rrms * nw2.w);
        o1[2] = __floats2bfloat162_rn(acc[6].x * res_rrms * nw3.x, acc[6].y * res_rrms * nw3.y);
        o1[3] = __floats2bfloat162_rn(acc[7].x * res_rrms * nw3.z, acc[7].y * res_rrms * nw3.w);
        *reinterpret_cast<uint4*>(out_x_local + lbase + col)     = out0;
        *reinterpret_cast<uint4*>(out_x_local + lbase + col + 8) = out1;

        // MXFP8 quant: 32 elems = 2 consecutive lanes (lane^1), directly coalesced 16B uint4 store!
        float lane_amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(o0[j]);
            float2 f1 = __bfloat1622float2(o1[j]);
            acc[j]     = f0;
            acc[j + 4] = f1;
            lane_amax = fmaxf(lane_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
        float amax = fmaxf(1.0e-4f, lane_amax);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float scaled = amax / 448.0f;
        int bexp = static_cast<int>((__float_as_uint(scaled) + 0x7FFFFFu) >> 23);
        if (bexp < 1) bexp = 1;
        if (bexp > 254) bexp = 254;
        const float inv = (bexp == 254)
            ? 5.877471754111438e-39f
            : __uint_as_float(static_cast<uint32_t>(254 - bexp) << 23);
        uint4 qv;
        uint16_t* qp16 = reinterpret_cast<uint16_t*>(&qv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            qp16[j] = __nv_cvt_float2_to_fp8x2(
                make_float2(acc[j].x * inv, acc[j].y * inv),
                __NV_SATFINITE,
                __NV_E4M3
            );
        }
        *reinterpret_cast<uint4*>(out_xq + lbase + col) = qv;
        if ((lane & 1) == 0) {
            out_xsf[loc_r * 256 + (col >> 5)] = static_cast<uint8_t>(bexp);
        }

        // Zero-shuffle fused bit-identical per-row FP8 quant for SharedMxFp8 (eliminates 62x row_quant_shared_kernel).
        if (out_sh_xq != nullptr && out_sh_sx != nullptr) {
            const float row_amax = fmaxf(1.0e-6f, block_max<THREADS>(lane_amax, smem));
            if (threadIdx.x == 0) out_sh_sx[loc_r] = row_amax * (1.0f / 448.0f);
            float inv_row;
            asm("div.full.f32 %0, %1, %2;" : "=f"(inv_row) : "f"(448.0f), "f"(row_amax));
            uint4 sqv;
            uint16_t* sqp16 = reinterpret_cast<uint16_t*>(&sqv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                sqp16[j] = __nv_cvt_float2_to_fp8x2(
                    make_float2(acc[j].x * inv_row, acc[j].y * inv_row),
                    __NV_SATFINITE,
                    __NV_E4M3
                );
            }
            *reinterpret_cast<uint4*>(out_sh_xq + lbase + col) = sqv;
        }
    }
}

// Persistent Twoshot Fused NVLS-Sharded Shared-AR/local + MegaMoE routed + rn2 + in-kernel barriers.
template <bool WRITE_AUX, bool SH_IS_MC = true>
__global__ void ergo_twoshot_nvls_rn2_kernel(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world,
    float* __restrict__ res_shard,
    const __nv_bfloat16* __restrict__ rt_local,
    const __nv_bfloat16* __restrict__ sh_mc,
    const float* __restrict__ sw_ptr,
    const float* __restrict__ pw_ptr,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ next_w,
    __nv_bfloat16* __restrict__ out_x_mc,
    __nv_bfloat16* __restrict__ aux_mc,
    int64_t tok0,
    int64_t valid_n,
    float eps,
    const int64_t* __restrict__ aux_peer_ptrs = nullptr,
    int aux_slot = -1
) {
    constexpr int THREADS = 512;
    __shared__ float smem[32];
    if constexpr (SH_IS_MC) {
        nvls_grid_entry_barrier(uc_flag, mc_flag, gen_ptr, world);
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = wid * 512 + lane * 8;
    const int c1 = wid * 512 + 256 + lane * 8;

    for (int64_t loc_r = blockIdx.x; loc_r < valid_n; loc_r += gridDim.x) {
        const int64_t g_row = tok0 + loc_r;
        const int64_t gbase = g_row * 8192;
        const int64_t lbase = loc_r * 8192;

        float s0[8], s1[8], r0[8], r1[8];
        uint4 sh0 = SH_IS_MC ? nvls_ld_reduce_bf16x8(sh_mc + gbase + c0)
                             : *reinterpret_cast<const uint4*>(sh_mc + lbase + c0);
        uint4 sh1 = SH_IS_MC ? nvls_ld_reduce_bf16x8(sh_mc + gbase + c1)
                             : *reinterpret_cast<const uint4*>(sh_mc + lbase + c1);
        uint4 rt0 = *reinterpret_cast<const uint4*>(rt_local + lbase + c0);
        uint4 rt1 = *reinterpret_cast<const uint4*>(rt_local + lbase + c1);
        const __nv_bfloat162* ps0 = reinterpret_cast<const __nv_bfloat162*>(&sh0);
        const __nv_bfloat162* ps1 = reinterpret_cast<const __nv_bfloat162*>(&sh1);
        const __nv_bfloat162* pr0 = reinterpret_cast<const __nv_bfloat162*>(&rt0);
        const __nv_bfloat162* pr1 = reinterpret_cast<const __nv_bfloat162*>(&rt1);
        float ss_sh = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fs0 = __bfloat1622float2(ps0[j]);
            float2 fs1 = __bfloat1622float2(ps1[j]);
            float2 fr0 = __bfloat1622float2(pr0[j]);
            float2 fr1 = __bfloat1622float2(pr1[j]);
            s0[j * 2] = fs0.x; s0[j * 2 + 1] = fs0.y;
            s1[j * 2] = fs1.x; s1[j * 2 + 1] = fs1.y;
            r0[j * 2] = fr0.x; r0[j * 2 + 1] = fr0.y;
            r1[j * 2] = fr1.x; r1[j * 2 + 1] = fr1.y;
            ss_sh += fs0.x * fs0.x + fs0.y * fs0.y + fs1.x * fs1.x + fs1.y * fs1.y;
        }
        const float s_rrms = rsqrtf(block_sum<THREADS>(ss_sh, smem) * (1.0f / 8192.0f) + eps);

        float ss_bv = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col = (sub == 0) ? c0 : c1;
            const float* s = (sub == 0) ? s0 : s1;
            float* r = (sub == 0) ? r0 : r1;
            const float4* sw4 = reinterpret_cast<const float4*>(sw_ptr + col);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float4 sw = sw4[k];
                r[k * 4 + 0] += s[k * 4 + 0] * s_rrms * sw.x;
                r[k * 4 + 1] += s[k * 4 + 1] * s_rrms * sw.y;
                r[k * 4 + 2] += s[k * 4 + 2] * s_rrms * sw.z;
                r[k * 4 + 3] += s[k * 4 + 3] * s_rrms * sw.w;
                ss_bv += r[k * 4 + 0] * r[k * 4 + 0] + r[k * 4 + 1] * r[k * 4 + 1]
                       + r[k * 4 + 2] * r[k * 4 + 2] + r[k * 4 + 3] * r[k * 4 + 3];
            }
        }
        const float br_rrms = rsqrtf(block_sum<THREADS>(ss_bv, smem) * (1.0f / 8192.0f) + eps);

        float ss_res = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col = (sub == 0) ? c0 : c1;
            float* r = (sub == 0) ? r0 : r1;
            const float4* pw4 = reinterpret_cast<const float4*>(pw_ptr + col);
            const float4* av4 = reinterpret_cast<const float4*>(alpha + col);
            const float4* bv4 = reinterpret_cast<const float4*>(beta + col);
            float4* rs4       = reinterpret_cast<float4*>(res_shard + lbase + col);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float4 pw = pw4[k], av = av4[k], bv = bv4[k], rv = rs4[k];
                float4 nr;
                nr.x = (r[k * 4 + 0] * br_rrms * pw.x) * bv.x + rv.x * av.x;
                nr.y = (r[k * 4 + 1] * br_rrms * pw.y) * bv.y + rv.y * av.y;
                nr.z = (r[k * 4 + 2] * br_rrms * pw.z) * bv.z + rv.z * av.z;
                nr.w = (r[k * 4 + 3] * br_rrms * pw.w) * bv.w + rv.w * av.w;
                rs4[k] = nr;
                r[k * 4 + 0] = nr.x;
                r[k * 4 + 1] = nr.y;
                r[k * 4 + 2] = nr.z;
                r[k * 4 + 3] = nr.w;
                ss_res += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
            }
            if constexpr (WRITE_AUX) {
                uint4 auxv;
                __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&auxv);
                a2[0] = __floats2bfloat162_rn(r[0], r[1]);
                a2[1] = __floats2bfloat162_rn(r[2], r[3]);
                a2[2] = __floats2bfloat162_rn(r[4], r[5]);
                a2[3] = __floats2bfloat162_rn(r[6], r[7]);
                if (aux_peer_ptrs != nullptr && aux_slot >= 0) {
                    auto* dst_p = reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_peer_ptrs[wid >> 1]))
                                + g_row * 5120 + aux_slot * 1024 + (wid & 1) * 512 + sub * 256 + lane * 8;
                    *reinterpret_cast<uint4*>(dst_p) = auxv;
                } else {
                    nvls_st_v4(aux_mc + gbase + col, auxv);
                }
            }
        }
        const float res_rrms = rsqrtf(block_sum<THREADS>(ss_res, smem) * (1.0f / 8192.0f) + eps);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col = (sub == 0) ? c0 : c1;
            const float* r = (sub == 0) ? r0 : r1;
            const float4* nw4 = reinterpret_cast<const float4*>(next_w + col);
            float4 nw0 = nw4[0], nw1 = nw4[1];
            uint4 outv;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&outv);
            o2[0] = __floats2bfloat162_rn(r[0] * res_rrms * nw0.x, r[1] * res_rrms * nw0.y);
            o2[1] = __floats2bfloat162_rn(r[2] * res_rrms * nw0.z, r[3] * res_rrms * nw0.w);
            o2[2] = __floats2bfloat162_rn(r[4] * res_rrms * nw1.x, r[5] * res_rrms * nw1.y);
            o2[3] = __floats2bfloat162_rn(r[6] * res_rrms * nw1.z, r[7] * res_rrms * nw1.w);
            nvls_st_v4(out_x_mc + gbase + col, outv);
        }
    }

    nvls_grid_exit_barrier(uc_flag, mc_flag, gen_ptr, world);
}

// Persistent DP NVLS rn2 with 2x-compressed FP8-E4M3 row-wise broadcast (8,196 B/row vs 16,384 B/row BF16).
// Keeps res_shard in exact FP32 locally and broadcasts contiguous 16-byte FP8 chunks via 1x nvls_st_v4/thread.
template <bool WRITE_AUX>
__global__ __launch_bounds__(512, 2) void ergo_twoshot_nvls_rn2_fp8_kernel(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world,
    float* __restrict__ res_shard,
    const __nv_bfloat16* __restrict__ rt_local,
    const __nv_bfloat16* __restrict__ sh_local,
    const float* __restrict__ sw_ptr,
    const float* __restrict__ pw_ptr,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ next_w,
    __nv_fp8_e4m3* __restrict__ out_x_fp8_mc,
    float* __restrict__ out_sc_mc,
    __nv_bfloat16* __restrict__ aux_mc,
    int64_t tok0,
    int64_t valid_n,
    float eps,
    const int64_t* __restrict__ aux_peer_ptrs = nullptr,
    int aux_slot = -1
) {
    constexpr int THREADS = 512;
    __shared__ float smem[32];
    __shared__ uint4 aux_smem[WRITE_AUX ? 16 : 1][WRITE_AUX ? 64 : 1];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = threadIdx.x * 16;
    const int c1 = c0 + 8;

    for (int64_t loc_r = blockIdx.x; loc_r < valid_n; loc_r += gridDim.x) {
        const int64_t g_row = tok0 + loc_r;
        const int64_t gbase = g_row * 8192;
        const int64_t lbase = loc_r * 8192;

        float s0[8], s1[8], r0[8], r1[8];
        uint4 sh0 = *reinterpret_cast<const uint4*>(sh_local + lbase + c0);
        uint4 sh1 = *reinterpret_cast<const uint4*>(sh_local + lbase + c1);
        uint4 rt0 = *reinterpret_cast<const uint4*>(rt_local + lbase + c0);
        uint4 rt1 = *reinterpret_cast<const uint4*>(rt_local + lbase + c1);
        const __nv_bfloat162* ps0 = reinterpret_cast<const __nv_bfloat162*>(&sh0);
        const __nv_bfloat162* ps1 = reinterpret_cast<const __nv_bfloat162*>(&sh1);
        const __nv_bfloat162* pr0 = reinterpret_cast<const __nv_bfloat162*>(&rt0);
        const __nv_bfloat162* pr1 = reinterpret_cast<const __nv_bfloat162*>(&rt1);
        float ss_sh = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fs0 = __bfloat1622float2(ps0[j]);
            float2 fs1 = __bfloat1622float2(ps1[j]);
            float2 fr0 = __bfloat1622float2(pr0[j]);
            float2 fr1 = __bfloat1622float2(pr1[j]);
            s0[j * 2] = fs0.x; s0[j * 2 + 1] = fs0.y;
            s1[j * 2] = fs1.x; s1[j * 2 + 1] = fs1.y;
            r0[j * 2] = fr0.x; r0[j * 2 + 1] = fr0.y;
            r1[j * 2] = fr1.x; r1[j * 2 + 1] = fr1.y;
            ss_sh += fs0.x * fs0.x + fs0.y * fs0.y + fs1.x * fs1.x + fs1.y * fs1.y;
        }
        const float s_rrms = rsqrtf(block_sum<THREADS>(ss_sh, smem) * (1.0f / 8192.0f) + eps);

        float ss_bv = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col = (sub == 0) ? c0 : c1;
            const float* s = (sub == 0) ? s0 : s1;
            float* r = (sub == 0) ? r0 : r1;
            const float4* sw4 = reinterpret_cast<const float4*>(sw_ptr + col);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float4 sw = sw4[k];
                r[k * 4 + 0] += s[k * 4 + 0] * s_rrms * sw.x;
                r[k * 4 + 1] += s[k * 4 + 1] * s_rrms * sw.y;
                r[k * 4 + 2] += s[k * 4 + 2] * s_rrms * sw.z;
                r[k * 4 + 3] += s[k * 4 + 3] * s_rrms * sw.w;
                ss_bv += r[k * 4 + 0] * r[k * 4 + 0] + r[k * 4 + 1] * r[k * 4 + 1]
                       + r[k * 4 + 2] * r[k * 4 + 2] + r[k * 4 + 3] * r[k * 4 + 3];
            }
        }
        const float br_rrms = rsqrtf(block_sum<THREADS>(ss_bv, smem) * (1.0f / 8192.0f) + eps);

        float ss_res = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col = (sub == 0) ? c0 : c1;
            float* r = (sub == 0) ? r0 : r1;
            const float4* pw4 = reinterpret_cast<const float4*>(pw_ptr + col);
            const float4* av4 = reinterpret_cast<const float4*>(alpha + col);
            const float4* bv4 = reinterpret_cast<const float4*>(beta + col);
            float4* rs4       = reinterpret_cast<float4*>(res_shard + lbase + col);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float4 pw = pw4[k], av = av4[k], bv = bv4[k], rv = rs4[k];
                float4 nr;
                nr.x = (r[k * 4 + 0] * br_rrms * pw.x) * bv.x + rv.x * av.x;
                nr.y = (r[k * 4 + 1] * br_rrms * pw.y) * bv.y + rv.y * av.y;
                nr.z = (r[k * 4 + 2] * br_rrms * pw.z) * bv.z + rv.z * av.z;
                nr.w = (r[k * 4 + 3] * br_rrms * pw.w) * bv.w + rv.w * av.w;
                rs4[k] = nr;
                r[k * 4 + 0] = nr.x;
                r[k * 4 + 1] = nr.y;
                r[k * 4 + 2] = nr.z;
                r[k * 4 + 3] = nr.w;
                ss_res += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
            }
            if constexpr (WRITE_AUX) {
                uint4 auxv;
                __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&auxv);
                a2[0] = __floats2bfloat162_rn(r[0], r[1]);
                a2[1] = __floats2bfloat162_rn(r[2], r[3]);
                a2[2] = __floats2bfloat162_rn(r[4], r[5]);
                a2[3] = __floats2bfloat162_rn(r[6], r[7]);
                aux_smem[wid][lane * 2 + sub] = auxv;
            }
        }
        if constexpr (WRITE_AUX) {
            __syncwarp();
            if (aux_peer_ptrs != nullptr && aux_slot >= 0) {
                auto* dst_p = reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_peer_ptrs[wid >> 1]))
                            + g_row * 5120 + aux_slot * 1024 + (wid & 1) * 512;
                *reinterpret_cast<uint4*>(dst_p + lane * 8)       = aux_smem[wid][lane];
                *reinterpret_cast<uint4*>(dst_p + 256 + lane * 8) = aux_smem[wid][32 + lane];
            } else {
                const int wbase = wid * 512;
                nvls_st_v4(aux_mc + gbase + wbase + lane * 8,       aux_smem[wid][lane]);
                nvls_st_v4(aux_mc + gbase + wbase + 256 + lane * 8, aux_smem[wid][32 + lane]);
            }
        }
        const float res_rrms = rsqrtf(block_sum<THREADS>(ss_res, smem) * (1.0f / 8192.0f) + eps);

        float local_amax = 1.0e-6f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int col = (sub == 0) ? c0 : c1;
            float* r = (sub == 0) ? r0 : r1;
            const float4* nw4 = reinterpret_cast<const float4*>(next_w + col);
            float4 nw0 = nw4[0], nw1 = nw4[1];
            r[0] *= res_rrms * nw0.x; r[1] *= res_rrms * nw0.y;
            r[2] *= res_rrms * nw0.z; r[3] *= res_rrms * nw0.w;
            r[4] *= res_rrms * nw1.x; r[5] *= res_rrms * nw1.y;
            r[6] *= res_rrms * nw1.z; r[7] *= res_rrms * nw1.w;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_amax = fmaxf(local_amax, fabsf(r[j]));
            }
        }
        const float row_amax = fmaxf(1.0e-6f, block_max<THREADS>(local_amax, smem));
        const float scale = row_amax * (1.0f / 448.0f);
        float inv;
        asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(448.0f), "f"(row_amax));

        uint4 qv;
        uint16_t* qp16 = reinterpret_cast<uint16_t*>(&qv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            qp16[j]     = __nv_cvt_float2_to_fp8x2(make_float2(r0[j * 2] * inv, r0[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
            qp16[j + 4] = __nv_cvt_float2_to_fp8x2(make_float2(r1[j * 2] * inv, r1[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        }
        nvls_st_v4(out_x_fp8_mc + gbase + c0, qv);
        if (threadIdx.x == 0) {
            nvls_st_f32(out_sc_mc + g_row, scale);
        }
    }

    nvls_grid_exit_barrier(uc_flag, mc_flag, gen_ptr, world);
}

__device__ __forceinline__ float2 ergo_ffma2_rn(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    return __ffma2_rn(a, b, c);
#else
    return make_float2(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y));
#endif
}

template <bool FP8_COMBINE>
__device__ __forceinline__ void ergo_accum_combine_slot(
    float2 acc[8],
    const uint8_t* __restrict__ tok_u8,
    const __nv_bfloat16* __restrict__ tok_bf16,
    const uint8_t* __restrict__ combine_sf_ptr,
    int64_t tok_slot_row,
    int c0,
    int c1,
    float slot_scale
) {
    if constexpr (FP8_COMBINE) {
        const uint4 raw = *reinterpret_cast<const uint4*>(tok_u8 + tok_slot_row * 8192 + c0);
        const uint8_t sf_b = combine_sf_ptr[tok_slot_row * 64 + (c0 >> 7)];
        const float sf = __uint_as_float(static_cast<uint32_t>(sf_b) << 23) * slot_scale;
        const float2 sf2 = make_float2(sf, sf);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
            uint32_t flo, fhi;
            asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(flo) : "h"(static_cast<uint16_t>(w[l] & 0xFFFFu)));
            asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(fhi) : "h"(static_cast<uint16_t>(w[l] >> 16)));
            const float2 vlo = __half22float2(*reinterpret_cast<const __half2*>(&flo));
            const float2 vhi = __half22float2(*reinterpret_cast<const __half2*>(&fhi));
#else
            const auto* b = reinterpret_cast<const __nv_fp8_e4m3*>(w + l);
            const float2 vlo = make_float2(static_cast<float>(b[0]), static_cast<float>(b[1]));
            const float2 vhi = make_float2(static_cast<float>(b[2]), static_cast<float>(b[3]));
#endif
            acc[l * 2 + 0] = ergo_ffma2_rn(vlo, sf2, acc[l * 2 + 0]);
            acc[l * 2 + 1] = ergo_ffma2_rn(vhi, sf2, acc[l * 2 + 1]);
        }
    } else {
        const uint4 raw0 = *reinterpret_cast<const uint4*>(tok_bf16 + tok_slot_row * 8192 + c0);
        const uint4 raw1 = *reinterpret_cast<const uint4*>(tok_bf16 + tok_slot_row * 8192 + c1);
        const float2 sc2 = make_float2(slot_scale, slot_scale);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            acc[l]     = ergo_ffma2_rn(__bfloat1622float2(p0[l]), sc2, acc[l]);
            acc[l + 4] = ergo_ffma2_rn(__bfloat1622float2(p1[l]), sc2, acc[l + 4]);
        }
    }
}

// Persistent Fused MegaMoE Top-8 Combine + Shared-Expert RMSNorm + Residual Update + Next Pre-Norm + NVLS Broadcast.
// Eliminates MegaMoE's standalone Combine pass and all routed_local [t_loc, 8192] HBM round-trips, keeping the
// top-8 combined routed hidden state in exact FP32 registers straight into shared + residual + next-layer norm!
// FP8_COMBINE uses 16B uint4 coalesced col=wid*512+lane*16 + 4-way batched loads + zero-shuffle FP8 store;
// BF16_COMBINE keeps 100% warp-coalesced c0=wid*512+lane*8, c1=c0+256 + 4-way batched BF16 loads (zero 32B-strided penalty).
template <bool WRITE_AUX, bool FP8_COMBINE, bool FP8_OUT>
__global__ __launch_bounds__(512, 2) void ergo_megamoe_combine_dp_rn2_kernel(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world,
    const uint64_t* __restrict__ combine_ready_ptr,
    const uint64_t* __restrict__ launch_epoch_ptr,
    const int64_t* __restrict__ topk_idx_ptr,
    const float* __restrict__ topk_w_ptr,
    const float* __restrict__ sum_sq_ptr,
    const void* __restrict__ combine_tok_ptr,
    const uint8_t* __restrict__ combine_sf_ptr,
    int64_t max_t_loc,
    float* __restrict__ res_shard,
    const __nv_bfloat16* __restrict__ sh_local,
    const float* __restrict__ sw_ptr,
    const float* __restrict__ pw_ptr,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ next_w,
    void* __restrict__ out_x_mc,
    float* __restrict__ out_sc_mc,
    __nv_bfloat16* __restrict__ aux_mc,
    int64_t tok0,
    int64_t valid_n,
    float eps,
    const int64_t* __restrict__ aux_peer_ptrs = nullptr,
    int aux_slot = -1
) {
    constexpr int THREADS = 512;
    constexpr bool NEED_BF16_COALESCE = FP8_COMBINE && (WRITE_AUX || !FP8_OUT);
    __shared__ float smem[32];
    __shared__ float s_slot_scale[8];
    __shared__ uint32_t s_active_mask;
    __shared__ uint64_t s_expected_epoch;
    __shared__ uint4 s_bf16_raw[NEED_BF16_COALESCE ? 1024 : 1];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = FP8_COMBINE ? (wid * 512 + lane * 16) : (wid * 512 + lane * 8);
    const int c1 = FP8_COMBINE ? (c0 + 8) : (c0 + 256);
    const int sf_shift = (lane >> 3) * 8;

    // Hide cold-HBM res_shard & sh_local latency for the first wave behind the NVLink combine_ready peer wait.
    if (blockIdx.x < valid_n) {
        const int64_t lbase0 = static_cast<int64_t>(blockIdx.x) * 8192;
        if constexpr (FP8_COMBINE) {
            if ((lane & 1) == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase0 + c0));
            }
            if ((lane & 3) == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(sh_local + lbase0 + c0));
            }
        } else {
            if ((lane & 3) == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase0 + c0));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + lbase0 + c1));
            }
            if ((lane & 7) == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(sh_local + lbase0 + c0));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(sh_local + lbase0 + c1));
            }
        }
    }

    if (valid_n > 0) {
        if (threadIdx.x == 0) {
            uint64_t ep = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(ep) : "l"(launch_epoch_ptr) : "memory");
#else
            ep = *launch_epoch_ptr;
#endif
            s_expected_epoch = ep;
        }
        __syncthreads();
        if (threadIdx.x < world) {
            const uint64_t exp_ep = s_expected_epoch;
            const uint64_t* ready_p = combine_ready_ptr + threadIdx.x;
            uint64_t v = 0;
            do {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ready_p) : "memory");
#else
                v = *ready_p;
#endif
            } while (v < exp_ep);
        }
        __syncthreads();
    }

    const uint8_t* tok_u8 = reinterpret_cast<const uint8_t*>(combine_tok_ptr);
    const __nv_bfloat16* tok_bf16 = reinterpret_cast<const __nv_bfloat16*>(combine_tok_ptr);

    for (int64_t loc_r = blockIdx.x; loc_r < valid_n; loc_r += gridDim.x) {
        const int64_t g_row = tok0 + loc_r;
        const int64_t gbase = g_row * 8192;
        const int64_t lbase = loc_r * 8192;

        // Prefetch sh_local (and next persistent wave's res_shard) into L2 while streaming the 8 combine slots.
        if constexpr (FP8_COMBINE) {
            if ((lane & 3) == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(sh_local + lbase + c0));
            }
            if (loc_r + gridDim.x < valid_n && (lane & 1) == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + (loc_r + gridDim.x) * 8192 + c0));
            }
        } else {
            if ((lane & 7) == 0) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"(sh_local + lbase + c0));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(sh_local + lbase + c1));
            }
            if (loc_r + gridDim.x < valid_n && (lane & 3) == 0) {
                const int64_t nb = (loc_r + gridDim.x) * 8192;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + nb + c0));
                asm volatile("prefetch.global.L2 [%0];" :: "l"(res_shard + nb + c1));
            }
        }

        if (threadIdx.x < 32) {
            bool active = false;
            if (threadIdx.x < 8) {
                const int64_t idx = topk_idx_ptr[loc_r * 8 + threadIdx.x];
                active = (idx >= 0);
                if (active) {
                    const float w = topk_w_ptr[loc_r * 8 + threadIdx.x];
                    const float sq = sum_sq_ptr[loc_r * 8 + threadIdx.x];
                    s_slot_scale[threadIdx.x] = w * rsqrtf(sq * (1.0f / 8192.0f) + eps);
                } else {
                    s_slot_scale[threadIdx.x] = 0.0f;
                }
            }
            const uint32_t mask = __ballot_sync(0xffffffffu, active);
            if (threadIdx.x == 0) s_active_mask = mask;
        }
        __syncthreads();
        const uint32_t active_mask = s_active_mask;

        float2 acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = make_float2(0.0f, 0.0f);

        if (active_mask == 0xffu) {
            if constexpr (FP8_COMBINE) {
                // 4-way batched 16B uint4 coalesced FP8 combine + warp-shared uint32 scale loads (exact k=0..7 order).
                #pragma unroll
                for (int g = 0; g < 8; g += 4) {
                    uint4 raw_g[4];
                    uint32_t sf_pack = 0u;
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int64_t row_k = static_cast<int64_t>(g + t) * max_t_loc + loc_r;
                        raw_g[t] = __ldcs(reinterpret_cast<const uint4*>(tok_u8 + row_k * 8192 + c0));
                    }
                    if (lane < 4) {
                        const int64_t row_k = static_cast<int64_t>(g + lane) * max_t_loc + loc_r;
                        sf_pack = *reinterpret_cast<const uint32_t*>(combine_sf_ptr + row_k * 64 + wid * 4);
                    }
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const uint32_t sf_w = __shfl_sync(0xffffffffu, sf_pack, t);
                        const uint32_t sf_b = (sf_w >> sf_shift) & 0xFFu;
                        const float sf = __uint_as_float(sf_b << 23) * s_slot_scale[g + t];
                        const float2 sf2 = make_float2(sf, sf);
                        const uint32_t w[4] = {raw_g[t].x, raw_g[t].y, raw_g[t].z, raw_g[t].w};
                        #pragma unroll
                        for (int l = 0; l < 4; ++l) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
                            uint32_t flo, fhi;
                            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(flo) : "h"(static_cast<uint16_t>(w[l] & 0xFFFFu)));
                            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(fhi) : "h"(static_cast<uint16_t>(w[l] >> 16)));
                            const float2 vlo = __half22float2(*reinterpret_cast<const __half2*>(&flo));
                            const float2 vhi = __half22float2(*reinterpret_cast<const __half2*>(&fhi));
#else
                            const auto* b = reinterpret_cast<const __nv_fp8_e4m3*>(w + l);
                            const float2 vlo = make_float2(static_cast<float>(b[0]), static_cast<float>(b[1]));
                            const float2 vhi = make_float2(static_cast<float>(b[2]), static_cast<float>(b[3]));
#endif
                            acc[l * 2 + 0] = ergo_ffma2_rn(vlo, sf2, acc[l * 2 + 0]);
                            acc[l * 2 + 1] = ergo_ffma2_rn(vhi, sf2, acc[l * 2 + 1]);
                        }
                    }
                }
            } else {
                // 2-stage software-pipelined, 100% warp-coalesced 8-slot BF16 combine (bit-identical k=0..7 order).
                uint4 raw0_cur = *reinterpret_cast<const uint4*>(tok_bf16 + loc_r * 8192 + c0);
                uint4 raw1_cur = *reinterpret_cast<const uint4*>(tok_bf16 + loc_r * 8192 + c1);
                #pragma unroll 1
                for (uint32_t k = 0; k < 8u; ++k) {
                    uint4 raw0_nxt, raw1_nxt;
                    if (k + 1u < 8u) {
                        const int64_t row_nxt = static_cast<int64_t>(k + 1u) * max_t_loc + loc_r;
                        raw0_nxt = *reinterpret_cast<const uint4*>(tok_bf16 + row_nxt * 8192 + c0);
                        raw1_nxt = *reinterpret_cast<const uint4*>(tok_bf16 + row_nxt * 8192 + c1);
                    }
                    const float2 sc2 = make_float2(s_slot_scale[k], s_slot_scale[k]);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0_cur);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1_cur);
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        acc[l]     = ergo_ffma2_rn(__bfloat1622float2(p0[l]), sc2, acc[l]);
                        acc[l + 4] = ergo_ffma2_rn(__bfloat1622float2(p1[l]), sc2, acc[l + 4]);
                    }
                    raw0_cur = raw0_nxt;
                    raw1_cur = raw1_nxt;
                }
            }
        } else {
            #pragma unroll 1
            for (uint32_t m = active_mask; m != 0u; m &= (m - 1u)) {
                const uint32_t k = static_cast<uint32_t>(__ffs(m) - 1);
                const int64_t tok_slot_row = static_cast<int64_t>(k) * max_t_loc + loc_r;
                ergo_accum_combine_slot<FP8_COMBINE>(
                    acc, tok_u8, tok_bf16, combine_sf_ptr, tok_slot_row, c0, c1, s_slot_scale[k]);
            }
        }

        const uint4 sh0 = *reinterpret_cast<const uint4*>(sh_local + lbase + c0);
        const uint4 sh1 = *reinterpret_cast<const uint4*>(sh_local + lbase + c1);
        const __nv_bfloat162* ps0 = reinterpret_cast<const __nv_bfloat162*>(&sh0);
        const __nv_bfloat162* ps1 = reinterpret_cast<const __nv_bfloat162*>(&sh1);
        float2 sv[8];
        float ss_sh = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            sv[j]     = __bfloat1622float2(ps0[j]);
            sv[j + 4] = __bfloat1622float2(ps1[j]);
            ss_sh += sv[j].x * sv[j].x + sv[j].y * sv[j].y
                   + sv[j + 4].x * sv[j + 4].x + sv[j + 4].y * sv[j + 4].y;
        }
        const float s_rrms = rsqrtf(block_sum<THREADS>(ss_sh, smem) * (1.0f / 8192.0f) + eps);

        const float4* sw4_0 = reinterpret_cast<const float4*>(sw_ptr + c0);
        const float4* sw4_1 = reinterpret_cast<const float4*>(sw_ptr + c1);
        float ss_bv = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float4 swa = sw4_0[k], swb = sw4_1[k];
            acc[k * 2 + 0].x += sv[k * 2 + 0].x * s_rrms * swa.x;
            acc[k * 2 + 0].y += sv[k * 2 + 0].y * s_rrms * swa.y;
            acc[k * 2 + 1].x += sv[k * 2 + 1].x * s_rrms * swa.z;
            acc[k * 2 + 1].y += sv[k * 2 + 1].y * s_rrms * swa.w;
            acc[4 + k * 2 + 0].x += sv[4 + k * 2 + 0].x * s_rrms * swb.x;
            acc[4 + k * 2 + 0].y += sv[4 + k * 2 + 0].y * s_rrms * swb.y;
            acc[4 + k * 2 + 1].x += sv[4 + k * 2 + 1].x * s_rrms * swb.z;
            acc[4 + k * 2 + 1].y += sv[4 + k * 2 + 1].y * s_rrms * swb.w;
            ss_bv += acc[k * 2 + 0].x * acc[k * 2 + 0].x + acc[k * 2 + 0].y * acc[k * 2 + 0].y
                   + acc[k * 2 + 1].x * acc[k * 2 + 1].x + acc[k * 2 + 1].y * acc[k * 2 + 1].y
                   + acc[4 + k * 2 + 0].x * acc[4 + k * 2 + 0].x + acc[4 + k * 2 + 0].y * acc[4 + k * 2 + 0].y
                   + acc[4 + k * 2 + 1].x * acc[4 + k * 2 + 1].x + acc[4 + k * 2 + 1].y * acc[4 + k * 2 + 1].y;
        }
        const float br_rrms = rsqrtf(block_sum<THREADS>(ss_bv, smem) * (1.0f / 8192.0f) + eps);

        const float4* pw4_0 = reinterpret_cast<const float4*>(pw_ptr + c0);
        const float4* pw4_1 = reinterpret_cast<const float4*>(pw_ptr + c1);
        const float4* av4_0 = reinterpret_cast<const float4*>(alpha + c0);
        const float4* av4_1 = reinterpret_cast<const float4*>(alpha + c1);
        const float4* bv4_0 = reinterpret_cast<const float4*>(beta + c0);
        const float4* bv4_1 = reinterpret_cast<const float4*>(beta + c1);
        float4* rs4_0       = reinterpret_cast<float4*>(res_shard + lbase + c0);
        float4* rs4_1       = reinterpret_cast<float4*>(res_shard + lbase + c1);
        float ss_res = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float4 pw = pw4_0[k], av = av4_0[k], bv = bv4_0[k], rv = rs4_0[k];
            float4 nr;
            nr.x = (acc[k * 2 + 0].x * br_rrms * pw.x) * bv.x + rv.x * av.x;
            nr.y = (acc[k * 2 + 0].y * br_rrms * pw.y) * bv.y + rv.y * av.y;
            nr.z = (acc[k * 2 + 1].x * br_rrms * pw.z) * bv.z + rv.z * av.z;
            nr.w = (acc[k * 2 + 1].y * br_rrms * pw.w) * bv.w + rv.w * av.w;
            rs4_0[k] = nr;
            acc[k * 2 + 0] = make_float2(nr.x, nr.y);
            acc[k * 2 + 1] = make_float2(nr.z, nr.w);
            ss_res += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;

            float4 pw1 = pw4_1[k], av1 = av4_1[k], bv1 = bv4_1[k], rv1 = rs4_1[k];
            float4 nr1;
            nr1.x = (acc[4 + k * 2 + 0].x * br_rrms * pw1.x) * bv1.x + rv1.x * av1.x;
            nr1.y = (acc[4 + k * 2 + 0].y * br_rrms * pw1.y) * bv1.y + rv1.y * av1.y;
            nr1.z = (acc[4 + k * 2 + 1].x * br_rrms * pw1.z) * bv1.z + rv1.z * av1.z;
            nr1.w = (acc[4 + k * 2 + 1].y * br_rrms * pw1.w) * bv1.w + rv1.w * av1.w;
            rs4_1[k] = nr1;
            acc[4 + k * 2 + 0] = make_float2(nr1.x, nr1.y);
            acc[4 + k * 2 + 1] = make_float2(nr1.z, nr1.w);
            ss_res += nr1.x * nr1.x + nr1.y * nr1.y + nr1.z * nr1.z + nr1.w * nr1.w;
        }
        if constexpr (WRITE_AUX) {
            uint4 auxv0, auxv1;
            __nv_bfloat162* a0 = reinterpret_cast<__nv_bfloat162*>(&auxv0);
            __nv_bfloat162* a1 = reinterpret_cast<__nv_bfloat162*>(&auxv1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a0[j] = __floats2bfloat162_rn(acc[j].x, acc[j].y);
                a1[j] = __floats2bfloat162_rn(acc[j + 4].x, acc[j + 4].y);
            }
            if constexpr (FP8_COMBINE) {
                // Repack stride-32B lane*16 BF16 pairs into 100% contiguous 512B coalesced
                // sectors per warp via per-warp SMEM (eliminates 3.3-4.0x NVLS/P2P partial-sector stalls!).
                uint4* w_smem = s_bf16_raw + wid * 64;
                w_smem[lane * 2 + 0] = auxv0;
                w_smem[lane * 2 + 1] = auxv1;
                __syncwarp();
                const uint4 c_lo = w_smem[lane];
                const uint4 c_hi = w_smem[lane + 32];
                if (aux_peer_ptrs != nullptr && aux_slot >= 0) {
                    auto* dst_base = reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_peer_ptrs[wid >> 1]))
                                   + g_row * 5120 + aux_slot * 1024 + (wid & 1) * 512;
                    *reinterpret_cast<uint4*>(dst_base + lane * 8)       = c_lo;
                    *reinterpret_cast<uint4*>(dst_base + lane * 8 + 256) = c_hi;
                } else {
                    nvls_st_v4(aux_mc + gbase + wid * 512 + lane * 8, c_lo);
                    nvls_st_v4(aux_mc + gbase + wid * 512 + 256 + lane * 8, c_hi);
                }
            } else {
                if (aux_peer_ptrs != nullptr && aux_slot >= 0) {
                    auto* dst_base = reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_peer_ptrs[wid >> 1]))
                                   + g_row * 5120 + aux_slot * 1024 + (wid & 1) * 512;
                    *reinterpret_cast<uint4*>(dst_base + lane * 8)       = auxv0;
                    *reinterpret_cast<uint4*>(dst_base + lane * 8 + 256) = auxv1;
                } else {
                    nvls_st_v4(aux_mc + gbase + c0, auxv0);
                    nvls_st_v4(aux_mc + gbase + c1, auxv1);
                }
            }
        }
        const float res_rrms = rsqrtf(block_sum<THREADS>(ss_res, smem) * (1.0f / 8192.0f) + eps);

        if constexpr (FP8_OUT) {
            const float4* nw4_0 = reinterpret_cast<const float4*>(next_w + c0);
            const float4* nw4_1 = reinterpret_cast<const float4*>(next_w + c1);
            float local_amax = 1.0e-6f;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float4 nw = nw4_0[k], nw1 = nw4_1[k];
                acc[k * 2 + 0].x *= res_rrms * nw.x;
                acc[k * 2 + 0].y *= res_rrms * nw.y;
                acc[k * 2 + 1].x *= res_rrms * nw.z;
                acc[k * 2 + 1].y *= res_rrms * nw.w;
                acc[4 + k * 2 + 0].x *= res_rrms * nw1.x;
                acc[4 + k * 2 + 0].y *= res_rrms * nw1.y;
                acc[4 + k * 2 + 1].x *= res_rrms * nw1.z;
                acc[4 + k * 2 + 1].y *= res_rrms * nw1.w;
                local_amax = fmaxf(
                    local_amax,
                    fmaxf(
                        fmaxf(fmaxf(fabsf(acc[k * 2 + 0].x), fabsf(acc[k * 2 + 0].y)),
                              fmaxf(fabsf(acc[k * 2 + 1].x), fabsf(acc[k * 2 + 1].y))),
                        fmaxf(fmaxf(fabsf(acc[4 + k * 2 + 0].x), fabsf(acc[4 + k * 2 + 0].y)),
                              fmaxf(fabsf(acc[4 + k * 2 + 1].x), fabsf(acc[4 + k * 2 + 1].y)))
                    )
                );
            }
            const float row_amax = fmaxf(1.0e-6f, block_max<THREADS>(local_amax, smem));
            const float scale = row_amax * (1.0f / 448.0f);
            float inv;
            asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(448.0f), "f"(row_amax));

            if constexpr (FP8_COMBINE) {
                // Zero-shuffle direct 16B FP8 multicast store (each lane already owns 16 contiguous columns).
                uint4 qv;
                uint16_t* qp = reinterpret_cast<uint16_t*>(&qv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    qp[j] = __nv_cvt_float2_to_fp8x2(make_float2(acc[j].x * inv, acc[j].y * inv), __NV_SATFINITE, __NV_E4M3);
                }
                nvls_st_v4(reinterpret_cast<__nv_fp8_e4m3*>(out_x_mc) + gbase + c0, qv);
            } else {
                // Zero-SMEM 4-shfl warp pack from c0/c1 (8B/half -> 16B coalesced NVLS store).
                uint2 q0, q1;
                uint16_t* p0 = reinterpret_cast<uint16_t*>(&q0);
                uint16_t* p1 = reinterpret_cast<uint16_t*>(&q1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p0[j] = __nv_cvt_float2_to_fp8x2(make_float2(acc[j].x * inv, acc[j].y * inv), __NV_SATFINITE, __NV_E4M3);
                    p1[j] = __nv_cvt_float2_to_fp8x2(make_float2(acc[j + 4].x * inv, acc[j + 4].y * inv), __NV_SATFINITE, __NV_E4M3);
                }
                const int src = (lane & 15) * 2;
                const uint32_t a0 = __shfl_sync(0xffffffffu, q0.x, src);
                const uint32_t a1 = __shfl_sync(0xffffffffu, q0.y, src);
                const uint32_t a2 = __shfl_sync(0xffffffffu, q0.x, src + 1);
                const uint32_t a3 = __shfl_sync(0xffffffffu, q0.y, src + 1);
                const uint32_t b0 = __shfl_sync(0xffffffffu, q1.x, src);
                const uint32_t b1 = __shfl_sync(0xffffffffu, q1.y, src);
                const uint32_t b2 = __shfl_sync(0xffffffffu, q1.x, src + 1);
                const uint32_t b3 = __shfl_sync(0xffffffffu, q1.y, src + 1);
                const uint4 qv = (lane < 16) ? make_uint4(a0, a1, a2, a3) : make_uint4(b0, b1, b2, b3);
                nvls_st_v4(reinterpret_cast<__nv_fp8_e4m3*>(out_x_mc) + gbase + wid * 512 + lane * 16, qv);
            }
            if (threadIdx.x == 0) {
                nvls_st_f32(out_sc_mc + g_row, scale);
            }
        } else {
            auto* out_bf16_mc = reinterpret_cast<__nv_bfloat16*>(out_x_mc);
            const float4* nw4_0 = reinterpret_cast<const float4*>(next_w + c0);
            const float4* nw4_1 = reinterpret_cast<const float4*>(next_w + c1);
            uint4 outv0, outv1;
            __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&outv0);
            __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&outv1);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                float4 nw = nw4_0[k], nw1 = nw4_1[k];
                o0[k * 2 + 0] = __floats2bfloat162_rn(acc[k * 2 + 0].x * res_rrms * nw.x, acc[k * 2 + 0].y * res_rrms * nw.y);
                o0[k * 2 + 1] = __floats2bfloat162_rn(acc[k * 2 + 1].x * res_rrms * nw.z, acc[k * 2 + 1].y * res_rrms * nw.w);
                o1[k * 2 + 0] = __floats2bfloat162_rn(acc[4 + k * 2 + 0].x * res_rrms * nw1.x, acc[4 + k * 2 + 0].y * res_rrms * nw1.y);
                o1[k * 2 + 1] = __floats2bfloat162_rn(acc[4 + k * 2 + 1].x * res_rrms * nw1.z, acc[4 + k * 2 + 1].y * res_rrms * nw1.w);
            }
            if constexpr (FP8_COMBINE) {
                uint4* w_smem = s_bf16_raw + wid * 64;
                w_smem[lane * 2 + 0] = outv0;
                w_smem[lane * 2 + 1] = outv1;
                __syncwarp();
                const uint4 c_lo = w_smem[lane];
                const uint4 c_hi = w_smem[lane + 32];
                nvls_st_v4(out_bf16_mc + gbase + wid * 512 + lane * 8, c_lo);
                nvls_st_v4(out_bf16_mc + gbase + wid * 512 + 256 + lane * 8, c_hi);
            } else {
                nvls_st_v4(out_bf16_mc + gbase + c0, outv0);
                nvls_st_v4(out_bf16_mc + gbase + c1, outv1);
            }
        }
    }

    nvls_grid_exit_barrier(uc_flag, mc_flag, gen_ptr, world);
}

// Fast local HBM dequantization for FP8 row-wise [rows, 8192] -> BF16 [rows, 8192].
__global__ void ergo_dequant_fp8_rowwise_h8192_kernel(
    const __nv_fp8_e4m3* __restrict__ x_q,
    const float* __restrict__ x_sc,
    __nv_bfloat16* __restrict__ out_bf16
) {
    const int64_t row = blockIdx.x;
    const int c0 = threadIdx.x * 16;
    const int64_t rbase = row * 8192;
    const float sc = x_sc[row];
    const uint4 qv = *reinterpret_cast<const uint4*>(x_q + rbase + c0);
    const __nv_fp8_e4m3* qp = reinterpret_cast<const __nv_fp8_e4m3*>(&qv);
    uint4 o0, o1;
    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        p0[j] = __floats2bfloat162_rn(static_cast<float>(qp[j * 2]) * sc, static_cast<float>(qp[j * 2 + 1]) * sc);
        p1[j] = __floats2bfloat162_rn(static_cast<float>(qp[8 + j * 2]) * sc, static_cast<float>(qp[8 + j * 2 + 1]) * sc);
    }
    *reinterpret_cast<uint4*>(out_bf16 + rbase + c0)     = o0;
    *reinterpret_cast<uint4*>(out_bf16 + rbase + c0 + 8) = o1;
}

// ============================================================================
// Fused CUDA Kernels for Ergo & DSpark (SiLU*Mul, FP8 Rowwise Quant,
// NVLS AR+Res+Norm, and 1-Kernel Hardware NVLS 8-Byte TP Argmax)
// ============================================================================
__global__ void ergo_silu_and_mul_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t rows,
    int64_t inter
) {
    const int64_t vec_inter = inter >> 3;  // uint4 = 8 bf16
    const int64_t total_vec = rows * vec_inter;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vec;
         idx += stride) {
        const int64_t r = idx / vec_inter;
        const int64_t v = idx % vec_inter;
        const int64_t g_off = (r * 2 * inter) + (v << 3);
        const int64_t u_off = g_off + inter;
        uint4 gv = *reinterpret_cast<const uint4*>(gu_ptr + g_off);
        uint4 uv = *reinterpret_cast<const uint4*>(gu_ptr + u_off);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 gf = __bfloat1622float2(gp[j]);
            float2 uf = __bfloat1622float2(up[j]);
            float ax = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
            float ay = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
            op[j] = __floats2bfloat162_rn(ax, ay);
        }
        *reinterpret_cast<uint4*>(out_ptr + r * inter + (v << 3)) = ov;
    }
}

__global__ void ergo_quant_fp8_rowwise_h8192_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    __nv_fp8_e4m3* __restrict__ out_q,
    float* __restrict__ out_scale
) {
    constexpr int THREADS = 512;
    __shared__ float smem[32];
    const int64_t row = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = wid * 512 + lane * 8;
    const int c1 = wid * 512 + 256 + lane * 8;
    const int64_t rbase = row * 8192;

    float v0[8], v1[8];
    uint4 b0 = *reinterpret_cast<const uint4*>(x_ptr + rbase + c0);
    uint4 b1 = *reinterpret_cast<const uint4*>(x_ptr + rbase + c1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b1);
    float amax = 1.0e-6f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        v0[j * 2] = f0.x; v0[j * 2 + 1] = f0.y;
        v1[j * 2] = f1.x; v1[j * 2 + 1] = f1.y;
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if (lane == 0) smem[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < (THREADS >> 5)) ? smem[lane] : 1.0e-6f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (lane == 0) smem[0] = m;
    }
    __syncthreads();
    const float row_amax = smem[0];
    const float scale = row_amax * (1.0f / 448.0f);
    const float inv = 448.0f / row_amax;
    if (threadIdx.x == 0) out_scale[row] = scale;

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int col = (sub == 0) ? c0 : c1;
        const float* v = (sub == 0) ? v0 : v1;
        uint2 qv;
        uint8_t* qp = reinterpret_cast<uint8_t*>(&qv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float val = fminf(448.0f, fmaxf(-448.0f, v[j] * inv));
            __nv_fp8_e4m3 f8(val);
            qp[j] = *reinterpret_cast<uint8_t*>(&f8);
        }
        *reinterpret_cast<uint2*>(out_q + rbase + col) = qv;
    }
}

// Single-pass warp-coalesced H=8192 BF16 RMSNorm + dynamic per-row FP8-E4M3 quantization (for DSpark L0).
// Uses zero-SMEM 4-shfl FP8 pack for 16B coalesced uint4 stores (eliminates separate BF16 norm + quant round-trip).
__global__ __launch_bounds__(512, 2) void ergo_rms_norm_fp8_h8192_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float* __restrict__ norm_w,
    __nv_fp8_e4m3* __restrict__ out_q,
    float* __restrict__ out_scale,
    float eps
) {
    constexpr int THREADS = 512;
    __shared__ float smem[32];
    const int64_t row = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = wid * 512 + lane * 8;
    const int c1 = wid * 512 + 256 + lane * 8;
    const int64_t rbase = row * 8192;

    uint4 x0 = *reinterpret_cast<const uint4*>(x_ptr + rbase + c0);
    uint4 x1 = *reinterpret_cast<const uint4*>(x_ptr + rbase + c1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

    float v0[8], v1[8];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f0 = __bfloat1622float2(p0[j]);
        float2 f1 = __bfloat1622float2(p1[j]);
        v0[j * 2] = f0.x; v0[j * 2 + 1] = f0.y;
        v1[j * 2] = f1.x; v1[j * 2 + 1] = f1.y;
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    const float rrms = rsqrtf(block_sum<THREADS>(ss, smem) * (1.0f / 8192.0f) + eps);

    float local_amax = 1.0e-6f;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int col = (sub == 0) ? c0 : c1;
        float* v = (sub == 0) ? v0 : v1;
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w + col);
        float4 nw0 = nw4[0], nw1 = nw4[1];
        v[0] *= rrms * nw0.x; v[1] *= rrms * nw0.y;
        v[2] *= rrms * nw0.z; v[3] *= rrms * nw0.w;
        v[4] *= rrms * nw1.x; v[5] *= rrms * nw1.y;
        v[6] *= rrms * nw1.z; v[7] *= rrms * nw1.w;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            local_amax = fmaxf(local_amax, fabsf(v[j]));
        }
    }
    const float row_amax = fmaxf(1.0e-6f, block_max<THREADS>(local_amax, smem));
    const float scale = row_amax * (1.0f / 448.0f);
    float inv;
    asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(448.0f), "f"(row_amax));
    if (threadIdx.x == 0) out_scale[row] = scale;

    uint2 q0, q1;
    uint16_t* qp0 = reinterpret_cast<uint16_t*>(&q0);
    uint16_t* qp1 = reinterpret_cast<uint16_t*>(&q1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        qp0[j] = __nv_cvt_float2_to_fp8x2(make_float2(v0[j * 2] * inv, v0[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        qp1[j] = __nv_cvt_float2_to_fp8x2(make_float2(v1[j * 2] * inv, v1[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
    }
    const int src_lo = (lane & 15) * 2;
    const int src_hi = src_lo + 1;
    const uint32_t a0 = __shfl_sync(0xffffffffu, q0.x, src_lo);
    const uint32_t a1 = __shfl_sync(0xffffffffu, q0.y, src_lo);
    const uint32_t a2 = __shfl_sync(0xffffffffu, q0.x, src_hi);
    const uint32_t a3 = __shfl_sync(0xffffffffu, q0.y, src_hi);
    const uint32_t b0 = __shfl_sync(0xffffffffu, q1.x, src_lo);
    const uint32_t b1 = __shfl_sync(0xffffffffu, q1.y, src_lo);
    const uint32_t b2 = __shfl_sync(0xffffffffu, q1.x, src_hi);
    const uint32_t b3 = __shfl_sync(0xffffffffu, q1.y, src_hi);
    const uint4 qv = (lane < 16) ? make_uint4(a0, a1, a2, a3) : make_uint4(b0, b1, b2, b3);
    *reinterpret_cast<uint4*>(out_q + rbase + wid * 512 + lane * 16) = qv;
}

// Zero-SMEM 9-warp fused QK-Norm + NeoX RoPE with direct cos_table/sin_table lookup for DSpark (Hq=8, Hkv=1, D=128).
// Accepts strided Q/K directly from qkv.split() and eliminates clamp + 2x index_select + Triton launch overhead.
__global__ __launch_bounds__(288, 4) void ergo_dspark_qk_norm_rope_neox_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const float* __restrict__ qw,
    const float* __restrict__ kw,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int64_t* __restrict__ flat_pos,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    int64_t q_stride_m,
    int64_t k_stride_m,
    int64_t max_pos_idx,
    float eps
) {
    const int64_t tok = blockIdx.x;
    const int wid = threadIdx.x >> 5;   // 0..7 = Q heads, 8 = K head
    const int lane = threadIdx.x & 31;  // 0..31 -> pairs (lane*2, lane*2+1) & (+64)
    const int c0 = lane * 2;
    const int c1 = 64 + lane * 2;

    const __nv_bfloat16* src = (wid < 8)
        ? (q_in + tok * q_stride_m + wid * 128)
        : (k_in + tok * k_stride_m);
    const float* w_ptr = (wid < 8) ? qw : kw;
    __nv_bfloat16* dst = (wid < 8)
        ? (q_out + (tok * 8 + wid) * 128)
        : (k_out + tok * 128);

    const __nv_bfloat162 x0_b = *reinterpret_cast<const __nv_bfloat162*>(src + c0);
    const __nv_bfloat162 x1_b = *reinterpret_cast<const __nv_bfloat162*>(src + c1);
    const float2 x0 = __bfloat1622float2(x0_b);
    const float2 x1 = __bfloat1622float2(x1_b);

    float ss = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;
    ss = warp_sum(ss);
    const float rrms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float2 w0 = *reinterpret_cast<const float2*>(w_ptr + c0);
    const float2 w1 = *reinterpret_cast<const float2*>(w_ptr + c1);
    // Match Triton qk_norm_rope exact BF16 intermediate rounding before NeoX RoPE.
    const float2 f0 = __bfloat1622float2(__floats2bfloat162_rn(x0.x * rrms * w0.x, x0.y * rrms * w0.y));
    const float2 f1 = __bfloat1622float2(__floats2bfloat162_rn(x1.x * rrms * w1.x, x1.y * rrms * w1.y));

    int64_t pos = flat_pos[tok];
    if (pos < 0) pos = 0;
    if (pos > max_pos_idx) pos = max_pos_idx;
    const int64_t cs_base = pos * 64 + c0;
    const float2 cs = *reinterpret_cast<const float2*>(cos_table + cs_base);
    const float2 sn = *reinterpret_cast<const float2*>(sin_table + cs_base);

    const __nv_bfloat162 r0 = __floats2bfloat162_rn(f0.x * cs.x - f1.x * sn.x, f0.y * cs.y - f1.y * sn.y);
    const __nv_bfloat162 r1 = __floats2bfloat162_rn(f0.x * sn.x + f1.x * cs.x, f0.y * sn.y + f1.y * cs.y);
    *reinterpret_cast<__nv_bfloat162*>(dst + c0) = r0;
    *reinterpret_cast<__nv_bfloat162*>(dst + c1) = r1;
}

// Persistent 1-kernel NVLS Twoshot AR + local BF16 residual_add + H=8192 RMSNorm (for DSpark 5 layers).
// Stores residual locally (uc) because each rank only reads its own [tok0..tok0+valid_n] shard on the next layer.
// When FP8_OUT=true, quantizes normalized output to row-wise E4M3 in registers and broadcasts 2x-smaller FP8
// via 100% warp-coalesced multimem.st.v4.b32 (eliminating standalone quant_fp8_rowwise + halving NVLink traffic!).
template <bool SKIP_ENTRY_BARRIER = false, bool HAS_RES = true, bool FP8_OUT = false>
__global__ __launch_bounds__(512, 2) void ergo_nvls_ar_res_norm_h8192_kernel(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world,
    const __nv_bfloat16* __restrict__ res_in,
    const __nv_bfloat16* __restrict__ br_mc,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ res_out_uc,
    void* __restrict__ norm_out_mc,
    float* __restrict__ norm_sc_mc,
    int64_t tok0,
    int64_t valid_n,
    float eps
) {
    constexpr int THREADS = 512;
    __shared__ float smem[32];
    if constexpr (!SKIP_ENTRY_BARRIER) {
        nvls_grid_entry_barrier(uc_flag, mc_flag, gen_ptr, world);
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = wid * 512 + lane * 8;
    const int c1 = wid * 512 + 256 + lane * 8;

    for (int64_t loc_r = blockIdx.x; loc_r < valid_n; loc_r += gridDim.x) {
        const int64_t g_row = tok0 + loc_r;
        const int64_t gbase = g_row * 8192;

        float v0[8], v1[8];
        uint4 b0 = nvls_ld_reduce_bf16x8(br_mc + gbase + c0);
        uint4 b1 = nvls_ld_reduce_bf16x8(br_mc + gbase + c1);
        const __nv_bfloat162* pb0 = reinterpret_cast<const __nv_bfloat162*>(&b0);
        const __nv_bfloat162* pb1 = reinterpret_cast<const __nv_bfloat162*>(&b1);

        float ss = 0.0f;
        if constexpr (HAS_RES) {
            uint4 r0 = *reinterpret_cast<const uint4*>(res_in + gbase + c0);
            uint4 r1 = *reinterpret_cast<const uint4*>(res_in + gbase + c1);
            const __nv_bfloat162* pr0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* pr1 = reinterpret_cast<const __nv_bfloat162*>(&r1);

            uint4 or0, or1;
            __nv_bfloat162* po0 = reinterpret_cast<__nv_bfloat162*>(&or0);
            __nv_bfloat162* po1 = reinterpret_cast<__nv_bfloat162*>(&or1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fb0 = __bfloat1622float2(pb0[j]);
                float2 fb1 = __bfloat1622float2(pb1[j]);
                float2 fr0 = __bfloat1622float2(pr0[j]);
                float2 fr1 = __bfloat1622float2(pr1[j]);
                __nv_bfloat162 s0 = __floats2bfloat162_rn(fr0.x + fb0.x, fr0.y + fb0.y);
                __nv_bfloat162 s1 = __floats2bfloat162_rn(fr1.x + fb1.x, fr1.y + fb1.y);
                po0[j] = s0;
                po1[j] = s1;
                float2 sf0 = __bfloat1622float2(s0);
                float2 sf1 = __bfloat1622float2(s1);
                v0[j * 2] = sf0.x; v0[j * 2 + 1] = sf0.y;
                v1[j * 2] = sf1.x; v1[j * 2 + 1] = sf1.y;
                ss += sf0.x * sf0.x + sf0.y * sf0.y + sf1.x * sf1.x + sf1.y * sf1.y;
            }
            *reinterpret_cast<uint4*>(res_out_uc + gbase + c0) = or0;
            *reinterpret_cast<uint4*>(res_out_uc + gbase + c1) = or1;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fb0 = __bfloat1622float2(pb0[j]);
                float2 fb1 = __bfloat1622float2(pb1[j]);
                v0[j * 2] = fb0.x; v0[j * 2 + 1] = fb0.y;
                v1[j * 2] = fb1.x; v1[j * 2 + 1] = fb1.y;
                ss += fb0.x * fb0.x + fb0.y * fb0.y + fb1.x * fb1.x + fb1.y * fb1.y;
            }
        }

        const float rrms = rsqrtf(block_sum<THREADS>(ss, smem) * (1.0f / 8192.0f) + eps);
        if constexpr (FP8_OUT) {
            float local_amax = 1.0e-6f;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int col = (sub == 0) ? c0 : c1;
                float* v = (sub == 0) ? v0 : v1;
                const float4* nw4 = reinterpret_cast<const float4*>(norm_w + col);
                float4 nw0 = nw4[0], nw1 = nw4[1];
                v[0] *= rrms * nw0.x; v[1] *= rrms * nw0.y;
                v[2] *= rrms * nw0.z; v[3] *= rrms * nw0.w;
                v[4] *= rrms * nw1.x; v[5] *= rrms * nw1.y;
                v[6] *= rrms * nw1.z; v[7] *= rrms * nw1.w;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    local_amax = fmaxf(local_amax, fabsf(v[j]));
                }
            }
            const float row_amax = fmaxf(1.0e-6f, block_max<THREADS>(local_amax, smem));
            const float scale = row_amax * (1.0f / 448.0f);
            float inv;
            asm("div.full.f32 %0, %1, %2;" : "=f"(inv) : "f"(448.0f), "f"(row_amax));

            uint2 q0, q1;
            uint16_t* q0p = reinterpret_cast<uint16_t*>(&q0);
            uint16_t* q1p = reinterpret_cast<uint16_t*>(&q1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                q0p[j] = __nv_cvt_float2_to_fp8x2(make_float2(v0[j * 2] * inv, v0[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                q1p[j] = __nv_cvt_float2_to_fp8x2(make_float2(v1[j * 2] * inv, v1[j * 2 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
            }
            // Zero-SMEM warp shuffle pack: 32 lanes x (q0: 8B, q1: 8B) -> 32 lanes x 16B contiguous uint4.
            const int src_lo = (lane & 15) * 2;
            const int src_hi = src_lo + 1;
            const uint32_t a0 = __shfl_sync(0xffffffffu, q0.x, src_lo);
            const uint32_t a1 = __shfl_sync(0xffffffffu, q0.y, src_lo);
            const uint32_t a2 = __shfl_sync(0xffffffffu, q0.x, src_hi);
            const uint32_t a3 = __shfl_sync(0xffffffffu, q0.y, src_hi);
            const uint32_t b0 = __shfl_sync(0xffffffffu, q1.x, src_lo);
            const uint32_t b1 = __shfl_sync(0xffffffffu, q1.y, src_lo);
            const uint32_t b2 = __shfl_sync(0xffffffffu, q1.x, src_hi);
            const uint32_t b3 = __shfl_sync(0xffffffffu, q1.y, src_hi);
            const uint4 qv = (lane < 16) ? make_uint4(a0, a1, a2, a3) : make_uint4(b0, b1, b2, b3);
            auto* dst_fp8 = reinterpret_cast<uint8_t*>(norm_out_mc);
            nvls_st_v4(dst_fp8 + gbase + wid * 512 + lane * 16, qv);
            if (threadIdx.x == 0) {
                nvls_st_f32(norm_sc_mc + g_row, scale);
            }
        } else {
            auto* dst_bf16 = reinterpret_cast<__nv_bfloat16*>(norm_out_mc);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int col = (sub == 0) ? c0 : c1;
                const float* v = (sub == 0) ? v0 : v1;
                const float4* nw4 = reinterpret_cast<const float4*>(norm_w + col);
                float4 nw0 = nw4[0], nw1 = nw4[1];
                uint4 ov;
                __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
                o2[0] = __floats2bfloat162_rn(v[0] * rrms * nw0.x, v[1] * rrms * nw0.y);
                o2[1] = __floats2bfloat162_rn(v[2] * rrms * nw0.z, v[3] * rrms * nw0.w);
                o2[2] = __floats2bfloat162_rn(v[4] * rrms * nw1.x, v[5] * rrms * nw1.y);
                o2[3] = __floats2bfloat162_rn(v[6] * rrms * nw1.z, v[7] * rrms * nw1.w);
                nvls_st_v4(dst_bf16 + gbase + col, ov);
            }
        }
    }

    nvls_grid_exit_barrier(uc_flag, mc_flag, gen_ptr, world);
}

// Vectorized 1-pass row-wise argmax over [M, local_v] BF16 -> (local_vals [M] FP32, local_gidx [M] int32).
// Exact lowest-index tie-breaking matching PyTorch argmax. Uses branchless ordered uint32 keys +
// hardware redux.sync.max.u32 when local_v <= 32768 (100% bit-exact, ~2x faster on SM103).
__global__ __launch_bounds__(256, 4) void ergo_local_argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_gidx,
    int64_t local_v,
    int32_t vocab_offset
) {
    constexpr int THREADS = 256;
    const int64_t row = blockIdx.x;
    const __nv_bfloat16* row_ptr = logits + row * local_v;
    const int64_t nvec = local_v >> 3;  // uint4 = 8 bf16
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (local_v <= 32768 && (local_v & 7) == 0) {
        __shared__ uint32_t s_key[8];
        uint32_t best_key = 0u;
        for (int64_t v = threadIdx.x; v < nvec; v += THREADS) {
            const uint4 pack = *reinterpret_cast<const uint4*>(row_ptr + (v << 3));
            const uint16_t* h = reinterpret_cast<const uint16_t*>(&pack);
            const uint32_t base = static_cast<uint32_t>(v << 3);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t bits = static_cast<uint32_t>(h[j]);
                if (bits == 0x8000u) bits = 0u;  // -0.0 == +0.0, lower index wins
                uint32_t ordered = (bits & 0x8000u) ? (bits ^ 0xFFFFu) : (bits ^ 0x8000u);
                if ((bits & 0x7FFFu) > 0x7F80u) ordered = 0xFFFFu;  // NaN matches PyTorch max
                const uint32_t key = (ordered << 16) | (32767u - (base + static_cast<uint32_t>(j)));
                if (key > best_key) best_key = key;
            }
        }
        best_key = __reduce_max_sync(0xffffffffu, best_key);
        if (lane == 0) s_key[wid] = best_key;
        __syncthreads();
        if (wid == 0) {
            uint32_t wk = (lane < 8) ? s_key[lane] : 0u;
            wk = __reduce_max_sync(0xffffffffu, wk);
            if (lane == 0) {
                const int32_t best_col = 32767 - static_cast<int32_t>(wk & 0xFFFFu);
                out_vals[row] = __bfloat162float(row_ptr[best_col]);
                out_gidx[row] = vocab_offset + best_col;
            }
        }
        return;
    }

    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    float best_v = -1.0e38f;
    int32_t best_id = 0x7fffffff;

    for (int64_t v = threadIdx.x; v < nvec; v += THREADS) {
        uint4 pack = *reinterpret_cast<const uint4*>(row_ptr + (v << 3));
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&pack);
        const int32_t base = static_cast<int32_t>(v << 3);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            const int32_t i0 = base + (j << 1);
            const int32_t i1 = i0 + 1;
            if (f.x > best_v || (f.x == best_v && i0 < best_id)) {
                best_v = f.x;
                best_id = i0;
            }
            if (f.y > best_v || (f.y == best_v && i1 < best_id)) {
                best_v = f.y;
                best_id = i1;
            }
        }
    }
    const int64_t tail_start = nvec << 3;
    for (int64_t c = tail_start + threadIdx.x; c < local_v; c += THREADS) {
        float fv = __bfloat162float(row_ptr[c]);
        const int32_t ci = static_cast<int32_t>(c);
        if (fv > best_v || (fv == best_v && ci < best_id)) {
            best_v = fv;
            best_id = ci;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, off);
        if (ov > best_v || (ov == best_v && oid < best_id)) {
            best_v = ov;
            best_id = oid;
        }
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_id;
    }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -1.0e38f;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oid = __shfl_xor_sync(0xffffffffu, wi, off);
            if (ov > wv || (ov == wv && oid < wi)) {
                wv = ov;
                wi = oid;
            }
        }
        if (lane == 0) {
            out_vals[row] = wv;
            out_gidx[row] = vocab_offset + wi;
        }
    }
}

// Single-CTA 1-kernel hardware NVLS 8-byte (max_val, global_idx) TP Argmax (replaces NCCL all_gather!).
__global__ void ergo_nvls_tp_argmax_kernel(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world,
    uint32_t rank,
    const float* __restrict__ local_vals,
    const int32_t* __restrict__ local_gidx,
    uint2* __restrict__ ag_uc,
    uint2* __restrict__ ag_mc,
    int64_t* __restrict__ out_tok,
    int64_t m,
    int64_t max_ag_m
) {
    // Ping-pong 2 slots using L2-coherent gen_ptr[0] & 1 so zero entry barrier needed.
    uint32_t g0 = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g0) : "l"(gen_ptr) : "memory");
#endif
    const uint32_t ping = g0 & 1u;
    const int64_t slot_stride = static_cast<int64_t>(world) * max_ag_m;
    uint2* my_mc = ag_mc + ping * slot_stride + static_cast<int64_t>(rank) * m;
    const uint2* base_uc = ag_uc + ping * slot_stride;

    for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
        uint2 pair;
        pair.x = __float_as_uint(local_vals[i]);
        pair.y = static_cast<uint32_t>(local_gidx[i]);
        nvls_st_v2_u32(my_mc + i, pair);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.sc.sys;" ::: "memory");
        nvls_single_leader_barrier(uc_flag, mc_flag, gen_ptr, world);
    }
    __syncthreads();
    for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
        float best_v = -1.0e38f;
        int32_t best_id = 0x7fffffff;
        for (uint32_t r = 0; r < world; ++r) {
            uint2 p = base_uc[static_cast<int64_t>(r) * m + i];
            float v = __uint_as_float(p.x);
            int32_t id = static_cast<int32_t>(p.y);
            if (r == 0 || v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        out_tok[i] = static_cast<int64_t>(best_id);
    }
}

// Single-CTA 16-warp PDL fused partial-tile reduction [m, tiles] + hardware NVLS TP Argmax.
// Eliminates 8x _dspark_markov_finish_sm103 Triton launches + 8x HBM roundtrips per step for small B<=16.
__global__ void ergo_nvls_tp_argmax_partial_kernel(
    uint32_t* __restrict__ uc_flag,
    uint32_t* __restrict__ mc_flag,
    uint32_t* __restrict__ gen_ptr,
    uint32_t world,
    uint32_t rank,
    const float* __restrict__ partial_vals,
    const int32_t* __restrict__ partial_idx,
    int32_t vocab_offset,
    int64_t tiles,
    uint2* __restrict__ ag_uc,
    uint2* __restrict__ ag_mc,
    int64_t* __restrict__ out_tok,
    int64_t m,
    int64_t max_ag_m
) {
    uint32_t g0 = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(g0) : "l"(gen_ptr) : "memory");
#endif
    const uint32_t ping = g0 & 1u;
    const int64_t slot_stride = static_cast<int64_t>(world) * max_ag_m;
    uint2* my_mc = ag_mc + ping * slot_stride + static_cast<int64_t>(rank) * m;
    const uint2* base_uc = ag_uc + ping * slot_stride;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;

    pdl_wait();

    for (int64_t row = wid; row < m; row += num_warps) {
        const float* pv_row = partial_vals + row * tiles;
        const int32_t* pi_row = partial_idx + row * tiles;
        float best_v = -1.0e38f;
        int32_t best_id = 0x7fffffff;
        for (int64_t t = lane; t < tiles; t += 32) {
            const float v = pv_row[t];
            const int32_t id = pi_row[t];
            if (v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (ov > best_v || (ov == best_v && oid < best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        if (lane == 0) {
            uint2 pair;
            pair.x = __float_as_uint(best_v);
            pair.y = static_cast<uint32_t>(best_id + vocab_offset);
            nvls_st_v2_u32(my_mc + row, pair);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("fence.sc.sys;" ::: "memory");
        nvls_single_leader_barrier(uc_flag, mc_flag, gen_ptr, world);
    }
    __syncthreads();
    for (int64_t i = threadIdx.x; i < m; i += blockDim.x) {
        float best_v = -1.0e38f;
        int32_t best_id = 0x7fffffff;
        for (uint32_t r = 0; r < world; ++r) {
            const uint2 p = base_uc[static_cast<int64_t>(r) * m + i];
            const float v = __uint_as_float(p.x);
            const int32_t id = static_cast<int32_t>(p.y);
            if (r == 0 || v > best_v || (v == best_v && id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        out_tok[i] = static_cast<int64_t>(best_id);
    }
}

// ============================================================================
// POSIX SCM_RIGHTS Unix-socket FD exchange helpers for isolated-GPU NVLS setup
// ============================================================================
bool send_fd_over_sock(int sock, int fd) {
    struct msghdr msg {};
    char buf[1] = {'F'};
    struct iovec iov {buf, sizeof(buf)};
    char cbuf[CMSG_SPACE(sizeof(int))];
    std::memset(cbuf, 0, sizeof(cbuf));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);
    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(int));
    return sendmsg(sock, &msg, 0) >= 0;
}

int recv_fd_over_sock(int sock) {
    struct msghdr msg {};
    char buf[1] = {0};
    struct iovec iov {buf, sizeof(buf)};
    char cbuf[CMSG_SPACE(sizeof(int))];
    std::memset(cbuf, 0, sizeof(cbuf));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);
    if (recvmsg(sock, &msg, 0) < 0) return -1;
    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) return -1;
    int fd = -1;
    std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(int));
    return fd;
}

size_t gcd_size(size_t a, size_t b) {
    while (b != 0) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}

size_t lcm_size(size_t a, size_t b) {
    return (a / gcd_size(a, b)) * b;
}

}  // namespace

// ============================================================================
// Isolated-GPU CUDA Driver API NVLS Multicast buffer create / destroy / wrap
// ============================================================================
std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t> create_nvls_buf(
    int rank, int world, int64_t req_bytes, const std::string& sock_path
) {
    const auto fail = std::make_tuple<int64_t, int64_t, int64_t, int64_t, int64_t>(0, 0, 0, 0, 0);
    if (world <= 1 || req_bytes <= 0) return fail;
    if (cuInit(0) != CUDA_SUCCESS) return fail;

    CUdevice dev = 0;
    if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
        if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return fail;
    }
    int mc_supported = 0;
    if (cuDeviceGetAttribute(&mc_supported, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev) != CUDA_SUCCESS ||
        mc_supported == 0) {
        return fail;
    }

    CUmemAllocationProp phys_prop {};
    phys_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    phys_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    phys_prop.location.id = dev;
    phys_prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

    size_t phys_gran = 0;
    if (cuMemGetAllocationGranularity(&phys_gran, &phys_prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
        return fail;
    }

    CUmulticastObjectProp mc_prop {};
    mc_prop.numDevices = static_cast<unsigned int>(world);
    mc_prop.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    mc_prop.flags = 0;
    mc_prop.size = static_cast<size_t>(req_bytes);

    size_t mc_gran = 0;
    if (cuMulticastGetGranularity(&mc_gran, &mc_prop, CU_MULTICAST_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) {
        if (cuMulticastGetGranularity(&mc_gran, &mc_prop, CU_MULTICAST_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
            return fail;
        }
    }
    const size_t gran = lcm_size(phys_gran, mc_gran);
    const size_t alloc_bytes = ((static_cast<size_t>(req_bytes) + gran - 1) / gran) * gran;
    mc_prop.size = alloc_bytes;

    CUmemGenericAllocationHandle mc_hdl = 0;
    if (rank == 0) {
        if (cuMulticastCreate(&mc_hdl, &mc_prop) != CUDA_SUCCESS) return fail;
        int mc_fd = -1;
        if (cuMemExportToShareableHandle(
                &mc_fd, mc_hdl, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) != CUDA_SUCCESS) {
            cuMemRelease(mc_hdl);
            return fail;
        }
        int srv = socket(AF_UNIX, SOCK_STREAM, 0);
        if (srv < 0) {
            close(mc_fd);
            cuMemRelease(mc_hdl);
            return fail;
        }
        struct sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
        unlink(addr.sun_path);
        if (bind(srv, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0 ||
            listen(srv, world) < 0) {
            close(srv);
            close(mc_fd);
            cuMemRelease(mc_hdl);
            return fail;
        }
        bool ok = true;
        for (int p = 1; p < world; ++p) {
            int cli = accept(srv, nullptr, nullptr);
            if (cli < 0 || !send_fd_over_sock(cli, mc_fd)) {
                ok = false;
            }
            if (cli >= 0) close(cli);
        }
        close(srv);
        unlink(addr.sun_path);
        close(mc_fd);
        if (!ok) {
            cuMemRelease(mc_hdl);
            return fail;
        }
    } else {
        int cli = socket(AF_UNIX, SOCK_STREAM, 0);
        if (cli < 0) return fail;
        struct sockaddr_un addr {};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
        bool connected = false;
        for (int retry = 0; retry < 400; ++retry) {
            if (connect(cli, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
                connected = true;
                break;
            }
            usleep(25000);
        }
        if (!connected) {
            close(cli);
            return fail;
        }
        int mc_fd = recv_fd_over_sock(cli);
        close(cli);
        if (mc_fd < 0) return fail;
        CUresult imp = cuMemImportFromShareableHandle(
            &mc_hdl,
            reinterpret_cast<void*>(static_cast<uintptr_t>(mc_fd)),
            CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        );
        close(mc_fd);
        if (imp != CUDA_SUCCESS) return fail;
    }

    if (cuMulticastAddDevice(mc_hdl, dev) != CUDA_SUCCESS) {
        cuMemRelease(mc_hdl);
        return fail;
    }

    CUmemGenericAllocationHandle phys_hdl = 0;
    if (cuMemCreate(&phys_hdl, alloc_bytes, &phys_prop, 0) != CUDA_SUCCESS) {
        cuMemRelease(mc_hdl);
        return fail;
    }
    if (cuMulticastBindMem(mc_hdl, 0, phys_hdl, 0, alloc_bytes, 0) != CUDA_SUCCESS) {
        cuMemRelease(phys_hdl);
        cuMemRelease(mc_hdl);
        return fail;
    }

    CUdeviceptr uc_ptr = 0, mc_ptr = 0;
    if (cuMemAddressReserve(&uc_ptr, alloc_bytes, gran, 0, 0) != CUDA_SUCCESS ||
        cuMemAddressReserve(&mc_ptr, alloc_bytes, gran, 0, 0) != CUDA_SUCCESS) {
        if (uc_ptr) cuMemAddressFree(uc_ptr, alloc_bytes);
        if (mc_ptr) cuMemAddressFree(mc_ptr, alloc_bytes);
        cuMulticastUnbind(mc_hdl, dev, 0, alloc_bytes);
        cuMemRelease(phys_hdl);
        cuMemRelease(mc_hdl);
        return fail;
    }

    CUmemAccessDesc access {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    if (cuMemMap(uc_ptr, alloc_bytes, 0, phys_hdl, 0) != CUDA_SUCCESS ||
        cuMemMap(mc_ptr, alloc_bytes, 0, mc_hdl, 0) != CUDA_SUCCESS ||
        cuMemSetAccess(uc_ptr, alloc_bytes, &access, 1) != CUDA_SUCCESS ||
        cuMemSetAccess(mc_ptr, alloc_bytes, &access, 1) != CUDA_SUCCESS) {
        cuMemUnmap(uc_ptr, alloc_bytes);
        cuMemUnmap(mc_ptr, alloc_bytes);
        cuMemAddressFree(uc_ptr, alloc_bytes);
        cuMemAddressFree(mc_ptr, alloc_bytes);
        cuMulticastUnbind(mc_hdl, dev, 0, alloc_bytes);
        cuMemRelease(phys_hdl);
        cuMemRelease(mc_hdl);
        return fail;
    }

    return std::make_tuple(
        static_cast<int64_t>(uc_ptr),
        static_cast<int64_t>(mc_ptr),
        static_cast<int64_t>(alloc_bytes),
        static_cast<int64_t>(phys_hdl),
        static_cast<int64_t>(mc_hdl)
    );
}

void destroy_nvls_buf(
    int64_t uc_ptr_i, int64_t mc_ptr_i, int64_t alloc_bytes_i, int64_t phys_hdl_i, int64_t mc_hdl_i
) {
    if (alloc_bytes_i <= 0) return;
    const size_t alloc_bytes = static_cast<size_t>(alloc_bytes_i);
    CUdevice dev = 0;
    bool has_dev = (cuCtxGetDevice(&dev) == CUDA_SUCCESS);
    if (uc_ptr_i != 0) {
        cuMemUnmap(static_cast<CUdeviceptr>(uc_ptr_i), alloc_bytes);
        cuMemAddressFree(static_cast<CUdeviceptr>(uc_ptr_i), alloc_bytes);
    }
    if (mc_ptr_i != 0) {
        cuMemUnmap(static_cast<CUdeviceptr>(mc_ptr_i), alloc_bytes);
        cuMemAddressFree(static_cast<CUdeviceptr>(mc_ptr_i), alloc_bytes);
    }
    if (mc_hdl_i != 0 && has_dev) {
        cuMulticastUnbind(static_cast<CUmemGenericAllocationHandle>(mc_hdl_i), dev, 0, alloc_bytes);
    }
    if (phys_hdl_i != 0) {
        cuMemRelease(static_cast<CUmemGenericAllocationHandle>(phys_hdl_i));
    }
    if (mc_hdl_i != 0) {
        cuMemRelease(static_cast<CUmemGenericAllocationHandle>(mc_hdl_i));
    }
}

torch::Tensor wrap_ptr_bf16(int64_t ptr, int64_t rows, int64_t cols) {
    int dev_idx = 0;
    cudaGetDevice(&dev_idx);
    auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, dev_idx);
    return torch::from_blob(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)), {rows, cols}, opts);
}

torch::Tensor wrap_ptr_fp8(int64_t ptr, int64_t rows, int64_t cols) {
    int dev_idx = 0;
    cudaGetDevice(&dev_idx);
    auto opts = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(torch::kCUDA, dev_idx);
    return torch::from_blob(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)), {rows, cols}, opts);
}

torch::Tensor wrap_ptr_f32(int64_t ptr, int64_t n) {
    int dev_idx = 0;
    cudaGetDevice(&dev_idx);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, dev_idx);
    return torch::from_blob(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)), {n}, opts);
}

// ============================================================================
// Standard single-GPU launchers
// ============================================================================
void launch_rn1_mega(
    torch::Tensor res, torch::Tensor br, torch::Tensor pw, torch::Tensor al, torch::Tensor be,
    torch::Tensor nw, torch::Tensor ores, torch::Tensor ox, torch::Tensor mxq, torch::Tensor mxsf,
    int64_t tok_lo, int64_t tok_hi, double eps
) {
    const int64_t t = res.size(0);
    if (t <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(res.device().index()).stream();
    ergo_rn1_h8192_kernel<true, true><<<static_cast<unsigned int>(t), 512, 0, stream>>>(
        res.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()),
        pw.data_ptr<float>(),
        al.data_ptr<float>(),
        be.data_ptr<float>(),
        nw.data_ptr<float>(),
        ores.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(ox.data_ptr()),
        reinterpret_cast<__nv_fp8_e4m3*>(mxq.data_ptr()),
        mxsf.data_ptr<uint8_t>(),
        tok_lo,
        tok_hi,
        static_cast<float>(eps)
    );
}

void launch_rn1_full(
    torch::Tensor res, torch::Tensor br, torch::Tensor pw, torch::Tensor al, torch::Tensor be,
    torch::Tensor nw, torch::Tensor ores, torch::Tensor ox, torch::Tensor oxq, torch::Tensor oxsf,
    double eps
) {
    const int64_t t = res.size(0);
    if (t <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(res.device().index()).stream();
    ergo_rn1_h8192_kernel<true, false><<<static_cast<unsigned int>(t), 512, 0, stream>>>(
        res.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()),
        pw.data_ptr<float>(),
        al.data_ptr<float>(),
        be.data_ptr<float>(),
        nw.data_ptr<float>(),
        ores.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(ox.data_ptr()),
        reinterpret_cast<__nv_fp8_e4m3*>(oxq.data_ptr()),
        oxsf.data_ptr<uint8_t>(),
        0,
        t,
        static_cast<float>(eps)
    );
}

void launch_rn1_plain(
    torch::Tensor res, torch::Tensor br, torch::Tensor pw, torch::Tensor al, torch::Tensor be,
    torch::Tensor nw, torch::Tensor ores, torch::Tensor ox, double eps
) {
    const int64_t t = res.size(0);
    if (t <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(res.device().index()).stream();
    ergo_rn1_h8192_kernel<false, false><<<static_cast<unsigned int>(t), 512, 0, stream>>>(
        res.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()),
        pw.data_ptr<float>(),
        al.data_ptr<float>(),
        be.data_ptr<float>(),
        nw.data_ptr<float>(),
        ores.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(ox.data_ptr()),
        nullptr,
        nullptr,
        0,
        0,
        static_cast<float>(eps)
    );
}

void launch_rn2(
    torch::Tensor res, torch::Tensor rt, torch::Tensor sh, torch::Tensor sw, torch::Tensor pw,
    torch::Tensor al, torch::Tensor be, torch::Tensor nw, torch::Tensor ores, torch::Tensor ox,
    double eps
) {
    const int64_t t = res.size(0);
    if (t <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(res.device().index()).stream();
    ergo_rn2_h8192_kernel<<<static_cast<unsigned int>(t), 512, 0, stream>>>(
        res.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(rt.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(sh.data_ptr()),
        sw.data_ptr<float>(),
        pw.data_ptr<float>(),
        al.data_ptr<float>(),
        be.data_ptr<float>(),
        nw.data_ptr<float>(),
        ores.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(ox.data_ptr()),
        static_cast<float>(eps)
    );
}

// ============================================================================
// Twoshot NVLS Hardware Multicast Launchers (Single-Launch In-Kernel Barriers!)
// ============================================================================
static inline unsigned int persistent_nvls_grid(int64_t n, unsigned int cap = 96u) {
    if (n <= 1) return 1u;
    return (n < static_cast<int64_t>(cap)) ? static_cast<unsigned int>(n) : cap;
}

void launch_twoshot_nvls_ar(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    int64_t mc_buf, int64_t numel, int rank
) {
    if (numel <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());

    const int64_t nvec = numel >> 3;
    const int64_t per = (nvec + world - 1) / world;
    const int64_t v_lo = static_cast<int64_t>(rank) * per;
    const int64_t v_hi = (v_lo + per < nvec) ? (v_lo + per) : nvec;
    const int64_t cnt = (v_lo < v_hi) ? (v_hi - v_lo) : 0;
    const unsigned int blocks = persistent_nvls_grid((cnt + 255) / 256, 96u);
    nvls_twoshot_ar_kernel<<<blocks, 256, 0, stream>>>(
        ucf, mcf, gp, static_cast<uint32_t>(world),
        reinterpret_cast<uint4*>(static_cast<uintptr_t>(mc_buf)), v_lo, v_hi
    );
}

void launch_twoshot_nvls_rn1_mega(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    torch::Tensor res_shard, int64_t br_mc,
    torch::Tensor pw, torch::Tensor al, torch::Tensor be, torch::Tensor nw,
    int64_t out_x_mc, torch::Tensor mxq, torch::Tensor mxsf,
    int64_t tok0, int64_t valid_n, double eps
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    const unsigned int blocks = persistent_nvls_grid(valid_n, 96u);

    ergo_twoshot_nvls_rn1_kernel<true, false, true><<<blocks, 512, 0, stream>>>(
        ucf, mcf, gp, static_cast<uint32_t>(world),
        res_shard.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
        pw.data_ptr<float>(),
        al.data_ptr<float>(),
        be.data_ptr<float>(),
        nw.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(out_x_mc)),
        nullptr,
        reinterpret_cast<__nv_fp8_e4m3*>(mxq.data_ptr()),
        mxsf.data_ptr<uint8_t>(),
        tok0,
        valid_n,
        static_cast<float>(eps)
    );
}

void launch_twoshot_nvls_rn1_plain(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    torch::Tensor res_shard, int64_t br_mc,
    torch::Tensor pw, torch::Tensor al, torch::Tensor be, torch::Tensor nw,
    int64_t out_x_mc, int64_t aux_mc, bool write_aux,
    int64_t tok0, int64_t valid_n, double eps,
    int64_t aux_peer_ptrs = 0, int aux_slot = -1
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    const auto* aux_pp = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(aux_peer_ptrs));
    const bool do_aux = write_aux && ((aux_pp != nullptr && aux_slot >= 0) || aux_mc != 0);
    const unsigned int blocks = persistent_nvls_grid(valid_n, 144u);

    if (valid_n > 144) {
        nvls_entry_barrier_kernel<<<1, 1, 0, stream>>>(ucf, mcf, gp, static_cast<uint32_t>(world));
        const unsigned int full_blocks = static_cast<unsigned int>(valid_n);
        if (do_aux) {
            ergo_twoshot_nvls_rn1_kernel<false, true, true, true><<<full_blocks, 512, 0, stream>>>(
                ucf, mcf, gp, static_cast<uint32_t>(world),
                res_shard.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
                pw.data_ptr<float>(),
                al.data_ptr<float>(),
                be.data_ptr<float>(),
                nw.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(out_x_mc)),
                reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_mc)),
                nullptr,
                nullptr,
                tok0,
                valid_n,
                static_cast<float>(eps),
                aux_pp,
                aux_slot
            );
        } else {
            ergo_twoshot_nvls_rn1_kernel<false, false, true, true><<<full_blocks, 512, 0, stream>>>(
                ucf, mcf, gp, static_cast<uint32_t>(world),
                res_shard.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
                pw.data_ptr<float>(),
                al.data_ptr<float>(),
                be.data_ptr<float>(),
                nw.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(out_x_mc)),
                nullptr,
                nullptr,
                nullptr,
                tok0,
                valid_n,
                static_cast<float>(eps)
            );
        }
        return;
    }

    if (do_aux) {
        ergo_twoshot_nvls_rn1_kernel<false, true, true><<<blocks, 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            res_shard.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
            pw.data_ptr<float>(),
            al.data_ptr<float>(),
            be.data_ptr<float>(),
            nw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(out_x_mc)),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_mc)),
            nullptr,
            nullptr,
            tok0,
            valid_n,
            static_cast<float>(eps),
            aux_pp,
            aux_slot
        );
    } else {
        ergo_twoshot_nvls_rn1_kernel<false, false, true><<<blocks, 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            res_shard.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
            pw.data_ptr<float>(),
            al.data_ptr<float>(),
            be.data_ptr<float>(),
            nw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(out_x_mc)),
            nullptr,
            nullptr,
            nullptr,
            tok0,
            valid_n,
            static_cast<float>(eps)
        );
    }
}

void launch_twoshot_nvls_rn2(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    torch::Tensor res_shard, torch::Tensor rt_local, int64_t sh_mc,
    torch::Tensor sw, torch::Tensor pw, torch::Tensor al, torch::Tensor be, torch::Tensor nw,
    int64_t out_x_mc, int64_t aux_mc, bool write_aux,
    int64_t tok0, int64_t valid_n, double eps,
    int64_t aux_peer_ptrs = 0, int aux_slot = -1
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    const auto* aux_pp = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(aux_peer_ptrs));
    const bool do_aux = write_aux && ((aux_pp != nullptr && aux_slot >= 0) || aux_mc != 0);
    const unsigned int blocks = persistent_nvls_grid(valid_n, 144u);

    if (do_aux) {
        ergo_twoshot_nvls_rn2_kernel<true, true><<<blocks, 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            res_shard.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(rt_local.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(sh_mc)),
            sw.data_ptr<float>(),
            pw.data_ptr<float>(),
            al.data_ptr<float>(),
            be.data_ptr<float>(),
            nw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(out_x_mc)),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_mc)),
            tok0,
            valid_n,
            static_cast<float>(eps),
            aux_pp,
            aux_slot
        );
    } else {
        ergo_twoshot_nvls_rn2_kernel<false, true><<<blocks, 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            res_shard.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(rt_local.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(sh_mc)),
            sw.data_ptr<float>(),
            pw.data_ptr<float>(),
            al.data_ptr<float>(),
            be.data_ptr<float>(),
            nw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(out_x_mc)),
            nullptr,
            tok0,
            valid_n,
            static_cast<float>(eps)
        );
    }
}

// 1-warp coalesced sigmoid + bias + deterministic Top-8 + renorm CUDA kernel for E=256 (8 experts/lane in regs)
__global__ void ergo_route_topk8_e256_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int64_t* __restrict__ out_idx,
    float* __restrict__ out_w,
    int64_t valid_t,
    float scale
) {
    const int64_t row = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= valid_t) {
        if (lane < 8) {
            out_idx[row * 8 + lane] = -1;
            out_w[row * 8 + lane] = 0.0f;
        }
        return;
    }
    float sc[8], wk[8];
    int eid[8];
    const float* lrow = logits + row * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        eid[i] = e;
        const float s = 1.0f / (1.0f + expf(-lrow[e]));
        sc[i] = s;
        wk[i] = s + bias[e];
    }
    int best_ids[8];
    float best_sc[8];
    float wsum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float lv = -1.0e38f;
        int le = 256;
        int li = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (wk[i] > lv || (wk[i] == lv && eid[i] < le)) {
                lv = wk[i];
                le = eid[i];
                li = i;
            }
        }
        float wv = lv;
        int we = le;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int oe = __shfl_xor_sync(0xffffffffu, we, off);
            if (ov > wv || (ov == wv && oe < we)) {
                wv = ov;
                we = oe;
            }
        }
        const float my_s = (le == we) ? sc[li] : 0.0f;
        const float win_s = warp_sum(my_s);
        if (le == we) wk[li] = -1.0e38f;
        best_ids[k] = we;
        best_sc[k] = win_s;
        wsum += win_s;
    }
    if (lane < 8) {
        out_idx[row * 8 + lane] = static_cast<int64_t>(best_ids[lane]);
        out_w[row * 8 + lane] = (best_sc[lane] / (wsum + 1.0e-20f)) * scale;
    }
}

void launch_dp_nvls_rn1_mega(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    torch::Tensor res_shard, int64_t br_mc,
    torch::Tensor pw, torch::Tensor al, torch::Tensor be, torch::Tensor nw,
    torch::Tensor out_x_local, torch::Tensor mxq, torch::Tensor mxsf,
    int64_t tok0, int64_t valid_n, double eps,
    c10::optional<torch::Tensor> out_sh_xq = c10::nullopt,
    c10::optional<torch::Tensor> out_sh_sx = c10::nullopt
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    __nv_fp8_e4m3* sh_xq_ptr = out_sh_xq.has_value()
        ? reinterpret_cast<__nv_fp8_e4m3*>(out_sh_xq->data_ptr())
        : nullptr;
    float* sh_sx_ptr = out_sh_sx.has_value() ? out_sh_sx->data_ptr<float>() : nullptr;
    if (valid_n > 144) {
        nvls_entry_barrier_kernel<<<1, 1, 0, stream>>>(ucf, mcf, gp, static_cast<uint32_t>(world));
        launch_pdl_kernel(
            ergo_twoshot_nvls_rn1_kernel<true, false, false, true>,
            persistent_nvls_grid(valid_n, 296u), 512u, stream,
            ucf, mcf, gp, static_cast<uint32_t>(world),
            res_shard.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
            pw.data_ptr<float>(),
            al.data_ptr<float>(),
            be.data_ptr<float>(),
            nw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out_x_local.data_ptr()),
            static_cast<__nv_bfloat16*>(nullptr),
            reinterpret_cast<__nv_fp8_e4m3*>(mxq.data_ptr()),
            mxsf.data_ptr<uint8_t>(),
            tok0,
            valid_n,
            static_cast<float>(eps),
            static_cast<const int64_t*>(nullptr),
            -1,
            sh_xq_ptr,
            sh_sx_ptr
        );
        return;
    }
    const unsigned int blocks = persistent_nvls_grid(valid_n, 144u);

    ergo_twoshot_nvls_rn1_kernel<true, false, false, false><<<blocks, 512, 0, stream>>>(
        ucf, mcf, gp, static_cast<uint32_t>(world),
        res_shard.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
        pw.data_ptr<float>(),
        al.data_ptr<float>(),
        be.data_ptr<float>(),
        nw.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_x_local.data_ptr()),
        nullptr,
        reinterpret_cast<__nv_fp8_e4m3*>(mxq.data_ptr()),
        mxsf.data_ptr<uint8_t>(),
        tok0,
        valid_n,
        static_cast<float>(eps),
        nullptr,
        -1,
        sh_xq_ptr,
        sh_sx_ptr
    );
}

void launch_dp_p2p_mxfp8_rn1_mega(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world, int rank,
    int64_t peer_fp8_ptrs, int64_t peer_sfd_ptrs,
    torch::Tensor res_shard,
    torch::Tensor pw, torch::Tensor al, torch::Tensor be, torch::Tensor nw,
    torch::Tensor out_x_local, torch::Tensor mxq, torch::Tensor mxsf,
    int64_t tok0, int64_t valid_n, double eps,
    c10::optional<torch::Tensor> out_sh_xq = c10::nullopt,
    c10::optional<torch::Tensor> out_sh_sx = c10::nullopt
) {
    if (valid_n <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    __nv_fp8_e4m3* sh_xq_ptr = out_sh_xq.has_value()
        ? reinterpret_cast<__nv_fp8_e4m3*>(out_sh_xq->data_ptr())
        : nullptr;
    float* sh_sx_ptr = out_sh_sx.has_value() ? out_sh_sx->data_ptr<float>() : nullptr;
    nvls_entry_barrier_kernel<<<1, 1, 0, stream>>>(ucf, mcf, gp, static_cast<uint32_t>(world));
    // 148 CTAs (1 CTA/SM) cuts NVSwitch queue contention at 8K/16K prefill (-5..-8 us/L),
    // while 296 CTAs (2 CTAs/SM) maximizes latency hiding for decode & 4K chunks.
    const unsigned int blocks = persistent_nvls_grid(valid_n, valid_n >= 1024 ? 148u : 296u);
    launch_pdl_kernel(
        ergo_p2p_mxfp8_rn1_mega_kernel,
        blocks, 512u, stream,
        reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(peer_fp8_ptrs)),
        reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(peer_sfd_ptrs)),
        rank,
        res_shard.data_ptr<float>(),
        pw.data_ptr<float>(),
        al.data_ptr<float>(),
        be.data_ptr<float>(),
        nw.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_x_local.data_ptr()),
        reinterpret_cast<__nv_fp8_e4m3*>(mxq.data_ptr()),
        mxsf.data_ptr<uint8_t>(),
        tok0,
        valid_n,
        static_cast<float>(eps),
        sh_xq_ptr,
        sh_sx_ptr
    );
}

void launch_dp_nvls_rn2(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    torch::Tensor res_shard, torch::Tensor rt_local, torch::Tensor sh_local,
    torch::Tensor sw, torch::Tensor pw, torch::Tensor al, torch::Tensor be, torch::Tensor nw,
    int64_t out_x_mc, int64_t aux_mc, bool write_aux,
    int64_t tok0, int64_t valid_n, double eps,
    int64_t aux_peer_ptrs = 0, int aux_slot = -1
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    const auto* aux_pp = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(aux_peer_ptrs));
    const bool do_aux = write_aux && ((aux_pp != nullptr && aux_slot >= 0) || aux_mc != 0);
    // Cap at 144 CTAs for decode (avoid multi-wave exit-fence contention at C=256), 296 CTAs (2/SM) for large prefill.
    const unsigned int blocks = persistent_nvls_grid(valid_n, valid_n >= 512 ? 296u : 144u);

    if (do_aux) {
        ergo_twoshot_nvls_rn2_kernel<true, false><<<blocks, 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            res_shard.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(rt_local.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(sh_local.data_ptr()),
            sw.data_ptr<float>(),
            pw.data_ptr<float>(),
            al.data_ptr<float>(),
            be.data_ptr<float>(),
            nw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(out_x_mc)),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_mc)),
            tok0,
            valid_n,
            static_cast<float>(eps),
            aux_pp,
            aux_slot
        );
    } else {
        ergo_twoshot_nvls_rn2_kernel<false, false><<<blocks, 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            res_shard.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(rt_local.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(sh_local.data_ptr()),
            sw.data_ptr<float>(),
            pw.data_ptr<float>(),
            al.data_ptr<float>(),
            be.data_ptr<float>(),
            nw.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(out_x_mc)),
            nullptr,
            tok0,
            valid_n,
            static_cast<float>(eps)
        );
    }
}

void launch_dp_nvls_rn2_fp8(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    torch::Tensor res_shard, torch::Tensor rt_local, torch::Tensor sh_local,
    torch::Tensor sw, torch::Tensor pw, torch::Tensor al, torch::Tensor be, torch::Tensor nw,
    int64_t out_x_fp8_mc, int64_t out_sc_mc, int64_t aux_mc, bool write_aux,
    int64_t tok0, int64_t valid_n, double eps,
    int64_t aux_peer_ptrs = 0, int aux_slot = -1
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    const auto* aux_pp = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(aux_peer_ptrs));
    const bool do_aux = write_aux && ((aux_pp != nullptr && aux_slot >= 0) || aux_mc != 0);
    const unsigned int blocks = persistent_nvls_grid(valid_n, valid_n >= 512 ? 296u : 144u);

    if (do_aux) {
        ergo_twoshot_nvls_rn2_fp8_kernel<true><<<blocks, 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            res_shard.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(rt_local.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(sh_local.data_ptr()),
            sw.data_ptr<float>(),
            pw.data_ptr<float>(),
            al.data_ptr<float>(),
            be.data_ptr<float>(),
            nw.data_ptr<float>(),
            reinterpret_cast<__nv_fp8_e4m3*>(static_cast<uintptr_t>(out_x_fp8_mc)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(out_sc_mc)),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_mc)),
            tok0,
            valid_n,
            static_cast<float>(eps),
            aux_pp,
            aux_slot
        );
    } else {
        ergo_twoshot_nvls_rn2_fp8_kernel<false><<<blocks, 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            res_shard.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(rt_local.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(sh_local.data_ptr()),
            sw.data_ptr<float>(),
            pw.data_ptr<float>(),
            al.data_ptr<float>(),
            be.data_ptr<float>(),
            nw.data_ptr<float>(),
            reinterpret_cast<__nv_fp8_e4m3*>(static_cast<uintptr_t>(out_x_fp8_mc)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(out_sc_mc)),
            nullptr,
            tok0,
            valid_n,
            static_cast<float>(eps)
        );
    }
}

void launch_megamoe_combine_dp_rn2(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    int64_t combine_ready_ptr, int64_t launch_epoch_ptr,
    int64_t topk_idx_ptr, int64_t topk_w_ptr, int64_t sum_sq_ptr,
    int64_t combine_tok_ptr, int64_t combine_sf_ptr,
    int64_t max_t_loc, bool use_fp8_combine,
    torch::Tensor res_shard, torch::Tensor sh_local,
    torch::Tensor sw, torch::Tensor pw, torch::Tensor al, torch::Tensor be, torch::Tensor nw,
    int64_t out_x_mc, int64_t aux_mc, bool write_aux,
    int64_t tok0, int64_t valid_n, double eps,
    int64_t aux_peer_ptrs = 0, int aux_slot = -1
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    auto* cr  = reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(combine_ready_ptr));
    auto* ep  = reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(launch_epoch_ptr));
    auto* ti  = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(topk_idx_ptr));
    auto* tw  = reinterpret_cast<const float*>(static_cast<uintptr_t>(topk_w_ptr));
    auto* sq  = reinterpret_cast<const float*>(static_cast<uintptr_t>(sum_sq_ptr));
    auto* ct  = reinterpret_cast<const void*>(static_cast<uintptr_t>(combine_tok_ptr));
    auto* cs  = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(combine_sf_ptr));
    auto* ox  = reinterpret_cast<void*>(static_cast<uintptr_t>(out_x_mc));
    const auto* aux_pp = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(aux_peer_ptrs));
    const bool do_aux = write_aux && ((aux_pp != nullptr && aux_slot >= 0) || aux_mc != 0);
    auto* ax  = (do_aux && aux_mc != 0) ? reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_mc)) : nullptr;
    const unsigned int blocks = persistent_nvls_grid(valid_n, 148u);
    const auto launch = [&](auto w_aux_tag, auto fp8_c_tag) {
        ergo_megamoe_combine_dp_rn2_kernel<decltype(w_aux_tag)::value, decltype(fp8_c_tag)::value, false>
            <<<blocks, 512, 0, stream>>>(
                ucf, mcf, gp, static_cast<uint32_t>(world),
                cr, ep, ti, tw, sq, ct, cs, max_t_loc,
                res_shard.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(sh_local.data_ptr()),
                sw.data_ptr<float>(), pw.data_ptr<float>(), al.data_ptr<float>(),
                be.data_ptr<float>(), nw.data_ptr<float>(),
                ox, nullptr, ax, tok0, valid_n, static_cast<float>(eps),
                aux_pp, aux_slot);
    };
    if (do_aux) {
        if (use_fp8_combine) launch(std::true_type{}, std::true_type{});
        else                 launch(std::true_type{}, std::false_type{});
    } else {
        if (use_fp8_combine) launch(std::false_type{}, std::true_type{});
        else                 launch(std::false_type{}, std::false_type{});
    }
}

void launch_megamoe_combine_dp_rn2_fp8(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    int64_t combine_ready_ptr, int64_t launch_epoch_ptr,
    int64_t topk_idx_ptr, int64_t topk_w_ptr, int64_t sum_sq_ptr,
    int64_t combine_tok_ptr, int64_t combine_sf_ptr,
    int64_t max_t_loc, bool use_fp8_combine,
    torch::Tensor res_shard, torch::Tensor sh_local,
    torch::Tensor sw, torch::Tensor pw, torch::Tensor al, torch::Tensor be, torch::Tensor nw,
    int64_t out_x_fp8_mc, int64_t out_sc_mc, int64_t aux_mc, bool write_aux,
    int64_t tok0, int64_t valid_n, double eps,
    int64_t aux_peer_ptrs = 0, int aux_slot = -1
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    auto* cr  = reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(combine_ready_ptr));
    auto* ep  = reinterpret_cast<const uint64_t*>(static_cast<uintptr_t>(launch_epoch_ptr));
    auto* ti  = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(topk_idx_ptr));
    auto* tw  = reinterpret_cast<const float*>(static_cast<uintptr_t>(topk_w_ptr));
    auto* sq  = reinterpret_cast<const float*>(static_cast<uintptr_t>(sum_sq_ptr));
    auto* ct  = reinterpret_cast<const void*>(static_cast<uintptr_t>(combine_tok_ptr));
    auto* cs  = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(combine_sf_ptr));
    auto* ox  = reinterpret_cast<void*>(static_cast<uintptr_t>(out_x_fp8_mc));
    auto* sc  = reinterpret_cast<float*>(static_cast<uintptr_t>(out_sc_mc));
    const auto* aux_pp = reinterpret_cast<const int64_t*>(static_cast<uintptr_t>(aux_peer_ptrs));
    const bool do_aux = write_aux && ((aux_pp != nullptr && aux_slot >= 0) || aux_mc != 0);
    auto* ax  = (do_aux && aux_mc != 0) ? reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(aux_mc)) : nullptr;
    const unsigned int blocks = persistent_nvls_grid(valid_n, 148u);
    const auto launch = [&](auto w_aux_tag, auto fp8_c_tag) {
        ergo_megamoe_combine_dp_rn2_kernel<decltype(w_aux_tag)::value, decltype(fp8_c_tag)::value, true>
            <<<blocks, 512, 0, stream>>>(
                ucf, mcf, gp, static_cast<uint32_t>(world),
                cr, ep, ti, tw, sq, ct, cs, max_t_loc,
                res_shard.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(sh_local.data_ptr()),
                sw.data_ptr<float>(), pw.data_ptr<float>(), al.data_ptr<float>(),
                be.data_ptr<float>(), nw.data_ptr<float>(),
                ox, sc, ax, tok0, valid_n, static_cast<float>(eps),
                aux_pp, aux_slot);
    };
    if (do_aux) {
        if (use_fp8_combine) launch(std::true_type{}, std::true_type{});
        else                 launch(std::true_type{}, std::false_type{});
    } else {
        if (use_fp8_combine) launch(std::false_type{}, std::true_type{});
        else                 launch(std::false_type{}, std::false_type{});
    }
}

void launch_dequant_fp8_rowwise_h8192(torch::Tensor x_q, torch::Tensor x_sc, torch::Tensor out_bf16) {
    const int64_t rows = x_q.size(0);
    if (rows <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_q.device().index()).stream();
    ergo_dequant_fp8_rowwise_h8192_kernel<<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(x_q.data_ptr()),
        x_sc.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr())
    );
}

void launch_silu_and_mul_bf16(torch::Tensor gate_up, torch::Tensor out) {
    const int64_t rows = gate_up.size(0);
    const int64_t inter = out.size(1);
    if (rows <= 0 || inter <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gate_up.device().index()).stream();
    const int64_t total_vec = rows * (inter >> 3);
    unsigned int blocks = static_cast<unsigned int>((total_vec + 255) / 256);
    if (blocks > 592u) blocks = 592u;
    ergo_silu_and_mul_bf16_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        rows,
        inter
    );
}

void launch_quant_fp8_rowwise_h8192(torch::Tensor x, torch::Tensor out_q, torch::Tensor out_scale) {
    const int64_t rows = x.size(0);
    if (rows <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    ergo_quant_fp8_rowwise_h8192_kernel<<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_fp8_e4m3*>(out_q.data_ptr()),
        out_scale.data_ptr<float>()
    );
}

void launch_nvls_ar_res_norm_h8192(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    torch::Tensor res_in, int64_t br_mc, torch::Tensor norm_w,
    int64_t res_out_mc, int64_t norm_out_mc,
    int64_t tok0, int64_t valid_n, double eps
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    if (valid_n > 144) {
        nvls_entry_barrier_kernel<<<1, 1, 0, stream>>>(ucf, mcf, gp, static_cast<uint32_t>(world));
        ergo_nvls_ar_res_norm_h8192_kernel<true, true, false><<<static_cast<unsigned int>(valid_n), 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            reinterpret_cast<const __nv_bfloat16*>(res_in.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
            norm_w.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(res_out_mc)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(norm_out_mc)),
            nullptr,
            tok0,
            valid_n,
            static_cast<float>(eps)
        );
        return;
    }
    const unsigned int blocks = persistent_nvls_grid(valid_n, 144u);
    ergo_nvls_ar_res_norm_h8192_kernel<false, true, false><<<blocks, 512, 0, stream>>>(
        ucf, mcf, gp, static_cast<uint32_t>(world),
        reinterpret_cast<const __nv_bfloat16*>(res_in.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
        norm_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(res_out_mc)),
        reinterpret_cast<void*>(static_cast<uintptr_t>(norm_out_mc)),
        nullptr,
        tok0,
        valid_n,
        static_cast<float>(eps)
    );
}

void launch_nvls_ar_res_norm_fp8_h8192(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    torch::Tensor res_in, int64_t br_mc, torch::Tensor norm_w,
    int64_t res_out_uc, int64_t norm_out_fp8_mc, int64_t norm_sc_mc,
    int64_t tok0, int64_t valid_n, double eps
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    if (valid_n > 512) {
        nvls_entry_barrier_kernel<<<1, 1, 0, stream>>>(ucf, mcf, gp, static_cast<uint32_t>(world));
        ergo_nvls_ar_res_norm_h8192_kernel<true, true, true><<<static_cast<unsigned int>(valid_n), 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            reinterpret_cast<const __nv_bfloat16*>(res_in.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
            norm_w.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(res_out_uc)),
            reinterpret_cast<void*>(static_cast<uintptr_t>(norm_out_fp8_mc)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(norm_sc_mc)),
            tok0,
            valid_n,
            static_cast<float>(eps)
        );
        return;
    }
    const unsigned int blocks = persistent_nvls_grid(valid_n, 148u);
    ergo_nvls_ar_res_norm_h8192_kernel<false, true, true><<<blocks, 512, 0, stream>>>(
        ucf, mcf, gp, static_cast<uint32_t>(world),
        reinterpret_cast<const __nv_bfloat16*>(res_in.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
        norm_w.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(static_cast<uintptr_t>(res_out_uc)),
        reinterpret_cast<void*>(static_cast<uintptr_t>(norm_out_fp8_mc)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(norm_sc_mc)),
        tok0,
        valid_n,
        static_cast<float>(eps)
    );
}

void launch_nvls_ar_norm_h8192(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    int64_t br_mc, torch::Tensor norm_w, int64_t norm_out_mc,
    int64_t tok0, int64_t valid_n, double eps
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    if (valid_n > 144) {
        nvls_entry_barrier_kernel<<<1, 1, 0, stream>>>(ucf, mcf, gp, static_cast<uint32_t>(world));
        ergo_nvls_ar_res_norm_h8192_kernel<true, false, false><<<static_cast<unsigned int>(valid_n), 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            nullptr,
            reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
            norm_w.data_ptr<float>(),
            nullptr,
            reinterpret_cast<void*>(static_cast<uintptr_t>(norm_out_mc)),
            nullptr,
            tok0,
            valid_n,
            static_cast<float>(eps)
        );
        return;
    }
    const unsigned int blocks = persistent_nvls_grid(valid_n, 144u);
    ergo_nvls_ar_res_norm_h8192_kernel<false, false, false><<<blocks, 512, 0, stream>>>(
        ucf, mcf, gp, static_cast<uint32_t>(world),
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
        norm_w.data_ptr<float>(),
        nullptr,
        reinterpret_cast<void*>(static_cast<uintptr_t>(norm_out_mc)),
        nullptr,
        tok0,
        valid_n,
        static_cast<float>(eps)
    );
}

void launch_nvls_ar_norm_fp8_h8192(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world,
    int64_t br_mc, torch::Tensor norm_w,
    int64_t norm_out_fp8_mc, int64_t norm_sc_mc,
    int64_t tok0, int64_t valid_n, double eps
) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    if (valid_n > 512) {
        nvls_entry_barrier_kernel<<<1, 1, 0, stream>>>(ucf, mcf, gp, static_cast<uint32_t>(world));
        ergo_nvls_ar_res_norm_h8192_kernel<true, false, true><<<static_cast<unsigned int>(valid_n), 512, 0, stream>>>(
            ucf, mcf, gp, static_cast<uint32_t>(world),
            nullptr,
            reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
            norm_w.data_ptr<float>(),
            nullptr,
            reinterpret_cast<void*>(static_cast<uintptr_t>(norm_out_fp8_mc)),
            reinterpret_cast<float*>(static_cast<uintptr_t>(norm_sc_mc)),
            tok0,
            valid_n,
            static_cast<float>(eps)
        );
        return;
    }
    const unsigned int blocks = persistent_nvls_grid(valid_n, 148u);
    ergo_nvls_ar_res_norm_h8192_kernel<false, false, true><<<blocks, 512, 0, stream>>>(
        ucf, mcf, gp, static_cast<uint32_t>(world),
        nullptr,
        reinterpret_cast<const __nv_bfloat16*>(static_cast<uintptr_t>(br_mc)),
        norm_w.data_ptr<float>(),
        nullptr,
        reinterpret_cast<void*>(static_cast<uintptr_t>(norm_out_fp8_mc)),
        reinterpret_cast<float*>(static_cast<uintptr_t>(norm_sc_mc)),
        tok0,
        valid_n,
        static_cast<float>(eps)
    );
}

void launch_rms_norm_fp8_h8192(
    torch::Tensor x, torch::Tensor norm_w,
    torch::Tensor out_q, torch::Tensor out_scale, double eps
) {
    const int64_t rows = x.size(0);
    if (rows <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    ergo_rms_norm_fp8_h8192_kernel<<<static_cast<unsigned int>(rows), 512, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        norm_w.data_ptr<float>(),
        reinterpret_cast<__nv_fp8_e4m3*>(out_q.data_ptr()),
        out_scale.data_ptr<float>(),
        static_cast<float>(eps)
    );
}

void launch_dspark_qk_norm_rope_neox(
    torch::Tensor q_in, torch::Tensor k_in,
    torch::Tensor qw, torch::Tensor kw,
    torch::Tensor cos_table, torch::Tensor sin_table,
    torch::Tensor flat_pos,
    torch::Tensor q_out, torch::Tensor k_out,
    double eps
) {
    const int64_t rows = q_in.size(0);
    if (rows <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q_in.device().index()).stream();
    ergo_dspark_qk_norm_rope_neox_kernel<<<static_cast<unsigned int>(rows), 288, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_in.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_in.data_ptr()),
        qw.data_ptr<float>(),
        kw.data_ptr<float>(),
        cos_table.data_ptr<float>(),
        sin_table.data_ptr<float>(),
        flat_pos.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
        q_in.stride(0),
        k_in.stride(0),
        cos_table.size(0) - 1,
        static_cast<float>(eps)
    );
}

void launch_nvls_tp_argmax(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world, int rank,
    torch::Tensor local_vals, torch::Tensor local_gidx,
    int64_t ag_uc, int64_t ag_mc, torch::Tensor out_tok, int64_t max_ag_m
) {
    const int64_t m = local_vals.size(0);
    if (m <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    ergo_nvls_tp_argmax_kernel<<<1, 256, 0, stream>>>(
        ucf, mcf, gp, static_cast<uint32_t>(world), static_cast<uint32_t>(rank),
        local_vals.data_ptr<float>(),
        local_gidx.data_ptr<int32_t>(),
        reinterpret_cast<uint2*>(static_cast<uintptr_t>(ag_uc)),
        reinterpret_cast<uint2*>(static_cast<uintptr_t>(ag_mc)),
        out_tok.data_ptr<int64_t>(),
        m,
        max_ag_m
    );
}

void launch_nvls_tp_argmax_partial(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world, int rank,
    torch::Tensor partial_vals, torch::Tensor partial_idx, int32_t vocab_offset,
    int64_t ag_uc, int64_t ag_mc, torch::Tensor out_tok, int64_t max_ag_m
) {
    const int64_t m = partial_vals.size(0);
    const int64_t tiles = partial_vals.size(1);
    if (m <= 0 || tiles <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    launch_pdl_kernel(
        ergo_nvls_tp_argmax_partial_kernel,
        1u, 512u, stream,
        ucf, mcf, gp, static_cast<uint32_t>(world), static_cast<uint32_t>(rank),
        partial_vals.data_ptr<float>(),
        partial_idx.data_ptr<int32_t>(),
        vocab_offset,
        tiles,
        reinterpret_cast<uint2*>(static_cast<uintptr_t>(ag_uc)),
        reinterpret_cast<uint2*>(static_cast<uintptr_t>(ag_mc)),
        out_tok.data_ptr<int64_t>(),
        m,
        max_ag_m
    );
}

void launch_nvls_tp_argmax_bf16(
    int64_t uc_flag, int64_t mc_flag, torch::Tensor gen, int world, int rank,
    torch::Tensor local_logits, int32_t vocab_offset,
    torch::Tensor tmp_vals, torch::Tensor tmp_gidx,
    int64_t ag_uc, int64_t ag_mc, torch::Tensor out_tok, int64_t max_ag_m
) {
    const int64_t m = local_logits.size(0);
    const int64_t local_v = local_logits.size(1);
    if (m <= 0 || local_v <= 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(gen.device().index()).stream();
    ergo_local_argmax_bf16_kernel<<<static_cast<unsigned int>(m), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_logits.data_ptr()),
        tmp_vals.data_ptr<float>(),
        tmp_gidx.data_ptr<int32_t>(),
        local_v,
        vocab_offset
    );
    auto* ucf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(uc_flag));
    auto* mcf = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc_flag));
    auto* gp  = reinterpret_cast<uint32_t*>(gen.data_ptr<int32_t>());
    ergo_nvls_tp_argmax_kernel<<<1, 256, 0, stream>>>(
        ucf, mcf, gp, static_cast<uint32_t>(world), static_cast<uint32_t>(rank),
        tmp_vals.data_ptr<float>(),
        tmp_gidx.data_ptr<int32_t>(),
        reinterpret_cast<uint2*>(static_cast<uintptr_t>(ag_uc)),
        reinterpret_cast<uint2*>(static_cast<uintptr_t>(ag_mc)),
        out_tok.data_ptr<int64_t>(),
        m,
        max_ag_m
    );
}

void launch_moe_route_e256_k8(
    torch::Tensor x,
    torch::Tensor gate_kernel,
    torch::Tensor router_bias,
    torch::Tensor logits_buf,
    torch::Tensor out_idx,
    torch::Tensor out_w,
    int64_t total_rows,
    double scale
) {
    if (total_rows <= 0) return;
    const int64_t t = x.size(0);
    const int64_t h = x.size(1);
    const int64_t e = gate_kernel.size(1);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    if (t > 0) {
        cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
        cublasSetStream(handle, stream);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasGemmEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            static_cast<int>(e),
            static_cast<int>(t),
            static_cast<int>(h),
            &alpha,
            gate_kernel.data_ptr(),
            CUDA_R_16BF,
            static_cast<int>(e),
            x.data_ptr(),
            CUDA_R_16BF,
            static_cast<int>(h),
            &beta,
            logits_buf.data_ptr<float>(),
            CUDA_R_32F,
            static_cast<int>(e),
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
    ergo_route_topk8_e256_kernel<<<static_cast<unsigned int>(total_rows), 32, 0, stream>>>(
        logits_buf.data_ptr<float>(),
        router_bias.data_ptr<float>(),
        out_idx.data_ptr<int64_t>(),
        out_w.data_ptr<float>(),
        t,
        static_cast<float>(scale)
    );
}

// ============================================================================
// Split-K Reduction (Plain BF16 & Fused ReLU^2), In-Place ReLU^2, and M=1 GEMV
// Fused ReLU^2 + QKV/Wo auxiliary CUDA kernels
// ============================================================================
template <int S, bool RELU2>
__global__ void ergo_reduce_parts_bf16_kernel(
    const float4* __restrict__ parts,
    __nv_bfloat162* __restrict__ out,
    int vectors
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors) return;
    float4 sum = parts[i];
    #pragma unroll
    for (int s = 1; s < S; ++s) {
        float4 p = parts[static_cast<int64_t>(s) * vectors + i];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(sum.x, sum.y);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(sum.z, sum.w);
    if constexpr (RELU2) {
        const __nv_bfloat162 zero = __float2bfloat162_rn(0.0f);
        b0 = __hmax2(b0, zero);
        b1 = __hmax2(b1, zero);
        b0 = __hmul2(b0, b0);
        b1 = __hmul2(b1, b1);
    }
    out[2 * i] = b0;
    out[2 * i + 1] = b1;
}

__global__ void ergo_relu2_inplace_bf16_kernel(uint4* __restrict__ values, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint4 vec = values[i];
    auto* pairs = reinterpret_cast<__nv_bfloat162*>(&vec);
    const __nv_bfloat162 zero = __float2bfloat162_rn(0.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 p = __hmax2(pairs[j], zero);
        pairs[j] = __hmul2(p, p);
    }
    values[i] = vec;
}

template <int K, int ROWS, bool ACTIVATE>
__global__ void ergo_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y
) {
    constexpr int LANES = 128 / ROWS;
    const int thread = threadIdx.x % LANES;
    const int row = blockIdx.x * ROWS + threadIdx.x / LANES;
    float v = 0.0f;
    #pragma unroll
    for (int q = 0; q < K / (LANES * 8); ++q) {
        const int col = (q * LANES + thread) * 8;
        uint4 a = *reinterpret_cast<const uint4*>(x + col);
        uint4 b = *reinterpret_cast<const uint4*>(w + static_cast<int64_t>(row) * K + col);
        const auto* ax = reinterpret_cast<const __nv_bfloat162*>(&a);
        const auto* bx = reinterpret_cast<const __nv_bfloat162*>(&b);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 av = __bfloat1622float2(ax[j]);
            float2 bv = __bfloat1622float2(bx[j]);
            v = fmaf(av.x, bv.x, v);
            v = fmaf(av.y, bv.y, v);
        }
    }
    constexpr int WIDTH = (LANES < 32) ? LANES : 32;
    #pragma unroll
    for (int step = WIDTH / 2; step > 0; step >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, step, WIDTH);
    }
    if constexpr (LANES > 32) {
        __shared__ float warp_sums[4];
        if ((thread & 31) == 0) warp_sums[threadIdx.x >> 5] = v;
        __syncthreads();
        if (thread == 0) {
            #pragma unroll
            for (int j = 1; j < LANES / 32; ++j) v += warp_sums[(threadIdx.x >> 5) + j];
        }
    }
    if (thread == 0) {
        __nv_bfloat16 r = __float2bfloat16_rn(v);
        if constexpr (ACTIVATE) {
            float pos = fmaxf(0.0f, __bfloat162float(r));
            r = __float2bfloat16_rn(pos * pos);
        }
        y[row] = r;
    }
}

void launch_reduce_parts_bf16(torch::Tensor parts_f32, torch::Tensor out_bf16, int splits, bool apply_relu2) {
    const int64_t elems = out_bf16.numel();
    if (elems <= 0 || (elems & 3) != 0) return;
    const int vectors = static_cast<int>(elems >> 2);
    const int blocks = (vectors + 127) / 128;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(out_bf16.device().index()).stream();
    const auto* p4 = reinterpret_cast<const float4*>(parts_f32.data_ptr<float>());
    auto* o2 = reinterpret_cast<__nv_bfloat162*>(out_bf16.data_ptr());
    if (apply_relu2) {
        switch (splits) {
            case 2: ergo_reduce_parts_bf16_kernel<2, true><<<blocks, 128, 0, stream>>>(p4, o2, vectors); break;
            case 4: ergo_reduce_parts_bf16_kernel<4, true><<<blocks, 128, 0, stream>>>(p4, o2, vectors); break;
            case 8: ergo_reduce_parts_bf16_kernel<8, true><<<blocks, 128, 0, stream>>>(p4, o2, vectors); break;
            case 16: ergo_reduce_parts_bf16_kernel<16, true><<<blocks, 128, 0, stream>>>(p4, o2, vectors); break;
            default: TORCH_CHECK(false, "unsupported split-k count: ", splits);
        }
    } else {
        switch (splits) {
            case 2: ergo_reduce_parts_bf16_kernel<2, false><<<blocks, 128, 0, stream>>>(p4, o2, vectors); break;
            case 4: ergo_reduce_parts_bf16_kernel<4, false><<<blocks, 128, 0, stream>>>(p4, o2, vectors); break;
            case 8: ergo_reduce_parts_bf16_kernel<8, false><<<blocks, 128, 0, stream>>>(p4, o2, vectors); break;
            case 16: ergo_reduce_parts_bf16_kernel<16, false><<<blocks, 128, 0, stream>>>(p4, o2, vectors); break;
            default: TORCH_CHECK(false, "unsupported split-k count: ", splits);
        }
    }
}

void launch_relu2_inplace_bf16(torch::Tensor x) {
    const int64_t elems = x.numel();
    if (elems <= 0 || (elems & 7) != 0) return;
    const int64_t count = elems >> 3;
    const unsigned int blocks = static_cast<unsigned int>((count + 127) / 128);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    ergo_relu2_inplace_bf16_kernel<<<blocks, 128, 0, stream>>>(reinterpret_cast<uint4*>(x.data_ptr()), count);
}

bool launch_gemv_bf16(torch::Tensor x, torch::Tensor w, torch::Tensor y, bool apply_relu2) {
    const int64_t n = w.size(0);
    const int64_t k = w.size(1);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    if (k == 8192 && (n == 1024 || n == 1280)) {
        if (apply_relu2) {
            ergo_gemv_bf16_kernel<8192, 1, true><<<static_cast<unsigned int>(n), 128, 0, stream>>>(xp, wp, yp);
        } else {
            ergo_gemv_bf16_kernel<8192, 1, false><<<static_cast<unsigned int>(n), 128, 0, stream>>>(xp, wp, yp);
        }
        return true;
    }
    if (k == 1024 && n == 8192 && !apply_relu2) {
        ergo_gemv_bf16_kernel<1024, 8, false><<<1024, 128, 0, stream>>>(xp, wp, yp);
        return true;
    }
    return false;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_rn1_mega", &launch_rn1_mega);
    m.def("launch_rn1_full", &launch_rn1_full);
    m.def("launch_rn1_plain", &launch_rn1_plain);
    m.def("launch_rn2", &launch_rn2);
    m.def("create_nvls_buf", &create_nvls_buf);
    m.def("destroy_nvls_buf", &destroy_nvls_buf);
    m.def("wrap_ptr_bf16", &wrap_ptr_bf16);
    m.def("wrap_ptr_fp8", &wrap_ptr_fp8);
    m.def("wrap_ptr_f32", &wrap_ptr_f32);
    m.def("launch_twoshot_nvls_ar", &launch_twoshot_nvls_ar);
    m.def("launch_twoshot_nvls_rn1_mega", &launch_twoshot_nvls_rn1_mega);
    m.def("launch_twoshot_nvls_rn1_plain", &launch_twoshot_nvls_rn1_plain,
          py::arg("uc_flag"), py::arg("mc_flag"), py::arg("gen"), py::arg("world"),
          py::arg("res_shard"), py::arg("br_mc"), py::arg("pw"), py::arg("al"), py::arg("be"), py::arg("nw"),
          py::arg("out_x_mc"), py::arg("aux_mc"), py::arg("write_aux"),
          py::arg("tok0"), py::arg("valid_n"), py::arg("eps"),
          py::arg("aux_peer_ptrs") = 0, py::arg("aux_slot") = -1);
    m.def("launch_twoshot_nvls_rn2", &launch_twoshot_nvls_rn2,
          py::arg("uc_flag"), py::arg("mc_flag"), py::arg("gen"), py::arg("world"),
          py::arg("res_shard"), py::arg("rt_local"), py::arg("sh_mc"),
          py::arg("sw"), py::arg("pw"), py::arg("al"), py::arg("be"), py::arg("nw"),
          py::arg("out_x_mc"), py::arg("aux_mc"), py::arg("write_aux"),
          py::arg("tok0"), py::arg("valid_n"), py::arg("eps"),
          py::arg("aux_peer_ptrs") = 0, py::arg("aux_slot") = -1);
    m.def("launch_dp_nvls_rn1_mega", &launch_dp_nvls_rn1_mega,
          py::arg("uc_flag"), py::arg("mc_flag"), py::arg("gen"), py::arg("world"),
          py::arg("res_shard"), py::arg("br_mc"),
          py::arg("pw"), py::arg("al"), py::arg("be"), py::arg("nw"),
          py::arg("out_x_local"), py::arg("mxq"), py::arg("mxsf"),
          py::arg("tok0"), py::arg("valid_n"), py::arg("eps"),
          py::arg("out_sh_xq") = py::none(), py::arg("out_sh_sx") = py::none());
    m.def("launch_dp_p2p_mxfp8_rn1_mega", &launch_dp_p2p_mxfp8_rn1_mega,
          py::arg("uc_flag"), py::arg("mc_flag"), py::arg("gen"), py::arg("world"), py::arg("rank"),
          py::arg("peer_fp8_ptrs"), py::arg("peer_sfd_ptrs"),
          py::arg("res_shard"),
          py::arg("pw"), py::arg("al"), py::arg("be"), py::arg("nw"),
          py::arg("out_x_local"), py::arg("mxq"), py::arg("mxsf"),
          py::arg("tok0"), py::arg("valid_n"), py::arg("eps"),
          py::arg("out_sh_xq") = py::none(), py::arg("out_sh_sx") = py::none());
    m.def("launch_dp_nvls_rn2", &launch_dp_nvls_rn2,
          py::arg("uc_flag"), py::arg("mc_flag"), py::arg("gen"), py::arg("world"),
          py::arg("res_shard"), py::arg("rt_local"), py::arg("sh_local"),
          py::arg("sw"), py::arg("pw"), py::arg("al"), py::arg("be"), py::arg("nw"),
          py::arg("out_x_mc"), py::arg("aux_mc"), py::arg("write_aux"),
          py::arg("tok0"), py::arg("valid_n"), py::arg("eps"),
          py::arg("aux_peer_ptrs") = 0, py::arg("aux_slot") = -1);
    m.def("launch_dp_nvls_rn2_fp8", &launch_dp_nvls_rn2_fp8,
          py::arg("uc_flag"), py::arg("mc_flag"), py::arg("gen"), py::arg("world"),
          py::arg("res_shard"), py::arg("rt_local"), py::arg("sh_local"),
          py::arg("sw"), py::arg("pw"), py::arg("al"), py::arg("be"), py::arg("nw"),
          py::arg("out_x_fp8_mc"), py::arg("out_sc_mc"), py::arg("aux_mc"), py::arg("write_aux"),
          py::arg("tok0"), py::arg("valid_n"), py::arg("eps"),
          py::arg("aux_peer_ptrs") = 0, py::arg("aux_slot") = -1);
    m.def("launch_megamoe_combine_dp_rn2", &launch_megamoe_combine_dp_rn2,
          py::arg("uc_flag"), py::arg("mc_flag"), py::arg("gen"), py::arg("world"),
          py::arg("combine_ready_ptr"), py::arg("launch_epoch_ptr"),
          py::arg("topk_idx_ptr"), py::arg("topk_w_ptr"), py::arg("sum_sq_ptr"),
          py::arg("combine_tok_ptr"), py::arg("combine_sf_ptr"),
          py::arg("max_t_loc"), py::arg("use_fp8_combine"),
          py::arg("res_shard"), py::arg("sh_local"),
          py::arg("sw"), py::arg("pw"), py::arg("al"), py::arg("be"), py::arg("nw"),
          py::arg("out_x_mc"), py::arg("aux_mc"), py::arg("write_aux"),
          py::arg("tok0"), py::arg("valid_n"), py::arg("eps"),
          py::arg("aux_peer_ptrs") = 0, py::arg("aux_slot") = -1);
    m.def("launch_megamoe_combine_dp_rn2_fp8", &launch_megamoe_combine_dp_rn2_fp8,
          py::arg("uc_flag"), py::arg("mc_flag"), py::arg("gen"), py::arg("world"),
          py::arg("combine_ready_ptr"), py::arg("launch_epoch_ptr"),
          py::arg("topk_idx_ptr"), py::arg("topk_w_ptr"), py::arg("sum_sq_ptr"),
          py::arg("combine_tok_ptr"), py::arg("combine_sf_ptr"),
          py::arg("max_t_loc"), py::arg("use_fp8_combine"),
          py::arg("res_shard"), py::arg("sh_local"),
          py::arg("sw"), py::arg("pw"), py::arg("al"), py::arg("be"), py::arg("nw"),
          py::arg("out_x_fp8_mc"), py::arg("out_sc_mc"), py::arg("aux_mc"), py::arg("write_aux"),
          py::arg("tok0"), py::arg("valid_n"), py::arg("eps"),
          py::arg("aux_peer_ptrs") = 0, py::arg("aux_slot") = -1);
    m.def("launch_dequant_fp8_rowwise_h8192", &launch_dequant_fp8_rowwise_h8192);
    m.def("launch_moe_route_e256_k8", &launch_moe_route_e256_k8);
    m.def("launch_silu_and_mul_bf16", &launch_silu_and_mul_bf16);
    m.def("launch_quant_fp8_rowwise_h8192", &launch_quant_fp8_rowwise_h8192);
    m.def("launch_nvls_ar_res_norm_h8192", &launch_nvls_ar_res_norm_h8192);
    m.def("launch_nvls_ar_res_norm_fp8_h8192", &launch_nvls_ar_res_norm_fp8_h8192);
    m.def("launch_nvls_ar_norm_h8192", &launch_nvls_ar_norm_h8192);
    m.def("launch_nvls_ar_norm_fp8_h8192", &launch_nvls_ar_norm_fp8_h8192);
    m.def("launch_rms_norm_fp8_h8192", &launch_rms_norm_fp8_h8192);
    m.def("launch_dspark_qk_norm_rope_neox", &launch_dspark_qk_norm_rope_neox);
    m.def("launch_nvls_tp_argmax", &launch_nvls_tp_argmax);
    m.def("launch_nvls_tp_argmax_partial", &launch_nvls_tp_argmax_partial);
    m.def("launch_nvls_tp_argmax_bf16", &launch_nvls_tp_argmax_bf16);
    m.def("launch_reduce_parts_bf16", &launch_reduce_parts_bf16);
    m.def("launch_relu2_inplace_bf16", &launch_relu2_inplace_bf16);
    m.def("launch_gemv_bf16", &launch_gemv_bf16);
}

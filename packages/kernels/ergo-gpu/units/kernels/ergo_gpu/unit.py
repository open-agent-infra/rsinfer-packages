"""``kernels.ergo_gpu``: registers CUDA/Triton GPU solutions for ``ergo.*@1``."""

from __future__ import annotations

from typing import Any

from core.contracts.kernels import Implementation, Solution

BACKEND = "ergo_gpu"


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        _ = config
        devices = ctx.platform.devices()
        if not devices or "cuda" not in devices[0].capabilities:
            return
        from functools import partial
        import torch

        from kernels.ergo_gpu import (
            mxfp4_moe,
            ops,
            sm103_dspark_attn,
            sm103_dspark_swiglu,
            sm103_fused,
            sm103_global_prefill,
            sm103_global_verify,
            sm103_lm_head_argmax,
            sm103_lt,
            sm103_norms_cuda,
            sm103_relu2,
            sm103_router,
            sm103_swa_prefill,
            sm103_swa_verify,
        )
        from kernels.ergo_gpu.megamoe import runtime as megamoe_runtime

        self._moe_runtime = mxfp4_moe.MoERuntime()
        self._megamoe_runtime = megamoe_runtime.ErgoMegaMoERuntime()
        self._norms_cuda = sm103_norms_cuda.ErgoNormsCudaRuntime()
        self._nvls_runtime = sm103_norms_cuda.ErgoNvlsRuntime()
        self._lt_runtime = sm103_lt.ErgoLtRuntime(norms_rt=self._norms_cuda)
        self._dspark_scratch = ops.DSparkAttnScratch(num_splits=16)
        self._dspark_sm103_scratch = sm103_dspark_attn.DSparkPagedAttnScratch()
        self._dspark_swiglu_rt = sm103_dspark_swiglu.DSparkSwigluRuntime()
        self._global_verify_scratch = sm103_global_verify.GlobalVerifyScratch()
        self._global_prefill_runtime = sm103_global_verify.GlobalPrefillTRTLLMRuntime()
        self._global_fa4_scratch = sm103_global_prefill.GlobalPrefillFa4Scratch()
        self._swa_prefill_scratch = sm103_swa_prefill.SwaPrefillScratch()
        self._swa_verify_scratch = sm103_swa_verify.SwaVerifyScratch()
        self._lm_head_argmax_rt = sm103_lm_head_argmax.LmHeadArgmaxRuntime()
        self._router_rt = sm103_router.ErgoRouterRuntime()
        self._relu2_rt = sm103_relu2.ErgoRelu2Runtime(lt_rt=self._lt_runtime)
        self._markov_scratch = sm103_fused.DSparkMarkovScratch()
        res_add_norm_fn = partial(ops.residual_add_norm, norms_rt=self._norms_cuda)
        res_add_norm_mxfp8_fn = partial(ops.residual_add_norm_mxfp8, norms_rt=self._norms_cuda)
        moe_res_add_norm_fn = partial(ops.moe_residual_add_norm, norms_rt=self._norms_cuda)
        norms_cuda_init_fn = partial(ops.norms_cuda_init, runtime=self._norms_cuda)
        nvls_init_fn = partial(ops.nvls_init, norms_rt=self._norms_cuda, runtime=self._nvls_runtime)
        lt_init_fn = partial(
            ops.lt_init,
            runtime=self._lt_runtime,
            swa_scratch=self._swa_prefill_scratch,
            global_fa4_scratch=self._global_fa4_scratch,
            lm_head_argmax_rt=self._lm_head_argmax_rt,
            router_rt=self._router_rt,
            relu2_rt=self._relu2_rt,
            dspark_sm103_scratch=self._dspark_sm103_scratch,
            dspark_swiglu_rt=self._dspark_swiglu_rt,
        )
        bf16_mm_fn = partial(ops.bf16_mm, lt_rt=self._lt_runtime)
        lm_head_local_argmax_fn = partial(ops.lm_head_local_argmax, runtime=self._lm_head_argmax_rt)
        fp8_rowwise_mm_fn = partial(ops.fp8_rowwise_mm, lt_rt=self._lt_runtime)
        fp8_wo_mm_fn = partial(ops.fp8_wo_mm, lt_rt=self._lt_runtime)
        fp8_relu2_dense_fn = partial(ops.fp8_relu2_dense, lt_rt=self._lt_runtime)
        fp8_dspark_swiglu_fn = partial(ops.fp8_dspark_swiglu, lt_rt=self._lt_runtime)
        fp8_fc_mm_fn = partial(ops.fp8_fc_mm, lt_rt=self._lt_runtime)
        silu_and_mul_fn = partial(ops.silu_and_mul, norms_rt=self._norms_cuda)
        quant_fp8_rowwise_fn = partial(ops.quant_fp8_rowwise, norms_rt=self._norms_cuda)
        qk_norm_rope_fn = partial(ops.qk_norm_rope, norms_rt=self._norms_cuda)
        relu2_dense_fn = partial(ops.relu2_dense, lt_rt=self._lt_runtime, relu2_rt=self._relu2_rt)
        dspark_swiglu_fn = partial(
            ops.dspark_swiglu,
            lt_rt=self._lt_runtime,
            norms_rt=self._norms_cuda,
            swiglu_rt=self._dspark_swiglu_rt,
        )
        moe_route_fn = partial(ops.moe_route, norms_rt=self._norms_cuda, router_rt=self._router_rt)
        moe_fn = partial(ops.moe_mxfp4_local, runtime=self._moe_runtime)
        megamoe_init_fn = partial(ops.megamoe_init, runtime=self._megamoe_runtime)
        dspark_paged_attn_fn = partial(
            ops.dspark_paged_block_attn,
            scratch=self._dspark_scratch,
            sm103_scratch=self._dspark_sm103_scratch,
        )
        global_verify_fn = partial(ops.global_nope_verify, scratch=self._global_verify_scratch)
        global_prefill_fn = partial(ops.global_prefill_trtllm, runtime=self._global_prefill_runtime)
        global_qkv_prefill_fn = partial(ops.global_qkv_prefill, scratch=self._global_fa4_scratch)
        swa_qkv_prefill_fn = partial(ops.swa_qkv_prefill, scratch=self._swa_prefill_scratch)
        swa_qkv_verify_fn = partial(ops.swa_qkv_verify, scratch=self._swa_verify_scratch)
        markov_step_fn = partial(ops.dspark_markov_step, scratch=self._markov_scratch)
        sm103_moe = mxfp4_moe.available(torch.device("cuda:0"))
        for definition, fn, symbol, capturable in (
            ("ergo.rms_norm@1", ops.rms_norm, "rms_norm", True),
            ("ergo.residual_add@1", ops.residual_add, "residual_add", True),
            ("ergo.residual_add_norm@1", res_add_norm_fn, "residual_add_norm", True),
            ("ergo.residual_add_norm_mxfp8@1", res_add_norm_mxfp8_fn, "residual_add_norm_mxfp8", True),
            ("ergo.moe_residual_add_norm@1", moe_res_add_norm_fn, "moe_residual_add_norm", True),
            ("ergo.qk_norm_rope@1", qk_norm_rope_fn, "qk_norm_rope", True),
            ("ergo.swa_ring_attn@1", ops.swa_ring_attn, "swa_ring_attn", True),
            ("ergo.swa_ring_verify@1", ops.swa_ring_verify, "swa_ring_verify", True),
            ("ergo.swa_qkv_verify@1", swa_qkv_verify_fn, "swa_qkv_verify", True),
            ("ergo.swa_qkv_prefill@1", swa_qkv_prefill_fn, "swa_qkv_prefill", False),
            ("ergo.global_nope_verify@1", global_verify_fn, "global_nope_verify", True),
            ("ergo.global_prefill_trtllm@1", global_prefill_fn, "global_prefill_trtllm", False),
            ("ergo.global_qkv_prefill@1", global_qkv_prefill_fn, "global_qkv_prefill", False),
            ("ergo.swa_ring_commit@1", ops.swa_ring_commit, "swa_ring_commit", True),
            ("ergo.swa_ring_commit_all@1", ops.swa_ring_commit_all, "swa_ring_commit_all", True),
            ("ergo.dspark_store_kv@1", ops.dspark_store_kv, "dspark_store_kv", True),
            ("ergo.dspark_block_attn@1", ops.dspark_block_attn, "dspark_block_attn", True),
            ("ergo.dspark_store_paged_kv@1", ops.dspark_store_paged_kv, "dspark_store_paged_kv", True),
            ("ergo.dspark_store_paged_kv_all@1", ops.dspark_store_paged_kv_all, "dspark_store_paged_kv_all", True),
            ("ergo.dspark_store_paged_kv_prefill@1", ops.dspark_store_paged_kv_prefill, "dspark_store_paged_kv_prefill", False),
            ("ergo.dspark_paged_block_attn@1", dspark_paged_attn_fn, "dspark_paged_block_attn", True),
            ("ergo.dspark_markov_step@1", markov_step_fn, "dspark_markov_step", True),
            ("ergo.relu2_dense@1", relu2_dense_fn, "relu2_dense", True),
            ("ergo.dspark_swiglu@1", dspark_swiglu_fn, "dspark_swiglu", True),
            ("ergo.bf16_mm@1", bf16_mm_fn, "bf16_mm", True),
            ("ergo.lm_head_local_argmax@1", lm_head_local_argmax_fn, "lm_head_local_argmax", True),
            ("ergo.fp8_rowwise_mm@1", fp8_rowwise_mm_fn, "fp8_rowwise_mm", True),
            ("ergo.fp8_wo_mm@1", fp8_wo_mm_fn, "fp8_wo_mm", True),
            ("ergo.fp8_relu2_dense@1", fp8_relu2_dense_fn, "fp8_relu2_dense", True),
            ("ergo.fp8_dspark_swiglu@1", fp8_dspark_swiglu_fn, "fp8_dspark_swiglu", True),
            ("ergo.fp8_fc_mm@1", fp8_fc_mm_fn, "fp8_fc_mm", True),
            ("ergo.silu_and_mul@1", silu_and_mul_fn, "silu_and_mul", True),
            ("ergo.quant_fp8_rowwise@1", quant_fp8_rowwise_fn, "quant_fp8_rowwise", True),
            ("ergo.moe_route@1", moe_route_fn, "moe_route", True),
            ("ergo.moe_mxfp4_local@1", moe_fn, "moe_mxfp4_local", sm103_moe),
            ("ergo.megamoe_init@1", megamoe_init_fn, "megamoe_init", False),
            ("ergo.norms_cuda_init@1", norms_cuda_init_fn, "norms_cuda_init", False),
            ("ergo.nvls_init@1", nvls_init_fn, "nvls_init", False),
            ("ergo.lt_init@1", lt_init_fn, "lt_init", False),
            ("ergo.lm_unpermute@1", ops.lm_unpermute, "lm_unpermute", True),
        ):
            sol = f"{BACKEND}.{definition}"
            ctx.register(
                "kernels.catalog@1",
                Implementation(
                    Solution(
                        sol,
                        definition,
                        f"{ops.__name__}:{symbol}",
                        capturable=capturable,
                        requires=["cuda"],
                    ),
                    fn,
                ),
                label=f"solution {sol}",
            )

    def close(self) -> None:
        for attr in (
            "_lt_runtime",
            "_nvls_runtime",
            "_megamoe_runtime",
            "_swa_prefill_scratch",
            "_swa_verify_scratch",
            "_global_fa4_scratch",
            "_lm_head_argmax_rt",
            "_router_rt",
            "_relu2_rt",
            "_dspark_sm103_scratch",
            "_dspark_swiglu_rt",
        ):
            rt = getattr(self, attr, None)
            if rt is not None and hasattr(rt, "close"):
                try:
                    rt.close()
                except Exception:
                    pass
        gvs = getattr(self, "_global_verify_scratch", None)
        if gvs is not None and hasattr(gvs, "clear"):
            try:
                gvs.clear()
            except Exception:
                pass

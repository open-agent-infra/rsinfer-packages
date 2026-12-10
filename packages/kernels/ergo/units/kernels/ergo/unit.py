"""``kernels.ergo``: registers Amazon Ergo's op definitions and PyTorch reference solutions
into ``kernels.catalog@1``.

Hardware accelerator packages (e.g. ``kernels-ergo-gpu`` or FlashInfer/CUTLASS MXFP4
adapters) register faster solutions for these same definitions without touching
``models.ergo`` or ``layers.ergo``.
"""

from __future__ import annotations

from typing import Any

from core.contracts.kernels import CAPTURE, Definition, Implementation, KernelFn, Solution, Tolerance
from kernels.ergo import ops

TIGHT = Tolerance(atol=1e-5, rtol=1e-5)
LOOSE = Tolerance(atol=2e-2, rtol=2e-2)
CHAINED = Tolerance(atol=8e-2, rtol=8e-2)

DEFINITIONS: tuple[tuple[str, str, KernelFn, Tolerance, bool, bool], ...] = (
    (
        "ergo.rms_norm@1",
        "FP32 RMSNorm (eps=1e-12) with FP32 weight and optional output dtype cast",
        ops.rms_norm,
        TIGHT,
        True,
        True,
    ),
    (
        "ergo.residual_add@1",
        "FP32 variance-preserving ErgoResidual sandwich update: beta * rms_norm(branch) + alpha * residual",
        ops.residual_add,
        TIGHT,
        True,
        True,
    ),
    (
        "ergo.residual_add_norm@1",
        "Fused FP32 ErgoResidual sandwich update + next sublayer pre-RMSNorm (BF16)",
        ops.residual_add_norm,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.moe_residual_add_norm@1",
        "Fused shared expert output RMSNorm + routed sum + ErgoResidual sandwich + next pre-RMSNorm",
        ops.moe_residual_add_norm,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.qk_norm_rope@1",
        "Per-head FP32 QK-norm (eps=1e-12) with optional Interleaved adjacent-pair RoPE",
        ops.qk_norm_rope,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.swa_ring_attn@1",
        "Causal sliding-window ring-buffer attention over state.swa.slots@1 (updates ring in place)",
        ops.swa_ring_attn,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.swa_ring_verify@1",
        "Read-only multi-token causal SWA-512 verify attention over state.swa.slots@1",
        ops.swa_ring_verify,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.swa_ring_commit@1",
        "Commit accepted verify K/V tokens into state.swa.slots@1 ring buffer",
        ops.swa_ring_commit,
        TIGHT,
        True,
        False,
    ),
    (
        "ergo.dspark_store_kv@1",
        "Fused FP32 k_norm + NeoX RoPE + DSpark context ring scatter for accepted verify tokens",
        ops.dspark_store_kv,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.dspark_block_attn@1",
        "Zero-copy non-causal DSpark block cross+self attention over context KV rings",
        ops.dspark_block_attn,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.dspark_store_paged_kv@1",
        "Fused FP32 k_norm + NeoX RoPE + Radix-cached paged KV scatter for DSpark context",
        ops.dspark_store_paged_kv,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.dspark_paged_block_attn@1",
        "Split-K parallel non-causal DSpark block cross+self attention over Radix-cached paged KV",
        ops.dspark_paged_block_attn,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.relu2_dense@1",
        "Layer 0 non-gated ReLU^2 dense FFN: down(relu(up(x))^2)",
        ops.relu2_dense,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.dspark_swiglu@1",
        "DSpark draft SwiGLU FFN: down(silu(gate) * up) with optional out buffer",
        ops.dspark_swiglu,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.moe_route@1",
        "Ergo DeepSeek-style sigmoid top-k routing with router_bias and 2*sqrt(2) scaling",
        ops.moe_route,
        TIGHT,
        True,
        True,
    ),
    (
        "ergo.moe_mxfp4_local@1",
        "Local EP-sharded MXFP4 ReLU^2 MoE with per-expert output RMSNorm before top-k weight multiply",
        ops.moe_mxfp4_local,
        CHAINED,
        True,
        False,
    ),
    (
        "ergo.residual_add_norm_mxfp8@1",
        "Fused FP32 ErgoResidual sandwich + pre-FFN RMSNorm + block-32 UE8M0 MXFP8 quantization",
        ops.residual_add_norm_mxfp8,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.swa_qkv_verify@1",
        "Fused QKV strided read + FP32 QK-norm + Interleaved RoPE + candidate KV write + SWA-512 verify",
        ops.swa_qkv_verify,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.global_nope_verify@1",
        "Fused QKV strided read + FP32 QK-norm + paged KV scatter + Split-K causal Global NoPE verify",
        ops.global_nope_verify,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.swa_ring_commit_all@1",
        "Batched 1-launch commit of accepted verify K/V tokens across all local SWA-512 layers",
        ops.swa_ring_commit_all,
        TIGHT,
        True,
        False,
    ),
    (
        "ergo.dspark_markov_step@1",
        "Fused single-pass DSpark VanillaMarkov bias dot + base_logits add + local vocab shard argmax",
        ops.dspark_markov_step,
        TIGHT,
        True,
        True,
    ),
    (
        "ergo.megamoe_init@1",
        "Initialize persistent SM103 NVLink Ergo MegaMoE runtime (returns None when unavailable)",
        ops.megamoe_init,
        TIGHT,
        True,
        False,
    ),
    (
        "ergo.dspark_store_paged_kv_prefill@1",
        "Single-launch batched prefill FP32 k_norm + NeoX RoPE + paged KV scatter across all DSpark layers",
        ops.dspark_store_paged_kv_prefill,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.global_prefill_trtllm@1",
        "Blackwell SM100/SM103 FlashInfer trtllm-gen paged prefill over native page_size=16 KV pages (None fallback)",
        ops.global_prefill_trtllm,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.norms_cuda_init@1",
        "Initialize cached warp-coalesced CUDA H=8192 residual-norm kernels (no-op fallback)",
        ops.norms_cuda_init,
        TIGHT,
        True,
        False,
    ),
    (
        "ergo.nvls_init@1",
        "Initialize isolated-GPU CUDA Driver NVLS multicast Twoshot AR+Norm runtime (None fallback)",
        ops.nvls_init,
        TIGHT,
        True,
        False,
    ),
    (
        "ergo.lt_init@1",
        "Initialize instance-scoped SM103 static-workspace cuBLASLt auto-tuned linear cache (None fallback)",
        ops.lt_init,
        TIGHT,
        True,
        False,
    ),
    (
        "ergo.bf16_mm@1",
        "SM103 auto-tuned BF16 linear projection x @ w.T with optional direct out buffer",
        ops.bf16_mm,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.fp8_rowwise_mm@1",
        "SM103 auto-tuned per-row FP8-E4M3 linear -> BF16 (for lossless-verified draft heads)",
        ops.fp8_rowwise_mm,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.fp8_wo_mm@1",
        "Fused PDL per-row E4M3 quantization + SM103 CUTLASS FP8 wo linear -> BF16",
        ops.fp8_wo_mm,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.fp8_relu2_dense@1",
        "Fused PDL SM103 CUTLASS FP8 ReLU^2 Shared Expert FFN -> BF16",
        ops.fp8_relu2_dense,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.fp8_dspark_swiglu@1",
        "SM103 CUTLASS FP8 DSpark SwiGLU FFN with fused PDL silu_and_mul_quant -> BF16",
        ops.fp8_dspark_swiglu,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.fp8_fc_mm@1",
        "Fused PDL per-row E4M3 quantization + SM103 CUTLASS FP8 DSpark fc_shard linear -> BF16",
        ops.fp8_fc_mm,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.silu_and_mul@1",
        "Fused SwiGLU silu(gate) * up over [T, 2 * I] BF16",
        ops.silu_and_mul,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.quant_fp8_rowwise@1",
        "Single-pass per-row dynamic FP8-E4M3 quantization -> (q_fp8, scale_fp32)",
        ops.quant_fp8_rowwise,
        LOOSE,
        True,
        True,
    ),
    (
        "ergo.lm_unpermute@1",
        "Coalesced unpermute of TP all-gathered logits [tp, M, V_loc] -> [M, tp * V_loc]",
        ops.lm_unpermute,
        TIGHT,
        True,
        True,
    ),
    (
        "ergo.swa_qkv_prefill@1",
        "Fused QK-norm + Interleaved RoPE + FA4 CuTe SWA-512 prefill + ring writeback (returns None on CPU)",
        ops.swa_qkv_prefill,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.dspark_store_paged_kv_all@1",
        "Single-launch fused FP32 k_norm + NeoX RoPE + paged KV scatter across all DSpark layers during verify",
        ops.dspark_store_paged_kv_all,
        LOOSE,
        True,
        False,
    ),
    (
        "ergo.lm_head_local_argmax@1",
        "Fused SM103 BF16 LM-Head projection + local first-index argmax (eliminates logits HBM roundtrip)",
        ops.lm_head_local_argmax,
        TIGHT,
        True,
        True,
    ),
    (
        "ergo.global_qkv_prefill@1",
        "Fused SM103 FA4 CuTe FP32 QK-Norm + paged KV scatter + causal Global NoPE prefill (None fallback)",
        ops.global_qkv_prefill,
        LOOSE,
        True,
        False,
    ),
)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        for name, doc, fn, tol, invariant, capturable in DEFINITIONS:
            ref_id = f"reference.{name}"
            ctx.register(
                "kernels.catalog@1",
                Definition(name, doc, reference=ref_id, tolerance=tol, batch_invariant=invariant),
                label=f"definition {name}",
            )
            ctx.register(
                "kernels.catalog@1",
                Implementation(
                    Solution(
                        ref_id,
                        name,
                        f"{ops.__name__}:{fn.__name__}",
                        capturable=capturable,
                    ),
                    fn,
                ),
                label=f"solution {ref_id}",
            )
            if not capturable:
                # Marker kept available for future fixed-shape capturable reference variants
                _ = CAPTURE

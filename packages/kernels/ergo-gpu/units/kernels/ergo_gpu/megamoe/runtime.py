"""Instance-scoped SM100/SM103 Native Ergo MegaMoE runtime (zero global state, CUDA-Graph safe).

Manages:
- Self-contained ``ergo_sm103_megamoe`` extension loading (rank-0 build, barrier, cached load).
- NVLink symmetric ``SymmBuffer`` + NVLS multicast ``routed_mc_buf`` for zero-AllReduce TP8=EP8.
- One-time UTCCP + MN-major scale packing (zero weight mutation or duplication on raw MXFP4 weights).
- Dedicated ``shared_stream`` + pre-allocated CUDA events for 100% overlapped BF16 shared expert.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.distributed as dist

from kernels.ergo_gpu.megamoe import source_build


def _align(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _sf_pack_utccp(sf_u8: torch.Tensor) -> torch.Tensor:
    """Pack raw ``[E, N, K//32]`` uint8 UE8M0 scales into MN-major UTCCP-transposed ``[E, N, K//128]`` int32."""
    e, n, kb = sf_u8.shape
    sf_i32 = sf_u8.contiguous().view(torch.int32)
    sf_i32 = sf_i32.reshape(e, n // 128, 4, 32, kb // 4).transpose(2, 3).reshape(e, n, kb // 4)
    return sf_i32.transpose(-1, -2).contiguous().transpose(-1, -2)


class ErgoMegaMoERuntime:
    """Per-backend SM103 Native Ergo ``ReLU^2`` + Per-Expert RMSNorm + NVLS Broadcast MegaMoE runtime."""

    def __init__(self) -> None:
        self.ready: bool = False
        self.mod: Any = None
        self.group: Any = None
        self.rank: int = 0
        self.world: int = 1
        self.device: torch.device | None = None
        self.num_experts: int = 0
        self.top_k: int = 8
        self.hidden: int = 0
        self.inter: int = 0
        self.max_tokens_total: int = 0
        self.max_t_loc: int = 0
        fp8_comb_env = os.environ.get("RSINFER_ERGO_FP8_COMBINE", "auto").strip().lower()
        self.fp8_combine_mode: str = fp8_comb_env
        self.fp8_combine_min_t: int = int(os.environ.get("RSINFER_ERGO_FP8_COMBINE_MIN_T", "2048"))
        self.use_fp8_combine: bool = fp8_comb_env == "1"

        self.symm_buf: torch.Tensor | None = None
        self.symm_hdl: Any = None
        self.buf_x: torch.Tensor | None = None
        self.buf_x_sf: torch.Tensor | None = None
        self.buf_x_sf_u8: torch.Tensor | None = None
        self.buf_topk_idx: torch.Tensor | None = None
        self.buf_topk_w: torch.Tensor | None = None

        self.routed_mc_buf: torch.Tensor | None = None
        self.routed_mc_hdl: Any = None
        self.routed_mc_ptr: int = 0
        self.routed_peer_ptrs: list[int] = []
        self._dummy_y: torch.Tensor | None = None
        self._combine_ptrs_bf16: tuple[int, int, int, int, int, int, int] | None = None
        self._combine_ptrs_fp8: tuple[int, int, int, int, int, int, int] | None = None

        # Pre-allocated static scratch for shared_stream so CUDA Graph capture & T=16384 prefill do ZERO side-stream allocations
        self.sh_static_max_tokens: int = 16384
        self.sh_up_buf: torch.Tensor | None = None
        self.sh_out_buf: torch.Tensor | None = None

        self.shared_stream: torch.cuda.Stream | None = None
        self.ev_fork: torch.cuda.Event | None = None
        self.ev_join: torch.cuda.Event | None = None

        self._sf_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def init(
        self,
        group: Any,
        device: torch.device,
        *,
        num_experts: int = 256,
        top_k: int = 8,
        hidden: int = 8192,
        inter: int = 4096,
        max_tokens_total: int = 16384,
    ) -> bool:
        if self.ready:
            return True
        if os.environ.get("RSINFER_DISABLE_ERGO_MEGAMOE", "0") == "1":
            return False
        if device.type != "cuda" or not source_build.available(device):
            return False
        if group is None or getattr(group, "size", 1) <= 1 or getattr(group, "device_group", None) is None:
            return False
        if hidden % 256 != 0 or inter % 256 != 0 or num_experts % int(group.size) != 0:
            return False

        import torch.distributed._symmetric_memory as symm_mem

        dg = group.device_group
        rank = int(group.rank)
        world = int(group.size)

        # Build C++ extension cleanly on rank 0 first so peers reuse cached .so without lock contention.
        # Keep collective synchronization unconditional so a rank-0 build error never skews peers.
        mod: Any = None
        build_err: Exception | None = None
        ok = torch.zeros(1, device=device, dtype=torch.int32)
        if rank == 0:
            try:
                mod = source_build.build(device)
                if mod is not None:
                    ok.fill_(1)
            except Exception as e:
                build_err = e
                mod = None
        dist.all_reduce(ok, op=dist.ReduceOp.SUM, group=dg)
        if rank != 0 and int(ok.item()) > 0:
            try:
                mod = source_build.build(device)
            except Exception as e:
                build_err = e
                mod = None
        dist.barrier(group=dg)
        if mod is None:
            if build_err is not None:
                raise build_err
            raise RuntimeError("Ergo MegaMoE extension build failed on rank 0")

        max_t_loc = _align((max_tokens_total + world - 1) // world, 16)
        max_total_aligned = max_t_loc * world
        # Allocate symm_buf for BF16 combine unless forced FP8-only so both BF16 (small T) and FP8 (large T)
        # share the exact same workspace/input offsets at zero extra VRAM.
        alloc_fp8_only = self.fp8_combine_mode == "1"
        layout_args = (
            world, num_experts, max_t_loc, top_k, hidden, inter, "fp8xfp4", "relu2", 0, alloc_fp8_only
        )
        nbytes = int(mod.get_symm_buffer_size_for_mega_moe(*layout_args))

        with torch.inference_mode(False):
            symm_buf = symm_mem.empty(nbytes, dtype=torch.int8, device=device)
            symm_hdl = symm_mem.rendezvous(symm_buf, group=dg)
            symm_buf.zero_()

            routed_mc_buf = symm_mem.empty((max_total_aligned, hidden), dtype=torch.bfloat16, device=device)
            routed_mc_hdl = symm_mem.rendezvous(routed_mc_buf, group=dg)
            routed_mc_buf.zero_()

            dummy_y = torch.empty((max_t_loc, hidden), dtype=torch.bfloat16, device=device)
            sh_max = min(self.sh_static_max_tokens, max_total_aligned)
            sh_out_buf = torch.empty((sh_max, hidden), dtype=torch.bfloat16, device=device)
            dist.barrier(group=dg)
            torch.cuda.synchronize(device)

        mc_ptr = int(getattr(routed_mc_hdl, "multicast_ptr", 0))
        peer_ptrs = [int(p) for p in getattr(routed_mc_hdl, "buffer_ptrs", ())]
        if mc_ptr == 0 and len(peer_ptrs) != world:
            return False

        views = mod.slice_symm_buffer_for_mega_moe(symm_buf, *layout_args)
        buf_x, buf_x_sf, buf_topk_idx, buf_topk_w = views[:4]
        combine_ptrs_bf16: tuple[int, int, int, int, int, int, int] | None = None
        combine_ptrs_fp8: tuple[int, int, int, int, int, int, int] | None = None
        if hasattr(mod, "get_combine_layout_ptrs"):
            base_args = (world, num_experts, max_t_loc, top_k, hidden, inter, "fp8xfp4", "relu2", 0)
            if not alloc_fp8_only:
                raw_bf16 = mod.get_combine_layout_ptrs(symm_buf, *base_args, False)
                combine_ptrs_bf16 = tuple(int(p) for p in raw_bf16)  # type: ignore[assignment]
            raw_fp8 = mod.get_combine_layout_ptrs(symm_buf, *base_args, True)
            combine_ptrs_fp8 = tuple(int(p) for p in raw_fp8)  # type: ignore[assignment]

        self.mod = mod
        self.group = group
        self.rank = rank
        self.world = world
        self.device = device
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden = hidden
        self.inter = inter
        self.max_tokens_total = max_total_aligned
        self.max_t_loc = max_t_loc
        self.symm_buf = symm_buf
        self.symm_hdl = symm_hdl
        self.buf_x = buf_x
        self.buf_x_sf = buf_x_sf
        self.buf_x_sf_u8 = buf_x_sf.view(torch.uint8)
        self.buf_topk_idx = buf_topk_idx
        self.buf_topk_w = buf_topk_w
        self.routed_mc_buf = routed_mc_buf
        self.routed_mc_hdl = routed_mc_hdl
        self.routed_mc_ptr = mc_ptr
        self.routed_peer_ptrs = peer_ptrs
        self._dummy_y = dummy_y
        self._combine_ptrs_bf16 = combine_ptrs_bf16
        self._combine_ptrs_fp8 = combine_ptrs_fp8
        self.sh_static_max_tokens = sh_max
        self.sh_out_buf = sh_out_buf
        self.sh_up_buf = None
        self.shared_stream = torch.cuda.Stream(device=device)
        self.ev_fork = torch.cuda.Event()
        self.ev_join = torch.cuda.Event()
        self.ready = True
        if os.environ.get("RSINFER_DISABLE_MEGAMOE_PRECOMPILE", "0") != "1":
            self._precompile_all_buckets(dg)
        return True

    def _use_fp8_combine_for(self, t_total: int) -> bool:
        if self.fp8_combine_mode == "1":
            return True
        if self.fp8_combine_mode == "0":
            return False
        return t_total >= self.fp8_combine_min_t

    def has_combine_ptrs(self) -> bool:
        return bool(self._combine_ptrs_fp8 is not None and (self.fp8_combine_mode == "1" or self._combine_ptrs_bf16 is not None))

    def combine_ptrs_for(self, t_total: int) -> tuple[tuple[int, int, int, int, int, int, int], bool]:
        use_fp8 = self._use_fp8_combine_for(t_total)
        ptrs = self._combine_ptrs_fp8 if use_fp8 else self._combine_ptrs_bf16
        assert ptrs is not None
        return ptrs, use_fp8

    def _precompile_all_buckets(self, dg: Any) -> None:
        """Precompile all Ergo MegaMoE (block_m, combine_chunks, evict) variants on rank 0 at startup (JIT_DELTA=0)."""
        assert self.device is not None and self.mod is not None
        assert self.symm_buf is not None and self.symm_hdl is not None and self._dummy_y is not None
        if self.rank == 0:
            local_e = self.num_experts // self.world
            prev_env = os.environ.get("ERGO_MEGAMOE_COMPILE_ONLY")
            os.environ["ERGO_MEGAMOE_COMPILE_ONLY"] = "1"
            try:
                with torch.inference_mode(False):
                    d_up = torch.empty((local_e, self.inter, self.hidden // 2), dtype=torch.int8, device=self.device)
                    d_up_sf = torch.empty(
                        (local_e, self.hidden // 128, self.inter), dtype=torch.int32, device=self.device
                    ).transpose(-1, -2)
                    d_dn = torch.empty((local_e, self.hidden, self.inter // 2), dtype=torch.int8, device=self.device)
                    d_dn_sf = torch.empty(
                        (local_e, self.inter // 128, self.hidden), dtype=torch.int32, device=self.device
                    ).transpose(-1, -2)
                    d_norm = torch.empty((local_e, self.hidden), dtype=torch.float32, device=self.device)
                    # Cover every Ergo block_m (16, 32, 64, 96, 128, 192, 240) + evict_first + combine_chunks variant
                    tp_res = int(os.environ.get("RSINFER_TP_RESERVE_SMS", "2"))
                    dp_res_env = os.environ.get("RSINFER_DP_RESERVE_SMS")
                    dp_res_small = int(dp_res_env) if dp_res_env is not None else 2
                    dp_res_mid = int(dp_res_env) if dp_res_env is not None else 2
                    serial_fp8 = os.environ.get("RSINFER_ERGO_FP8_SHARED_SERIAL", "1") == "1" and os.environ.get(
                        "RSINFER_ERGO_FP8_SHARED", "1"
                    ) == "1"
                    ov_after_max_t = int(os.environ.get("RSINFER_ERGO_FP8_SHARED_OVERLAP_AFTER_MAX_T", "2560"))
                    dp_res_c256 = int(dp_res_env) if dp_res_env is not None else (10 if (serial_fp8 and 2304 <= ov_after_max_t) else (0 if serial_fp8 else 2))
                    dp_res_4k = int(dp_res_env) if dp_res_env is not None else (24 if (serial_fp8 and 4096 <= ov_after_max_t) else (0 if serial_fp8 else 2))
                    dp_res_prefill = int(dp_res_env) if dp_res_env is not None else (0 if serial_fp8 else 2)
                    specs = (
                        (16, False, 12),
                        (16, True, tp_res),
                        (72, True, dp_res_small),
                        (144, True, dp_res_small),
                        (192, True, tp_res),
                        (288, True, dp_res_small),
                        (512, True, dp_res_small),
                        (576, True, dp_res_small),
                        (896, True, dp_res_small),
                        (1024, True, dp_res_mid),
                        (1088, True, dp_res_mid),
                        (1152, True, dp_res_mid),
                        (1792, True, dp_res_mid),
                        (1920, True, dp_res_mid),
                        (2048, True, dp_res_c256),
                        (2176, True, dp_res_c256),
                        (2304, True, dp_res_c256),
                        (3072, True, dp_res_4k),
                        (3264, True, dp_res_4k),
                        (4096, True, dp_res_4k),
                        (4352, True, dp_res_4k),
                        (6144, True, dp_res_prefill),
                        (8192, True, dp_res_prefill),
                        (12288, True, dp_res_prefill),
                        (16384, True, dp_res_prefill),
                    )
                    fused_combine = (
                        os.environ.get("RSINFER_ERGO_FUSED_COMBINE_RN2", "1") == "1"
                        and self.world == 8
                        and self.has_combine_ptrs()
                    )
                    dp_min_t = int(
                        os.environ.get(
                            "RSINFER_ERGO_DP_NVLS_MIN_T",
                            os.environ.get("RSINFER_DP_NVLS_MIN_T", "72"),
                        )
                    )
                    for t_tot, loc_only, res_sms in specs:
                        if t_tot > self.max_tokens_total:
                            continue
                        t_loc, tok0, _ = self.slice_bounds(t_tot)
                        skip_comb = bool(fused_combine and loc_only and t_tot >= dp_min_t)
                        self.mod.fp8_fp4_mega_moe(
                            self._dummy_y[:t_loc],
                            (d_up, d_up_sf),
                            (d_dn, d_dn_sf),
                            sym_buffer=self.symm_buf,
                            sym_buffer_ptrs=self.symm_hdl.buffer_ptrs,
                            rank_idx=self.rank,
                            num_max_tokens_per_rank=self.max_t_loc,
                            num_experts=self.num_experts,
                            num_topk=self.top_k,
                            mma_type="fp8xfp4",
                            recipe=(1, 1, 32),
                            activation="relu2",
                            fast_math=True,
                            use_fp8_combine=self._use_fp8_combine_for(t_tot),
                            global_num_tokens=t_tot,
                            post_expert_norm=True,
                            post_expert_norm_weight=d_norm,
                            post_expert_norm_eps=1e-12,
                            post_expert_norm_per_expert=True,
                            y_multicast_ptr=0 if loc_only else self.routed_mc_ptr,
                            y_peer_ptrs=[] if loc_only else self.routed_peer_ptrs,
                            y_tok_offset=0 if loc_only else tok0,
                            y_total_tokens=0 if loc_only else t_tot,
                            reserve_sms=res_sms,
                            skip_combine=skip_comb,
                        )
            finally:
                if prev_env is None:
                    os.environ.pop("ERGO_MEGAMOE_COMPILE_ONLY", None)
                else:
                    os.environ["ERGO_MEGAMOE_COMPILE_ONLY"] = prev_env
        dist.barrier(group=dg)

    def can_run(self, t_total: int, hidden: int) -> bool:
        # Use deterministic TRT-LLM FP4 MoE for t==1 so core.plan's strict 1e-3 bucket=1 graph
        # parity check is bit-exact (MegaMoE's cross-CTA FP32 atomic sum_sq has 1-ULP arrival jitter).
        return self.ready and 1 < t_total <= self.max_tokens_total and hidden == self.hidden

    def shared_scratch(self, t_total: int, up_dim: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return pre-allocated ``(sh_up_buf[:t], sh_out_buf[:t])`` for zero-alloc side-stream CUDA Graph capture."""
        if not self.ready or t_total > self.sh_static_max_tokens or self.sh_out_buf is None:
            return None, None
        if self.sh_up_buf is None or self.sh_up_buf.shape[1] != up_dim:
            with torch.inference_mode(False):
                self.sh_up_buf = torch.empty(
                    (self.sh_static_max_tokens, up_dim), dtype=torch.bfloat16, device=self.device
                )
        return self.sh_up_buf[:t_total], self.sh_out_buf[:t_total]

    def slice_bounds(self, t_total: int) -> tuple[int, int, int]:
        """Return ``(t_loc, tok0, valid_n)`` for rank-local 1/world slicing of ``t_total`` tokens."""
        t_loc = (t_total + self.world - 1) // self.world
        tok0 = self.rank * t_loc
        valid_n = max(0, min(t_loc, t_total - tok0))
        return t_loc, tok0, valid_n

    def staging_views(self, t_total: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Return ``(mega_xq, mega_xsf_u8, tok_lo, tok_hi)`` for zero-copy write from ``residual_add_norm_mxfp8``."""
        assert self.buf_x is not None and self.buf_x_sf_u8 is not None
        t_loc, tok0, valid_n = self.slice_bounds(t_total)
        return self.buf_x[:t_loc], self.buf_x_sf_u8[:t_loc], tok0, tok0 + valid_n

    def routing_views(self, t_total: int) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
        """Return ``(buf_topk_idx[:t_loc], buf_topk_w[:t_loc], t_loc, tok0, valid_n)``."""
        assert self.buf_topk_idx is not None and self.buf_topk_w is not None
        t_loc, tok0, valid_n = self.slice_bounds(t_total)
        return self.buf_topk_idx[:t_loc], self.buf_topk_w[:t_loc], t_loc, tok0, valid_n

    def get_packed_scales(
        self, up_proj_scale: torch.Tensor, down_proj_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (int(up_proj_scale.data_ptr()), int(down_proj_scale.data_ptr()))
        cached = self._sf_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False):
            l1_sf = _sf_pack_utccp(up_proj_scale)
            l2_sf = _sf_pack_utccp(down_proj_scale)
        self._sf_cache[key] = (l1_sf, l2_sf)
        return l1_sf, l2_sf

    def run_staged(
        self,
        t_total: int,
        up_proj: torch.Tensor,
        up_proj_scale: torch.Tensor,
        down_proj: torch.Tensor,
        down_proj_scale: torch.Tensor,
        expert_output_norm: torch.Tensor,
        *,
        eps: float = 1e-12,
        reserve_sms: int = 12,
        local_only: bool = False,
        skip_combine: bool = False,
    ) -> torch.Tensor:
        """Run persistent SM103 Ergo MegaMoE over pre-staged SymmBuffer.

        When ``local_only=True``, writes only this rank's ``[t_loc, H]`` slice via local TMA store
        (zero NVLink broadcast traffic) for consumption by Twoshot NVLS sequence-sharded ``rn2``.
        """
        assert self.symm_buf is not None and self.symm_hdl is not None
        assert self.routed_mc_buf is not None and self._dummy_y is not None
        t_loc, tok0, _valid_n = self.slice_bounds(t_total)
        l1_sf, l2_sf = self.get_packed_scales(up_proj_scale, down_proj_scale)
        l1_tuple = (up_proj.view(torch.int8), l1_sf)
        l2_tuple = (down_proj.view(torch.int8), l2_sf)
        self.mod.fp8_fp4_mega_moe(
            self._dummy_y[:t_loc],
            l1_tuple,
            l2_tuple,
            sym_buffer=self.symm_buf,
            sym_buffer_ptrs=self.symm_hdl.buffer_ptrs,
            rank_idx=self.rank,
            num_max_tokens_per_rank=self.max_t_loc,
            num_experts=self.num_experts,
            num_topk=self.top_k,
            mma_type="fp8xfp4",
            recipe=(1, 1, 32),
            activation="relu2",
            fast_math=True,
            use_fp8_combine=self._use_fp8_combine_for(t_total),
            global_num_tokens=t_total,
            post_expert_norm=True,
            post_expert_norm_weight=expert_output_norm.contiguous(),
            post_expert_norm_eps=float(eps),
            post_expert_norm_per_expert=True,
            y_multicast_ptr=0 if local_only else self.routed_mc_ptr,
            y_peer_ptrs=[] if local_only else self.routed_peer_ptrs,
            y_tok_offset=0 if local_only else tok0,
            y_total_tokens=0 if local_only else t_total,
            reserve_sms=reserve_sms,
            skip_combine=skip_combine,
        )
        return self._dummy_y[:t_loc] if local_only else self.routed_mc_buf[:t_total]

    def close(self) -> None:
        self._sf_cache.clear()
        self.buf_x = self.buf_x_sf = self.buf_x_sf_u8 = None
        self.buf_topk_idx = self.buf_topk_w = None
        self.routed_mc_buf = self.routed_mc_hdl = None
        self.symm_buf = self.symm_hdl = None
        self._dummy_y = None
        self._combine_ptrs_bf16 = None
        self._combine_ptrs_fp8 = None
        self.ready = False

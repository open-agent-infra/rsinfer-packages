"""``layers.ergo``: Amazon Ergo layer backend (``layers.ergo@1``).

Owns:
- SWA-512 ring-buffer step preparation, fixed CUDA-Graph bucket metadata buffers, & prefix snapshots
  over ``state.swa.slots@1``.
- Kernel dispatch via ``kernels.catalog@1`` (``ergo.*@1``) for RMSNorm, ErgoResidual FP32 updates,
  per-head QK-norm + Interleaved RoPE, SWA ring attention, Layer-0 ReLU^2 Dense FFN, and
  TP=EP MXFP4 MoE + BF16 Shared Expert with single stacked AllReduce.
- FlashInfer TRT-LLM NVLink Hardware AllReduce (``kAllReduce`` with ``fp32_acc=True``) for TP>1 on CUDA,
  falling back cleanly to ``torch.distributed.all_reduce`` when unavailable or disabled.
- Global NoPE layers (``(layer + 1) % 4 == 0``) are executed via ``layers.attn@1`` over
  ``state.kv.paged@1`` (reusing FlashInfer PagedAttention, Radix Cache, and CUDA Graphs).
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from core.contracts.plan import GRAPH, PersistentBatch, PlanKey
from core.contracts.records import BatchPlan
from core.contracts.state import StateDecl
from layers.solutions import Kernels
from models.ergo_config import SWA_KIND

DEFINITIONS = (
    "ergo.rms_norm@1",
    "ergo.residual_add@1",
    "ergo.residual_add_norm@1",
    "ergo.residual_add_norm_mxfp8@1",
    "ergo.moe_residual_add_norm@1",
    "ergo.qk_norm_rope@1",
    "ergo.swa_ring_attn@1",
    "ergo.swa_ring_verify@1",
    "ergo.swa_qkv_verify@1",
    "ergo.global_nope_verify@1",
    "ergo.swa_ring_commit@1",
    "ergo.swa_ring_commit_all@1",
    "ergo.dspark_store_kv@1",
    "ergo.dspark_block_attn@1",
    "ergo.dspark_store_paged_kv@1",
    "ergo.dspark_store_paged_kv_all@1",
    "ergo.dspark_paged_block_attn@1",
    "ergo.dspark_markov_step@1",
    "ergo.relu2_dense@1",
    "ergo.dspark_swiglu@1",
    "ergo.bf16_mm@1",
    "ergo.lm_head_local_argmax@1",
    "ergo.fp8_rowwise_mm@1",
    "ergo.fp8_wo_mm@1",
    "ergo.fp8_relu2_dense@1",
    "ergo.fp8_dspark_swiglu@1",
    "ergo.fp8_fc_mm@1",
    "ergo.silu_and_mul@1",
    "ergo.quant_fp8_rowwise@1",
    "ergo.moe_route@1",
    "ergo.moe_mxfp4_local@1",
    "ergo.lm_unpermute@1",
)

PREFILL_ONLY_DEFINITIONS = (
    "ergo.megamoe_init@1",
    "ergo.norms_cuda_init@1",
    "ergo.nvls_init@1",
    "ergo.lt_init@1",
    "ergo.dspark_store_paged_kv_prefill@1",
    "ergo.global_prefill_trtllm@1",
    "ergo.global_qkv_prefill@1",
    "ergo.swa_qkv_prefill@1",
)


@dataclass(frozen=True)
class _GlobalPrefillPlan:
    """Prepared native page-size-16 metadata for Blackwell ``trtllm-gen`` Global NoPE prefill."""

    step_id: int
    page_size: int
    qo_indptr_cpu: torch.Tensor
    kv_indptr_cpu: torch.Tensor
    kv_page_indices: torch.Tensor
    kv_last_page_len_cpu: torch.Tensor
    out_cache_loc: torch.Tensor


def _on_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type != "cuda":
        return values.to(device)
    return values.pin_memory().to(device, non_blocking=True)


@dataclass(frozen=True)
class GraphBinding:
    """``Binding``: fixed GPU metadata buffers for captured SWA CUDA-Graph buckets."""

    generation: int
    tensors: Mapping[str, torch.Tensor]

    def buffers(self) -> Mapping[str, torch.Tensor]:
        return self.tensors


@dataclass(frozen=True)
class StepMeta:
    """Prepared SWA step metadata for one engine step."""

    phase: str
    bucket: int
    decode: bool
    slot_ids: torch.Tensor
    """``[B]`` int64 (1-based indices into ``state.swa.slots@1``; 0 is padding slot)."""
    pos_ids: torch.Tensor
    """``[B]`` int64 (0-based token start position per row; 0 for padding lanes)."""
    q_lens: list[int]
    start_positions: list[int]
    snap_rows: tuple[tuple[int, int, int, int, int, int], ...] = ()
    """Optional prefix snapshots ``(tok_end, cutoff_pos, dst_slot_1based, span, src_slot_1based, row_idx)``."""
    verify_steps: int = 0
    """When ``> 1``, speculative verify step with ``verify_steps`` tokens per row (read-only until ``commit``)."""
    rows1: torch.Tensor | None = None
    """``[B]`` int64 (1-based indices into ``req_to_token``; 0 for padding lanes)."""
    slot_ids_list: tuple[int, ...] = ()
    """Host-side copy of 1-based slot IDs for eager prefill (eliminates 48x GPU->CPU ``tolist()`` host syncs)."""
    q_offs: torch.Tensor | None = None
    """``[B]`` int64 cumulative token start offsets per row for single-launch batched SWA prefill."""
    q_lens_dev: torch.Tensor | None = None
    """``[B]`` int64 query token counts per row on device for single-launch batched SWA prefill."""


class ErgoLayerBackend:
    """``layers.ergo@1`` backend."""

    def __init__(self, catalog: Any, config: Any, swa_slots: Any, group: Any) -> None:
        self.swa_slots = swa_slots
        self.group = group
        self.tp_size = int(getattr(group, "size", 1)) if group is not None else 1
        self.tp_rank = int(getattr(group, "rank", 0)) if group is not None else 0
        self.kernels = Kernels(catalog, config, "ergo")
        self.meta: StepMeta | None = None
        self.graph_meta: dict[int, StepMeta] = {}
        self.verify_meta: dict[tuple[int, int], StepMeta] = {}
        self.graph_buffers: dict[str, torch.Tensor] = {}
        self.generation = 0
        self._verify_k: dict[int, torch.Tensor] = {}
        self._verify_v: dict[int, torch.Tensor] = {}
        self._verify_window: int = 512
        self._verify_last_meta: StepMeta | None = None
        self._commit_ptrs_cache: tuple[tuple[int, ...], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] | None = None
        self.req_to_token: torch.Tensor | None = None
        self._global_prefill_plan: _GlobalPrefillPlan | None = None
        self._global_prefill_step_id: int = 0
        self._trtllm_prefill_ok: bool | None = None
        self._global_prefill_cfg: tuple[int, str] | None = None

        # Fast NVLink Hardware AllReduce:
        # 1) PyTorch native NVLS multicast (`symm_mem.multimem_all_reduce_`, zero-copy in-place, ~8 us)
        # 2) FlashInfer TRT-LLM symmetric AllReduce (`kAllReduce`, fp32_acc=True) fallback
        # 3) NCCL `dist.all_reduce` fallback
        self._ar_workspace: Any = None
        self._ar_max_tokens: int = 4096
        self._ar_hidden_dim: int = 0
        self._ar_pattern_allreduce: int = 0
        self._fi_comm: Any = None
        self._direct_comm_op: Any = None
        self._symm_ar_buf: torch.Tensor | None = None
        self._symm_handle: Any = None
        self._symm_group_name: str = ""
        self._megamoe: Any = None
        self._megamoe_cfg: tuple[torch.device, int, int, int, int, int] | None = None
        self._norms_cuda_inited: bool = False
        self._norms_cuda_dev: torch.device | None = None
        self._lt: Any = None
        self._lt_inited: bool = False
        self._nvls: Any = None
        self._nvls_cfg: tuple[torch.device, int, int] | None = None
        self._replicate_shared: bool = False
        self._dp_nvls_min_t: int = int(os.environ.get("RSINFER_ERGO_DP_NVLS_MIN_T", "72"))
        self._commit_stream: torch.cuda.Stream | None = None
        self._commit_start_ev: torch.cuda.Event | None = None
        self._commit_done_ev: torch.cuda.Event | None = None
        self._commit_pending: bool = False
        self._commit_keepalive: Any = None

    def _wait_commit(self, device: torch.device | None = None) -> None:
        if not self._commit_pending:
            return
        if self._commit_done_ev is not None:
            dev = device if device is not None else self._norms_cuda_dev
            if dev is not None and dev.type == "cuda":
                torch.cuda.current_stream(dev).wait_event(self._commit_done_ev)
        self._commit_pending = False
        self._commit_keepalive = None

    def _init_lt(self) -> None:
        if self._lt_inited or self._norms_cuda_dev is None:
            return
        try:
            init_fn = self.kernels("prefill", "ergo.lt_init@1")
        except Exception:
            return
        self._lt_inited = True
        try:
            self._lt = init_fn(self.group, self._norms_cuda_dev)
            if self._lt is not None and self.tp_rank == 0:
                print(
                    "[layers.ergo] Instance-scoped SM103 static-workspace cuBLASLt auto-tuned linear active",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception:
            self._lt = None

    def _init_norms_cuda(self) -> None:
        if self._norms_cuda_inited or self._norms_cuda_dev is None:
            return
        try:
            init_fn = self.kernels("prefill", "ergo.norms_cuda_init@1")
        except Exception:
            return
        self._norms_cuda_inited = True
        try:
            ok = bool(init_fn(self.group, self._norms_cuda_dev))
            if ok and self.tp_rank == 0:
                print(
                    "[layers.ergo] Warp-coalesced single-pass CUDA H=8192 residual-norm kernels active",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception:
            pass

    def _init_nvls(self) -> None:
        if self._nvls is not None or self._nvls_cfg is None:
            return
        dev, hidden_size, max_tokens = self._nvls_cfg
        try:
            init_fn = self.kernels("prefill", "ergo.nvls_init@1")
        except Exception:
            return
        try:
            self._nvls = init_fn(self.group, dev, hidden=hidden_size, max_tokens=max_tokens)
            if self._nvls is not None and self.tp_rank == 0:
                dp_tag = f", DP-shared T>={self._dp_nvls_min_t}" if self._replicate_shared else ""
                print(
                    f"[layers.ergo] Hardware NVLS Multicast Twoshot Fused AR+Norm active "
                    f"(isolated-GPU Driver API, max_tokens={self._nvls.max_tokens}{dp_tag})",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as e:
            if self.tp_rank == 0:
                print(
                    f"[layers.ergo] Hardware NVLS Multicast unavailable ({e}); using fallback AR",
                    file=sys.stderr,
                    flush=True,
                )
            self._nvls = None

    def _init_megamoe(self) -> None:
        if self._megamoe is not None or self._megamoe_cfg is None:
            return
        dev, num_experts, top_k, hidden_size, inter, max_tokens = self._megamoe_cfg
        try:
            init_fn = self.kernels("prefill", "ergo.megamoe_init@1")
        except Exception:
            return
        try:
            self._megamoe = init_fn(
                self.group,
                dev,
                num_experts=num_experts,
                top_k=top_k,
                hidden=hidden_size,
                inter=inter,
                max_tokens_total=max_tokens,
            )
            if self._megamoe is not None and self.tp_rank == 0:
                bcast = "NVLS Multicast" if self._megamoe.routed_mc_ptr else "NVLink5 P2P Broadcast"
                print(
                    f"[layers.ergo] Native SM103 Ergo MegaMoE active "
                    f"(ReLU^2 + Per-Expert RMSNorm + {bcast}, max_tokens={self._megamoe.max_tokens_total})",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as e:
            print(
                f"[layers.ergo] Native SM103 Ergo MegaMoE unavailable ({e}); falling back to TRT-LLM MoE",
                file=sys.stderr,
                flush=True,
            )
            self._megamoe = None

    def init_comm_fusion(
        self,
        device: torch.device,
        hidden_size: int,
        *,
        num_experts: int = 256,
        top_k: int = 8,
        inter: int = 4096,
        max_tokens: int = 16384,
        replicate_shared: bool = False,
    ) -> None:
        """Initialize NVLS multicast (`symm_mem`), Native SM103 MegaMoE, and/or TRT-LLM AllReduce for TP>1."""
        self._replicate_shared = bool(replicate_shared and self.tp_size > 1)
        if device.type == "cuda":
            self._norms_cuda_dev = device
            self._init_norms_cuda()
            self._init_lt()
            if self._commit_stream is None and os.environ.get("RSINFER_DISABLE_COMMIT_OVERLAP", "0") != "1":
                self._commit_stream = torch.cuda.Stream(device=device)
                self._commit_start_ev = torch.cuda.Event()
                self._commit_done_ev = torch.cuda.Event()
        if self.tp_size <= 1 or self.group is None:
            return
        if device.type != "cuda" or self.group.device_group is None:
            return
        if os.environ.get("RSINFER_DISABLE_AR_FUSION", "0") == "1":
            return
        self._ar_hidden_dim = hidden_size
        self._nvls_cfg = (device, int(hidden_size), int(max_tokens))
        self._megamoe_cfg = (device, int(num_experts), int(top_k), int(hidden_size), int(inter), int(max_tokens))
        self._init_nvls()
        # 1. Try PyTorch native NVLS hardware multicast symmetric memory (when not already using Driver NVLS)
        if self._nvls is None and self._symm_ar_buf is None and os.environ.get("RSINFER_DISABLE_SYMM_AR", "0") != "1":
            try:
                import torch.distributed._symmetric_memory as symm_mem

                dg = self.group.device_group
                gname = dg.group_name
                with torch.inference_mode(False):
                    buf = symm_mem.empty((self._ar_max_tokens, hidden_size), dtype=torch.bfloat16, device=device)
                hdl = symm_mem.rendezvous(buf, dg)
                # Smoke-test multicast op once outside CUDA Graph capture
                buf[:1].zero_()
                torch.ops.symm_mem.multimem_all_reduce_(buf[:1], "sum", gname)
                self._symm_ar_buf = buf
                self._symm_handle = hdl
                self._symm_group_name = gname
                self._init_megamoe()
                return
            except Exception as e:
                print(
                    f"[layers.ergo] NVLS symm_mem AllReduce unavailable ({e}); trying TRT-LLM AllReduce",
                    file=sys.stderr,
                    flush=True,
                )
                self._symm_ar_buf = None
                self._symm_handle = None
                self._symm_group_name = ""

        if self._ar_workspace is None:
            try:
                fic: Any = importlib.import_module("flashinfer.comm")

                ws = fic.create_allreduce_fusion_workspace(
                    backend="trtllm",
                    world_size=self.tp_size,
                    rank=self.tp_rank,
                    max_token_num=self._ar_max_tokens,
                    hidden_dim=hidden_size,
                    dtype=torch.bfloat16,
                    group=self.group.device_group,
                )
                self._fi_comm = fic
                self._ar_workspace = ws
                self._ar_pattern_allreduce = int(fic.AllReduceFusionPattern.kAllReduce)
                try:
                    self._direct_comm_op = fic.trtllm_ar.get_trtllm_comm_module().trtllm_allreduce_fusion
                except Exception:
                    self._direct_comm_op = None
            except Exception as e:
                print(
                    f"[layers.ergo] TRT-LLM AllReduce unavailable ({e}); falling back to NCCL",
                    file=sys.stderr,
                    flush=True,
                )
                self._ar_workspace = None
        self._init_megamoe()

    def resolve(self, states: Sequence[StateDecl]) -> dict[str, dict[str, str]]:
        _ = states
        decode_defs = {d: {} for d in DEFINITIONS}
        prefill_defs = {**decode_defs, **{d: {} for d in PREFILL_ONLY_DEFINITIONS}}
        resolved = self.kernels.resolve({"prefill": prefill_defs, "decode": decode_defs})
        self._init_norms_cuda()
        self._init_lt()
        self._init_nvls()
        self._init_megamoe()
        return resolved

    def _phase(self) -> str:
        return self.meta.phase if self.meta is not None else "prefill"

    @property
    def binding(self) -> GraphBinding:
        return GraphBinding(self.generation, dict(self.graph_buffers))

    def release_graphs(self) -> None:
        self.graph_meta.clear()
        self.verify_meta.clear()
        self.graph_buffers.clear()
        self.meta = None
        self._verify_last_meta = None
        self.generation += 1

    def _ensure_bucket(self, size: int, device: torch.device) -> StepMeta:
        m = self.graph_meta.get(size)
        if m is not None:
            return m
        with torch.inference_mode(False):
            slot_buf = torch.zeros(size, dtype=torch.int64, device=device)
            pos_buf = torch.zeros(size, dtype=torch.int64, device=device)
        m = StepMeta(
            phase=GRAPH,
            bucket=size,
            decode=True,
            slot_ids=slot_buf,
            pos_ids=pos_buf,
            q_lens=[1] * size,
            start_positions=[0] * size,
            snap_rows=(),
            verify_steps=0,
        )
        self.graph_meta[size] = m
        self.graph_buffers[f"ergo.{size}.slot_ids"] = slot_buf
        self.graph_buffers[f"ergo.{size}.pos_ids"] = pos_buf
        self.generation += 1
        return m

    def _ensure_verify_bucket(self, size: int, steps: int, device: torch.device) -> StepMeta:
        key = (size, steps)
        m = self.verify_meta.get(key)
        if m is not None:
            return m
        with torch.inference_mode(False):
            slot_buf = torch.zeros(size, dtype=torch.int64, device=device)
            pos_buf = torch.zeros(size, dtype=torch.int64, device=device)
            rows1_buf = torch.zeros(size, dtype=torch.int64, device=device)
        m = StepMeta(
            phase=GRAPH,
            bucket=size,
            decode=False,
            slot_ids=slot_buf,
            pos_ids=pos_buf,
            q_lens=[steps] * size,
            start_positions=[0] * size,
            snap_rows=(),
            verify_steps=steps,
            rows1=rows1_buf,
        )
        self.verify_meta[key] = m
        self.graph_buffers[f"ergo.verify.{size}.{steps}.slot_ids"] = slot_buf
        self.graph_buffers[f"ergo.verify.{size}.{steps}.pos_ids"] = pos_buf
        self.graph_buffers[f"ergo.verify.{size}.{steps}.rows1"] = rows1_buf
        self.generation += 1
        return m

    def can_prepare_spec_dev(self, v_bucket: int, steps: int, d_bucket: int) -> bool:
        del d_bucket
        return (v_bucket, steps) in self.verify_meta

    def prepare_verify_graph_dev(
        self,
        batch: PersistentBatch,
        size: int,
        steps: int,
        rids: Sequence[int],
        idx_dev: torch.Tensor,
        start_dev: torch.Tensor,
        start_lb: Sequence[int],
    ) -> bool:
        self._wait_commit(idx_dev.device)
        self._global_prefill_plan = None
        m = self.verify_meta.get((size, steps))
        if m is None or m.rows1 is None:
            return False
        tables = batch.binding.buffers()
        self.req_to_token = tables["req_to_token"]
        slot_map = tables.get(f"slots.{SWA_KIND}")
        if slot_map is None:
            return False
        n = len(rids)
        if n < size:
            m.slot_ids[n:].zero_()
            m.pos_ids[n:].zero_()
            m.rows1[n:].zero_()
        if n > 0:
            m.slot_ids[:n].copy_(slot_map[idx_dev].to(torch.int64))
            m.pos_ids[:n].copy_(start_dev.to(torch.int64))
            m.rows1[:n].copy_(idx_dev.to(torch.int64))
        live_slots = batch.ids(SWA_KIND)
        # In async overlap (up to 3 pending steps), actual start + verify can reach start_lb + 3 * steps
        self._capture_decode_tracks(batch, [int(r) for r in rids], [int(s) for s in start_lb], 3 * steps, live_slots)
        self.meta = m
        self._verify_last_meta = m
        return True

    def prepare(self, batch: PersistentBatch, plan: BatchPlan, key: PlanKey) -> None:
        self._global_prefill_plan = None
        req_to_token = batch.binding.buffers()["req_to_token"]
        self._wait_commit(req_to_token.device)
        self.req_to_token = req_to_token
        device = req_to_token.device
        live_slots = batch.ids(SWA_KIND)
        rows = [int(r) for r in plan.rows.values()]
        starts = [int(p) for p in plan.positions.values()]
        counts = [int(n) for n in plan.num_tokens.values()]

        # Padding row (row == -1, used during eager_padding_step and GraphPlan.capture) maps to slot 0
        slot_1based = [0 if r < 0 else int(live_slots[r][-1]) + 1 for r in rows]
        rows_1based = [0 if r < 0 else r + 1 for r in rows]
        is_verify_plan = plan.phase == "decode" and bool(plan.draft_tokens)

        if key.bucket and is_verify_plan:
            m = self._ensure_verify_bucket(key.bucket, int(plan.draft_tokens), device)
            n = len(rows)
            if n < key.bucket:
                m.slot_ids[n:].zero_()
                m.pos_ids[n:].zero_()
                if m.rows1 is not None:
                    m.rows1[n:].zero_()
            if n > 0:
                m.slot_ids[:n].copy_(_on_device(torch.tensor(slot_1based, dtype=torch.int64), device))
                m.pos_ids[:n].copy_(_on_device(torch.tensor(starts, dtype=torch.int64), device))
                if m.rows1 is not None:
                    m.rows1[:n].copy_(_on_device(torch.tensor(rows_1based, dtype=torch.int64), device))
            self._capture_decode_tracks(batch, rows, starts, int(plan.draft_tokens), live_slots)
            self.meta = m
            self._verify_last_meta = m
            return

        if key.bucket and not is_verify_plan:
            m = self._ensure_bucket(key.bucket, device)
            n = len(rows)
            if n < key.bucket:
                m.slot_ids[n:].zero_()
                m.pos_ids[n:].zero_()
            if n > 0:
                m.slot_ids[:n].copy_(_on_device(torch.tensor(slot_1based, dtype=torch.int64), device))
                m.pos_ids[:n].copy_(_on_device(torch.tensor(starts, dtype=torch.int64), device))
            self.meta = m
            return

        # Snapshot SWA ring slots at mid-chunk radix-cache checkpoints (prefill/extend only; note scheduler sets
        # plan.draft_tokens > 0 even on prefill steps when speculation is enabled, so gate on plan.phase != "decode"!).
        tracked, destinations, cutoffs = batch.track(SWA_KIND)
        snap_rows: list[tuple[int, int, int, int, int, int]] = []
        if tracked and plan.phase != "decode":
            chunk_map: dict[int, tuple[int, int, int, int]] = {}
            off = 0
            for b_i, (r, sp, cnt) in enumerate(zip(rows, starts, counts, strict=True)):
                if r >= 0:
                    chunk_map[r] = (off, sp, cnt, b_i)
                off += cnt
            copy_src: list[int] = []
            copy_dst: list[int] = []
            for r, dst, cutoff in zip(tracked, destinations, cutoffs, strict=True):
                ch = chunk_map.get(int(r))
                if ch is None:
                    continue
                off_r, sp_r, cnt_r, b_i = ch
                if sp_r < int(cutoff) <= sp_r + cnt_r:
                    src_slot = int(live_slots[int(r)][-1])
                    copy_src.append(src_slot)
                    copy_dst.append(int(dst))
                    snap_rows.append(
                        (off_r + int(cutoff) - sp_r, int(cutoff), int(dst) + 1, int(cutoff) - sp_r, src_slot + 1, b_i)
                    )
            if copy_src:
                self.swa_slots.copy(copy_src, copy_dst)

        verify_steps = int(plan.draft_tokens) if is_verify_plan and all(c == plan.draft_tokens for c in counts) else 0
        decode = plan.phase == "decode" and not plan.draft_tokens and all(c == 1 for c in counts)
        phase = "decode" if (decode or verify_steps > 0) else "prefill"

        q_offs_list: list[int] = []
        running_off = 0
        for c in counts:
            q_offs_list.append(running_off)
            running_off += c

        self.meta = StepMeta(
            phase=phase,
            bucket=key.bucket,
            decode=decode,
            slot_ids=_on_device(torch.tensor(slot_1based, dtype=torch.int64), device),
            pos_ids=_on_device(torch.tensor(starts, dtype=torch.int64), device),
            q_lens=counts,
            start_positions=starts,
            snap_rows=tuple(snap_rows),
            verify_steps=verify_steps,
            rows1=_on_device(torch.tensor(rows_1based, dtype=torch.int64), device) if verify_steps > 0 else None,
            slot_ids_list=tuple(slot_1based),
            q_offs=_on_device(torch.tensor(q_offs_list, dtype=torch.int64), device) if phase == "prefill" else None,
            q_lens_dev=_on_device(torch.tensor(counts, dtype=torch.int64), device) if phase == "prefill" else None,
        )
        if verify_steps > 0:
            self._capture_decode_tracks(batch, rows, starts, verify_steps, live_slots)
            self._verify_last_meta = self.meta
        elif self._global_prefill_cfg is not None:
            pg_sz, kv_dt = self._global_prefill_cfg
            self.prepare_global_prefill(batch, plan, pg_sz, kv_dt)

    def _capture_decode_tracks(
        self,
        batch: PersistentBatch,
        rows: list[int],
        starts: list[int],
        verify_steps: int,
        live_slots: Mapping[int, Sequence[int]],
    ) -> None:
        tracked, destinations, uptos = batch.track(SWA_KIND)
        if not tracked:
            self._verify_track_pairs: list[tuple[int, int, int]] = []
            return
        lane = {int(r): i for i, r in enumerate(rows) if r >= 0}
        pairs: list[tuple[int, int, int]] = []
        for r, dst, upto in zip(tracked, destinations, uptos, strict=True):
            ri = int(r)
            if ri not in lane:
                continue
            li = lane[ri]
            u = int(upto)
            # Pure-host fast skip: only sync track_steps on the ~1/256 steps that can cross a grid boundary!
            if u < 0:
                grid = -u
                sp = starts[li]
                if sp // grid == (sp + verify_steps) // grid:
                    continue
            pairs.append((li, int(live_slots[ri][-1]), int(dst)))
        self._verify_track_pairs = pairs

    def bf16_mm(
        self, x: torch.Tensor, weight: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """SM103 auto-tuned static-workspace cuBLASLt BF16 linear (falls back cleanly to ``F.linear``)."""
        return self.kernels(self._phase(), "ergo.bf16_mm@1")(x, weight, out=out)

    def fp8_rowwise_mm(
        self,
        x_fp8: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_x: torch.Tensor,
        scale_w: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SM103 auto-tuned CUTLASS/cuBLASLt per-row FP8-E4M3 linear -> BF16."""
        return self.kernels(self._phase(), "ergo.fp8_rowwise_mm@1")(x_fp8, w_fp8, scale_x, scale_w, out=out)

    def fp8_wo_mm(
        self,
        x_bf16: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_w: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        out_sfd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused PDL per-row E4M3 quantization + SM103 CUTLASS FP8 ``wo`` projection -> BF16 (or MXFP8)."""
        return self.kernels(self._phase(), "ergo.fp8_wo_mm@1")(
            x_bf16, w_fp8, scale_w, out=out, out_sfd=out_sfd
        )

    def fp8_dspark_swiglu(
        self,
        x_in: torch.Tensor,
        w_gu_fp8: torch.Tensor,
        w_gu_scale: torch.Tensor,
        w_dn_fp8: torch.Tensor,
        w_dn_scale: torch.Tensor,
        *,
        scale_x: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SM103 CUTLASS FP8 DSpark SwiGLU FFN with fused PDL silu_and_mul_quant -> BF16."""
        return self.kernels(self._phase(), "ergo.fp8_dspark_swiglu@1")(
            x_in, w_gu_fp8, w_gu_scale, w_dn_fp8, w_dn_scale, scale_x=scale_x, out=out
        )

    def fp8_fc_mm(
        self,
        x_bf16: torch.Tensor,
        w_fc_fp8: torch.Tensor,
        w_fc_scale: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fused PDL per-row E4M3 quantization + SM103 CUTLASS FP8 DSpark ``fc_shard`` projection -> BF16."""
        return self.kernels(self._phase(), "ergo.fp8_fc_mm@1")(x_bf16, w_fc_fp8, w_fc_scale, out=out)

    def can_nvls_ar_res_norm_fp8(self) -> bool:
        return bool(
            self._nvls is not None
            and self._nvls.can_ar_res_norm_fp8()
            and os.environ.get("RSINFER_DISABLE_DSPARK_NVLS_FUSED", "0") != "1"
        )

    def can_nvls_ar_norm_fp8(self) -> bool:
        return bool(
            self._nvls is not None
            and self._nvls.can_ar_norm_fp8()
            and os.environ.get("RSINFER_DISABLE_DSPARK_NVLS_FUSED", "0") != "1"
        )

    def nvls_aux_sc_view(self, t_total: int) -> torch.Tensor:
        """View of FP32 row scales written alongside ``aux_fp8_uc`` by ``nvls_ar_norm_linear_fp8``."""
        assert self._nvls is not None
        return self._nvls.aux_sc_view(t_total)

    def silu_and_mul(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Fused vectorized CUDA ``silu(gate) * up`` over ``[T, 2 * I]`` BF16."""
        return self.kernels(self._phase(), "ergo.silu_and_mul@1")(gate_up)

    def quant_fp8_rowwise(
        self,
        x: torch.Tensor,
        *,
        norm_w: torch.Tensor | None = None,
        eps: float = 1e-12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-pass warp-coalesced per-row dynamic FP8-E4M3 quantization (with optional fused RMSNorm)."""
        if norm_w is not None:
            return self.kernels(self._phase(), "ergo.quant_fp8_rowwise@1")(x, norm_w=norm_w, eps=eps)
        return self.kernels(self._phase(), "ergo.quant_fp8_rowwise@1")(x)

    def dspark_swiglu(
        self,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SM103 DSpark SwiGLU FFN (QuACK gemm_gated + Split-K PDL cuBLASLt, with clean fallback)."""
        return self.kernels(self._phase(), "ergo.dspark_swiglu@1")(
            x, gate_up_weight, down_weight, out=out
        )

    def nvls_ar_norm_linear(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        *,
        fc_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        fp8_out: bool = False,
    ) -> torch.Tensor:
        """Fused row-parallel ``x @ weight.T`` + NVLS AR + H=8192 RMSNorm (zero residual, optional 2x FP8 broadcast)."""
        if (
            self._nvls is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.ndim == 2
            and 0 < x.shape[0] <= self._nvls.max_tokens
            and weight.shape[0] == self._nvls.hidden
            and os.environ.get("RSINFER_DISABLE_DSPARK_NVLS_FUSED", "0") != "1"
        ):
            t = int(x.shape[0])
            buf = self._nvls.br_view(t)
            if (
                fc_fp8 is not None
                and t >= 256
                and int(x.shape[-1]) == 5120
                and int(weight.shape[0]) == 8192
                and os.environ.get("RSINFER_ERGO_DSPARK_FP8_FC", "1") == "1"
            ):
                self.fp8_fc_mm(x, fc_fp8[0], fc_fp8[1], out=buf)
            else:
                self.bf16_mm(x, weight, out=buf)
            if fp8_out and self._nvls.can_ar_norm_fp8():
                return self._nvls.ar_norm_fp8(norm_weight, t, eps)
            return self._nvls.ar_norm(norm_weight, t, eps)
        proj = self.all_reduce_linear(x, weight)
        return self.rms_norm(proj, norm_weight, eps, out_dtype=torch.bfloat16)

    def nvls_ar_res_norm_dspark_swiglu(
        self,
        res_in: torch.Tensor,
        x: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        *,
        swiglu_fp8: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        x_fp8_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused DSpark SwiGLU FFN + NVLS AR + BF16 residual add + H=8192 RMSNorm."""
        if (
            self._nvls is not None
            and res_in.is_cuda
            and res_in.dtype == torch.bfloat16
            and gate_up_weight.dtype == torch.bfloat16
            and down_weight.dtype == torch.bfloat16
            and 0 < res_in.shape[0] <= self._nvls.max_tokens
            and down_weight.shape[0] == self._nvls.hidden
            and res_in.shape[1] == self._nvls.hidden
            and os.environ.get("RSINFER_DISABLE_DSPARK_NVLS_FUSED", "0") != "1"
        ):
            t = int(res_in.shape[0])
            buf = self._nvls.br_view(t)
            if (
                swiglu_fp8 is not None
                and os.environ.get("RSINFER_ERGO_DSPARK_FP8_SWIGLU", "1") == "1"
            ):
                x_in = x_fp8_pair[0] if x_fp8_pair is not None else x
                sx_in = x_fp8_pair[1] if x_fp8_pair is not None else None
                self.fp8_dspark_swiglu(
                    x_in, swiglu_fp8[0], swiglu_fp8[1], swiglu_fp8[2], swiglu_fp8[3], scale_x=sx_in, out=buf
                )
            else:
                self.dspark_swiglu(x, gate_up_weight, down_weight, out=buf)
            return self._nvls.ar_res_norm(res_in, norm_weight, t, eps)
        if swiglu_fp8 is not None and x_fp8_pair is not None:
            proj = self.fp8_dspark_swiglu(
                x_fp8_pair[0], swiglu_fp8[0], swiglu_fp8[1], swiglu_fp8[2], swiglu_fp8[3], scale_x=x_fp8_pair[1]
            )
        else:
            proj = self.dspark_swiglu(x, gate_up_weight, down_weight)
        proj = self.all_reduce(proj)
        hidden = res_in + proj
        normed = self.rms_norm(hidden, norm_weight, eps, out_dtype=torch.bfloat16)
        return hidden, normed

    def nvls_ar_res_norm_dspark_swiglu_fp8(
        self,
        res_in: torch.Tensor,
        x_in: torch.Tensor,
        swiglu_fp8: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        norm_weight: torch.Tensor,
        eps: float,
        *,
        scale_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Fused FP8 DSpark SwiGLU FFN + NVLS AR + BF16 residual + H=8192 RMSNorm + 2x-compressed FP8 broadcast."""
        assert self._nvls is not None and self._nvls.can_ar_res_norm_fp8()
        t = int(res_in.shape[0])
        buf = self._nvls.br_view(t)
        self.fp8_dspark_swiglu(
            x_in, swiglu_fp8[0], swiglu_fp8[1], swiglu_fp8[2], swiglu_fp8[3], scale_x=scale_x, out=buf
        )
        return self._nvls.ar_res_norm_fp8(res_in, norm_weight, t, eps)

    def nvls_ar_res_norm_linear_fp8(
        self,
        res_in: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        *,
        wo_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Fused DSpark ``o_proj`` + NVLS AR + BF16 residual + H=8192 RMSNorm + 2x-compressed FP8 broadcast."""
        assert self._nvls is not None and self._nvls.can_ar_res_norm_fp8()
        t = int(x.shape[0])
        buf = self._nvls.br_view(t)
        if (
            wo_fp8 is not None
            and t >= 144
            and int(x.shape[-1]) == 1024
            and int(weight.shape[0]) == 8192
            and os.environ.get("RSINFER_ERGO_DSPARK_FP8_PROJ", "1") == "1"
        ):
            self.fp8_wo_mm(x, wo_fp8[0], wo_fp8[1], out=buf)
        else:
            self.bf16_mm(x, weight, out=buf)
        return self._nvls.ar_res_norm_fp8(res_in, norm_weight, t, eps)

    def nvls_ar_res_norm_linear(
        self,
        res_in: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
        *,
        wo_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused row-parallel ``x @ weight.T`` + NVLS AR + local BF16 residual add + H=8192 RMSNorm (DSpark fast path)."""
        if (
            self._nvls is not None
            and x.is_cuda
            and res_in.is_cuda
            and x.dtype == torch.bfloat16
            and res_in.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.ndim == 2
            and 0 < x.shape[0] <= self._nvls.max_tokens
            and weight.shape[0] == self._nvls.hidden
            and res_in.shape == (x.shape[0], self._nvls.hidden)
            and os.environ.get("RSINFER_DISABLE_DSPARK_NVLS_FUSED", "0") != "1"
        ):
            t = int(x.shape[0])
            buf = self._nvls.br_view(t)
            if (
                wo_fp8 is not None
                and t >= 144
                and int(x.shape[-1]) == 1024
                and int(weight.shape[0]) == 8192
                and os.environ.get("RSINFER_ERGO_DSPARK_FP8_PROJ", "1") == "1"
            ):
                self.fp8_wo_mm(x, wo_fp8[0], wo_fp8[1], out=buf)
            else:
                self.bf16_mm(x, weight, out=buf)
            return self._nvls.ar_res_norm(res_in, norm_weight, t, eps)
        proj = self.all_reduce_linear(x, weight)
        hidden = res_in + proj
        normed = self.rms_norm(hidden, norm_weight, eps, out_dtype=torch.bfloat16)
        return hidden, normed

    def nvls_tp_argmax(self, local_vals: torch.Tensor, local_gidx: torch.Tensor) -> torch.Tensor | None:
        """1-kernel hardware NVLS 8-byte (val, gidx) TP argmax (returns ``None`` when unavailable)."""
        if (
            self._nvls is not None
            and local_vals.is_cuda
            and 0 < local_vals.shape[0] <= self._nvls.max_ag_m
            and os.environ.get("RSINFER_DISABLE_NVLS_ARGMAX", "0") != "1"
        ):
            return self._nvls.tp_argmax(local_vals, local_gidx)
        return None

    def can_nvls_tp_argmax_partial(self) -> bool:
        return bool(
            self._nvls is not None
            and self._nvls.can_tp_argmax_partial()
            and os.environ.get("RSINFER_DISABLE_NVLS_ARGMAX", "0") != "1"
        )

    def nvls_tp_argmax_partial(
        self,
        partial_vals: torch.Tensor,
        partial_idx: torch.Tensor,
        vocab_offset: int,
    ) -> torch.Tensor | None:
        """Single-CTA PDL fused partial-tile reduction + hardware NVLS TP argmax (wins for small B<=16)."""
        if (
            self._nvls is not None
            and partial_vals.is_cuda
            and 0 < partial_vals.shape[0] <= self._nvls.max_ag_m
            and self._nvls.can_tp_argmax_partial()
            and os.environ.get("RSINFER_DISABLE_NVLS_ARGMAX", "0") != "1"
        ):
            return self._nvls.tp_argmax_partial(partial_vals, partial_idx, vocab_offset)
        return None

    def nvls_tp_argmax_logits(self, local_logits: torch.Tensor, vocab_offset: int) -> torch.Tensor | None:
        """2-kernel zero-AllGather hardware NVLS TP argmax directly over ``[M, local_v]`` BF16 logits."""
        if (
            self._nvls is not None
            and local_logits.is_cuda
            and local_logits.dtype == torch.bfloat16
            and local_logits.ndim == 2
            and 0 < local_logits.shape[0] <= self._nvls.max_ag_m
            and os.environ.get("RSINFER_DISABLE_NVLS_ARGMAX", "0") != "1"
        ):
            return self._nvls.tp_argmax_bf16(local_logits, vocab_offset)
        return None

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        """Public TP AllReduce (NVLS multicast -> TRT-LLM -> NCCL)."""
        return self._all_reduce(x)

    def all_reduce_linear(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Row-parallel ``F.linear(x, weight)`` + TP AllReduce, writing directly into NVLS buffer when active."""
        nvls_min = 32 if self._ar_workspace is not None else 1
        if (
            self._nvls is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.ndim == 2
            and nvls_min <= x.shape[0] <= self._nvls.max_tokens
            and weight.shape[0] == self._nvls.hidden
        ):
            t = int(x.shape[0])
            buf = self._nvls.br_view(t)
            self.bf16_mm(x, weight, out=buf)
            self._nvls.all_reduce_br_inplace(t * self._nvls.hidden)
            return buf
        if (
            self._symm_ar_buf is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and x.ndim == 2
            and 0 < x.shape[0] <= self._ar_max_tokens
            and weight.shape[0] == self._ar_hidden_dim
        ):
            t = x.shape[0]
            buf = self._symm_ar_buf[:t]
            self.bf16_mm(x, weight, out=buf)
            torch.ops.symm_mem.multimem_all_reduce_(buf, "sum", self._symm_group_name)
            return buf
        return self._all_reduce(self.bf16_mm(x, weight))

    def _all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size <= 1 or self.group is None or self.group.device_group is None:
            return x
        nvls_min = 32 if self._ar_workspace is not None else 1
        if (
            self._nvls is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and nvls_min <= x.shape[0] <= self._nvls.max_tokens
            and x.shape[1] == self._nvls.hidden
        ):
            t = int(x.shape[0])
            buf = self._nvls.br_view(t)
            buf.copy_(x)
            self._nvls.all_reduce_br_inplace(t * self._nvls.hidden)
            return buf
        if (
            self._symm_ar_buf is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and 0 < x.shape[0] <= self._ar_max_tokens
            and x.shape[1] == self._ar_hidden_dim
        ):
            t = x.shape[0]
            buf = self._symm_ar_buf[:t]
            buf.copy_(x)
            torch.ops.symm_mem.multimem_all_reduce_(buf, "sum", self._symm_group_name)
            return buf
        if (
            self._ar_workspace is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and 0 < x.shape[0] <= self._ar_max_tokens
            and x.shape[1] == self._ar_hidden_dim
        ):
            t, h = x.shape
            inp = x.contiguous()
            out = torch.empty_like(inp)
            # Stay strictly within TRT-LLM Lamport MAX_COMM_SIZE (<= 4 MiB oneshot; twoshot for t > 32 > tp_size)
            use_os = (t * h * 2 * self.tp_size) <= (4 * 1024 * 1024) or (t <= self.tp_size)
            if self._direct_comm_op is not None and hasattr(self._ar_workspace, "workspace_tensor"):
                self._direct_comm_op(
                    allreduce_in=inp,
                    world_size=self.tp_size,
                    world_rank=self.tp_rank,
                    token_num=t,
                    hidden_dim=h,
                    workspace_ptrs=self._ar_workspace.workspace_tensor,
                    launch_with_pdl=False,
                    use_oneshot=use_os,
                    trigger_completion_at_end=True,
                    fp32_acc=True,
                    pattern_code=self._ar_pattern_allreduce,
                    allreduce_out=out,
                    residual_in=None,
                    residual_out=None,
                    norm_out=None,
                    quant_out=None,
                    scale_out=None,
                    rms_gamma=None,
                    rms_eps=0.0,
                    weight_bias=None,
                    scale_factor=None,
                    layout_code=None,
                    block_quant_group_size=None,
                )
            else:
                self._fi_comm.allreduce_fusion(
                    input=inp,
                    workspace=self._ar_workspace,
                    pattern=self._ar_pattern_allreduce,
                    launch_with_pdl=False,
                    trigger_completion_at_end=True,
                    use_oneshot=use_os,
                    allreduce_out=out,
                    fp32_acc=True,
                )
            return out
        dist.all_reduce(x, group=self.group.device_group)
        return x

    def rms_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        return self.kernels(self._phase(), "ergo.rms_norm@1")(x, weight, eps, out_dtype)

    def residual_add(
        self,
        residual_f32: torch.Tensor,
        branch: torch.Tensor,
        post_norm_weight: torch.Tensor,
        residual_scale: torch.Tensor,
        eps: float,
        alpha_beta: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.kernels(self._phase(), "ergo.residual_add@1")(
            residual_f32, branch, post_norm_weight, residual_scale, eps, alpha_beta=alpha_beta
        )

    def residual_add_norm(
        self,
        residual_f32: torch.Tensor,
        branch: torch.Tensor,
        post_norm_weight: torch.Tensor,
        residual_scale: torch.Tensor,
        next_norm_weight: torch.Tensor,
        eps: float,
        alpha_beta: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        inplace_res: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kernels(self._phase(), "ergo.residual_add_norm@1")(
            residual_f32, branch, post_norm_weight, residual_scale, next_norm_weight, eps,
            alpha_beta=alpha_beta, inplace_res=inplace_res,
        )

    def residual_add_norm_mxfp8(
        self,
        residual_f32: torch.Tensor,
        branch: torch.Tensor,
        post_norm_weight: torch.Tensor,
        residual_scale: torch.Tensor,
        next_norm_weight: torch.Tensor,
        eps: float,
        alpha_beta: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        inplace_res: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        t = int(residual_f32.shape[0]) if residual_f32.ndim >= 2 else 0
        h = int(residual_f32.shape[-1])
        mega = self._megamoe
        mega_dest = mega.staging_views(t) if (mega is not None and mega.can_run(t, h)) else None
        return self.kernels(self._phase(), "ergo.residual_add_norm_mxfp8@1")(
            residual_f32, branch, post_norm_weight, residual_scale, next_norm_weight, eps,
            alpha_beta=alpha_beta, mega_dest=mega_dest, inplace_res=inplace_res,
        )

    def moe_residual_add_norm(
        self,
        residual_f32: torch.Tensor,
        routed: torch.Tensor,
        shared: torch.Tensor,
        shared_norm_weight: torch.Tensor,
        post_norm_weight: torch.Tensor,
        residual_scale: torch.Tensor,
        next_norm_weight: torch.Tensor,
        eps: float,
        alpha_beta: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        inplace_res: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kernels(self._phase(), "ergo.moe_residual_add_norm@1")(
            residual_f32,
            routed,
            shared,
            shared_norm_weight,
            post_norm_weight,
            residual_scale,
            next_norm_weight,
            eps,
            alpha_beta=alpha_beta,
            inplace_res=inplace_res,
        )

    def qk_norm_rope(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        positions: torch.Tensor,
        *,
        eps: float,
        apply_rope: bool,
        rope_theta: float,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        neox: bool = False,
        cos_sin_table: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kernels(self._phase(), "ergo.qk_norm_rope@1")(
            q, k, q_norm_weight, k_norm_weight, positions,
            eps=eps, apply_rope=apply_rope, rope_theta=rope_theta, cos_sin=cos_sin, neox=neox,
            cos_sin_table=cos_sin_table,
        )

    def is_verify_step(self) -> bool:
        return self.meta is not None and self.meta.verify_steps > 1

    def swa_qkv_verify(
        self,
        layer_id: int,
        qkv: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        hq: int,
        hkv: int,
        hd: int,
        window: int,
        scale: float,
        eps: float,
    ) -> torch.Tensor:
        """Fused QKV -> QK-norm + Interleaved RoPE + candidate KV write + SWA-512 verify."""
        m = self.meta
        if m is None or m.verify_steps <= 1:
            raise RuntimeError("swa_qkv_verify called outside verify step")
        steps = m.verify_steps
        b = qkv.shape[0] // steps
        self._verify_window = window
        bufs = self.swa_slots.bind(layer_id).buffers()
        k_ring, v_ring = bufs["k"], bufs["v"]
        vk, vv = self._ensure_verify_kv(layer_id, b, steps, hkv, hd, k_ring.dtype, qkv.device)
        return self.kernels(m.phase, "ergo.swa_qkv_verify@1")(
            qkv, q_norm_weight, k_norm_weight, cos_table, sin_table,
            k_ring, v_ring, m.slot_ids, m.pos_ids, vk, vv,
            steps, hq, hkv, hd, window, scale, eps,
        )

    def global_nope_verify(
        self,
        qkv: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        hq: int,
        hkv: int,
        hd: int,
        scale: float,
        eps: float,
        *,
        page_size: int = 1,
        pack_pages: bool = True,
    ) -> torch.Tensor:
        """Fused QKV -> QK-norm + paged KV scatter + Split-K causal Global NoPE verify."""
        m = self.meta
        r2t = self.req_to_token
        if m is None or m.verify_steps <= 1 or m.rows1 is None or r2t is None:
            raise RuntimeError("global_nope_verify called outside verify step")
        return self.kernels(m.phase, "ergo.global_nope_verify@1")(
            qkv, q_norm_weight, k_norm_weight, k_pool, v_pool, r2t,
            m.rows1, m.pos_ids, m.verify_steps, hq, hkv, hd, scale, eps,
            page_size=page_size, pack_pages=pack_pages,
        )

    def _can_trtllm_prefill(self, device: torch.device, page_size: int, kv_dtype: str) -> bool:
        if (
            device.type != "cuda"
            or page_size not in (16, 32, 64)
            or kv_dtype not in ("auto", "bf16")
            or os.environ.get("RSINFER_DISABLE_ERGO_TRTLLM_PREFILL", "0") == "1"
        ):
            return False
        if self._trtllm_prefill_ok is None:
            ok = False
            try:
                major, _ = torch.cuda.get_device_capability(device)
                if major >= 10:
                    from importlib.util import find_spec

                    sol = self.kernels.catalog.select("ergo.global_prefill_trtllm@1", {})
                    ok = (not sol.fallback) and (find_spec("flashinfer") is not None)
            except Exception:
                ok = False
            self._trtllm_prefill_ok = ok
        return self._trtllm_prefill_ok

    def configure_global_prefill(self, page_size: int, kv_dtype: str, head_dim: int) -> bool:
        """Enable native ``trtllm-gen`` Global NoPE prefill ownership inside ``layers.ergo@1`` when SM100+ is present."""
        if head_dim != 128 or not torch.cuda.is_available():
            self._global_prefill_cfg = None
            return False
        if not self._can_trtllm_prefill(torch.device("cuda:0"), page_size, kv_dtype):
            self._global_prefill_cfg = None
            return False
        self._global_prefill_cfg = (int(page_size), kv_dtype)
        return True

    def has_global_prefill_plan(self) -> bool:
        return self._global_prefill_plan is not None

    def clear_global_prefill_plan(self) -> None:
        self._global_prefill_plan = None

    def prepare_global_prefill(
        self,
        batch: PersistentBatch,
        plan: BatchPlan,
        page_size: int,
        kv_dtype: str,
    ) -> bool:
        """Build native ``page_size``-16 paged metadata for Blackwell ``trtllm-gen`` Global NoPE prefill."""
        self._global_prefill_plan = None
        req_to_token = batch.binding.buffers()["req_to_token"]
        device = req_to_token.device
        if not self._can_trtllm_prefill(device, page_size, kv_dtype):
            return False
        rows = [int(r) for r in plan.rows.values()]
        starts = [int(p) for p in plan.positions.values()]
        counts = [int(n) for n in plan.num_tokens.values()]
        if not rows or any(c <= 0 for c in counts):
            return False
        kv_ids = batch.ids("kv.paged")
        qo_indptr = [0]
        kv_indptr = [0]
        kv_pages: list[int] = []
        kv_last_lens: list[int] = []
        loc_slices: list[torch.Tensor] = []
        for r, sp, cnt in zip(rows, starts, counts, strict=True):
            if r < 0:
                # Padding row (used in startup eager_padding_step): reserved physical page 0.
                qo_indptr.append(qo_indptr[-1] + cnt)
                kv_indptr.append(kv_indptr[-1] + 1)
                kv_pages.append(0)
                kv_last_lens.append(min(cnt, page_size))
                loc_slices.append(req_to_token[0, :cnt])
                continue
            seq_len = sp + cnt
            num_pages = (seq_len + page_size - 1) // page_size
            held = kv_ids.get(r)
            if held is None or len(held) < num_pages:
                return False
            qo_indptr.append(qo_indptr[-1] + cnt)
            kv_indptr.append(kv_indptr[-1] + num_pages)
            # Physical page 0 is reserved for padding; active page ids are 1-based.
            kv_pages.extend(int(p) + 1 for p in held[:num_pages])
            kv_last_lens.append(((seq_len - 1) % page_size) + 1)
            loc_slices.append(req_to_token[r + 1, sp : sp + cnt])
        self._global_prefill_step_id += 1
        self._global_prefill_plan = _GlobalPrefillPlan(
            step_id=self._global_prefill_step_id,
            page_size=page_size,
            qo_indptr_cpu=torch.tensor(qo_indptr, dtype=torch.int32),
            kv_indptr_cpu=torch.tensor(kv_indptr, dtype=torch.int32),
            kv_page_indices=_on_device(torch.tensor(kv_pages, dtype=torch.int32), device),
            kv_last_page_len_cpu=torch.tensor(kv_last_lens, dtype=torch.int32),
            out_cache_loc=torch.cat(loc_slices).to(torch.int64),
        )
        return True

    def global_prefill_trtllm(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        hq: int,
        hkv: int,
        hd: int,
        scale: float,
    ) -> torch.Tensor | None:
        """Run Blackwell ``trtllm-gen`` paged prefill over native ``page_size=16`` pages (returns ``None`` if unavailable)."""
        gp = self._global_prefill_plan
        if gp is None:
            return None
        return self.kernels("prefill", "ergo.global_prefill_trtllm@1")(
            q,
            k,
            v,
            k_pool,
            v_pool,
            gp.out_cache_loc,
            gp.qo_indptr_cpu,
            gp.kv_indptr_cpu,
            gp.kv_page_indices,
            gp.kv_last_page_len_cpu,
            gp.page_size,
            hq,
            hkv,
            hd,
            scale,
            gp.step_id,
        )

    def global_qkv_prefill(
        self,
        qkv: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        hq: int,
        hkv: int,
        hd: int,
        scale: float,
        eps: float,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Run SM103 FA4 CuTe fused QK-Norm + paged KV scatter + causal Global NoPE prefill (returns ``None`` if unavailable)."""
        gp = self._global_prefill_plan
        if gp is None:
            return None
        return self.kernels("prefill", "ergo.global_qkv_prefill@1")(
            qkv,
            q_norm_w,
            k_norm_w,
            k_pool,
            v_pool,
            gp.out_cache_loc,
            gp.qo_indptr_cpu,
            gp.kv_indptr_cpu,
            gp.kv_page_indices,
            gp.kv_last_page_len_cpu,
            gp.page_size,
            hq,
            hkv,
            hd,
            scale,
            eps,
            gp.step_id,
            out=out,
        )

    def lm_head_local_argmax(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        vocab_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """SM103 fused BF16 LM-Head projection + local first-index argmax (returns ``None`` when unavailable)."""
        return self.kernels(self._phase(), "ergo.lm_head_local_argmax@1")(x, weight, vocab_offset)

    def _ensure_verify_kv(self, layer_id: int, b: int, steps: int, hkv: int, hd: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        vk = self._verify_k.get(layer_id)
        if vk is None or vk.shape[0] < b or vk.shape[1] != steps:
            cap_b = max(b, 256)
            with torch.inference_mode(False):
                vk = torch.empty((cap_b, steps, hkv, hd), dtype=dtype, device=device)
                vv = torch.empty((cap_b, steps, hkv, hd), dtype=dtype, device=device)
            self._verify_k[layer_id] = vk
            self._verify_v[layer_id] = vv
            self._commit_ptrs_cache = None
        return self._verify_k[layer_id], self._verify_v[layer_id]

    def swa_qkv_prefill(
        self,
        layer_id: int,
        qkv: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        hq: int,
        hkv: int,
        hd: int,
        window: int,
        scale: float,
        eps: float,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Fused SM103 FA4 CuTe QK-norm + Interleaved RoPE + SWA-512 prefill + ring write (returns ``None`` if unavailable)."""
        m = self.meta
        if (
            m is None
            or m.decode
            or m.verify_steps > 1
            or m.q_offs is None
            or m.q_lens_dev is None
            or not m.q_lens
        ):
            return None
        max_ql = max(m.q_lens)
        if max_ql <= 0:
            return out if (out is not None and tuple(out.shape) == (qkv.shape[0], hq * hd)) else torch.empty((qkv.shape[0], hq * hd), dtype=qkv.dtype, device=qkv.device)
        bufs = self.swa_slots.bind(layer_id).buffers()
        k_ring, v_ring = bufs["k"], bufs["v"]
        res = self.kernels("prefill", "ergo.swa_qkv_prefill@1")(
            qkv,
            q_norm_weight,
            k_norm_weight,
            cos,
            sin,
            k_ring,
            v_ring,
            m.slot_ids,
            m.q_offs,
            m.q_lens_dev,
            m.pos_ids,
            max_ql,
            hq,
            hkv,
            hd,
            window,
            scale,
            eps,
            force_ragged=bool(m.snap_rows),
            out=out,
        )
        if res is None:
            return None
        out_flat, k_packed, v_packed = res
        if m.snap_rows:
            for tok_end, cutoff_pos, dst_slot, span, _src, b_idx in m.snap_rows:
                keep = min(span, window)
                k_shift = b_idx * (window + 128) + window
                src0 = tok_end - keep
                dst_pos = torch.arange(cutoff_pos - keep, cutoff_pos, dtype=torch.int64, device=qkv.device) % window
                k_ring[dst_slot].index_copy_(0, dst_pos, k_packed[src0 + k_shift : tok_end + k_shift].to(k_ring.dtype))
                v_ring[dst_slot].index_copy_(0, dst_pos, v_packed[src0 + k_shift : tok_end + k_shift].to(v_ring.dtype))
        return out_flat

    def swa_attention(
        self,
        layer_id: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        window: int,
        scale: float,
    ) -> torch.Tensor:
        m = self.meta
        if m is None:
            raise RuntimeError("layers.ergo ran before prepare")
        bufs = self.swa_slots.bind(layer_id).buffers()
        k_ring, v_ring = bufs["k"], bufs["v"]
        if m.verify_steps > 1:
            steps = m.verify_steps
            b = q.shape[0] // steps
            self._verify_window = window
            q4 = q.view(b, steps, q.shape[1], q.shape[2])
            k4 = k.view(b, steps, k.shape[1], k.shape[2])
            v4 = v.view(b, steps, v.shape[1], v.shape[2])
            vk, vv = self._ensure_verify_kv(layer_id, b, steps, k.shape[1], k.shape[2], k_ring.dtype, k.device)
            vk[:b].copy_(k4.to(k_ring.dtype))
            vv[:b].copy_(v4.to(v_ring.dtype))
            out4 = self.kernels(m.phase, "ergo.swa_ring_verify@1")(
                q4, k4, v4, k_ring, v_ring, m.slot_ids, m.pos_ids, window, scale
            )
            return out4.reshape(b * steps, q.shape[1], q.shape[2])
        out = self.kernels(m.phase, "ergo.swa_ring_attn@1")(
            q, k, v, k_ring, v_ring, m.slot_ids, m.q_lens, m.start_positions, window, scale,
            pos_ids=m.pos_ids, decode=m.decode, slot_ids_list=m.slot_ids_list,
            q_offs=m.q_offs, q_lens_dev=m.q_lens_dev,
        )
        # Write prefix snapshot ring tails if any row had a radix-cache cutoff in this chunk (eager only)
        if m.snap_rows:
            for tok_end, cutoff_pos, dst_slot, span, _src, _b_idx in m.snap_rows:
                keep = min(span, window)
                src0 = tok_end - keep
                dst_pos = torch.arange(cutoff_pos - keep, cutoff_pos, dtype=torch.int64, device=q.device) % window
                k_ring[dst_slot].index_copy_(0, dst_pos, k[src0:tok_end].to(k_ring.dtype))
                v_ring[dst_slot].index_copy_(0, dst_pos, v[src0:tok_end].to(v_ring.dtype))
        return out

    def commit(self, steps: torch.Tensor, track_steps: torch.Tensor, *, after_event: Any = None) -> None:
        """``CommitBackend``: commit accepted verify K/V tokens ``0..steps[b]`` into SWA-512 rings.

        Also snapshots any row that crossed a Radix-Cache decode tracking boundary (``track_steps[b] >= 0``)
        into its assigned ``StateTrack`` slot BEFORE committing tokens past that boundary.
        """
        m = self._verify_last_meta
        if m is None or not self._verify_k:
            return
        if after_event is not None and steps.is_cuda:
            torch.cuda.current_stream(steps.device).wait_event(after_event)
        swa_gen = int(getattr(self.swa_slots, "generation", 0))
        lids = tuple(self._verify_k.keys())
        vk0 = self._verify_k[lids[0]]
        cache_key = (swa_gen, len(lids), int(vk0.shape[0]), int(vk0.shape[1]))
        cached = self._commit_ptrs_cache
        if cached is None or cached[0] != cache_key:
            k_rings: list[torch.Tensor] = []
            v_rings: list[torch.Tensor] = []
            vks: list[torch.Tensor] = []
            vvs: list[torch.Tensor] = []
            for lid in lids:
                bufs = self.swa_slots.bind(lid).buffers()
                k_rings.append(bufs["k"])
                v_rings.append(bufs["v"])
                vks.append(self._verify_k[lid])
                vvs.append(self._verify_v[lid])
            ptrs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            if k_rings and k_rings[0].is_cuda:
                dev = k_rings[0].device
                with torch.inference_mode(False):
                    ptrs = (
                        torch.tensor([t.data_ptr() for t in k_rings], dtype=torch.int64, device=dev),
                        torch.tensor([t.data_ptr() for t in v_rings], dtype=torch.int64, device=dev),
                        torch.tensor([t.data_ptr() for t in vks], dtype=torch.int64, device=dev),
                        torch.tensor([t.data_ptr() for t in vvs], dtype=torch.int64, device=dev),
                    )
            cached = (cache_key, k_rings, v_rings, vks, vvs, ptrs)
            self._commit_ptrs_cache = cached
        _, k_rings, v_rings, vks, vvs, ptrs = cached

        track_pairs = getattr(self, "_verify_track_pairs", ())
        track_info: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if track_pairs and track_steps.numel() > 0:
            kr0 = k_rings[0]
            can_gpu_track = (
                ptrs is not None
                and steps.is_cuda
                and kr0.dtype == torch.bfloat16
                and kr0.shape[2] == 1
                and kr0.stride(-1) == 1
                and vk0.dtype == torch.bfloat16
                and vk0.stride(-1) == 1
            )
            if can_gpu_track:
                # Zero-host-sync GPU Radix-Cache decode track snapshot (eliminates track_steps.tolist() stall!)
                lanes_t = _on_device(torch.tensor([lane for lane, _, _ in track_pairs], dtype=torch.int64), steps.device)
                srcs_t = _on_device(torch.tensor([src + 1 for _, src, _ in track_pairs], dtype=torch.int64), steps.device)
                dsts_t = _on_device(torch.tensor([dst + 1 for _, _, dst in track_pairs], dtype=torch.int64), steps.device)
                track_info = (lanes_t, srcs_t, dsts_t, track_steps)
            else:
                commit_fn = self.kernels("decode", "ergo.swa_ring_commit@1")
                ts_l = [int(x) for x in track_steps.tolist()]
                hit = [(lane, src, dst, ts_l[lane]) for lane, src, dst in track_pairs if lane < len(ts_l) and ts_l[lane] >= 0]
                if hit:
                    self.swa_slots.copy([src for _, src, _, _ in hit], [dst for _, _, dst, _ in hit])
                    dst_slots = _on_device(torch.tensor([dst + 1 for _, _, dst, _ in hit], dtype=torch.int64), steps.device)
                    lanes_t = _on_device(torch.tensor([lane for lane, _, _, _ in hit], dtype=torch.int64), steps.device)
                    hit_steps = _on_device(torch.tensor([st for _, _, _, st in hit], dtype=torch.int64), steps.device)
                    hit_pos = m.pos_ids.index_select(0, lanes_t)
                    for layer_id, vk in self._verify_k.items():
                        vv = self._verify_v[layer_id]
                        bufs = self.swa_slots.bind(layer_id).buffers()
                        commit_fn(
                            bufs["k"], bufs["v"],
                            vk.index_select(0, lanes_t), vv.index_select(0, lanes_t),
                            dst_slots, hit_pos, hit_steps, self._verify_window,
                        )
        use_aux_commit = (
            self._commit_stream is not None
            and self._commit_start_ev is not None
            and self._commit_done_ev is not None
            and steps.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and (not track_pairs or track_info is not None)
        )
        if use_aux_commit:
            assert self._commit_stream is not None and self._commit_start_ev is not None and self._commit_done_ev is not None
            main_stream = torch.cuda.current_stream(steps.device)
            cstream = self._commit_stream
            self._commit_start_ev.record(main_stream)
            # Keep tensors alive until _wait_commit() so PyTorch allocator cannot recycle them during async commit
            steps.record_stream(cstream)
            if track_info is not None:
                for t_ref in track_info:
                    t_ref.record_stream(cstream)
            self._commit_keepalive = (steps, track_steps, track_info)
            with torch.cuda.stream(cstream):
                cstream.wait_event(self._commit_start_ev)
                if after_event is not None:
                    cstream.wait_event(after_event)
                self.kernels("decode", "ergo.swa_ring_commit_all@1")(
                    k_rings, v_rings, vks, vvs, m.slot_ids, m.pos_ids, steps, self._verify_window,
                    ptrs=ptrs, track_info=track_info,
                )
                self._commit_done_ev.record(cstream)
            self._commit_pending = True
            return
        self.kernels("decode", "ergo.swa_ring_commit_all@1")(
            k_rings, v_rings, vks, vvs, m.slot_ids, m.pos_ids, steps, self._verify_window,
            ptrs=ptrs, track_info=track_info,
        )

    def dspark_store_kv(
        self,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        k_norm_w: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        rows1: torch.Tensor,
        starts: torch.Tensor,
        accepts: torch.Tensor,
        eps: float = 1e-12,
    ) -> None:
        self.kernels("decode", "ergo.dspark_store_kv@1")(
            k_raw, v_raw, k_ring, v_ring, k_norm_w, cos_table, sin_table, rows1, starts, accepts, eps=eps
        )

    def dspark_block_attn(
        self,
        q: torch.Tensor,
        k_blk: torch.Tensor,
        v_blk: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        rows1: torch.Tensor,
        ctx_starts: torch.Tensor,
        ctx_ends: torch.Tensor,
        scale: float,
        causal: bool = False,
    ) -> torch.Tensor:
        return self.kernels("decode", "ergo.dspark_block_attn@1")(
            q, k_blk, v_blk, k_ring, v_ring, rows1, ctx_starts, ctx_ends, scale=scale, causal=causal
        )

    def dspark_store_paged_kv(
        self,
        k_raw: torch.Tensor,
        v_raw: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        req_to_token: torch.Tensor,
        k_norm_w: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        rows1: torch.Tensor,
        starts: torch.Tensor,
        accepts: torch.Tensor,
        eps: float = 1e-12,
    ) -> None:
        self.kernels("decode", "ergo.dspark_store_paged_kv@1")(
            k_raw, v_raw, k_pool, v_pool, req_to_token, k_norm_w, cos_table, sin_table,
            rows1, starts, accepts, eps=eps,
        )

    def dspark_store_paged_kv_all(
        self,
        all_kv: torch.Tensor,
        k_pools: Sequence[torch.Tensor],
        v_pools: Sequence[torch.Tensor],
        k_norm_w_all: torch.Tensor,
        req_to_token: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        rows1: torch.Tensor,
        starts: torch.Tensor,
        accepts: torch.Tensor,
        hkv: int,
        hd: int,
        *,
        eps: float = 1e-12,
        ptrs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.kernels("decode", "ergo.dspark_store_paged_kv_all@1")(
            all_kv, k_pools, v_pools, k_norm_w_all, req_to_token, cos_table, sin_table,
            rows1, starts, accepts, hkv, hd, eps=eps, ptrs=ptrs,
        )

    def lm_unpermute(self, gathered: torch.Tensor) -> torch.Tensor:
        return self.kernels(self._phase(), "ergo.lm_unpermute@1")(gathered)

    def dspark_store_paged_kv_prefill(
        self,
        all_kv: torch.Tensor,
        k_pools: Sequence[torch.Tensor],
        v_pools: Sequence[torch.Tensor],
        k_norm_w_all: torch.Tensor,
        req_to_token: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        tok_row1: torch.Tensor,
        tok_pos: torch.Tensor,
        hkv: int,
        hd: int,
        *,
        eps: float = 1e-12,
        ptrs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.kernels("prefill", "ergo.dspark_store_paged_kv_prefill@1")(
            all_kv, k_pools, v_pools, k_norm_w_all, req_to_token, cos_table, sin_table,
            tok_row1, tok_pos, hkv, hd, eps=eps, ptrs=ptrs,
        )

    def dspark_paged_block_attn(
        self,
        q: torch.Tensor,
        k_blk: torch.Tensor,
        v_blk: torch.Tensor,
        k_pool: torch.Tensor,
        v_pool: torch.Tensor,
        req_to_token: torch.Tensor,
        rows1: torch.Tensor,
        ctx_ends: torch.Tensor,
        window: int,
        scale: float,
        causal: bool = False,
        *,
        page_size: int = 1,
        pack_pages: bool = True,
    ) -> torch.Tensor:
        return self.kernels("decode", "ergo.dspark_paged_block_attn@1")(
            q,
            k_blk,
            v_blk,
            k_pool,
            v_pool,
            req_to_token,
            rows1,
            ctx_ends,
            window=window,
            scale=scale,
            causal=causal,
            page_size=page_size,
            pack_pages=pack_pages,
        )

    def dspark_markov_step(
        self,
        base_logits: torch.Tensor,
        prev_emb: torch.Tensor | None,
        w2_shard: torch.Tensor,
        lm_head_offset: int,
        *,
        prev_tok: torch.Tensor | None = None,
        w1: torch.Tensor | None = None,
        return_partials: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kernels("decode", "ergo.dspark_markov_step@1")(
            base_logits,
            prev_emb,
            w2_shard,
            lm_head_offset,
            prev_tok=prev_tok,
            w1=w1,
            return_partials=return_partials,
        )

    def can_nvls_fused(self, t_total: int, hidden: int) -> bool:
        """True when isolated-GPU Twoshot NVLS sequence-sharded fused AR+Norm + local-only MegaMoE can run.

        Uses 1-roundtrip TRT-LLM oneshot AR for tiny latency-bound steps (``t < 32``, e.g. ``C=1..3``)
        and switches to Twoshot NVLS Fused AR+Norm + local-only MegaMoE for ``32 <= t <= 16384``.
        """
        nvls_min = 32 if self._ar_workspace is not None else 2
        return (
            self._nvls is not None
            and self._megamoe is not None
            and self._megamoe.can_run(t_total, hidden)
            and nvls_min <= t_total <= self._nvls.max_tokens
            and hidden == self._nvls.hidden
        )

    def nvls_slice_bounds(self, t_total: int) -> tuple[int, int, int]:
        assert self._nvls is not None
        return self._nvls.slice_bounds(t_total)

    def nvls_wo_local(
        self,
        attn_flat: torch.Tensor,
        wo_weight: torch.Tensor,
        *,
        wo_fp8: tuple[torch.Tensor, torch.Tensor] | None = None,
        mxfp8: bool = False,
    ) -> bool:
        assert self._nvls is not None
        t = int(attn_flat.shape[0])
        if (
            mxfp8
            and wo_fp8 is not None
            and t >= int(os.environ.get("RSINFER_ERGO_MXFP8_WO_MIN_T", "576"))
            and int(attn_flat.shape[-1]) == 1024
            and int(wo_weight.shape[0]) == 8192
            and os.environ.get("RSINFER_ERGO_FP8_WO", "1") == "1"
            and os.environ.get("RSINFER_ERGO_MXFP8_WO", "1") == "1"
            and self._nvls.can_dp_mxfp8_wo(t)
            and self._lt is not None
            and getattr(self._lt, "_cutlass_fp8", None) is not None
        ):
            out_fp8, out_sfd = self._nvls.br_mxfp8_views(t)
            self.fp8_wo_mm(attn_flat, wo_fp8[0], wo_fp8[1], out=out_fp8, out_sfd=out_sfd)
            return True
        buf = self._nvls.br_view(t)
        if (
            wo_fp8 is not None
            and (t >= 360 or (t >= 144 and (t % 8) == 0))
            and int(attn_flat.shape[-1]) == 1024
            and int(wo_weight.shape[0]) == 8192
            and os.environ.get("RSINFER_ERGO_FP8_WO", "1") == "1"
        ):
            self.fp8_wo_mm(attn_flat, wo_fp8[0], wo_fp8[1], out=buf)
            return False
        self.bf16_mm(attn_flat, wo_weight, out=buf)
        return False

    def nvls_dense_ffn_local(
        self,
        x: torch.Tensor,
        up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        *,
        dense_fp8: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        assert self._nvls is not None
        phase = self._phase()
        t = int(x.shape[0])
        buf = self._nvls.br_view(t)
        if (
            dense_fp8 is not None
            and t >= int(os.environ.get("RSINFER_ERGO_FP8_DENSE_MIN_T", "576"))
            and os.environ.get("RSINFER_ERGO_FP8_DENSE", "1") == "1"
        ):
            self.kernels(phase, "ergo.fp8_relu2_dense@1")(
                x,
                dense_fp8[0],
                dense_fp8[1],
                dense_fp8[2],
                dense_fp8[3],
                out=buf,
            )
            return
        self.kernels(phase, "ergo.relu2_dense@1")(x, up_weight, down_weight, out=buf)

    def nvls_rn1_plain(
        self,
        res_shard: torch.Tensor,
        post_w: torch.Tensor,
        alpha_beta: tuple[torch.Tensor, torch.Tensor],
        next_w: torch.Tensor,
        eps: float,
        t_total: int,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> torch.Tensor:
        assert self._nvls is not None
        alpha, beta = alpha_beta
        return self._nvls.rn1_plain(
            res_shard, post_w, alpha, beta, next_w, t_total, eps, write_aux=write_aux, aux_slot=aux_slot
        )

    def nvls_rn1_mega(
        self,
        res_shard: torch.Tensor,
        post_w: torch.Tensor,
        alpha_beta: tuple[torch.Tensor, torch.Tensor],
        next_w: torch.Tensor,
        eps: float,
        t_total: int,
    ) -> torch.Tensor:
        assert self._nvls is not None and self._megamoe is not None
        alpha, beta = alpha_beta
        mxq, mxsf, _tok_lo, _tok_hi = self._megamoe.staging_views(t_total)
        return self._nvls.rn1_mega(res_shard, post_w, alpha, beta, next_w, mxq, mxsf, t_total, eps)

    def _tp_shared_weights(self, w: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return rank-local TP-sliced views of ``(shared_up_proj, shared_down_proj)`` (zero-copy when replicated)."""
        su = w["feed_forward.shared_up_proj"]
        sd = w["feed_forward.shared_down_proj"]
        if self._replicate_shared and self.tp_size > 1:
            local_i = int(su.shape[0]) // self.tp_size
            c0 = self.tp_rank * local_i
            return su.narrow(0, c0, local_i), sd.narrow(1, c0, local_i)
        return su, sd

    def can_nvls_dp_fused(self, t_total: int, hidden: int) -> bool:
        """True when 1-barrier Data-Parallel replicated shared_expert + sequence-sharded NVLS path is optimal."""
        return (
            self._replicate_shared
            and t_total >= self._dp_nvls_min_t
            and self.can_nvls_fused(t_total, hidden)
        )

    def nvls_dp_rn1_mega(
        self,
        res_shard: torch.Tensor,
        post_w: torch.Tensor,
        alpha_beta: tuple[torch.Tensor, torch.Tensor],
        next_w: torch.Tensor,
        eps: float,
        t_total: int,
        *,
        mxfp8: bool = False,
    ) -> torch.Tensor:
        """1-barrier Reduce-Scatter + rn1 + MXFP8 -> local ``[valid_n, H]`` BF16 (zero NVLS broadcast!)."""
        assert self._nvls is not None and self._megamoe is not None
        alpha, beta = alpha_beta
        mxq, mxsf, _tok_lo, _tok_hi = self._megamoe.staging_views(t_total)
        if mxfp8:
            return self._nvls.dp_p2p_mxfp8_rn1_mega(res_shard, post_w, alpha, beta, next_w, mxq, mxsf, t_total, eps)
        return self._nvls.dp_rn1_mega(res_shard, post_w, alpha, beta, next_w, mxq, mxsf, t_total, eps)

    def nvls_dp_moe_ffn_local(
        self,
        x_loc: torch.Tensor,
        w: Mapping[str, torch.Tensor],
        t_total: int,
        *,
        top_k: int,
        routed_scaling_factor: float,
        eps: float,
        shared_fp8: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run local-only cuBLAS+CUDA route + overlapped DP replicated shared_expert + local-only MegaMoE on ``T/8`` rows."""
        assert self._nvls is not None and self._megamoe is not None
        phase = self._phase()
        mega = self._megamoe
        buf_idx, buf_w, t_loc, _tok0, valid_n = mega.routing_views(t_total)
        sh_up_full = w["feed_forward.shared_up_proj"]
        sh_dn_full = w["feed_forward.shared_down_proj"]
        sh_up_buf, sh_out_buf = self._nvls.dp_shared_scratch(valid_n, int(sh_up_full.shape[0]))
        # Overlap replicated DP shared_expert on shared_stream across decode AND prefill (T <= 16384):
        # hides 35-51 us/L (~2.0-3.16 ms/step) behind moe_route and MegaMoE straggler waits.
        overlap_max_t = int(os.environ.get("RSINFER_ERGO_DP_OVERLAP_MAX_T", "16385"))
        overlap_capable = (
            t_total < overlap_max_t
            and mega.shared_stream is not None
            and mega.ev_fork is not None
            and mega.ev_join is not None
            and os.environ.get("RSINFER_DISABLE_DP_SHARED_OVERLAP", "0") != "1"
        )
        overlap_dp = valid_n > 0 and overlap_capable
        fp8_shared_min_t = int(
            os.environ.get("RSINFER_ERGO_FP8_SHARED_PREFILL_MIN_T", "72")
            if phase == "prefill"
            else os.environ.get("RSINFER_ERGO_FP8_SHARED_MIN_T", "72")
        )
        # SM-throttled overlapped FP8 CUTLASS shared_expert (sh_sms=16 across all T<=16384) eliminates
        # SM & L2 contention with persistent MegaMoE (-2.52ms/16K chunk!). Reserve 4 SMs for 1024<=T<=4096
        # (72 clean 2-SM clusters for MegaMoE + 2 concurrent shared clusters: -0.66..-1.27ms/step at C=128/256)
        # and 2 SMs for small decode (T<1024) and large prefill (T>4096).
        fp8_shared_max_t = int(os.environ.get("RSINFER_ERGO_FP8_SHARED_OVERLAP_MAX_T", "16385"))
        fp8_shared_ready = (
            shared_fp8 is not None
            and t_total >= fp8_shared_min_t
            and os.environ.get("RSINFER_ERGO_FP8_SHARED", "1") == "1"
        )
        # SM103 MegaMoE + SharedMxFp8 scheduling (validated on SH_I=8192 balanced + skewed):
        # - T < 2048: pre-launch overlap_dp with res_sms=2, sh_sms=16 (hides Shared behind route + MegaMoE).
        # - 2048 <= T <= 2560 (C=224..256 decode): MegaMoE-first (res_sms=10 -> 138 SMs) + SharedMxFp8 (sh_sms=10).
        # - T > 2560 (4K/8K/16K prefill): serial MegaMoE (res_sms=0, full 148 SMs) -> SharedMxFp8 (full 148 SMs),
        #   saving -1.36 ms/chunk at 4K skewed prefill and eliminating L2/SM contention at 8K/16K.
        serial_fp8_min_t = int(os.environ.get("RSINFER_ERGO_FP8_SHARED_SERIAL_MIN_T", "2048"))
        overlap_after_max_t = int(os.environ.get("RSINFER_ERGO_FP8_SHARED_OVERLAP_AFTER_MAX_T", "2560"))
        post_mega_fp8 = (
            fp8_shared_ready
            and t_total >= serial_fp8_min_t
            and os.environ.get("RSINFER_ERGO_FP8_SHARED_SERIAL", "1") == "1"
        )
        overlap_after_mega = (
            post_mega_fp8
            and valid_n > 0
            and overlap_capable
            and t_total <= overlap_after_max_t
        )
        serial_fp8_after_mega = post_mega_fp8 and not overlap_after_mega
        if post_mega_fp8:
            overlap_dp = False
        use_fp8_shared = (
            fp8_shared_ready
            and valid_n > 0
            and ((not overlap_dp) or t_total < fp8_shared_max_t)
        )
        res_sms_env = os.environ.get("RSINFER_DP_RESERVE_SMS")
        if overlap_after_mega:
            res_sms = int(res_sms_env) if res_sms_env is not None else 10
        elif serial_fp8_after_mega:
            res_sms = int(res_sms_env) if res_sms_env is not None else 0
        elif not overlap_capable:
            res_sms = 0
        elif res_sms_env is not None:
            res_sms = int(res_sms_env)
        else:
            res_sms = 2
        sh_sms: int | None = 16 if (overlap_dp and use_fp8_shared) else None
        if overlap_dp:
            main_stream = torch.cuda.current_stream(x_loc.device)
            sh_stream = mega.shared_stream
            ev_fork = mega.ev_fork
            ev_join = mega.ev_join
            assert sh_stream is not None and ev_fork is not None and ev_join is not None
            ev_fork.record(main_stream)
            with torch.cuda.stream(sh_stream):
                sh_stream.wait_event(ev_fork)
                if use_fp8_shared and shared_fp8 is not None:
                    sh_x_in, sh_sx_in, sh_y_out = self._nvls.dp_shared_fp8_views(x_loc, sh_out_buf)
                    self.kernels(phase, "ergo.fp8_relu2_dense@1")(
                        sh_x_in,
                        shared_fp8[0],
                        shared_fp8[1],
                        shared_fp8[2],
                        shared_fp8[3],
                        out=sh_y_out,
                        sms=sh_sms,
                        scale_x=sh_sx_in,
                    )
                else:
                    self.kernels(phase, "ergo.relu2_dense@1")(
                        x_loc,
                        sh_up_full,
                        sh_dn_full,
                        out=sh_out_buf,
                        up_buf=sh_up_buf,
                    )
                ev_join.record(sh_stream)
        self.kernels(phase, "ergo.moe_route@1")(
            x_loc,
            w["feed_forward.gate_kernel"],
            w["feed_forward.router_bias"],
            top_k,
            routed_scaling_factor,
            out_idx=buf_idx,
            out_w=buf_w,
            pad_rows=t_loc,
        )
        if not overlap_dp and not post_mega_fp8 and valid_n > 0:
            if use_fp8_shared and shared_fp8 is not None:
                sh_x_in, sh_sx_in, sh_y_out = self._nvls.dp_shared_fp8_views(x_loc, sh_out_buf)
                self.kernels(phase, "ergo.fp8_relu2_dense@1")(
                    sh_x_in,
                    shared_fp8[0],
                    shared_fp8[1],
                    shared_fp8[2],
                    shared_fp8[3],
                    out=sh_y_out,
                    scale_x=sh_sx_in,
                )
            else:
                self.kernels(phase, "ergo.relu2_dense@1")(
                    x_loc,
                    sh_up_full,
                    sh_dn_full,
                    out=sh_out_buf,
                    up_buf=sh_up_buf,
                )
        if overlap_after_mega:
            main_stream = torch.cuda.current_stream(x_loc.device)
            assert mega.ev_fork is not None
            mega.ev_fork.record(main_stream)
        routed_local = mega.run_staged(
            t_total,
            w["feed_forward.up_proj"],
            w["feed_forward.up_proj_scale"],
            w["feed_forward.down_proj"],
            w["feed_forward.down_proj_scale"],
            w["feed_forward.expert_output_norm.scale"],
            eps=eps,
            reserve_sms=res_sms,
            local_only=True,
            skip_combine=self._use_fused_combine_rn2(t_total),
        )
        if overlap_after_mega and shared_fp8 is not None:
            main_stream = torch.cuda.current_stream(x_loc.device)
            sh_stream = mega.shared_stream
            ev_fork = mega.ev_fork
            ev_join = mega.ev_join
            assert sh_stream is not None and ev_fork is not None and ev_join is not None
            with torch.cuda.stream(sh_stream):
                sh_stream.wait_event(ev_fork)
                sh_x_in, sh_sx_in, sh_y_out = self._nvls.dp_shared_fp8_views(x_loc, sh_out_buf)
                self.kernels(phase, "ergo.fp8_relu2_dense@1")(
                    sh_x_in,
                    shared_fp8[0],
                    shared_fp8[1],
                    shared_fp8[2],
                    shared_fp8[3],
                    out=sh_y_out,
                    sms=max(res_sms, 4),
                    scale_x=sh_sx_in,
                )
                ev_join.record(sh_stream)
            main_stream.wait_event(ev_join)
        elif serial_fp8_after_mega and valid_n > 0 and shared_fp8 is not None:
            sh_x_in, sh_sx_in, sh_y_out = self._nvls.dp_shared_fp8_views(x_loc, sh_out_buf)
            self.kernels(phase, "ergo.fp8_relu2_dense@1")(
                sh_x_in,
                shared_fp8[0],
                shared_fp8[1],
                shared_fp8[2],
                shared_fp8[3],
                out=sh_y_out,
                scale_x=sh_sx_in,
            )
        if overlap_dp:
            assert mega.ev_join is not None
            torch.cuda.current_stream(x_loc.device).wait_event(mega.ev_join)
        return routed_local, sh_out_buf

    def _use_fused_combine_rn2(self, t_total: int) -> bool:
        """True when MegaMoE combine is fused directly into NVLS ``dp_rn2`` / ``dp_rn2_fp8``."""
        return bool(
            os.environ.get("RSINFER_ERGO_FUSED_COMBINE_RN2", "1") == "1"
            and self._megamoe is not None
            and self._megamoe.world == 8
            and self._megamoe.has_combine_ptrs()
            and self._nvls is not None
            and self._nvls.can_combine_dp_rn2()
            and t_total >= self._dp_nvls_min_t
        )

    def can_nvls_dp_rn2_fp8(self) -> bool:
        """True when 2x-compressed FP8 NVLS ``dp_rn2`` broadcast is available and enabled."""
        if os.environ.get("RSINFER_ERGO_FP8_RN2", "1") == "0":
            return False
        return bool(self._nvls is not None and self._nvls.can_dp_rn2_fp8())

    def nvls_dp_rn2_fp8(
        self,
        res_shard: torch.Tensor,
        routed_local: torch.Tensor,
        shared_local: torch.Tensor,
        sh_w: torch.Tensor,
        post_w: torch.Tensor,
        alpha_beta: tuple[torch.Tensor, torch.Tensor],
        next_w: torch.Tensor,
        eps: float,
        t_total: int,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """1-barrier local ``routed_local + shared_local`` rn2 + 2x-compressed FP8 NVLS All-Gather."""
        assert self._nvls is not None
        alpha, beta = alpha_beta
        if self._use_fused_combine_rn2(t_total):
            assert self._megamoe is not None
            ptrs, use_fp8_c = self._megamoe.combine_ptrs_for(t_total)
            return self._nvls.combine_dp_rn2_fp8(
                ptrs,
                self._megamoe.max_t_loc,
                use_fp8_c,
                res_shard,
                shared_local,
                sh_w,
                post_w,
                alpha,
                beta,
                next_w,
                t_total,
                eps,
                write_aux=write_aux,
                aux_slot=aux_slot,
            )
        return self._nvls.dp_rn2_fp8(
            res_shard,
            routed_local,
            shared_local,
            sh_w,
            post_w,
            alpha,
            beta,
            next_w,
            t_total,
            eps,
            write_aux=write_aux,
            aux_slot=aux_slot,
        )

    def nvls_dequant_fp8_rowwise(self, x_fp8: torch.Tensor, x_sc: torch.Tensor) -> torch.Tensor:
        """Fast local HBM dequantization ``(x_fp8 [T, 8192], x_sc [T]) -> BF16 [T, 8192]``."""
        assert self._nvls is not None
        return self._nvls.dequant_fp8_rowwise(x_fp8, x_sc)

    def nvls_dp_rn2(
        self,
        res_shard: torch.Tensor,
        routed_local: torch.Tensor,
        shared_local: torch.Tensor,
        sh_w: torch.Tensor,
        post_w: torch.Tensor,
        alpha_beta: tuple[torch.Tensor, torch.Tensor],
        next_w: torch.Tensor,
        eps: float,
        t_total: int,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> torch.Tensor:
        """1-barrier local ``routed_local + shared_local`` rn2 + NVLS All-Gather ``out_x`` (+ optional ``aux``)."""
        assert self._nvls is not None
        alpha, beta = alpha_beta
        if self._use_fused_combine_rn2(t_total):
            assert self._megamoe is not None
            ptrs, use_fp8_c = self._megamoe.combine_ptrs_for(t_total)
            return self._nvls.combine_dp_rn2(
                ptrs,
                self._megamoe.max_t_loc,
                use_fp8_c,
                res_shard,
                shared_local,
                sh_w,
                post_w,
                alpha,
                beta,
                next_w,
                t_total,
                eps,
                write_aux=write_aux,
                aux_slot=aux_slot,
            )
        return self._nvls.dp_rn2(
            res_shard,
            routed_local,
            shared_local,
            sh_w,
            post_w,
            alpha,
            beta,
            next_w,
            t_total,
            eps,
            write_aux=write_aux,
            aux_slot=aux_slot,
        )

    def nvls_moe_ffn_local(
        self,
        x: torch.Tensor,
        w: Mapping[str, torch.Tensor],
        *,
        top_k: int,
        routed_scaling_factor: float,
        eps: float,
    ) -> torch.Tensor:
        """Run local-only MegaMoE (zero routed NVLink broadcast) overlapped with shared_stream -> NVLS ``br_uc``."""
        assert self._nvls is not None and self._megamoe is not None
        phase = self._phase()
        t = int(x.shape[0])
        mega = self._megamoe
        main_stream = torch.cuda.current_stream(x.device)
        sh_stream = mega.shared_stream
        ev_fork = mega.ev_fork
        ev_join = mega.ev_join

        sh_up, sh_dn = self._tp_shared_weights(w)
        sh_buf = self._nvls.br_view(t)
        sh_up_buf, _ = mega.shared_scratch(t, int(sh_up.shape[0]))
        buf_idx, buf_w, t_loc, tok0, valid_n = mega.routing_views(t)

        ev_fork.record(main_stream)
        with torch.cuda.stream(sh_stream):
            sh_stream.wait_event(ev_fork)
            self.kernels(phase, "ergo.relu2_dense@1")(
                x,
                sh_up,
                sh_dn,
                out=sh_buf,
                up_buf=sh_up_buf,
            )
            ev_join.record(sh_stream)

        self.kernels(phase, "ergo.moe_route@1")(
            x[tok0 : tok0 + valid_n],
            w["feed_forward.gate_kernel"],
            w["feed_forward.router_bias"],
            top_k,
            routed_scaling_factor,
            out_idx=buf_idx,
            out_w=buf_w,
            pad_rows=t_loc,
        )
        tp_res_sms = int(os.environ.get("RSINFER_TP_RESERVE_SMS", "2"))
        routed_local = mega.run_staged(
            t,
            w["feed_forward.up_proj"],
            w["feed_forward.up_proj_scale"],
            w["feed_forward.down_proj"],
            w["feed_forward.down_proj_scale"],
            w["feed_forward.expert_output_norm.scale"],
            eps=eps,
            reserve_sms=tp_res_sms,
            local_only=True,
        )
        main_stream.wait_event(ev_join)
        return routed_local

    def nvls_rn2(
        self,
        res_shard: torch.Tensor,
        routed_local: torch.Tensor,
        sh_w: torch.Tensor,
        post_w: torch.Tensor,
        alpha_beta: tuple[torch.Tensor, torch.Tensor],
        next_w: torch.Tensor,
        eps: float,
        t_total: int,
        *,
        write_aux: bool = False,
        aux_slot: int = -1,
    ) -> torch.Tensor:
        assert self._nvls is not None
        alpha, beta = alpha_beta
        return self._nvls.rn2(
            res_shard,
            routed_local,
            sh_w,
            post_w,
            alpha,
            beta,
            next_w,
            t_total,
            eps,
            write_aux=write_aux,
            aux_slot=aux_slot,
        )

    def can_nvls_aux_p2p(self) -> bool:
        return bool(self._nvls is not None and self._nvls.can_aux_p2p())

    def nvls_aux_p2p_view(self, t_total: int) -> torch.Tensor:
        assert self._nvls is not None
        return self._nvls.aux_p2p_view(t_total)

    def nvls_aux_slice(self, t_total: int, c_lo: int, c_hi: int) -> torch.Tensor:
        assert self._nvls is not None
        return self._nvls.aux_slice(t_total, c_lo, c_hi)

    def output_proj(self, attn_flat: torch.Tensor, wo_weight: torch.Tensor) -> torch.Tensor:
        return self.all_reduce_linear(attn_flat, wo_weight)

    def dense_ffn(self, x: torch.Tensor, up_weight: torch.Tensor, down_weight: torch.Tensor) -> torch.Tensor:
        if (
            self._symm_ar_buf is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and 0 < x.shape[0] <= self._ar_max_tokens
            and down_weight.shape[0] == self._ar_hidden_dim
        ):
            buf = self._symm_ar_buf[: x.shape[0]]
            self.kernels(self._phase(), "ergo.relu2_dense@1")(x, up_weight, down_weight, out=buf)
            torch.ops.symm_mem.multimem_all_reduce_(buf, "sum", self._symm_group_name)
            return buf
        out = self.kernels(self._phase(), "ergo.relu2_dense@1")(x, up_weight, down_weight)
        return self._all_reduce(out)

    def moe_ffn_parts(
        self,
        x: torch.Tensor,
        w: Mapping[str, torch.Tensor],
        *,
        top_k: int,
        routed_scaling_factor: float,
        expert_offset: int,
        eps: float,
        x_quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """TP=EP MXFP4 MoE + BF16 Shared Expert returning reduced ``(routed_full, shared_full)`` for fused norm+residual."""
        phase = self._phase()
        t, h = int(x.shape[0]), int(x.shape[1])
        sh_up, sh_dn = self._tp_shared_weights(w)
        mega = self._megamoe
        if (
            mega is not None
            and mega.can_run(t, h)
            and x.is_cuda
            and int(w["feed_forward.router_bias"].shape[0]) == mega.num_experts
        ):
            # Native SM103 Ergo MegaMoE (ReLU^2 + Per-Expert RMSNorm + NVLS/P2P Broadcast) +
            # 100% overlapped BF16 Shared Expert on dedicated shared_stream + single half-size AR!
            main_stream = torch.cuda.current_stream(x.device)
            sh_stream = mega.shared_stream
            ev_fork = mega.ev_fork
            ev_join = mega.ev_join

            use_symm_sh = (
                self._symm_ar_buf is not None
                and t <= self._ar_max_tokens
                and h == self._ar_hidden_dim
            )
            sh_buf = self._symm_ar_buf[:t] if use_symm_sh and self._symm_ar_buf is not None else None

            sh_up_buf, sh_out_buf = mega.shared_scratch(t, int(sh_up.shape[0]))
            sh_target = sh_buf if sh_buf is not None else sh_out_buf
            buf_idx, buf_w, t_loc, tok0, valid_n = mega.routing_views(t)

            ev_fork.record(main_stream)
            with torch.cuda.stream(sh_stream):
                sh_stream.wait_event(ev_fork)
                if sh_target is not None:
                    self.kernels(phase, "ergo.relu2_dense@1")(
                        x,
                        sh_up,
                        sh_dn,
                        out=sh_target,
                        up_buf=sh_up_buf,
                    )
                    sh_local = sh_target
                else:
                    sh_local = self.kernels(phase, "ergo.relu2_dense@1")(x, sh_up, sh_dn)
                ev_join.record(sh_stream)

            # 1/world sliced router writes directly into SymmBuffer (8x less work, zero pre_dispatch!)
            self.kernels(phase, "ergo.moe_route@1")(
                x[tok0 : tok0 + valid_n],
                w["feed_forward.gate_kernel"],
                w["feed_forward.router_bias"],
                top_k,
                routed_scaling_factor,
                out_idx=buf_idx,
                out_w=buf_w,
                pad_rows=t_loc,
            )
            routed_full = mega.run_staged(
                t,
                w["feed_forward.up_proj"],
                w["feed_forward.up_proj_scale"],
                w["feed_forward.down_proj"],
                w["feed_forward.down_proj_scale"],
                w["feed_forward.expert_output_norm.scale"],
                eps=eps,
                reserve_sms=12 if t <= 512 else 8,
            )
            main_stream.wait_event(ev_join)
            # Single half-size AllReduce for shared expert + global NVLink barrier for routed P2P/multicast stores!
            if sh_buf is not None:
                torch.ops.symm_mem.multimem_all_reduce_(sh_buf, "sum", self._symm_group_name)
                shared_full = sh_buf
            else:
                shared_full = self._all_reduce(sh_local)
            return routed_full, shared_full

        topk_idx, topk_w = self.kernels(phase, "ergo.moe_route@1")(
            x, w["feed_forward.gate_kernel"], w["feed_forward.router_bias"], top_k, routed_scaling_factor
        )
        use_symm = (
            self.tp_size > 1
            and self.group is not None
            and self.group.device_group is not None
            and self._symm_ar_buf is not None
            and x.is_cuda
            and 0 < 2 * t <= self._ar_max_tokens
            and x.shape[1] == self._ar_hidden_dim
        )
        if use_symm:
            # Zero-copy Direct-to-NVLS: routed MoE & shared expert write BF16 directly into symm_mem buffer!
            assert self._symm_ar_buf is not None
            buf = self._symm_ar_buf[: 2 * t]
            self.kernels(phase, "ergo.moe_mxfp4_local@1")(
                x,
                topk_idx,
                topk_w,
                w["feed_forward.up_proj"],
                w["feed_forward.up_proj_scale"],
                w["feed_forward.down_proj"],
                w["feed_forward.down_proj_scale"],
                w["feed_forward.expert_output_norm.scale"],
                expert_offset=expert_offset,
                num_experts=int(w["feed_forward.router_bias"].shape[0]),
                eps=eps,
                x_quant=x_quant,
                out=buf[:t],
            )
            self.kernels(phase, "ergo.relu2_dense@1")(x, sh_up, sh_dn, out=buf[t:])
            torch.ops.symm_mem.multimem_all_reduce_(buf, "sum", self._symm_group_name)
            return buf[:t], buf[t:]

        routed_local = self.kernels(phase, "ergo.moe_mxfp4_local@1")(
            x,
            topk_idx,
            topk_w,
            w["feed_forward.up_proj"],
            w["feed_forward.up_proj_scale"],
            w["feed_forward.down_proj"],
            w["feed_forward.down_proj_scale"],
            w["feed_forward.expert_output_norm.scale"],
            expert_offset=expert_offset,
            num_experts=int(w["feed_forward.router_bias"].shape[0]),
            eps=eps,
            x_quant=x_quant,
        )
        shared_local = self.kernels(phase, "ergo.relu2_dense@1")(x, sh_up, sh_dn)
        if self.tp_size > 1 and self.group is not None and self.group.device_group is not None:
            if (
                self._ar_workspace is not None
                and x.is_cuda
                and 0 < 2 * t <= self._ar_max_tokens
                and x.shape[1] == self._ar_hidden_dim
            ):
                stacked_bf16 = torch.cat((routed_local.to(torch.bfloat16), shared_local.to(torch.bfloat16)), dim=0)
                reduced = self._all_reduce(stacked_bf16)
                return reduced[:t], reduced[t:]
            stacked = torch.cat((routed_local.to(torch.bfloat16), shared_local.to(torch.bfloat16)), dim=0).contiguous()
            dist.all_reduce(stacked, group=self.group.device_group)
            return stacked[:t], stacked[t:]
        return routed_local, shared_local

    def moe_ffn(
        self,
        x: torch.Tensor,
        w: Mapping[str, torch.Tensor],
        *,
        top_k: int,
        routed_scaling_factor: float,
        expert_offset: int,
        eps: float,
    ) -> torch.Tensor:
        """TP=EP MXFP4 MoE + BF16 Shared Expert with single stacked AllReduce."""
        routed_full, shared_full = self.moe_ffn_parts(
            x,
            w,
            top_k=top_k,
            routed_scaling_factor=routed_scaling_factor,
            expert_offset=expert_offset,
            eps=eps,
        )
        shared_normed = self.rms_norm(
            shared_full, w["feed_forward.shared_expert_output_norm.scale"], eps=eps, out_dtype=torch.float32
        )
        return routed_full.float() + shared_normed


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        backend = ErgoLayerBackend(
            ctx.use("kernels.catalog@1"),
            config,
            ctx.use("state.swa.slots@1"),
            ctx.use("comm.group@1"),
        )
        ctx.provide("layers.ergo@1", backend)

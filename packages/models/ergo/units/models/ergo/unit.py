"""``models.ergo``: Amazon Ergo text decoder (``ErgoForCausalLM``), ``model@1``.

Follows the four-layer RSInfer boundary:
- Declares rank-local TP=EP weights (F32 embeddings/norms/residual scales, BF16 attention/dense/shared/output,
  MXFP4 U8+UE8M0 routed MoE experts) to ``state.weights@1``.
- Declares ``kv.paged`` for the 16 Global NoPE layers (delegated to ``layers.attn@1``) and
  ``swa.slots`` for the 48 Local SWA-512 layers (delegated to ``layers.ergo@1``).
- Preserves the exact FP32 residual stream and variance-preserving ``ErgoResidual`` sandwich updates.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from core.contracts.model import Assembly
from kernels import ergo_formats as formats
from models.ergo.dspark import ErgoDSparkRunner
from models.ergo_config import KV_KIND, SWA_KIND, ErgoConfig

_DECL_BYTES = MappingProxyType({"u8": 1, "i8": 1, "bf16": 2, "f16": 2, "f32": 4, "i32": 4, "i64": 8, "f64": 8})
_LAYER_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.(.+)$")

_EXPERT_DIM0_TAILS = frozenset({
    "feed_forward.up_proj",
    "feed_forward.up_proj_scale",
    "feed_forward.down_proj",
    "feed_forward.down_proj_scale",
    "feed_forward.expert_output_norm.scale",
})

_COL_PARALLEL_TAILS = frozenset({
    "feed_forward.up.weight",
})

_ROW_PARALLEL_TAILS = frozenset({
    "attention.wo.weight",
    "feed_forward.down.weight",
})

_TRANSPOSED_COL_TAILS = frozenset({
    # Published checkpoint stores [in=H, out=I]; transpose to [out=I, in=H] then TP-slice dim 0
    "feed_forward.shared_up_proj",
})

_TRANSPOSED_ROW_TAILS = frozenset({
    # Published checkpoint stores [in=I, out=H]; transpose to [out=H, in=I] then TP-slice dim 1
    "feed_forward.shared_down_proj",
})

_PREFILL_PIECEWISE_BUCKETS = (16, 64, 128, 256, 512, 1088, 2176, 3264, 4352, 6144, 8192, 12288, 16384)


@dataclass
class _PiecewisePrefillBucket:
    """Per-bucket piecewise CUDA Graphs for short-prefill FFN + NVLS AR + next-QKV across all 64 layers."""

    bucket: int
    res_buf: torch.Tensor       # [bucket, H] fp32 (live residual across layers, or Layer-0 init input under NVLS)
    attn_buf: torch.Tensor      # [bucket, q_dim] bf16
    qkv_buf: torch.Tensor       # [bucket, q_dim + 2 * kv_dim] bf16
    final_x_buf: torch.Tensor   # [bucket, H] bf16
    init_graph: Any
    layer_graphs: list[Any]
    use_nvls: bool = False
    use_aux_p2p: bool = False
    res_shard_buf: torch.Tensor | None = None
    tok0: int = 0
    valid_n: int = 0


class _ErgoDSparkDrafter:
    """``core.contracts.plan.BlockDrafter`` adapter around ``ErgoDSparkRunner``."""

    def __init__(self, model: ErgoForCausalLM) -> None:
        self._model = model

    def validate_spec_config(self, config: Any) -> int:
        algorithm = str(config["spec.algorithm"] or "")
        if not algorithm:
            return 0
        if algorithm != "dspark":
            raise ValueError(
                f"spec.algorithm = {algorithm!r}: Ergo supports \"\" (off) or \"dspark\" "
                "(pass --speculative-algorithm dspark --draft-model <dir>)"
            )
        tokens = int(config["spec.num_draft_tokens"])
        if tokens < 2:
            raise ValueError(f"spec.num_draft_tokens = {tokens} must be >= 2 for dspark")
        if not self._model.dspark_path:
            raise ValueError("spec.algorithm = 'dspark' requires ergo.dspark_path (--draft-model <dir>)")
        return tokens

    def supports_async_draft(self, batch_size: int) -> bool:
        return self._model.dspark is not None and self._model.dspark.can_step_graph(batch_size)

    def prefill_draft(
        self,
        rows: Sequence[int],
        starts: Sequence[int],
        counts: Sequence[int],
        sampled: torch.Tensor,
        target_hidden: torch.Tensor,
        *,
        sample_at: Sequence[int] | None = None,
    ) -> torch.Tensor:
        if self._model.dspark is None:
            raise RuntimeError("prefill_draft called without ErgoDSparkRunner")
        return self._model.dspark.prefill_draft(
            rows, starts, counts, sampled, target_hidden, sample_at=sample_at
        )

    def step_draft(
        self,
        idx: torch.Tensor,
        starts: torch.Tensor,
        accepts: torch.Tensor,
        last_tokens: torch.Tensor,
        target_hidden: torch.Tensor,
    ) -> torch.Tensor:
        if self._model.dspark is None:
            raise RuntimeError("step_draft called without ErgoDSparkRunner")
        return self._model.dspark.step_draft(idx, starts, accepts, last_tokens, target_hidden)

    def reset_rows(self, rows: set[int] | None = None) -> None:
        if self._model.dspark is not None:
            self._model.dspark.reset_rows(None if rows is None else sorted(rows))


class ErgoForCausalLM:
    """``model@1`` for Amazon Ergo TP=EP text inference."""

    def __init__(
        self,
        cfg: ErgoConfig,
        page_size: int,
        kv_dtype: str,
        services: Mapping[str, Any],
        *,
        draft_tokens: int = 0,
        dspark_path: str = "",
        max_rows: int = 64,
        max_context: int = 8192,
    ) -> None:
        self.cfg = cfg
        self.page_size = page_size
        self.kv_dtype = kv_dtype
        self.draft_tokens = int(draft_tokens) if (draft_tokens and dspark_path) else 0
        self.dspark_path = dspark_path
        self.max_rows = int(max_rows)
        self.max_context = int(max_context)
        self.dspark: ErgoDSparkRunner | None = None
        self.block_drafter = _ErgoDSparkDrafter(self)
        self.weights = services["state.weights@1"]
        self.holder = services["state.holder@1"]
        self.kv = services["state.kv.paged@1"]
        self.swa_slots = services["state.swa.slots@1"]
        self.attn = services["layers.attn@1"]
        self.ergo_layers = services["layers.ergo@1"]
        self.group = services.get("comm.group@1")
        self.tp_size = int(getattr(self.group, "size", 1)) if self.group is not None else 1
        self.tp_rank = int(getattr(self.group, "rank", 0)) if self.group is not None else 0
        self.local_q_heads, self.local_kv_heads, self.head_dim = cfg.local_attn_dims(self.tp_size)
        self.local_experts = cfg.num_experts // self.tp_size
        self.expert_offset = self.tp_rank * self.local_experts

        self._num_dspark_layers = 0
        if self.draft_tokens > 0 and self.dspark_path:
            dspark_cfg_path = os.path.join(self.dspark_path, "config.json")
            if os.path.isfile(dspark_cfg_path):
                with open(dspark_cfg_path) as f:
                    self._num_dspark_layers = int(json.load(f).get("num_hidden_layers", 5))

        cfg_gp = getattr(self.ergo_layers, "configure_global_prefill", None)
        self._has_trtllm_global_prefill = bool(
            cfg_gp is not None and cfg_gp(self.page_size, self.kv_dtype, self.head_dim)
        )
        # With DSpark verify + SM100+ trtllm-gen Global prefill, layers.ergo@1 handles 100% of both
        # Prefill and Verify Global NoPE attention: dropping layers.attn@1 from backends avoids dead
        # verify KV_INDICES + ~2.8 GB dead verify buffers and unlocks device-resident verify_dev overlap.
        self._owns_global_attn = bool(self.draft_tokens > 0 and self._has_trtllm_global_prefill)

        layer_services = [
            "layers.ergo@1" if (self._owns_global_attn or not cfg.is_global(i)) else "layers.attn@1"
            for i in range(cfg.num_hidden_layers)
        ]
        self._replicate_shared = (
            self.tp_size > 1
            and cfg.hidden_size == 8192
            and torch.cuda.is_available()
            and os.environ.get("RSINFER_DISABLE_DP_SHARED", "0") != "1"
            and torch.cuda.get_device_properties(0).total_memory >= 120 * (1024**3)
        )
        self._assembly = Assembly(
            layer_services,
            cfg.states(
                page_size=page_size,
                tp_size=self.tp_size,
                kv_dtype=kv_dtype,
                num_dspark_layers=self._num_dspark_layers,
            ),
            cfg.weights(tp_size=self.tp_size, replicate_shared=self._replicate_shared),
        )
        self._views: list[Any] = []
        self._cached: tuple[tuple[int, int], list[Mapping[str, torch.Tensor]]] = ((-1, -1), [])
        self._alpha_beta: list[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = []
        self._wqkv_fp8: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        self._wo_fp8: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        self._shared_fp8: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
        self._dense_fp8: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
        self._rope_cap = max(self.max_context + 128, 65536)
        self._rope_table = formats.PreallocatedRoPETable(cfg.head_dim, cfg.rope_theta, initial_len=self._rope_cap)
        self._has_local = any(cfg.is_local(i) for i in range(cfg.num_hidden_layers))
        self._first_global_layer = next((i for i in range(cfg.num_hidden_layers) if not cfg.is_local(i)), -1)
        self._piecewise_buckets: dict[int, _PiecewisePrefillBucket] = {}
        self._piecewise_pool: Any = None
        self._piecewise_shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None
        self._piecewise_max_t: int = int(os.environ.get("RSINFER_ERGO_PREFILL_PIECEWISE_MAX", "16384"))

    @property
    def assembly(self) -> Assembly:
        return self._assembly

    @property
    def backends(self) -> Mapping[str, Any]:
        out: dict[str, Any] = {"layers.ergo@1": self.ergo_layers}
        if not self._owns_global_attn and any(self.cfg.is_global(i) for i in range(self.cfg.num_hidden_layers)):
            out["layers.attn@1"] = self.attn
        return out

    @property
    def stores(self) -> Mapping[str, Any]:
        out: dict[str, Any] = {SWA_KIND: self.swa_slots}
        if any(s.kind == KV_KIND for s in self._assembly.states):
            out[KV_KIND] = self.kv
        return out

    @property
    def hidden_size(self) -> int:
        return self.cfg.hidden_size

    @property
    def dtype(self) -> str:
        return "bf16"

    def wants_weight(self, name: str) -> bool:
        """Filter checkpoint tensors before reading from disk (skip layers past ``num_hidden_layers``)."""
        norm = name.removeprefix("model.")
        if norm in ("tok_embeddings.weight", "norm.weight", "output.weight"):
            return not (norm == "output.weight" and self.cfg.tie_word_embeddings)
        m = _LAYER_RE.match(name)
        if m is None:
            return False
        return int(m.group(1)) < self.cfg.num_hidden_layers

    def weight_rows(self, name: str) -> tuple[int, int] | None:
        """Return ``(start, end)`` dim-0 slice for rank-local TP=EP reading (avoids reading other ranks' 7/8 experts)."""
        if self.tp_size <= 1:
            return None
        norm = name.removeprefix("model.")
        if norm == "output.weight" and not self.cfg.tie_word_embeddings:
            shard = self.cfg.vocab_size // self.tp_size
            return self.tp_rank * shard, (self.tp_rank + 1) * shard
        m = _LAYER_RE.match(name)
        if m is None:
            return None
        tail = m.group(2)
        if tail in _EXPERT_DIM0_TAILS:
            return self.expert_offset, self.expert_offset + self.local_experts
        if tail == "feed_forward.up.weight":
            shard = self.cfg.first_dense_intermediate_size // self.tp_size
            return self.tp_rank * shard, (self.tp_rank + 1) * shard
        return None

    def _slice_dim0(self, data: torch.Tensor, target_rows: int | None = None) -> torch.Tensor:
        if self.tp_size == 1 or (target_rows is not None and data.shape[0] == target_rows):
            return data
        shard = data.shape[0] // self.tp_size
        return data.narrow(0, self.tp_rank * shard, shard)

    def _slice_dim1(self, data: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return data
        shard = data.shape[1] // self.tp_size
        return data.narrow(1, self.tp_rank * shard, shard)

    def _slice_wqkv(self, data: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return data
        cfg = self.cfg
        q_full = cfg.num_attention_heads * cfg.head_dim
        kv_full = cfg.num_key_value_heads * cfg.head_dim
        q_shard = self.local_q_heads * cfg.head_dim
        kv_shard = self.local_kv_heads * cfg.head_dim
        q_part = data.narrow(0, self.tp_rank * q_shard, q_shard)
        if cfg.num_key_value_heads >= self.tp_size:
            kv_rank = self.tp_rank
        else:
            kv_rank = self.tp_rank // (self.tp_size // cfg.num_key_value_heads)
        k_part = data.narrow(0, q_full + kv_rank * kv_shard, kv_shard)
        v_part = data.narrow(0, q_full + kv_full + kv_rank * kv_shard, kv_shard)
        return torch.cat((q_part, k_part, v_part), dim=0)

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        params: Mapping[str, torch.Tensor],
    ) -> set[str]:
        loaded: set[str] = set()
        for raw, data in weights:
            norm = raw.removeprefix("model.")
            if norm in ("tok_embeddings.weight", "norm.weight"):
                params[norm].copy_(data)
                loaded.add(norm)
                continue
            if norm == "output.weight":
                if norm in params:
                    params[norm].copy_(self._slice_dim0(data, params[norm].shape[0]))
                    loaded.add(norm)
                continue

            m = _LAYER_RE.match(raw)
            if m is None:
                continue
            layer_idx = int(m.group(1))
            if layer_idx >= self.cfg.num_hidden_layers:
                continue
            tail = m.group(2)
            dest = f"layers.{layer_idx}.{tail}"
            if dest not in params:
                continue

            if tail == "attention.wqkv.weight":
                params[dest].copy_(self._slice_wqkv(data))
            elif tail in _COL_PARALLEL_TAILS:
                params[dest].copy_(self._slice_dim0(data, params[dest].shape[0]))
            elif tail in _ROW_PARALLEL_TAILS:
                params[dest].copy_(self._slice_dim1(data))
            elif tail in _TRANSPOSED_COL_TAILS:
                t_data = data.transpose(0, 1)
                params[dest].copy_(
                    t_data if self._replicate_shared else self._slice_dim0(t_data, params[dest].shape[0])
                )
            elif tail in _TRANSPOSED_ROW_TAILS:
                t_data = data.transpose(0, 1)
                params[dest].copy_(t_data if self._replicate_shared else self._slice_dim1(t_data))
            elif tail in _EXPERT_DIM0_TAILS:
                sliced = (
                    data
                    if data.shape[0] == self.local_experts
                    else data.narrow(0, self.expert_offset, self.local_experts)
                )
                if params[dest].dtype == torch.uint8:
                    sliced = sliced.contiguous().view(torch.uint8)
                params[dest].copy_(sliced)
            else:
                params[dest].copy_(data)
            loaded.add(dest)
        return loaded

    def start(self) -> None:
        a = self._assembly
        self.weights.declare(a.weights)
        weights_bytes = sum(math.prod(d.shape) * _DECL_BYTES[d.format] for d in a.weights)
        self.holder.size(a.states, weights_bytes)
        kv_decls = [s for s in a.states if s.kind == KV_KIND]
        swa_decls = [s for s in a.states if s.kind == SWA_KIND]
        if kv_decls:
            self.kv.declare(kv_decls)
        if swa_decls:
            self.swa_slots.declare(swa_decls)
        self.weights.load()
        self._views = [self.weights.bind(f"layers.{i}.") for i in range(self.cfg.num_hidden_layers)]
        self._views.append(self.weights.bind(""))
        top = self._views[-1].buffers()
        dev = top["tok_embeddings.weight"].device
        if self._has_local:
            self._rope_table.ensure(self._rope_cap, dev)
        if hasattr(self.ergo_layers, "init_comm_fusion"):
            self.ergo_layers.init_comm_fusion(
                dev,
                self.cfg.hidden_size,
                num_experts=self.cfg.num_experts,
                top_k=self.cfg.num_experts_per_tok,
                inter=self.cfg.moe_intermediate_size,
                replicate_shared=self._replicate_shared,
            )
        if self.draft_tokens > 0 and self.dspark_path:
            lm_head_w = top["tok_embeddings.weight"] if self.cfg.tie_word_embeddings else top["output.weight"]
            self.dspark = ErgoDSparkRunner(
                dspark_dir=self.dspark_path,
                max_rows=self.max_rows,
                max_context=self.max_context,
                draft_tokens=self.draft_tokens,
                tp_size=self.tp_size,
                tp_rank=self.tp_rank,
                device=dev,
                embed_weight=top["tok_embeddings.weight"],
                lm_head_weight=lm_head_w,
                layers_backend=self.ergo_layers,
                group=self.group,
                kv_store=self.kv if self._num_dspark_layers > 0 else None,
                kv_layer_base=self.cfg.num_hidden_layers,
                page_size=self.page_size,
            )

    def close(self) -> None:
        self._cached = ((-1, -1), [])
        self._alpha_beta.clear()
        self._wqkv_fp8.clear()
        self._wo_fp8.clear()
        self._shared_fp8.clear()
        self._dense_fp8.clear()
        self._piecewise_buckets.clear()
        self._piecewise_shared = None
        self._piecewise_pool = None
        self._views.clear()
        self.dspark = None

    def _layer_weights(self) -> list[Mapping[str, torch.Tensor]]:
        gen = self.weights.bind("").generation
        fills = getattr(self.weights, "fills", 0)
        key = (gen, fills)
        if self._cached[0] != key:
            views = [v.buffers() for v in self._views]
            self._cached = (key, views)
            self._piecewise_buckets.clear()
            self._alpha_beta = [
                (
                    formats.ergo_residual_alpha_beta(views[i]["post_attention_residual.scale"]),
                    formats.ergo_residual_alpha_beta(views[i]["post_ffn_residual.scale"]),
                )
                for i in range(self.cfg.num_hidden_layers)
            ]
            self._wqkv_fp8 = []
            if (
                fills > 0
                and self.tp_size > 1
                and os.environ.get("RSINFER_ERGO_FP8_RN2", "1") == "1"
                and hasattr(self.ergo_layers, "can_nvls_dp_rn2_fp8")
                and self.ergo_layers.can_nvls_dp_rn2_fp8()
            ):
                with torch.inference_mode(False):
                    for i in range(self.cfg.num_hidden_layers):
                        wqkv_w = views[i]["attention.wqkv.weight"]
                        if i >= 2 and wqkv_w.is_cuda and wqkv_w.dtype == torch.bfloat16:
                            wf = wqkv_w.float()
                            sc = (wf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
                            wq = (wf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                            self._wqkv_fp8.append((wq, sc))
                        else:
                            self._wqkv_fp8.append(None)
            self._wo_fp8 = []
            if (
                fills > 0
                and self.tp_size > 1
                and os.environ.get("RSINFER_ERGO_FP8_WO", "1") == "1"
            ):
                with torch.inference_mode(False):
                    for i in range(self.cfg.num_hidden_layers):
                        wo_w = views[i]["attention.wo.weight"]
                        if (
                            wo_w.is_cuda
                            and wo_w.dtype == torch.bfloat16
                            and tuple(wo_w.shape) == (8192, 1024)
                        ):
                            wf = wo_w.float()
                            sc = (wf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
                            wq = (wf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                            self._wo_fp8.append((wq, sc))
                        else:
                            self._wo_fp8.append(None)
            self._shared_fp8 = []
            if (
                fills > 0
                and self.tp_size > 1
                and os.environ.get("RSINFER_ERGO_FP8_SHARED", "1") == "1"
            ):
                mxfp8_quant_fn: Any = None
                if (
                    os.environ.get("RSINFER_ERGO_MXFP8_SHARED", "1") == "1"
                    and os.environ.get("RSINFER_DISABLE_CUTLASS_FP8", "0") != "1"
                    and torch.cuda.is_available()
                    and torch.cuda.get_device_capability()[0] >= 10
                ):
                    try:
                        import flashinfer as _fi  # type: ignore[import-not-found]

                        mxfp8_quant_fn = getattr(_fi, "mxfp8_quantize", None)
                    except Exception:
                        mxfp8_quant_fn = None
                with torch.inference_mode(False):
                    for i in range(self.cfg.num_hidden_layers):
                        if not self.cfg.is_moe(i):
                            self._shared_fp8.append(None)
                            continue
                        su = views[i]["feed_forward.shared_up_proj"]
                        sd = views[i]["feed_forward.shared_down_proj"]
                        sh_inter = int(su.shape[0])
                        if (
                            su.is_cuda
                            and sd.is_cuda
                            and su.dtype == torch.bfloat16
                            and sd.dtype == torch.bfloat16
                            and sh_inter in (4096, 8192)
                            and int(su.shape[1]) == 8192
                            and tuple(sd.shape) == (8192, sh_inter)
                        ):
                            suf = su.float()
                            susc = (suf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
                            suq = (suf / susc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                            del suf
                            if sh_inter == 8192 and mxfp8_quant_fn is not None:
                                sdq_raw, sdsf_raw = mxfp8_quant_fn(sd.contiguous(), is_sf_swizzled_layout=True)
                                self._shared_fp8.append((suq, susc, sdq_raw.contiguous(), sdsf_raw.contiguous()))
                            else:
                                sdf = sd.float()
                                sdsc = (sdf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
                                sdq = (sdf / sdsc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                                del sdf
                                self._shared_fp8.append((suq, susc, sdq, sdsc))
                        else:
                            self._shared_fp8.append(None)
            self._dense_fp8 = []
            if (
                fills > 0
                and self.tp_size > 1
                and os.environ.get("RSINFER_ERGO_FP8_DENSE", "1") == "1"
            ):
                with torch.inference_mode(False):
                    for i in range(self.cfg.num_hidden_layers):
                        if self.cfg.is_moe(i):
                            self._dense_fp8.append(None)
                            continue
                        du = views[i]["feed_forward.up.weight"]
                        dd = views[i]["feed_forward.down.weight"]
                        if (
                            du.is_cuda
                            and dd.is_cuda
                            and du.dtype == torch.bfloat16
                            and dd.dtype == torch.bfloat16
                            and tuple(du.shape) == (4096, 8192)
                            and tuple(dd.shape) == (8192, 4096)
                        ):
                            duf = du.float()
                            dusc = (duf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
                            duq = (duf / dusc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                            ddf = dd.float()
                            ddsc = (ddf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)).contiguous()
                            ddq = (ddf / ddsc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                            self._dense_fp8.append((duq, dusc, ddq, ddsc))
                        else:
                            self._dense_fp8.append(None)
            if self.dspark is not None and fills > 0:
                self.dspark.refresh_lm_head_fp8()
        return self._cached[1]

    def _get_piecewise_bucket(
        self,
        bucket: int,
        weights: list[Mapping[str, torch.Tensor]],
        device: torch.device,
    ) -> _PiecewisePrefillBucket:
        pw = self._piecewise_buckets.get(bucket)
        if pw is not None:
            return pw
        cfg, layers = self.cfg, self.ergo_layers
        eps = cfg.rms_norm_eps
        num_layers = cfg.num_hidden_layers
        top = weights[num_layers]
        q_dim = self.local_q_heads * self.head_dim
        kv_dim = self.local_kv_heads * self.head_dim
        can_nvls_fn = getattr(layers, "can_nvls_fused", None)
        use_nvls = bool(can_nvls_fn is not None and can_nvls_fn(bucket, cfg.hidden_size))
        can_dp_nvls_fn = getattr(layers, "can_nvls_dp_fused", None)
        use_dp_nvls = bool(use_nvls and can_dp_nvls_fn is not None and can_dp_nvls_fn(bucket, cfg.hidden_size))
        aux_layer_ids = (
            frozenset(self.dspark.target_layer_ids)
            if self.dspark is not None
            else frozenset()
        )
        can_aux_p2p_fn = getattr(layers, "can_nvls_aux_p2p", None)
        use_aux_p2p = bool(
            use_nvls
            and self.dspark is not None
            and self.dspark.use_interleaved_aux
            and can_aux_p2p_fn is not None
            and can_aux_p2p_fn()
        )
        aux_slot_map: dict[int, int] = (
            {tid: idx for idx, tid in enumerate(self.dspark.target_layer_ids)}
            if (use_aux_p2p and self.dspark is not None)
            else {}
        )
        tok0 = 0
        valid_n = 0
        res_shard_buf: torch.Tensor | None = None

        cap_pw = max(bucket, self._piecewise_max_t)
        if (
            self._piecewise_shared is None
            or int(self._piecewise_shared[0].shape[0]) < cap_pw
            or (use_nvls and self._piecewise_shared[4] is None)
        ):
            with torch.inference_mode(False):
                s_res = torch.zeros((cap_pw, cfg.hidden_size), dtype=torch.float32, device=device)
                s_attn = torch.zeros((cap_pw, q_dim), dtype=torch.bfloat16, device=device)
                s_qkv = torch.zeros((cap_pw, q_dim + 2 * kv_dim), dtype=torch.bfloat16, device=device)
                s_final = torch.zeros((cap_pw, cfg.hidden_size), dtype=torch.bfloat16, device=device)
                s_shard: torch.Tensor | None = None
                if use_nvls:
                    _max_t_loc, _, max_valid = layers.nvls_slice_bounds(cap_pw)
                    s_shard = torch.zeros((max(max_valid, 1), cfg.hidden_size), dtype=torch.float32, device=device)
            self._piecewise_shared = (s_res, s_attn, s_qkv, s_final, s_shard)
        s_res, s_attn, s_qkv, s_final, s_shard = self._piecewise_shared
        res_buf = s_res[:bucket]
        attn_buf = s_attn[:bucket]
        qkv_buf = s_qkv[:bucket]
        final_x_buf = s_final[:bucket]
        with torch.inference_mode(False):
            res_buf.zero_()
            attn_buf.zero_()
            qkv_buf.zero_()
            final_x_buf.zero_()
            if use_nvls:
                _t_loc, tok0, valid_n = layers.nvls_slice_bounds(bucket)
                assert s_shard is not None
                res_shard_buf = s_shard[: max(valid_n, 1)]
                res_shard_buf.zero_()
        if self._piecewise_pool is None:
            self._piecewise_pool = torch.cuda.graph_pool_handle()
        pool = self._piecewise_pool

        def _run_init() -> None:
            x0 = layers.rms_norm(res_buf, weights[0]["attention_norm.weight"], eps, out_dtype=torch.bfloat16)
            layers.bf16_mm(x0, weights[0]["attention.wqkv.weight"], out=qkv_buf)

        def _run_layer_ffn(i: int) -> None:
            w = weights[i]
            attn_ab, ffn_ab = self._alpha_beta[i]
            next_norm_w = weights[i + 1]["attention_norm.weight"] if (i + 1) < num_layers else top["norm.weight"]
            if use_nvls and res_shard_buf is not None:
                used_mxfp8_wo = layers.nvls_wo_local(
                    attn_buf,
                    w["attention.wo.weight"],
                    wo_fp8=(self._wo_fp8[i] if i < len(self._wo_fp8) else None),
                    mxfp8=(cfg.is_moe(i) and use_dp_nvls),
                )
                if not cfg.is_moe(i):
                    x_ffn = layers.nvls_rn1_plain(
                        res_shard_buf, w["post_attention_norm.weight"], attn_ab, w["ffn_norm.weight"], eps, bucket
                    )
                    layers.nvls_dense_ffn_local(
                        x_ffn,
                        w["feed_forward.up.weight"],
                        w["feed_forward.down.weight"],
                        dense_fp8=(self._dense_fp8[i] if i < len(self._dense_fp8) else None),
                    )
                    x_next = layers.nvls_rn1_plain(
                        res_shard_buf,
                        w["post_ffn_norm.weight"],
                        ffn_ab,
                        next_norm_w,
                        eps,
                        bucket,
                        write_aux=(i in aux_layer_ids),
                        aux_slot=aux_slot_map.get(i, -1),
                    )
                elif use_dp_nvls:
                    x_loc = layers.nvls_dp_rn1_mega(
                        res_shard_buf,
                        w["post_attention_norm.weight"],
                        attn_ab,
                        w["ffn_norm.weight"],
                        eps,
                        bucket,
                        mxfp8=used_mxfp8_wo,
                    )
                    routed_local, shared_local = layers.nvls_dp_moe_ffn_local(
                        x_loc,
                        w,
                        bucket,
                        top_k=cfg.num_experts_per_tok,
                        routed_scaling_factor=cfg.moe_routed_scaling_factor,
                        eps=eps,
                        shared_fp8=(self._shared_fp8[i] if i < len(self._shared_fp8) else None),
                    )
                    fp8_mode = os.environ.get("RSINFER_ERGO_FP8_RN2", "1")
                    next_fp8 = self._wqkv_fp8[i + 1] if (i + 1) < len(self._wqkv_fp8) else None
                    can_fp8_rn2 = (
                        (i + 1) < num_layers
                        and bucket >= 288
                        and layers.can_nvls_dp_rn2_fp8()
                        and (fp8_mode == "2" or (fp8_mode == "1" and next_fp8 is not None))
                    )
                    if can_fp8_rn2:
                        x_fp8, x_sc = layers.nvls_dp_rn2_fp8(
                            res_shard_buf,
                            routed_local,
                            shared_local,
                            w["feed_forward.shared_expert_output_norm.scale"],
                            w["post_ffn_norm.weight"],
                            ffn_ab,
                            next_norm_w,
                            eps,
                            bucket,
                            write_aux=(i in aux_layer_ids),
                            aux_slot=aux_slot_map.get(i, -1),
                        )
                        if fp8_mode == "1" and next_fp8 is not None:
                            layers.fp8_rowwise_mm(x_fp8, next_fp8[0], x_sc, next_fp8[1], out=qkv_buf)
                            return
                        x_next = layers.nvls_dequant_fp8_rowwise(x_fp8, x_sc)
                    else:
                        x_next = layers.nvls_dp_rn2(
                            res_shard_buf,
                            routed_local,
                            shared_local,
                            w["feed_forward.shared_expert_output_norm.scale"],
                            w["post_ffn_norm.weight"],
                            ffn_ab,
                            next_norm_w,
                            eps,
                            bucket,
                            write_aux=(i in aux_layer_ids),
                            aux_slot=aux_slot_map.get(i, -1),
                        )
                else:
                    x_ffn = layers.nvls_rn1_mega(
                        res_shard_buf, w["post_attention_norm.weight"], attn_ab, w["ffn_norm.weight"], eps, bucket
                    )
                    routed_local = layers.nvls_moe_ffn_local(
                        x_ffn,
                        w,
                        top_k=cfg.num_experts_per_tok,
                        routed_scaling_factor=cfg.moe_routed_scaling_factor,
                        eps=eps,
                    )
                    x_next = layers.nvls_rn2(
                        res_shard_buf,
                        routed_local,
                        w["feed_forward.shared_expert_output_norm.scale"],
                        w["post_ffn_norm.weight"],
                        ffn_ab,
                        next_norm_w,
                        eps,
                        bucket,
                        write_aux=(i in aux_layer_ids),
                        aux_slot=aux_slot_map.get(i, -1),
                    )
            else:
                o_out = layers.output_proj(attn_buf, w["attention.wo.weight"])
                if not cfg.is_moe(i):
                    res_mid, x_ffn = layers.residual_add_norm(
                        res_buf,
                        o_out,
                        w["post_attention_norm.weight"],
                        w["post_attention_residual.scale"],
                        w["ffn_norm.weight"],
                        eps,
                        alpha_beta=attn_ab,
                        inplace_res=True,
                    )
                    ffn_out = layers.dense_ffn(x_ffn, w["feed_forward.up.weight"], w["feed_forward.down.weight"])
                    res_new, x_next = layers.residual_add_norm(
                        res_mid,
                        ffn_out,
                        w["post_ffn_norm.weight"],
                        w["post_ffn_residual.scale"],
                        next_norm_w,
                        eps,
                        alpha_beta=ffn_ab,
                        inplace_res=True,
                    )
                else:
                    res_mid, x_ffn, x_q, x_sf = layers.residual_add_norm_mxfp8(
                        res_buf,
                        o_out,
                        w["post_attention_norm.weight"],
                        w["post_attention_residual.scale"],
                        w["ffn_norm.weight"],
                        eps,
                        alpha_beta=attn_ab,
                        inplace_res=True,
                    )
                    x_quant = (x_q, x_sf) if (x_q is not None and x_sf is not None) else None
                    routed_full, shared_full = layers.moe_ffn_parts(
                        x_ffn,
                        w,
                        top_k=cfg.num_experts_per_tok,
                        routed_scaling_factor=cfg.moe_routed_scaling_factor,
                        expert_offset=self.expert_offset,
                        eps=eps,
                        x_quant=x_quant,
                    )
                    res_new, x_next = layers.moe_residual_add_norm(
                        res_mid,
                        routed_full,
                        shared_full,
                        w["feed_forward.shared_expert_output_norm.scale"],
                        w["post_ffn_norm.weight"],
                        w["post_ffn_residual.scale"],
                        next_norm_w,
                        eps,
                        alpha_beta=ffn_ab,
                        inplace_res=True,
                    )
                if res_new.data_ptr() != res_buf.data_ptr():
                    res_buf.copy_(res_new)
            if (i + 1) < num_layers:
                layers.bf16_mm(x_next, weights[i + 1]["attention.wqkv.weight"], out=qkv_buf)
            else:
                final_x_buf.copy_(x_next)

        # Warmup once eagerly so all Triton/TRT-LLM kernels & weight layouts are ready before capture
        with torch.inference_mode():
            _run_init()
            for i in range(num_layers):
                _run_layer_ffn(i)
        torch.cuda.synchronize(device)

        init_graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(init_graph, pool=pool):
            _run_init()
        layer_graphs: list[Any] = []
        for i in range(num_layers):
            lg = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(lg, pool=pool):
                _run_layer_ffn(i)
            layer_graphs.append(lg)
        torch.cuda.synchronize(device)
        pw = _PiecewisePrefillBucket(
            bucket,
            res_buf,
            attn_buf,
            qkv_buf,
            final_x_buf,
            init_graph,
            layer_graphs,
            use_nvls=use_nvls,
            use_aux_p2p=use_aux_p2p,
            res_shard_buf=res_shard_buf,
            tok0=tok0,
            valid_n=valid_n,
        )
        self._piecewise_buckets[bucket] = pw
        return pw

    def _hidden(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        capture_aux: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        cfg, layers = self.cfg, self.ergo_layers
        eps = cfg.rms_norm_eps
        weights = self._layer_weights()
        top = weights[cfg.num_hidden_layers]

        # FP32 residual stream starts directly from F32 tok_embeddings
        residual = F.embedding(input_ids, top["tok_embeddings.weight"]).float()
        aux_slices: dict[int, tuple[int, int, int]] = (
            {tid: (idx, c_lo, c_hi) for idx, (tid, c_lo, c_hi) in enumerate(self.dspark.aux_col_slices)}
            if (capture_aux and self.dspark is not None)
            else {}
        )
        all_aux_layers = (
            frozenset(self.dspark.target_layer_ids)
            if (capture_aux and self.dspark is not None)
            else frozenset()
        )
        aux_captured: list[torch.Tensor | None] = [None] * len(aux_slices)

        is_verify = layers.is_verify_step()
        # Lookup Interleaved RoPE (cos, sin) from device-resident FP32 table (zero host sync, CUDA-Graph safe).
        # During verify steps, swa_qkv_verify indexes the full (cos_table, sin_table) directly inside the fused kernel!
        if self._has_local:
            if is_verify:
                cos_table, sin_table = self._rope_table.ensure(self._rope_cap, residual.device)
                cos_sin = None
            else:
                cos_table = sin_table = None
                cos_sin = self._rope_table.lookup(positions, cap_hint=self._rope_cap)
        else:
            cos_table = sin_table = None
            cos_sin = None

        q_dim = self.local_q_heads * self.head_dim
        kv_dim = self.local_kv_heads * self.head_dim
        local_scale = self.head_dim ** -0.5
        global_scale = local_scale * cfg.global_attention_scale if cfg.global_attention_scale is not None else local_scale
        num_layers = cfg.num_hidden_layers
        t_tok = int(input_ids.shape[0])

        # Piecewise FFN+QKV CUDA Graph fast path for prefill/extend (T <= _piecewise_max_t):
        # eliminates ~850 eager Python launches and 127 host-paced NVLS barriers per step.
        # For large chunks (T > 4352), only use a piecewise bucket when padding waste <= 6.25%
        # so exact 6K/8K/12K/16K chunks get graph speed without wasting MegaMoE work on irregular remainders.
        pw_buckets = tuple(b for b in _PREFILL_PIECEWISE_BUCKETS if b <= self._piecewise_max_t)
        pw_bucket = next((b for b in pw_buckets if b >= t_tok), 0) if (pw_buckets and t_tok > 0) else 0
        if pw_bucket > 4352 and (pw_bucket - t_tok) * 16 > t_tok:
            pw_bucket = 0
        use_piecewise = (
            not is_verify
            and layers.meta is not None
            and layers.meta.phase == "prefill"
            and num_layers > 0
            and residual.is_cuda
            and pw_bucket > 0
            and not torch.cuda.is_current_stream_capturing()
            and os.environ.get("RSINFER_DISABLE_PREFILL_PIECEWISE", "0") != "1"
        )
        if use_piecewise:
            if (
                not self._piecewise_buckets
                and self.tp_size > 1
                and os.environ.get("RSINFER_DISABLE_PREFILL_PIECEWISE_WARMUP", "0") != "1"
            ):
                for pre_b in reversed(pw_buckets):
                    self._get_piecewise_bucket(pre_b, weights, residual.device)
            bucket = pw_bucket
            pw = self._get_piecewise_bucket(bucket, weights, residual.device)
            pw.res_buf[:t_tok].copy_(residual)
            if t_tok < bucket:
                pw.res_buf[t_tok:].zero_()
                pw.attn_buf[t_tok:].zero_()
            if pw.use_nvls and pw.res_shard_buf is not None and pw.valid_n > 0:
                pw.res_shard_buf[: pw.valid_n].copy_(pw.res_buf[pw.tok0 : pw.tok0 + pw.valid_n])
            pw.init_graph.replay()
            for i in range(num_layers):
                w = weights[i]
                qkv = pw.qkv_buf[:t_tok]
                is_local = cfg.is_local(i)
                if is_local and cos_sin is not None:
                    attn_dst = pw.attn_buf[:t_tok]
                    attn_fast = layers.swa_qkv_prefill(
                        i,
                        qkv,
                        w["attention.q_norm.weight"],
                        w["attention.k_norm.weight"],
                        cos_sin[0],
                        cos_sin[1],
                        self.local_q_heads,
                        self.local_kv_heads,
                        self.head_dim,
                        cfg.local_attention_window,
                        local_scale,
                        eps,
                        out=attn_dst,
                    )
                    if attn_fast is not None:
                        if attn_fast.data_ptr() != attn_dst.data_ptr():
                            attn_dst.copy_(attn_fast)
                        pw.layer_graphs[i].replay()
                        aux_spec = None if pw.use_aux_p2p else aux_slices.get(i)
                        if aux_spec is not None:
                            slot_i, c_lo, c_hi = aux_spec
                            aux_captured[slot_i] = (
                                layers.nvls_aux_slice(t_tok, c_lo, c_hi)
                                if pw.use_nvls
                                else pw.res_buf[:t_tok, c_lo:c_hi].to(torch.bfloat16)
                            )
                        continue
                elif (not is_local) and layers.has_global_prefill_plan():
                    kv_bufs = self.kv.bind(i).buffers()
                    attn_dst = pw.attn_buf[:t_tok]
                    attn_fast = layers.global_qkv_prefill(
                        qkv,
                        w["attention.q_norm.weight"],
                        w["attention.k_norm.weight"],
                        kv_bufs["k"],
                        kv_bufs["v"],
                        self.local_q_heads,
                        self.local_kv_heads,
                        self.head_dim,
                        global_scale,
                        eps,
                        out=attn_dst,
                    )
                    if attn_fast is not None:
                        if attn_fast.data_ptr() != attn_dst.data_ptr():
                            attn_dst.copy_(attn_fast)
                        pw.layer_graphs[i].replay()
                        aux_spec = None if pw.use_aux_p2p else aux_slices.get(i)
                        if aux_spec is not None:
                            slot_i, c_lo, c_hi = aux_spec
                            aux_captured[slot_i] = (
                                layers.nvls_aux_slice(t_tok, c_lo, c_hi)
                                if pw.use_nvls
                                else pw.res_buf[:t_tok, c_lo:c_hi].to(torch.bfloat16)
                            )
                        continue
                q_flat, k_flat, v_flat = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                q = q_flat.view(-1, self.local_q_heads, self.head_dim)
                k = k_flat.view(-1, self.local_kv_heads, self.head_dim)
                q, k = layers.qk_norm_rope(
                    q,
                    k,
                    w["attention.q_norm.weight"],
                    w["attention.k_norm.weight"],
                    positions,
                    eps=eps,
                    apply_rope=is_local,
                    rope_theta=cfg.rope_theta,
                    cos_sin=cos_sin if is_local else None,
                )
                if is_local:
                    v = v_flat.view(-1, self.local_kv_heads, self.head_dim)
                    attn_out = layers.swa_attention(i, q, k, v, cfg.local_attention_window, local_scale)
                    pw.attn_buf[:t_tok].copy_(attn_out.reshape(t_tok, q_dim))
                else:
                    if layers.has_global_prefill_plan():
                        kv_bufs = self.kv.bind(i).buffers()
                        attn_flat = layers.global_prefill_trtllm(
                            q,
                            k,
                            v_flat.view(-1, self.local_kv_heads, self.head_dim),
                            kv_bufs["k"],
                            kv_bufs["v"],
                            self.local_q_heads,
                            self.local_kv_heads,
                            self.head_dim,
                            global_scale,
                        )
                    else:
                        attn_flat = None
                    if attn_flat is None:
                        v = v_flat.contiguous().view(-1, self.local_kv_heads, self.head_dim)
                        attn_flat = self.attn.forward(
                            i,
                            q.reshape(-1, q_dim),
                            k,
                            v,
                            self.local_q_heads,
                            self.local_kv_heads,
                            self.head_dim,
                            global_scale,
                        )
                    pw.attn_buf[:t_tok].copy_(attn_flat)
                pw.layer_graphs[i].replay()
                aux_spec = None if pw.use_aux_p2p else aux_slices.get(i)
                if aux_spec is not None:
                    slot_i, c_lo, c_hi = aux_spec
                    aux_captured[slot_i] = (
                        layers.nvls_aux_slice(t_tok, c_lo, c_hi)
                        if pw.use_nvls
                        else pw.res_buf[:t_tok, c_lo:c_hi].to(torch.bfloat16)
                    )
            final_h = pw.final_x_buf[:t_tok]
            if aux_slices:
                if pw.use_aux_p2p:
                    return final_h, [layers.nvls_aux_p2p_view(t_tok)]
                return final_h, [t for t in aux_captured if t is not None]
            return final_h, None

        # Initial pre-attention RMSNorm for Layer 0; subsequent pre-attention, pre-FFN, and final norms
        # are fused into the preceding residual_add_norm / moe_residual_add_norm launches!
        x = (
            layers.rms_norm(residual, weights[0]["attention_norm.weight"], eps, out_dtype=torch.bfloat16)
            if num_layers > 0
            else layers.rms_norm(residual, top["norm.weight"], eps, out_dtype=torch.bfloat16)
        )
        can_nvls_fn = getattr(layers, "can_nvls_fused", None)
        can_dp_fn = getattr(layers, "can_nvls_dp_fused", None)
        can_aux_p2p_fn = getattr(layers, "can_nvls_aux_p2p", None)
        use_nvls_fused = bool(num_layers > 0 and can_nvls_fn is not None and can_nvls_fn(t_tok, cfg.hidden_size))
        use_dp_nvls = bool(use_nvls_fused and can_dp_fn is not None and can_dp_fn(t_tok, cfg.hidden_size))
        use_aux_p2p = bool(
            use_nvls_fused
            and capture_aux
            and self.dspark is not None
            and self.dspark.use_interleaved_aux
            and can_aux_p2p_fn is not None
            and can_aux_p2p_fn()
        )
        aux_slot_map: dict[int, int] = (
            {tid: idx for idx, tid in enumerate(self.dspark.target_layer_ids)}
            if (use_aux_p2p and self.dspark is not None)
            else {}
        )
        res_shard: torch.Tensor | None = None
        if use_nvls_fused:
            _t_loc, tok0, valid_n = layers.nvls_slice_bounds(t_tok)
            res_shard = (
                residual[tok0 : tok0 + valid_n].contiguous()
                if valid_n > 0
                else torch.empty((1, cfg.hidden_size), dtype=torch.float32, device=residual.device)
            )
            # Release full [T, H] FP32 residual immediately (saves 512 MB at T=16384)
            residual = res_shard

        x_fp8_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        for i in range(num_layers):
            w = weights[i]
            attn_ab, ffn_ab = self._alpha_beta[i]

            # 1+2. QKV projection + Fused QK-norm (+ RoPE) + Core Attention
            if x_fp8_pair is not None and i < len(self._wqkv_fp8) and self._wqkv_fp8[i] is not None:
                wq_fp8, wq_sc = self._wqkv_fp8[i]  # type: ignore[misc]
                qkv = layers.fp8_rowwise_mm(x_fp8_pair[0], wq_fp8, x_fp8_pair[1], wq_sc)
                x_fp8_pair = None
            else:
                qkv = layers.bf16_mm(x, w["attention.wqkv.weight"])
            is_local = cfg.is_local(i)
            if is_verify and is_local and cos_table is not None and sin_table is not None:
                # Single-launch Blackwell Gluon TMA+MMA fused QKV -> QK-norm + RoPE + SWA-512 verify (~14 us!)
                attn_flat = layers.swa_qkv_verify(
                    i,
                    qkv,
                    w["attention.q_norm.weight"],
                    w["attention.k_norm.weight"],
                    cos_table,
                    sin_table,
                    self.local_q_heads,
                    self.local_kv_heads,
                    self.head_dim,
                    cfg.local_attention_window,
                    local_scale,
                    eps,
                )
            elif is_verify and not is_local:
                # Fused QKV -> QK-norm + paged KV scatter + SM-saturating Split-K Global NoPE verify!
                kv_bufs = self.kv.bind(i).buffers()
                attn_flat = layers.global_nope_verify(
                    qkv,
                    w["attention.q_norm.weight"],
                    w["attention.k_norm.weight"],
                    kv_bufs["k"],
                    kv_bufs["v"],
                    self.local_q_heads,
                    self.local_kv_heads,
                    self.head_dim,
                    global_scale,
                    eps,
                    page_size=self.page_size,
                    pack_pages=(i == self._first_global_layer),
                )
            elif (not is_verify) and is_local and cos_sin is not None:
                attn_fast = layers.swa_qkv_prefill(
                    i,
                    qkv,
                    w["attention.q_norm.weight"],
                    w["attention.k_norm.weight"],
                    cos_sin[0],
                    cos_sin[1],
                    self.local_q_heads,
                    self.local_kv_heads,
                    self.head_dim,
                    cfg.local_attention_window,
                    local_scale,
                    eps,
                )
                if attn_fast is not None:
                    attn_flat = attn_fast
                else:
                    q_flat, k_flat, v_flat = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                    q = q_flat.view(-1, self.local_q_heads, self.head_dim)
                    k = k_flat.view(-1, self.local_kv_heads, self.head_dim)
                    q, k = layers.qk_norm_rope(
                        q,
                        k,
                        w["attention.q_norm.weight"],
                        w["attention.k_norm.weight"],
                        positions,
                        eps=eps,
                        apply_rope=True,
                        rope_theta=cfg.rope_theta,
                        cos_sin=cos_sin,
                    )
                    v = v_flat.view(-1, self.local_kv_heads, self.head_dim)
                    attn_out = layers.swa_attention(i, q, k, v, cfg.local_attention_window, local_scale)
                    attn_flat = attn_out.reshape(-1, q_dim)
            elif (not is_verify) and (not is_local) and layers.has_global_prefill_plan():
                kv_bufs = self.kv.bind(i).buffers()
                attn_fast = layers.global_qkv_prefill(
                    qkv,
                    w["attention.q_norm.weight"],
                    w["attention.k_norm.weight"],
                    kv_bufs["k"],
                    kv_bufs["v"],
                    self.local_q_heads,
                    self.local_kv_heads,
                    self.head_dim,
                    global_scale,
                    eps,
                )
                if attn_fast is not None:
                    attn_flat = attn_fast
                else:
                    q_flat, k_flat, v_flat = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                    q = q_flat.view(-1, self.local_q_heads, self.head_dim)
                    k = k_flat.view(-1, self.local_kv_heads, self.head_dim)
                    q, k = layers.qk_norm_rope(
                        q,
                        k,
                        w["attention.q_norm.weight"],
                        w["attention.k_norm.weight"],
                        positions,
                        eps=eps,
                        apply_rope=False,
                        rope_theta=cfg.rope_theta,
                        cos_sin=None,
                    )
                    attn_flat = layers.global_prefill_trtllm(
                        q,
                        k,
                        v_flat.view(-1, self.local_kv_heads, self.head_dim),
                        kv_bufs["k"],
                        kv_bufs["v"],
                        self.local_q_heads,
                        self.local_kv_heads,
                        self.head_dim,
                        global_scale,
                    )
                    if attn_flat is None:
                        v = v_flat.contiguous().view(-1, self.local_kv_heads, self.head_dim)
                        attn_flat = self.attn.forward(
                            i,
                            q.reshape(-1, q_dim),
                            k,
                            v,
                            self.local_q_heads,
                            self.local_kv_heads,
                            self.head_dim,
                            global_scale,
                        )
            else:
                q_flat, k_flat, v_flat = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                q = q_flat.view(-1, self.local_q_heads, self.head_dim)
                k = k_flat.view(-1, self.local_kv_heads, self.head_dim)
                q, k = layers.qk_norm_rope(
                    q,
                    k,
                    w["attention.q_norm.weight"],
                    w["attention.k_norm.weight"],
                    positions,
                    eps=eps,
                    apply_rope=is_local,
                    rope_theta=cfg.rope_theta,
                    cos_sin=cos_sin if is_local else None,
                )
                if is_local:
                    v = v_flat.view(-1, self.local_kv_heads, self.head_dim)
                    attn_out = layers.swa_attention(i, q, k, v, cfg.local_attention_window, local_scale)
                    attn_flat = attn_out.reshape(-1, q_dim)
                else:
                    if layers.has_global_prefill_plan():
                        kv_bufs = self.kv.bind(i).buffers()
                        attn_flat = layers.global_prefill_trtllm(
                            q,
                            k,
                            v_flat.view(-1, self.local_kv_heads, self.head_dim),
                            kv_bufs["k"],
                            kv_bufs["v"],
                            self.local_q_heads,
                            self.local_kv_heads,
                            self.head_dim,
                            global_scale,
                        )
                    else:
                        attn_flat = None
                    if attn_flat is None:
                        v = v_flat.contiguous().view(-1, self.local_kv_heads, self.head_dim)
                        attn_flat = self.attn.forward(
                            i,
                            q.reshape(-1, q_dim),
                            k,
                            v,
                            self.local_q_heads,
                            self.local_kv_heads,
                            self.head_dim,
                            global_scale,
                        )
            # 3. Output projection + fused post-attn norm + ErgoResidual + pre-FFN norm + MoE/Dense FFN + rn2
            next_norm_w = weights[i + 1]["attention_norm.weight"] if (i + 1) < num_layers else top["norm.weight"]
            aux_spec = None if use_aux_p2p else aux_slices.get(i)
            need_aux_bcast = i in all_aux_layers
            aux_slot_i = aux_slot_map.get(i, -1)
            if use_nvls_fused and res_shard is not None:
                used_mxfp8_wo = layers.nvls_wo_local(
                    attn_flat,
                    w["attention.wo.weight"],
                    wo_fp8=(self._wo_fp8[i] if i < len(self._wo_fp8) else None),
                    mxfp8=(cfg.is_moe(i) and use_dp_nvls),
                )
                if not cfg.is_moe(i):
                    x_ffn = layers.nvls_rn1_plain(
                        res_shard, w["post_attention_norm.weight"], attn_ab, w["ffn_norm.weight"], eps, t_tok
                    )
                    layers.nvls_dense_ffn_local(
                        x_ffn,
                        w["feed_forward.up.weight"],
                        w["feed_forward.down.weight"],
                        dense_fp8=(self._dense_fp8[i] if i < len(self._dense_fp8) else None),
                    )
                    x = layers.nvls_rn1_plain(
                        res_shard,
                        w["post_ffn_norm.weight"],
                        ffn_ab,
                        next_norm_w,
                        eps,
                        t_tok,
                        write_aux=need_aux_bcast,
                        aux_slot=aux_slot_i,
                    )
                elif use_dp_nvls:
                    x_loc = layers.nvls_dp_rn1_mega(
                        res_shard,
                        w["post_attention_norm.weight"],
                        attn_ab,
                        w["ffn_norm.weight"],
                        eps,
                        t_tok,
                        mxfp8=used_mxfp8_wo,
                    )
                    routed_local, shared_local = layers.nvls_dp_moe_ffn_local(
                        x_loc,
                        w,
                        t_tok,
                        top_k=cfg.num_experts_per_tok,
                        routed_scaling_factor=cfg.moe_routed_scaling_factor,
                        eps=eps,
                        shared_fp8=(self._shared_fp8[i] if i < len(self._shared_fp8) else None),
                    )
                    fp8_mode = os.environ.get("RSINFER_ERGO_FP8_RN2", "1")
                    next_fp8 = self._wqkv_fp8[i + 1] if (i + 1) < len(self._wqkv_fp8) else None
                    can_fp8_rn2 = (
                        (i + 1) < num_layers
                        and t_tok >= 288
                        and layers.can_nvls_dp_rn2_fp8()
                        and (fp8_mode == "2" or (fp8_mode == "1" and next_fp8 is not None))
                    )
                    if can_fp8_rn2:
                        x_fp8, x_sc = layers.nvls_dp_rn2_fp8(
                            res_shard,
                            routed_local,
                            shared_local,
                            w["feed_forward.shared_expert_output_norm.scale"],
                            w["post_ffn_norm.weight"],
                            ffn_ab,
                            next_norm_w,
                            eps,
                            t_tok,
                            write_aux=need_aux_bcast,
                            aux_slot=aux_slot_i,
                        )
                        if fp8_mode == "1" and next_fp8 is not None:
                            x_fp8_pair = (x_fp8, x_sc)
                        else:
                            x = layers.nvls_dequant_fp8_rowwise(x_fp8, x_sc)
                    else:
                        x = layers.nvls_dp_rn2(
                            res_shard,
                            routed_local,
                            shared_local,
                            w["feed_forward.shared_expert_output_norm.scale"],
                            w["post_ffn_norm.weight"],
                            ffn_ab,
                            next_norm_w,
                            eps,
                            t_tok,
                            write_aux=need_aux_bcast,
                            aux_slot=aux_slot_i,
                        )
                else:
                    x_ffn = layers.nvls_rn1_mega(
                        res_shard, w["post_attention_norm.weight"], attn_ab, w["ffn_norm.weight"], eps, t_tok
                    )
                    routed_local = layers.nvls_moe_ffn_local(
                        x_ffn,
                        w,
                        top_k=cfg.num_experts_per_tok,
                        routed_scaling_factor=cfg.moe_routed_scaling_factor,
                        eps=eps,
                    )
                    x = layers.nvls_rn2(
                        res_shard,
                        routed_local,
                        w["feed_forward.shared_expert_output_norm.scale"],
                        w["post_ffn_norm.weight"],
                        ffn_ab,
                        next_norm_w,
                        eps,
                        t_tok,
                        write_aux=need_aux_bcast,
                        aux_slot=aux_slot_i,
                    )
                if aux_spec is not None:
                    slot_i, c_lo, c_hi = aux_spec
                    aux_captured[slot_i] = layers.nvls_aux_slice(t_tok, c_lo, c_hi)
            else:
                o_out = layers.output_proj(attn_flat, w["attention.wo.weight"])
                if not cfg.is_moe(i):
                    residual, x_ffn = layers.residual_add_norm(
                        residual,
                        o_out,
                        w["post_attention_norm.weight"],
                        w["post_attention_residual.scale"],
                        w["ffn_norm.weight"],
                        eps,
                        alpha_beta=attn_ab,
                        inplace_res=True,
                    )
                    ffn_out = layers.dense_ffn(x_ffn, w["feed_forward.up.weight"], w["feed_forward.down.weight"])
                    residual, x = layers.residual_add_norm(
                        residual,
                        ffn_out,
                        w["post_ffn_norm.weight"],
                        w["post_ffn_residual.scale"],
                        next_norm_w,
                        eps,
                        alpha_beta=ffn_ab,
                        inplace_res=True,
                    )
                else:
                    residual, x_ffn, x_q, x_sf = layers.residual_add_norm_mxfp8(
                        residual,
                        o_out,
                        w["post_attention_norm.weight"],
                        w["post_attention_residual.scale"],
                        w["ffn_norm.weight"],
                        eps,
                        alpha_beta=attn_ab,
                        inplace_res=True,
                    )
                    x_quant = (x_q, x_sf) if (x_q is not None and x_sf is not None) else None
                    routed_full, shared_full = layers.moe_ffn_parts(
                        x_ffn,
                        w,
                        top_k=cfg.num_experts_per_tok,
                        routed_scaling_factor=cfg.moe_routed_scaling_factor,
                        expert_offset=self.expert_offset,
                        eps=eps,
                        x_quant=x_quant,
                    )
                    residual, x = layers.moe_residual_add_norm(
                        residual,
                        routed_full,
                        shared_full,
                        w["feed_forward.shared_expert_output_norm.scale"],
                        w["post_ffn_norm.weight"],
                        w["post_ffn_residual.scale"],
                        next_norm_w,
                        eps,
                        alpha_beta=ffn_ab,
                        inplace_res=True,
                    )
                if aux_spec is not None:
                    slot_i, c_lo, c_hi = aux_spec
                    aux_captured[slot_i] = residual[:, c_lo:c_hi].to(torch.bfloat16)

        final_h = x
        if aux_slices:
            if use_aux_p2p:
                return final_h, [layers.nvls_aux_p2p_view(t_tok)]
            return final_h, [t for t in aux_captured if t is not None]
        return final_h, None

    def _logits(self, pruned_hidden: torch.Tensor) -> torch.Tensor:
        top = self._layer_weights()[self.cfg.num_hidden_layers]
        if self.cfg.tie_word_embeddings:
            w_out = top["tok_embeddings.weight"].to(pruned_hidden.dtype)
            return F.linear(pruned_hidden, w_out)
        w_out = top["output.weight"]
        local_logits = self.ergo_layers.bf16_mm(pruned_hidden, w_out)
        if self.tp_size > 1 and self.group is not None and self.group.device_group is not None:
            m = local_logits.shape[0]
            local_v = local_logits.shape[1]
            gathered = torch.empty((self.tp_size, m, local_v), dtype=local_logits.dtype, device=local_logits.device)
            dist.all_gather_into_tensor(gathered, local_logits.contiguous(), group=self.group.device_group)
            return self.ergo_layers.lm_unpermute(gathered)
        return local_logits

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor) -> torch.Tensor:
        hidden, _ = self._hidden(input_ids, positions)
        return self._logits(hidden[last_index])

    def _has_complete_aux(self, aux: list[torch.Tensor] | None) -> bool:
        if self.dspark is None or not aux:
            return False
        if len(aux) == len(self.dspark.aux_col_slices):
            return True
        return len(aux) == 1 and int(aux[0].shape[-1]) == self.dspark.fc_in_len

    def forward_hidden(
        self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden, aux = self._hidden(input_ids, positions, capture_aux=(self.dspark is not None))
        logits = self._logits(hidden[last_index])
        if self.dspark is not None and aux is not None and self._has_complete_aux(aux):
            return logits, self.dspark.project_target_hidden(aux)
        return logits, hidden

    def forward_verify_greedy_and_hidden(
        self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 64-layer target body + zero-AllGather sharded greedy argmax inside the verify CUDA Graph."""
        hidden, aux = self._hidden(input_ids, positions, capture_aux=(self.dspark is not None))
        pruned = hidden if (last_index.shape[0] == hidden.shape[0]) else hidden[last_index]
        pred_tokens = self.greedy_tokens_from_hidden(pruned)
        target_ctx = (
            self.dspark.project_target_hidden(aux)
            if (self.dspark is not None and aux is not None and self._has_complete_aux(aux))
            else hidden
        )
        return pred_tokens, pruned, target_ctx

    def logits_from_hidden(self, pruned_hidden: torch.Tensor) -> torch.Tensor:
        """Compute full vocabulary logits ``[M, V]`` from ``forward_verify_body`` final hidden states."""
        return self._logits(pruned_hidden)

    def greedy_tokens_from_hidden(self, pruned_hidden: torch.Tensor) -> torch.Tensor:
        """Compute exact greedy argmax tokens ``[M]`` with zero vocabulary AllGather (~3.2 ms saved at C=256)."""
        top = self._layer_weights()[self.cfg.num_hidden_layers]
        if self.cfg.tie_word_embeddings:
            w_out = top["tok_embeddings.weight"].to(pruned_hidden.dtype)
            return F.linear(pruned_hidden, w_out).argmax(dim=-1)
        w_out = top["output.weight"]
        local_v = int(w_out.shape[0])
        vocab_offset = self.tp_rank * local_v
        m_lm = int(pruned_hidden.shape[0])
        # Reuse DSpark's per-row FP8-E4M3 lm_head copy (zero extra VRAM!) for large-batch greedy verify
        # (saves -112 us at M=576, -197 us at M=1152, -291 us at M=2304 on SM103; non-greedy stays BF16).
        if (
            self.dspark is not None
            and self.dspark._lm_head_fp8 is not None
            and self.dspark._lm_head_fp8_scale is not None
            and m_lm >= 144
            and (m_lm % 8) == 0
            and local_v == 32768
            and pruned_hidden.is_cuda
            and pruned_hidden.dtype == torch.bfloat16
            and os.environ.get("RSINFER_ERGO_FP8_TARGET_LM", "0") == "1"
        ):
            xq, xsc = self.ergo_layers.quant_fp8_rowwise(pruned_hidden)
            local_logits = self.ergo_layers.fp8_rowwise_mm(
                xq, self.dspark._lm_head_fp8, xsc, self.dspark._lm_head_fp8_scale
            )
            if self.tp_size > 1 and self.group is not None and self.group.device_group is not None:
                fast = self.ergo_layers.nvls_tp_argmax_logits(local_logits, vocab_offset)
                if fast is not None:
                    return fast
        pair = self.ergo_layers.lm_head_local_argmax(pruned_hidden, w_out, vocab_offset)
        if pair is not None:
            vals, gidx = pair
            if self.tp_size > 1 and self.group is not None and self.group.device_group is not None:
                fast = self.ergo_layers.nvls_tp_argmax(vals, gidx)
                if fast is not None:
                    return fast
                pair_t = torch.stack((vals.view(torch.int32), gidx), dim=-1).contiguous()
                all_pairs = torch.empty((self.tp_size, pair_t.shape[0], 2), dtype=torch.int32, device=pair_t.device)
                dist.all_gather_into_tensor(all_pairs, pair_t, group=self.group.device_group)
                all_vals = all_pairs[:, :, 0].view(torch.float32)
                all_gidx = all_pairs[:, :, 1].to(torch.int64)
                best_r = all_vals.argmax(dim=0)
                return all_gidx.gather(0, best_r.unsqueeze(0)).squeeze(0)
            return gidx.to(torch.int64)
        local_logits = self.ergo_layers.bf16_mm(pruned_hidden, w_out)
        if self.tp_size > 1 and self.group is not None and self.group.device_group is not None:
            fast = self.ergo_layers.nvls_tp_argmax_logits(local_logits, vocab_offset)
            if fast is not None:
                return fast
            vals, lidx = local_logits.max(dim=-1)
            gidx = lidx.to(torch.int32) + (self.tp_rank * local_v)
            pair = torch.stack((vals.float().view(torch.int32), gidx), dim=-1).contiguous()
            all_pairs = torch.empty((self.tp_size, pair.shape[0], 2), dtype=torch.int32, device=pair.device)
            dist.all_gather_into_tensor(all_pairs, pair, group=self.group.device_group)
            all_vals = all_pairs[:, :, 0].view(torch.float32)
            all_gidx = all_pairs[:, :, 1].to(torch.int64)
            best_r = all_vals.argmax(dim=0)
            return all_gidx.gather(0, best_r.unsqueeze(0)).squeeze(0)
        return local_logits.argmax(dim=-1)


def _hf_config(path: str, inline: Mapping[str, Any]) -> dict[str, Any]:
    if path:
        with open(os.path.join(path, "config.json")) as f:
            return json.load(f)
    if not inline:
        raise ValueError("models.ergo needs model.path or model.hf_config")
    return dict(inline)


class Unit:
    SERVICES = (
        "state.weights@1",
        "state.holder@1",
        "state.kv.paged@1",
        "state.swa.slots@1",
        "layers.attn@1",
        "layers.ergo@1",
        "comm.group@1",
    )

    def __init__(self, ctx: Any, config: Any) -> None:
        cfg = ErgoConfig.from_hf(_hf_config(config["model.path"], config["model.hf_config"]))
        services = {name: ctx.use(name) for name in self.SERVICES}
        kv_dtype = config["state.kv.dtype"]
        spec_algo = str(config["spec.algorithm"] or "")
        dspark_path = str(config["ergo.dspark_path"] or "")
        if spec_algo and spec_algo != "dspark":
            raise ValueError(
                f"spec.algorithm = {spec_algo!r}: Ergo supports \"\" (off) or \"dspark\" "
                "(pass --speculative-algorithm dspark --draft-model <dir>)"
            )
        if spec_algo == "dspark" and not dspark_path:
            raise ValueError("spec.algorithm = 'dspark' requires ergo.dspark_path (--draft-model <dir>)")
        draft_tokens = int(config["spec.num_draft_tokens"]) if spec_algo else 0
        self.model = ErgoForCausalLM(
            cfg,
            int(config["state.kv.page_size"]),
            kv_dtype,
            services,
            draft_tokens=draft_tokens,
            dspark_path=dspark_path,
            max_rows=int(config["batch.max_rows"]),
            max_context=int(config["batch.max_context_len"]),
        )
        ctx.register("state.weights@1", self.model.load_weights, label="load_weights")
        self.model.start()
        ctx.provide("model@1", self.model)

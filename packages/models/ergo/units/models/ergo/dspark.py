"""``models.ergo.dspark``: Native Amazon Ergo-DSpark (``DSparkDraftModel``) block-diffusion + Markov draft runner.

Zero ``import sglang`` / ``import vllm`` dependencies:
- 5 pure-BF16 Qwen3 SwiGLU layers (``H=8192, I=16384, Hq=64, Hkv=8, D=128, eps=1e-12, rope_theta=1e6``)
- TP-sharded ``fc [8192, 40960]`` + ``hidden_norm [8192]`` over target layers ``target_layer_ids = [1, 16, 31, 46, 61]``
- NeoX half-split RoPE (``rope_is_neox_style=True``) + QK-norm + zero-copy Triton non-causal cross+self block attention
- ``sample_from_anchor=True``: ``gamma = block_size - 1 = 7`` queries ``[anchor, MASK*6]`` at ``[pos .. pos + 6]``
- TP-sharded ``lm_head`` + ``VanillaMarkov`` (rank-256 ``markov_w1`` / ``markov_w2``) 7-step sequential greedy rollout
  with 8-byte ``(max_val, max_idx)`` TP all-gather per step (zero full 262K vocab all-gather!).
- Per-bucket CUDA Graph capture for ``step_draft`` (zero host sync, ~2-3 ms/step on SM103 TP8!).
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

# Match SGLang-Ergo's exact 51 fine-grained decode/draft CUDA Graph buckets (1..256) so Target and
# DSpark replay 1:1 with zero intermediate bucket padding across all concurrencies.
_DSPARK_BUCKETS = (
    1, 2, 3, 4, 5, 6, 7, 8,
    10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32,
    40, 44, 48, 52, 56, 60, 64,
    72, 80, 88, 96, 104, 112, 120, 128,
    136, 144, 152, 160, 168, 176, 184, 192,
    200, 208, 216, 224, 232, 240, 248, 256,
)
_DSPARK_PREFILL_BUCKETS = (1, 2, 4, 8, 16, 32, 64)


@dataclass
class _DSparkLayerWeights:
    input_ln: torch.Tensor
    post_attn_ln: torch.Tensor
    qkv_weight: torch.Tensor   # [q_size + 2 * kv_size, H]
    q_norm: torch.Tensor       # [D]
    k_norm: torch.Tensor       # [D]
    o_proj: torch.Tensor       # [H, q_size]
    gate_up: torch.Tensor      # [2 * local_inter, H]
    down_proj: torch.Tensor    # [H, local_inter]
    o_proj_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
    swiglu_fp8: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    qkv_fp8: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass
class _StepDraftGraph:
    bucket: int
    rows1: torch.Tensor
    starts: torch.Tensor
    accepts: torch.Tensor
    last_tok: torch.Tensor
    ctx_hidden: torch.Tensor
    ctx_sc: torch.Tensor | None
    out_drafts: torch.Tensor
    graph: Any


@dataclass
class _PrefillDraftGraph:
    bucket: int
    rows1: torch.Tensor
    anchor_tok: torch.Tensor
    ends: torch.Tensor
    out_drafts: torch.Tensor
    graph: Any


class _NeoxRoPETable:
    """Device-resident NeoX half-split RoPE cos/sin table (FP64 inv_freq -> FP32 table)."""

    def __init__(self, head_dim: int, theta: float) -> None:
        self.head_dim = head_dim
        self.theta = float(theta)
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._cap = 0

    def ensure(self, need_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cos is not None and self._sin is not None and self._cos.device == device and self._cap >= need_len:
            return self._cos, self._sin
        cap = max(need_len, 32768)
        with torch.inference_mode(False):
            half = self.head_dim // 2
            idx = torch.arange(0, half, dtype=torch.float64)
            inv_freq = 1.0 / (self.theta ** (idx * 2.0 / self.head_dim))
            pos = torch.arange(cap, dtype=torch.float64)
            angles = torch.outer(pos, inv_freq)
            self._cos = torch.cos(angles).to(dtype=torch.float32, device=device).contiguous()
            self._sin = torch.sin(angles).to(dtype=torch.float32, device=device).contiguous()
        self._cap = cap
        return self._cos, self._sin

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Apply NeoX half-split RoPE to ``x [T, H, D]`` at ``positions [T]`` (zero host sync)."""
        if x.shape[0] == 0:
            return x
        if self._cos is None or self._sin is None or self._cos.device != x.device:
            cos_t, sin_t = self.ensure(32768, x.device)
        else:
            cos_t, sin_t = self._cos, self._sin
        pos_c = positions.clamp(0, self._cap - 1)
        cos = cos_t.index_select(0, pos_c).unsqueeze(1)  # [T, 1, D/2]
        sin = sin_t.index_select(0, pos_c).unsqueeze(1)
        xf = x.float()
        half = x.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        return out.to(x.dtype)


class ErgoDSparkRunner:
    """TP-sharded 5-layer BF16 Amazon Ergo-DSpark draft runner with zero-copy Triton ring attention & CUDA Graphs."""

    def __init__(
        self,
        dspark_dir: str,
        max_rows: int,
        max_context: int,
        draft_tokens: int,
        tp_size: int,
        tp_rank: int,
        device: torch.device,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        layers_backend: Any,
        group: Any,
        *,
        kv_store: Any = None,
        kv_layer_base: int = 0,
        page_size: int = 1,
    ) -> None:
        self.dspark_dir = dspark_dir
        self.max_rows = max(int(max_rows), 1)
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.device = device
        self.embed_weight = embed_weight
        self.lm_head_weight = lm_head_weight  # Already TP-sharded [V // tp_size, H] in ErgoForCausalLM!
        self.layers = layers_backend
        self.group = group
        self.kv_store = kv_store
        self.kv_layer_base = int(kv_layer_base)
        self.page_size = int(page_size)
        self._use_paged_kv = kv_store is not None and self.kv_layer_base >= 0
        self._kv_gen: int = -1
        self._paged_pools: list[tuple[torch.Tensor, torch.Tensor]] = []

        with open(os.path.join(dspark_dir, "config.json")) as f:
            raw = json.load(f)
        dcfg = raw.get("dflash_config") or {}
        self.hidden_size = int(raw["hidden_size"])
        self.intermediate_size = int(raw["intermediate_size"])
        self.num_layers = int(raw["num_hidden_layers"])
        self.num_heads = int(raw["num_attention_heads"])
        self.num_kv_heads = int(raw["num_key_value_heads"])
        self.head_dim = int(raw.get("head_dim", 128))
        self.vocab_size = int(raw.get("draft_vocab_size", raw.get("vocab_size", 262144)))
        self.rope_theta = float(raw.get("rope_theta", 1_000_000.0))
        self.rms_norm_eps = float(raw.get("rms_norm_eps", 1e-12))
        self.sliding_window = int(raw.get("sliding_window", 32768))
        self.block_size = int(raw.get("block_size", dcfg.get("block_size", 8)))
        self.draft_tokens = int(draft_tokens)
        self.gamma = self.draft_tokens - 1  # verify tokens = 1 anchor + gamma drafts
        self.q_len = self.gamma if bool(raw.get("sample_from_anchor", dcfg.get("sample_from_anchor", True))) else (self.gamma + 1)
        self.target_layer_ids = tuple(int(x) for x in dcfg.get("target_layer_ids", [1, 16, 31, 46, 61]))
        self.mask_token_id = int(dcfg.get("mask_token_id", 4))
        self.markov_rank = int(raw.get("markov_rank", dcfg.get("markov_rank", 256)))
        self.sample_from_anchor = bool(raw.get("sample_from_anchor", dcfg.get("sample_from_anchor", True)))
        raw_causal = raw.get("is_causal", dcfg.get("is_causal"))
        layer_types = raw.get("layer_types")
        if raw_causal is not None:
            self.layer_causal = tuple(bool(raw_causal) for _ in range(self.num_layers))
        elif isinstance(layer_types, list) and len(layer_types) == self.num_layers:
            self.layer_causal = tuple(str(lt) == "sliding_attention" for lt in layer_types)
        else:
            self.layer_causal = tuple(False for _ in range(self.num_layers))

        self.local_q_heads = self.num_heads // tp_size
        self.local_kv_heads = max(1, self.num_kv_heads // tp_size)
        self.q_size = self.local_q_heads * self.head_dim
        self.kv_size = self.local_kv_heads * self.head_dim
        self.local_inter = self.intermediate_size // tp_size
        self.scale = self.head_dim ** -0.5

        self.lm_head_shard_size = int(lm_head_weight.shape[0])
        self.lm_head_offset = self.tp_rank * self.lm_head_shard_size if tp_size > 1 else 0
        # Draft-only per-row FP8-E4M3 copy of lm_head_weight (2x lower HBM traffic, lossless under Target verification!).
        # Quantized lazily via refresh_lm_head_fp8() AFTER checkpoint load_weights populates lm_head_weight.
        self._lm_head_fp8: torch.Tensor | None = None
        self._lm_head_fp8_scale: torch.Tensor | None = None
        self._lm_head_fp8_enabled: bool = (
            device.type == "cuda"
            and lm_head_weight.dtype == torch.bfloat16
            and lm_head_weight.ndim == 2
            and lm_head_weight.shape[1] == self.hidden_size
            and torch.cuda.get_device_capability(device)[0] >= 10
            and os.environ.get("RSINFER_DISABLE_DSPARK_FP8_LM", "0") != "1"
        )

        self._rope_cap = max(int(max_context) + 128, 65536)
        self.rope = _NeoxRoPETable(self.head_dim, self.rope_theta)
        self.rope.ensure(self._rope_cap, device)

        self.use_interleaved_aux: bool = False
        (
            self.fc_shard,
            self.fc_in_start,
            self.fc_in_len,
            self.hidden_norm,
            self.final_norm,
            self.layer_weights,
            self.markov_w1,
            self.markov_w2_shard,
            self.conf_weight,
            self.conf_bias,
        ) = self._load_weights()

        # Stacked [num_layers * 2 * kv_size, H] for 1-GEMM context KV projection
        self.all_kv_weight = torch.cat(
            [lw.qkv_weight[self.q_size :] for lw in self.layer_weights], dim=0
        ).contiguous()
        self.all_k_norm = torch.stack([lw.k_norm for lw in self.layer_weights], dim=0).contiguous()
        # Draft-only per-row FP8 copies of 5x o_proj [8192, 1024] (40 MB), all_kv [1280, 8192] (10 MB),
        # fc_shard [8192, 5120] (40 MB), and 5x SwiGLU gate_up [4096, 8192] + down [8192, 2048] (240 MB):
        # 100% lossless under Target verification and runs on SM103 CUTLASS tcgen05 FP8 with PDL!
        self._all_kv_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        self._fc_fp8: tuple[torch.Tensor, torch.Tensor] | None = None
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 10:
            def _quant_row_fp8(w_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                wf = w_t.float()
                sc = wf.abs().amax(dim=-1).clamp_min(1e-6) * (1.0 / 448.0)
                wq = (wf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                return wq, sc.contiguous()

            with torch.inference_mode(False):
                if os.environ.get("RSINFER_ERGO_DSPARK_FP8_PROJ", "1") == "1":
                    if tuple(self.all_kv_weight.shape) == (1280, 8192):
                        self._all_kv_fp8 = _quant_row_fp8(self.all_kv_weight)
                    for li_q, lw in enumerate(self.layer_weights):
                        if tuple(lw.o_proj.shape) == (8192, 1024):
                            lw.o_proj_fp8 = _quant_row_fp8(lw.o_proj)
                        if li_q >= 1 and tuple(lw.qkv_weight.shape) == (1280, 8192):
                            lw.qkv_fp8 = _quant_row_fp8(lw.qkv_weight)
                if (
                    os.environ.get("RSINFER_ERGO_DSPARK_FP8_FC", "1") == "1"
                    and tuple(self.fc_shard.shape) == (8192, 5120)
                ):
                    self._fc_fp8 = _quant_row_fp8(self.fc_shard)
                if os.environ.get("RSINFER_ERGO_DSPARK_FP8_SWIGLU", "1") == "1":
                    for lw in self.layer_weights:
                        if tuple(lw.gate_up.shape) == (4096, 8192) and tuple(lw.down_proj.shape) == (8192, 2048):
                            guq, gusc = _quant_row_fp8(lw.gate_up)
                            dnq, dnsc = _quant_row_fp8(lw.down_proj)
                            lw.swiglu_fp8 = (guq, gusc, dnq, dnsc)
        self._lm_pad_buf: torch.Tensor | None = None
        if device.type == "cuda":
            with torch.inference_mode(False):
                self._lm_pad_buf = torch.zeros((8, self.hidden_size), dtype=torch.bfloat16, device=device)
        # Rank-local column slices of target_layer_ids needed for fc_shard (1/8 columns per rank).
        if self.use_interleaved_aux:
            c0 = self.tp_rank * 1024
            self.aux_col_slices: tuple[tuple[int, int, int], ...] = tuple(
                (tid, c0, c0 + 1024) for tid in self.target_layer_ids
            )
        else:
            h_dim = self.hidden_size
            fc_end = self.fc_in_start + self.fc_in_len
            self.aux_col_slices = tuple(
                (tid, max(idx * h_dim, self.fc_in_start) - idx * h_dim, min((idx + 1) * h_dim, fc_end) - idx * h_dim)
                for idx, tid in enumerate(self.target_layer_ids)
                if max(idx * h_dim, self.fc_in_start) < min((idx + 1) * h_dim, fc_end)
            )
        self._paged_pool_ptrs: tuple[torch.Tensor, torch.Tensor] | None = None
        self._paged_k_list: list[torch.Tensor] = []
        self._paged_v_list: list[torch.Tensor] = []
        self._graph_pool: Any = torch.cuda.graph_pool_handle() if device.type == "cuda" else None

        # Per-row context KV ring cache (used only in standalone/ring fallback when kv_store is None)
        self.ring_cap = min(self.sliding_window, max(int(max_context), 1024))
        with torch.inference_mode(False):
            if self._use_paged_kv:
                self.k_rings: list[torch.Tensor] = []
                self.v_rings: list[torch.Tensor] = []
            else:
                self.k_rings = [
                    torch.zeros(
                        (self.max_rows + 1, self.ring_cap, self.local_kv_heads, self.head_dim),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    for _ in range(self.num_layers)
                ]
                self.v_rings = [
                    torch.zeros(
                        (self.max_rows + 1, self.ring_cap, self.local_kv_heads, self.head_dim),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    for _ in range(self.num_layers)
                ]
            self.ctx_start_dev = torch.full((self.max_rows + 1,), -1, dtype=torch.int64, device=device)
            self.ctx_len_dev = torch.zeros((self.max_rows + 1,), dtype=torch.int64, device=device)
            self._q_offsets = torch.arange(self.q_len, dtype=torch.int64, device=device)
            self._mask_fill = torch.full((self.q_len,), self.mask_token_id, dtype=torch.int64, device=device)
            self._cols_cache: dict[int, torch.Tensor] = {}
            self._all_pairs_cache: dict[int, torch.Tensor] = {}

        self._step_graphs: dict[tuple[int, bool], _StepDraftGraph] = {}
        self._prefill_graphs: dict[int, _PrefillDraftGraph] = {}
        self._graphs_warmed: bool = False
        self._shared_step_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._shared_prefill_bufs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._use_step_graphs = device.type == "cuda" and os.environ.get("RSINFER_DISABLE_DSPARK_GRAPH", "0") != "1"

    def refresh_lm_head_fp8(self) -> None:
        """Build/refresh per-row FP8-E4M3 draft lm_head copy once target checkpoint weights are loaded."""
        if not self._lm_head_fp8_enabled or torch.cuda.is_current_stream_capturing():
            return
        with torch.inference_mode(False):
            n_v, k_h = int(self.lm_head_weight.shape[0]), int(self.lm_head_weight.shape[1])
            if self._lm_head_fp8 is None or self._lm_head_fp8.shape != (n_v, k_h):
                self._lm_head_fp8 = torch.empty((n_v, k_h), dtype=torch.float8_e4m3fn, device=self.device)
                self._lm_head_fp8_scale = torch.empty((n_v,), dtype=torch.float32, device=self.device)
            assert self._lm_head_fp8 is not None and self._lm_head_fp8_scale is not None
            for s0 in range(0, n_v, 8192):
                e0 = min(s0 + 8192, n_v)
                sub = self.lm_head_weight[s0:e0].float()
                amax = sub.abs().amax(dim=-1).clamp_min(1e-6)
                sc = amax * (1.0 / 448.0)
                self._lm_head_fp8_scale[s0:e0].copy_(sc)
                self._lm_head_fp8[s0:e0].copy_(
                    (sub / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                )

    def _slice_dim0(self, t: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return t
        s = t.shape[0] // self.tp_size
        return t.narrow(0, self.tp_rank * s, s)

    def _slice_dim1(self, t: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return t
        s = t.shape[1] // self.tp_size
        return t.narrow(1, self.tp_rank * s, s)

    def _slice_kv_dim0(self, t: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return t
        if self.num_kv_heads >= self.tp_size:
            kv_rank = self.tp_rank
        else:
            kv_rank = self.tp_rank // (self.tp_size // self.num_kv_heads)
        return t.narrow(0, kv_rank * self.kv_size, self.kv_size)

    def _load_weights(self) -> tuple[Any, ...]:
        st_path = os.path.join(self.dspark_dir, "model.safetensors")
        raw: dict[str, torch.Tensor] = {}
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                raw[k.removeprefix("model.")] = f.get_tensor(k)

        dev = self.device
        fc_full = raw["fc.weight"]  # [H, K * H]
        fc_in_total = fc_full.shape[1]
        self.use_interleaved_aux = bool(
            self.tp_size == 8
            and self.hidden_size == 8192
            and len(self.target_layer_ids) == 5
            and fc_in_total == 5 * 8192
            and os.environ.get("RSINFER_DISABLE_AUX_P2P", "0") != "1"
        )
        if self.use_interleaved_aux:
            c0 = self.tp_rank * 1024
            fc_in_start, fc_in_len = c0, 5120
            fc_shard = (
                torch.cat([fc_full.narrow(1, k * 8192 + c0, 1024) for k in range(5)], dim=1)
                .to(device=dev, dtype=torch.bfloat16)
                .contiguous()
            )
        elif self.tp_size > 1 and fc_in_total % self.tp_size == 0:
            fc_in_len = fc_in_total // self.tp_size
            fc_in_start = self.tp_rank * fc_in_len
            fc_shard = fc_full.narrow(1, fc_in_start, fc_in_len).to(device=dev, dtype=torch.bfloat16).contiguous()
        else:
            fc_in_start, fc_in_len = 0, fc_in_total
            fc_shard = fc_full.to(device=dev, dtype=torch.bfloat16).contiguous()

        hidden_norm = raw["hidden_norm.weight"].to(device=dev, dtype=torch.float32).contiguous()
        final_norm = raw["norm.weight"].to(device=dev, dtype=torch.float32).contiguous()

        layer_weights: list[_DSparkLayerWeights] = []
        for i in range(self.num_layers):
            p = f"layers.{i}."
            q_w = self._slice_dim0(raw[p + "self_attn.q_proj.weight"])
            k_w = self._slice_kv_dim0(raw[p + "self_attn.k_proj.weight"])
            v_w = self._slice_kv_dim0(raw[p + "self_attn.v_proj.weight"])
            qkv = torch.cat((q_w, k_w, v_w), dim=0).to(device=dev, dtype=torch.bfloat16).contiguous()
            o_w = self._slice_dim1(raw[p + "self_attn.o_proj.weight"]).to(device=dev, dtype=torch.bfloat16).contiguous()
            gate_w = self._slice_dim0(raw[p + "mlp.gate_proj.weight"])
            up_w = self._slice_dim0(raw[p + "mlp.up_proj.weight"])
            gate_up = torch.cat((gate_w, up_w), dim=0).to(device=dev, dtype=torch.bfloat16).contiguous()
            down_w = self._slice_dim1(raw[p + "mlp.down_proj.weight"]).to(device=dev, dtype=torch.bfloat16).contiguous()
            layer_weights.append(
                _DSparkLayerWeights(
                    input_ln=raw[p + "input_layernorm.weight"].to(device=dev, dtype=torch.float32).contiguous(),
                    post_attn_ln=raw[p + "post_attention_layernorm.weight"].to(device=dev, dtype=torch.float32).contiguous(),
                    qkv_weight=qkv,
                    q_norm=raw[p + "self_attn.q_norm.weight"].to(device=dev, dtype=torch.float32).contiguous(),
                    k_norm=raw[p + "self_attn.k_norm.weight"].to(device=dev, dtype=torch.float32).contiguous(),
                    o_proj=o_w,
                    gate_up=gate_up,
                    down_proj=down_w,
                )
            )

        markov_w1 = raw["markov_head.markov_w1.weight"].to(device=dev, dtype=torch.bfloat16).contiguous()
        markov_w2_full = raw["markov_head.markov_w2.weight"]
        markov_w2_shard = (
            markov_w2_full.narrow(0, self.lm_head_offset, self.lm_head_shard_size)
            .to(device=dev, dtype=torch.bfloat16)
            .contiguous()
        )
        conf_w = raw.get("confidence_head.proj.weight")
        conf_b = raw.get("confidence_head.proj.bias")
        conf_weight = conf_w.to(device=dev, dtype=torch.bfloat16).contiguous() if conf_w is not None else None
        conf_bias = conf_b.to(device=dev, dtype=torch.bfloat16).contiguous() if conf_b is not None else None
        return (
            fc_shard,
            fc_in_start,
            fc_in_len,
            hidden_norm,
            final_norm,
            layer_weights,
            markov_w1,
            markov_w2_shard,
            conf_weight,
            conf_bias,
        )

    def project_target_hidden(self, aux_list: Sequence[torch.Tensor]) -> torch.Tensor:
        """Project rank-local slice of concatenated target auxiliary hidden states -> ``hidden_norm(fc(.))`` ``[T, H]``."""
        tot_cols = sum(int(t.shape[-1]) for t in aux_list)
        t_tok = int(aux_list[0].shape[0]) if aux_list else 0
        can_fp8_fn = getattr(self.layers, "can_nvls_ar_norm_fp8", None)
        want_fp8 = bool(
            self._all_kv_fp8 is not None
            and t_tok >= 576
            and (t_tok % 8) == 0
            and self._use_paged_kv
            and can_fp8_fn is not None
            and can_fp8_fn()
            and os.environ.get("RSINFER_ERGO_DSPARK_AR_NORM_FP8", "1") == "1"
        )
        if tot_cols == self.fc_in_len:
            shard_in = aux_list[0] if len(aux_list) == 1 else torch.cat(list(aux_list), dim=-1)
            if self.tp_size > 1:
                return self.layers.nvls_ar_norm_linear(
                    shard_in, self.fc_shard, self.hidden_norm, self.rms_norm_eps,
                    fc_fp8=self._fc_fp8, fp8_out=want_fp8,
                )
            proj = F.linear(shard_in, self.fc_shard)
        else:
            cat = torch.cat(list(aux_list), dim=-1)
            if self.tp_size > 1 and self.fc_in_len < cat.shape[-1]:
                return self.layers.nvls_ar_norm_linear(
                    cat.narrow(-1, self.fc_in_start, self.fc_in_len),
                    self.fc_shard,
                    self.hidden_norm,
                    self.rms_norm_eps,
                    fc_fp8=self._fc_fp8,
                    fp8_out=want_fp8,
                )
            proj = F.linear(cat, self.fc_shard)
        return self.layers.rms_norm(proj, self.hidden_norm, self.rms_norm_eps, out_dtype=torch.bfloat16)

    def _get_paged_pools(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        gen = int(getattr(self.kv_store, "generation", 0))
        if not self._paged_pools or self._kv_gen != gen:
            self._paged_pools = []
            self._paged_k_list = []
            self._paged_v_list = []
            for li in range(self.num_layers):
                bufs = self.kv_store.bind(self.kv_layer_base + li).buffers()
                kp, vp = bufs["k"], bufs["v"]
                self._paged_pools.append((kp, vp))
                self._paged_k_list.append(kp)
                self._paged_v_list.append(vp)
            if self.device.type == "cuda" and self._paged_k_list:
                with torch.inference_mode(False):
                    self._paged_pool_ptrs = (
                        torch.tensor([p.data_ptr() for p in self._paged_k_list], dtype=torch.int64, device=self.device),
                        torch.tensor([p.data_ptr() for p in self._paged_v_list], dtype=torch.int64, device=self.device),
                    )
            else:
                self._paged_pool_ptrs = None
            self._kv_gen = gen
            self._step_graphs.clear()
            self._prefill_graphs.clear()
            self._graphs_warmed = False
        return self._paged_pools

    def reset_rows(self, rows: Sequence[int] | None = None) -> None:
        if self._use_paged_kv:
            return
        if rows is None:
            self.ctx_start_dev.fill_(-1)
            self.ctx_len_dev.zero_()
            return
        idxs = [int(r) + 1 for r in rows if 0 <= int(r) < self.max_rows]
        if not idxs:
            return
        idx_t = torch.tensor(idxs, dtype=torch.int64, device=self.device)
        self.ctx_start_dev.index_fill_(0, idx_t, -1)
        self.ctx_len_dev.index_fill_(0, idx_t, 0)

    def _store_prefill_row(self, row1: int, start_pos: int, ctx_h: torch.Tensor) -> None:
        """Store variable-length prefill context K/V for one row into Radix-cached paged KV (or fallback ring)."""
        n = ctx_h.shape[0]
        if n <= 0 or row1 <= 0 or row1 > self.max_rows:
            return
        if self._use_paged_kv:
            r2t = self.layers.req_to_token
            if r2t is None:
                raise RuntimeError("ErgoDSparkRunner paged KV requires layers.ergo.prepare before prefill_draft")
            pools = self._get_paged_pools()
            cos_t, sin_t = self.rope.ensure(max(start_pos + n + 64, self._rope_cap), self.device)
            rows1_t = torch.tensor([row1], dtype=torch.int64, device=self.device)
            # Chunk at 32768 tokens to keep Triton grid.y well within CUDA 65535 limit
            chunk_lim = 32768
            for off in range(0, n, chunk_lim):
                sub_h = ctx_h[off : off + chunk_lim]
                sub_n = sub_h.shape[0]
                starts_t = torch.tensor([start_pos + off], dtype=torch.int64, device=self.device)
                acc_t = torch.tensor([sub_n], dtype=torch.int64, device=self.device)
                all_kv = F.linear(sub_h, self.all_kv_weight).view(1, sub_n, self.num_layers, 2 * self.kv_size)
                for li, lw in enumerate(self.layer_weights):
                    kv_i = all_kv[:, :, li, :]
                    k_i = kv_i[:, :, : self.kv_size].view(1, sub_n, self.local_kv_heads, self.head_dim)
                    v_i = kv_i[:, :, self.kv_size :].view(1, sub_n, self.local_kv_heads, self.head_dim)
                    kp, vp = pools[li]
                    self.layers.dspark_store_paged_kv(
                        k_i, v_i, kp, vp, r2t, lw.k_norm, cos_t, sin_t,
                        rows1_t, starts_t, acc_t, eps=self.rms_norm_eps,
                    )
            return

        if n > self.ring_cap:
            drop = n - self.ring_cap
            ctx_h = ctx_h[drop:]
            start_pos += drop
            n = self.ring_cap
        # Update device-resident [ctx_start, ctx_len]
        cur_start = self.ctx_start_dev[row1]
        cur_len = self.ctx_len_dev[row1]
        sp_t = torch.tensor(start_pos, dtype=torch.int64, device=self.device)
        new_start = torch.where((cur_start < 0) | (cur_len != sp_t), sp_t, cur_start)
        new_end = sp_t + n
        self.ctx_start_dev[row1] = torch.maximum(new_start, new_end - self.ring_cap)
        self.ctx_len_dev[row1] = new_end

        cos_t, sin_t = self.rope.ensure(max(start_pos + n + 64, 32768), self.device)
        rows1_t = torch.tensor([row1], dtype=torch.int64, device=self.device)
        starts_t = torch.tensor([start_pos], dtype=torch.int64, device=self.device)
        acc_t = torch.tensor([n], dtype=torch.int64, device=self.device)
        all_kv = F.linear(ctx_h, self.all_kv_weight).view(1, n, self.num_layers, 2 * self.kv_size)
        for li, lw in enumerate(self.layer_weights):
            kv_i = all_kv[:, :, li, :]
            k_i = kv_i[:, :, : self.kv_size].view(1, n, self.local_kv_heads, self.head_dim)
            v_i = kv_i[:, :, self.kv_size :].view(1, n, self.local_kv_heads, self.head_dim)
            self.layers.dspark_store_kv(
                k_i, v_i, self.k_rings[li], self.v_rings[li], lw.k_norm, cos_t, sin_t,
                rows1_t, starts_t, acc_t, eps=self.rms_norm_eps,
            )

    def _tp_argmax_from_local(self, local_vals: torch.Tensor, local_gidx: torch.Tensor) -> torch.Tensor:
        """Bit-exact TP-sharded greedy argmax from rank-local ``(max_val fp32, global_idx int32)``."""
        if self.tp_size <= 1 or self.group is None or self.group.device_group is None:
            return local_gidx.to(torch.int64)
        nvls_argmax = getattr(self.layers, "nvls_tp_argmax", None)
        if nvls_argmax is not None:
            fast = nvls_argmax(local_vals, local_gidx)
            if fast is not None:
                return fast
        m = local_vals.shape[0]
        local_pair = torch.stack((local_vals.float().view(torch.int32), local_gidx.to(torch.int32)), dim=-1).contiguous()
        all_pairs = self._all_pairs_cache.get(m)
        if all_pairs is None:
            with torch.inference_mode(False):
                all_pairs = torch.empty((self.tp_size, m, 2), dtype=torch.int32, device=self.device)
            self._all_pairs_cache[m] = all_pairs
        dist.all_gather_into_tensor(all_pairs, local_pair, group=self.group.device_group)
        all_vals = all_pairs[:, :, 0].view(torch.float32)
        all_idx = all_pairs[:, :, 1].to(torch.int64)
        best_rank = all_vals.argmax(dim=0)
        cols = self._cols_cache.get(m)
        if cols is None:
            with torch.inference_mode(False):
                cols = torch.arange(m, dtype=torch.int64, device=self.device)
            self._cols_cache[m] = cols
        return all_idx[best_rank, cols]

    def _tp_argmax(self, local_logits: torch.Tensor) -> torch.Tensor:
        """Bit-exact TP-sharded greedy argmax: 8-byte ``(max_val, max_idx)`` all-gather per row (graph-safe)."""
        local_vals, local_idx = local_logits.max(dim=-1)
        return self._tp_argmax_from_local(local_vals, (local_idx + self.lm_head_offset).to(torch.int32))

    def _run_draft_block_dev(
        self,
        rows1_t: torch.Tensor,
        anchor_tokens: torch.Tensor,
        block_starts_t: torch.Tensor,
        ctx_starts_t: torch.Tensor | None,
        ctx_ends_t: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-host-sync, 100% CUDA-Graph-capturable 5-layer DSpark block + VanillaMarkov rollout."""
        b = rows1_t.shape[0]
        if b == 0:
            return torch.empty((0, self.gamma), dtype=torch.int64, device=self.device)
        q_len = self.q_len

        block_ids = self._mask_fill.unsqueeze(0).expand(b, q_len).clone()
        block_ids[:, 0] = anchor_tokens.to(torch.int64)
        flat_ids = block_ids.reshape(-1)
        flat_pos = (block_starts_t.unsqueeze(1) + self._q_offsets.unsqueeze(0)).reshape(-1)

        hidden = F.embedding(flat_ids, self.embed_weight).to(torch.bfloat16)
        pools = self._get_paged_pools() if self._use_paged_kv else None
        r2t = self.layers.req_to_token if self._use_paged_kv else None
        cos_t, sin_t = self.rope.ensure(self._rope_cap, self.device)
        rope_table = (cos_t, sin_t)

        can_ar_fp8_fn = getattr(self.layers, "can_nvls_ar_res_norm_fp8", None)
        can_ar_fp8 = bool(can_ar_fp8_fn is not None and can_ar_fp8_fn())
        enable_fp8_sw = os.environ.get("RSINFER_ERGO_DSPARK_FP8_SWIGLU", "1") == "1"
        enable_fp8_qkv = os.environ.get("RSINFER_ERGO_DSPARK_FP8_QKV", "1") == "1"
        final_fp8_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        x_fp8_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        x: torch.Tensor = hidden

        if (
            enable_fp8_qkv
            and self.layer_weights[0].qkv_fp8 is not None
            and (b * q_len) >= 112
            and ((b * q_len) % 8) == 0
        ):
            x_fp8_pair = self.layers.quant_fp8_rowwise(
                hidden, norm_w=self.layer_weights[0].input_ln, eps=self.rms_norm_eps
            )
        else:
            x = self.layers.rms_norm(hidden, self.layer_weights[0].input_ln, self.rms_norm_eps, out_dtype=torch.bfloat16)
        for li, lw in enumerate(self.layer_weights):
            if x_fp8_pair is not None and lw.qkv_fp8 is not None:
                qkv = self.layers.fp8_rowwise_mm(x_fp8_pair[0], lw.qkv_fp8[0], x_fp8_pair[1], lw.qkv_fp8[1])
                x_fp8_pair = None
            else:
                qkv = self.layers.bf16_mm(x, lw.qkv_weight)
            q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            q = q.view(b * q_len, self.local_q_heads, self.head_dim)
            k = k.view(b * q_len, self.local_kv_heads, self.head_dim)
            if self._use_paged_kv:
                v = v.unflatten(0, (b, q_len)).unflatten(-1, (self.local_kv_heads, self.head_dim))
            else:
                v = v.contiguous().view(b, q_len, self.local_kv_heads, self.head_dim)

            q, k = self.layers.qk_norm_rope(
                q, k, lw.q_norm, lw.k_norm, flat_pos,
                eps=self.rms_norm_eps, apply_rope=True, rope_theta=self.rope_theta,
                cos_sin_table=rope_table, neox=True,
            )
            q = q.view(b, q_len, self.local_q_heads, self.head_dim)
            k = k.view(b, q_len, self.local_kv_heads, self.head_dim)

            if pools is not None and r2t is not None:
                kp, vp = pools[li]
                attn_out = self.layers.dspark_paged_block_attn(
                    q, k, v, kp, vp, r2t, rows1_t, ctx_ends_t,
                    window=self.sliding_window, scale=self.scale, causal=self.layer_causal[li],
                    page_size=self.page_size,
                    pack_pages=(li == 0),
                )
            else:
                assert ctx_starts_t is not None
                attn_out = self.layers.dspark_block_attn(
                    q, k, v, self.k_rings[li], self.v_rings[li], rows1_t, ctx_starts_t, ctx_ends_t,
                    scale=self.scale, causal=self.layer_causal[li],
                )
            next_ln = self.layer_weights[li + 1].input_ln if (li + 1) < self.num_layers else self.final_norm
            use_fp8_sw_i = enable_fp8_sw and lw.swiglu_fp8 is not None and (b * q_len) <= 2048
            want_final_lm_fp8 = (
                (li + 1) == self.num_layers
                and can_ar_fp8
                and self.sample_from_anchor
                and self._lm_head_fp8 is not None
                and self._lm_head_fp8_scale is not None
                and ((b * self.gamma) % 8) == 0
            )
            want_next_qkv_fp8 = (
                (li + 1) < self.num_layers
                and can_ar_fp8
                and enable_fp8_qkv
                and self.layer_weights[li + 1].qkv_fp8 is not None
                and (b * q_len) >= 112
                and ((b * q_len) % 8) == 0
            )
            if use_fp8_sw_i and can_ar_fp8 and lw.swiglu_fp8 is not None:
                hidden, xf_fp8_pair = self.layers.nvls_ar_res_norm_linear_fp8(
                    hidden,
                    attn_out.reshape(b * q_len, self.q_size),
                    lw.o_proj,
                    lw.post_attn_ln,
                    self.rms_norm_eps,
                    wo_fp8=lw.o_proj_fp8,
                )
                if want_final_lm_fp8:
                    hidden, final_fp8_pair = self.layers.nvls_ar_res_norm_dspark_swiglu_fp8(
                        hidden,
                        xf_fp8_pair[0],
                        lw.swiglu_fp8,
                        next_ln,
                        self.rms_norm_eps,
                        scale_x=xf_fp8_pair[1],
                    )
                elif want_next_qkv_fp8:
                    hidden, x_fp8_pair = self.layers.nvls_ar_res_norm_dspark_swiglu_fp8(
                        hidden,
                        xf_fp8_pair[0],
                        lw.swiglu_fp8,
                        next_ln,
                        self.rms_norm_eps,
                        scale_x=xf_fp8_pair[1],
                    )
                else:
                    hidden, x = self.layers.nvls_ar_res_norm_dspark_swiglu(
                        hidden,
                        hidden,
                        lw.gate_up,
                        lw.down_proj,
                        next_ln,
                        self.rms_norm_eps,
                        swiglu_fp8=lw.swiglu_fp8,
                        x_fp8_pair=xf_fp8_pair,
                    )
            else:
                hidden, xf = self.layers.nvls_ar_res_norm_linear(
                    hidden,
                    attn_out.reshape(b * q_len, self.q_size),
                    lw.o_proj,
                    lw.post_attn_ln,
                    self.rms_norm_eps,
                    wo_fp8=lw.o_proj_fp8,
                )
                hidden, x = self.layers.nvls_ar_res_norm_dspark_swiglu(
                    hidden,
                    xf,
                    lw.gate_up,
                    lw.down_proj,
                    next_ln,
                    self.rms_norm_eps,
                    swiglu_fp8=(lw.swiglu_fp8 if use_fp8_sw_i else None),
                )

        if final_fp8_pair is not None and self._lm_head_fp8 is not None and self._lm_head_fp8_scale is not None:
            base_logits = self.layers.fp8_rowwise_mm(
                final_fp8_pair[0], self._lm_head_fp8, final_fp8_pair[1], self._lm_head_fp8_scale
            ).view(b, self.gamma, self.lm_head_shard_size)
        else:
            final_h = x.view(b, q_len, self.hidden_size)
            pred_h = final_h if self.sample_from_anchor else final_h[:, 1:, :]
            pred_flat = pred_h.reshape(b * self.gamma, self.hidden_size)
            if self._lm_head_fp8 is not None and self._lm_head_fp8_scale is not None:
                m_lm = b * self.gamma
                if m_lm < 8 and self._lm_pad_buf is not None:
                    self._lm_pad_buf[:m_lm].copy_(pred_flat)
                    xq, xsc = self.layers.quant_fp8_rowwise(self._lm_pad_buf)
                    base_logits = self.layers.fp8_rowwise_mm(
                        xq, self._lm_head_fp8, xsc, self._lm_head_fp8_scale
                    )[:m_lm].view(b, self.gamma, self.lm_head_shard_size)
                else:
                    xq, xsc = self.layers.quant_fp8_rowwise(pred_flat)
                    base_logits = self.layers.fp8_rowwise_mm(
                        xq, self._lm_head_fp8, xsc, self._lm_head_fp8_scale
                    ).view(b, self.gamma, self.lm_head_shard_size)
            else:
                base_logits = self.layers.bf16_mm(
                    pred_flat.to(self.lm_head_weight.dtype),
                    self.lm_head_weight,
                ).to(torch.bfloat16).view(b, self.gamma, self.lm_head_shard_size)

        draft_cols: list[torch.Tensor] = []
        prev_tok = anchor_tokens.to(torch.int64)
        markov_fn = getattr(self.layers, "dspark_markov_step", None)
        can_partial_fn = getattr(self.layers, "can_nvls_tp_argmax_partial", None)
        nvls_partial_fn = getattr(self.layers, "nvls_tp_argmax_partial", None)
        use_partial_argmax = bool(
            markov_fn is not None
            and b <= 16
            and self.tp_size > 1
            and self.group is not None
            and self.group.device_group is not None
            and can_partial_fn is not None
            and can_partial_fn()
            and nvls_partial_fn is not None
        )
        for j in range(self.gamma):
            if markov_fn is not None:
                if use_partial_argmax:
                    pv, pi = markov_fn(
                        base_logits[:, j, :], None, self.markov_w2_shard, self.lm_head_offset,
                        prev_tok=prev_tok, w1=self.markov_w1, return_partials=True,
                    )
                    if pv.ndim == 2:
                        assert nvls_partial_fn is not None
                        fast = nvls_partial_fn(pv, pi, self.lm_head_offset)
                        if fast is not None:
                            prev_tok = fast
                        else:
                            best_v, best_t = pv.max(dim=-1)
                            best_id = pi.gather(1, best_t.unsqueeze(1)).squeeze(1) + int(self.lm_head_offset)
                            prev_tok = self._tp_argmax_from_local(best_v, best_id)
                    else:
                        prev_tok = self._tp_argmax_from_local(pv, pi)
                else:
                    local_vals, local_gidx = markov_fn(
                        base_logits[:, j, :], None, self.markov_w2_shard, self.lm_head_offset,
                        prev_tok=prev_tok, w1=self.markov_w1,
                    )
                    prev_tok = self._tp_argmax_from_local(local_vals, local_gidx)
            else:
                emb = F.embedding(prev_tok, self.markov_w1)
                bias = F.linear(emb, self.markov_w2_shard)
                prev_tok = self._tp_argmax(base_logits[:, j, :] + bias)
            draft_cols.append(prev_tok)
        return torch.stack(draft_cols, dim=1)

    def _step_draft_body(
        self,
        rows1_t: torch.Tensor,
        starts_t: torch.Tensor,
        accepts_t: torch.Tensor,
        last_tokens: torch.Tensor,
        ctx_3d: torch.Tensor,
        ctx_sc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pure-device zero-host-sync ``step_draft`` body (safe for both eager and CUDA Graph capture)."""
        b, d = ctx_3d.shape[0], ctx_3d.shape[1]
        valid = rows1_t > 0
        acc_clamped = torch.where(valid, accepts_t.clamp(1, d), torch.zeros_like(accepts_t))
        next_ends = starts_t + acc_clamped

        cos_t, sin_t = self.rope.ensure(self._rope_cap, self.device)
        ctx_flat = ctx_3d.reshape(b * d, self.hidden_size)
        if ctx_flat.dtype == torch.float8_e4m3fn and ctx_sc is not None and self._all_kv_fp8 is not None:
            all_kv = self.layers.fp8_rowwise_mm(
                ctx_flat, self._all_kv_fp8[0], ctx_sc.reshape(b * d), self._all_kv_fp8[1]
            ).view(b, d, self.num_layers, 2 * self.kv_size)
        elif self._all_kv_fp8 is not None and (b * d) >= 576:
            xq_k, xsc_k = self.layers.quant_fp8_rowwise(ctx_flat)
            all_kv = self.layers.fp8_rowwise_mm(xq_k, self._all_kv_fp8[0], xsc_k, self._all_kv_fp8[1]).view(
                b, d, self.num_layers, 2 * self.kv_size
            )
        else:
            all_kv = self.layers.bf16_mm(ctx_flat, self.all_kv_weight).view(
                b, d, self.num_layers, 2 * self.kv_size
            )

        if self._use_paged_kv:
            r2t = self.layers.req_to_token
            if r2t is None:
                raise RuntimeError("ErgoDSparkRunner paged KV requires layers.ergo.prepare before step_draft")
            self._get_paged_pools()
            self.layers.dspark_store_paged_kv_all(
                all_kv,
                self._paged_k_list,
                self._paged_v_list,
                self.all_k_norm,
                r2t,
                cos_t,
                sin_t,
                rows1_t,
                starts_t,
                acc_clamped,
                self.local_kv_heads,
                self.head_dim,
                eps=self.rms_norm_eps,
                ptrs=self._paged_pool_ptrs,
            )
            return self._run_draft_block_dev(rows1_t, last_tokens, next_ends, None, next_ends)

        safe_r1 = rows1_t.clamp(0, self.max_rows)
        # Update device-resident [ctx_start, ctx_len] (slot 0 is unused padding lane)
        cur_starts = self.ctx_start_dev.index_select(0, safe_r1)
        cur_lens = self.ctx_len_dev.index_select(0, safe_r1)
        new_starts = torch.where((cur_starts < 0) | (cur_lens != starts_t), starts_t, cur_starts)
        new_starts = torch.maximum(new_starts, next_ends - self.ring_cap)
        self.ctx_start_dev.index_copy_(0, safe_r1, torch.where(valid, new_starts, cur_starts))
        self.ctx_len_dev.index_copy_(0, safe_r1, torch.where(valid, next_ends, cur_lens))

        for li, lw in enumerate(self.layer_weights):
            kv_i = all_kv[:, :, li, :]
            k_i = kv_i[:, :, : self.kv_size].view(b, d, self.local_kv_heads, self.head_dim)
            v_i = kv_i[:, :, self.kv_size :].view(b, d, self.local_kv_heads, self.head_dim)
            self.layers.dspark_store_kv(
                k_i, v_i, self.k_rings[li], self.v_rings[li], lw.k_norm, cos_t, sin_t,
                rows1_t, starts_t, acc_clamped, eps=self.rms_norm_eps,
            )

        ctx_starts = torch.where(valid, new_starts, torch.full_like(new_starts, -1))
        return self._run_draft_block_dev(rows1_t, last_tokens, next_ends, ctx_starts, next_ends)

    def _ensure_shared_step_bufs(
        self, need_b: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._shared_step_bufs is None or int(self._shared_step_bufs[0].shape[0]) < need_b:
            cap_b = max(
                need_b,
                next((c for c in _DSPARK_BUCKETS if c >= self.max_rows), _DSPARK_BUCKETS[-1]),
            )
            dev = self.device
            with torch.inference_mode(False):
                ctx_bf16 = torch.zeros((cap_b, self.draft_tokens, self.hidden_size), dtype=torch.bfloat16, device=dev)
                # Alias FP8 view onto first half of ctx_bf16 storage (zero extra VRAM, disjoint across graph replays).
                ctx_fp8 = (
                    ctx_bf16.view(torch.uint8)
                    .reshape(-1)[: cap_b * self.draft_tokens * self.hidden_size]
                    .view(torch.float8_e4m3fn)
                    .view(cap_b, self.draft_tokens, self.hidden_size)
                )
                ctx_sc = torch.ones((cap_b, self.draft_tokens), dtype=torch.float32, device=dev)
                self._shared_step_bufs = (
                    torch.zeros((cap_b,), dtype=torch.int64, device=dev),
                    torch.zeros((cap_b,), dtype=torch.int64, device=dev),
                    torch.zeros((cap_b,), dtype=torch.int64, device=dev),
                    torch.zeros((cap_b,), dtype=torch.int64, device=dev),
                    ctx_bf16,
                    ctx_fp8,
                    ctx_sc,
                )
        return self._shared_step_bufs

    def _ensure_shared_prefill_bufs(self, need_b: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._shared_prefill_bufs is None or int(self._shared_prefill_bufs[0].shape[0]) < need_b:
            cap_b = max(
                need_b,
                next((c for c in _DSPARK_PREFILL_BUCKETS if c >= self.max_rows), _DSPARK_PREFILL_BUCKETS[-1]),
            )
            dev = self.device
            with torch.inference_mode(False):
                self._shared_prefill_bufs = (
                    torch.zeros((cap_b,), dtype=torch.int64, device=dev),
                    torch.zeros((cap_b,), dtype=torch.int64, device=dev),
                    torch.zeros((cap_b,), dtype=torch.int64, device=dev),
                )
        return self._shared_prefill_bufs

    def warmup_graphs(self) -> None:
        """Pre-capture all DSpark step & prefill CUDA Graphs (largest-to-smallest) to eliminate live capture stalls."""
        if (
            not self._use_step_graphs
            or self._graphs_warmed
            or torch.cuda.is_current_stream_capturing()
            or os.environ.get("RSINFER_DISABLE_DSPARK_GRAPH_WARMUP", "0") == "1"
        ):
            return
        if self._use_paged_kv and self.layers.req_to_token is None:
            return
        if self._use_paged_kv:
            self._get_paged_pools()
        self._graphs_warmed = True
        cap_step = next((c for c in _DSPARK_BUCKETS if c >= self.max_rows), _DSPARK_BUCKETS[-1])
        can_fp8_fn = getattr(self.layers, "can_nvls_ar_norm_fp8", None)
        can_ctx_fp8 = bool(
            self._all_kv_fp8 is not None
            and self._use_paged_kv
            and can_fp8_fn is not None
            and can_fp8_fn()
            and os.environ.get("RSINFER_ERGO_DSPARK_AR_NORM_FP8", "1") == "1"
        )
        for b in reversed(_DSPARK_BUCKETS):
            if b <= cap_step:
                use_fp8_b = can_ctx_fp8 and ((b * self.draft_tokens) >= 576) and (((b * self.draft_tokens) % 8) == 0)
                self._get_step_graph(b, fp8_ctx=use_fp8_b)
        if self._use_paged_kv:
            cap_pre = next((c for c in _DSPARK_PREFILL_BUCKETS if c >= self.max_rows), _DSPARK_PREFILL_BUCKETS[-1])
            for b in reversed(_DSPARK_PREFILL_BUCKETS):
                if b <= cap_pre:
                    self._get_prefill_graph(b)

    def _get_step_graph(self, bucket: int, *, fp8_ctx: bool = False) -> _StepDraftGraph:
        if self._use_paged_kv:
            self._get_paged_pools()
        gkey = (bucket, fp8_ctx)
        sg = self._step_graphs.get(gkey)
        if sg is not None:
            return sg
        dev = self.device
        s_rows1, s_starts, s_accepts, s_last_tok, s_ctx_bf16, s_ctx_fp8, s_ctx_sc = self._ensure_shared_step_bufs(bucket)
        rows1 = s_rows1[:bucket]
        starts = s_starts[:bucket]
        accepts = s_accepts[:bucket]
        last_tok = s_last_tok[:bucket]
        ctx_hidden = s_ctx_fp8[:bucket] if fp8_ctx else s_ctx_bf16[:bucket]
        ctx_sc = s_ctx_sc[:bucket] if fp8_ctx else None
        with torch.inference_mode(False):
            rows1.zero_()
            starts.zero_()
            accepts.zero_()
            last_tok.zero_()
            if ctx_sc is not None:
                ctx_sc.fill_(1.0)
            # Pre-allocate _tp_argmax caches outside capture
            self._all_pairs_cache.setdefault(
                bucket, torch.empty((self.tp_size, bucket, 2), dtype=torch.int32, device=dev)
            )
            self._cols_cache.setdefault(bucket, torch.arange(bucket, dtype=torch.int64, device=dev))
        # Warmup eager runs (rows1=0 padding lanes -> zero KV mutation!)
        with torch.inference_mode():
            for _ in range(2):
                self._step_draft_body(rows1, starts, accepts, last_tok, ctx_hidden, ctx_sc)
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._graph_pool):
            out_drafts = self._step_draft_body(rows1, starts, accepts, last_tok, ctx_hidden, ctx_sc)
        torch.cuda.synchronize(dev)
        sg = _StepDraftGraph(bucket, rows1, starts, accepts, last_tok, ctx_hidden, ctx_sc, out_drafts, graph)
        self._step_graphs[gkey] = sg
        return sg

    def _get_prefill_graph(self, bucket: int) -> _PrefillDraftGraph:
        if self._use_paged_kv:
            self._get_paged_pools()
        pg = self._prefill_graphs.get(bucket)
        if pg is not None:
            return pg
        dev = self.device
        s_rows1, s_anchor_tok, s_ends = self._ensure_shared_prefill_bufs(bucket)
        rows1 = s_rows1[:bucket]
        anchor_tok = s_anchor_tok[:bucket]
        ends = s_ends[:bucket]
        with torch.inference_mode(False):
            rows1.zero_()
            anchor_tok.zero_()
            ends.zero_()
            self._all_pairs_cache.setdefault(
                bucket, torch.empty((self.tp_size, bucket, 2), dtype=torch.int32, device=dev)
            )
            self._cols_cache.setdefault(bucket, torch.arange(bucket, dtype=torch.int64, device=dev))
        with torch.inference_mode():
            for _ in range(2):
                self._run_draft_block_dev(rows1, anchor_tok, ends, None, ends)
        torch.cuda.synchronize(dev)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._graph_pool):
            out_drafts = self._run_draft_block_dev(rows1, anchor_tok, ends, None, ends)
        torch.cuda.synchronize(dev)
        pg = _PrefillDraftGraph(bucket, rows1, anchor_tok, ends, out_drafts, graph)
        self._prefill_graphs[bucket] = pg
        return pg

    def prefill_draft(
        self,
        rows: Sequence[int],
        starts: Sequence[int],
        counts: Sequence[int],
        sampled_tokens: torch.Tensor,
        target_ctx_hidden: torch.Tensor,
        *,
        sample_at: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Append target prefill context K/V for all rows, then draft ``[len(active), gamma]`` tokens."""
        tot_tok = int(target_ctx_hidden.shape[0])
        if self._use_paged_kv and tot_tok > 0:
            r2t = self.layers.req_to_token
            if r2t is None:
                raise RuntimeError("ErgoDSparkRunner paged KV requires layers.ergo.prepare before prefill_draft")
            self._get_paged_pools()
            max_end = max((int(sp) + int(cnt) for sp, cnt in zip(starts, counts, strict=True)), default=0)
            cos_t, sin_t = self.rope.ensure(max(max_end + 64, self._rope_cap), self.device)
            if target_ctx_hidden.dtype == torch.float8_e4m3fn and self._all_kv_fp8 is not None:
                xsc_k = self.layers.nvls_aux_sc_view(tot_tok)
                all_kv = self.layers.fp8_rowwise_mm(
                    target_ctx_hidden, self._all_kv_fp8[0], xsc_k, self._all_kv_fp8[1]
                ).view(tot_tok, self.num_layers, 2 * self.kv_size)
            elif self._all_kv_fp8 is not None and tot_tok >= 576:
                xq_k, xsc_k = self.layers.quant_fp8_rowwise(target_ctx_hidden)
                all_kv = self.layers.fp8_rowwise_mm(xq_k, self._all_kv_fp8[0], xsc_k, self._all_kv_fp8[1]).view(
                    tot_tok, self.num_layers, 2 * self.kv_size
                )
            else:
                all_kv = self.layers.bf16_mm(target_ctx_hidden, self.all_kv_weight).view(
                    tot_tok, self.num_layers, 2 * self.kv_size
                )
            if len(rows) == 1:
                r1_0 = int(rows[0]) + 1 if 0 <= int(rows[0]) < self.max_rows else 0
                sp_0 = int(starts[0])
                tok_row1 = torch.full((tot_tok,), r1_0, dtype=torch.int64, device=self.device)
                tok_pos = torch.arange(sp_0, sp_0 + tot_tok, dtype=torch.int64, device=self.device)
            else:
                r1_list = [int(r) + 1 if 0 <= int(r) < self.max_rows else 0 for r in rows]
                sp_list = [int(sp) for sp in starts]
                cnt_list = [int(cnt) for cnt in counts]
                meta_cpu = torch.tensor([r1_list, sp_list, cnt_list], dtype=torch.int64)
                meta_dev = meta_cpu.pin_memory().to(self.device, non_blocking=True) if self.device.type == "cuda" else meta_cpu.to(self.device)
                r1_d, sp_d, cnt_d = meta_dev[0], meta_dev[1], meta_dev[2]
                tok_row1 = torch.repeat_interleave(r1_d, cnt_d, output_size=tot_tok)
                row_offs = torch.cumsum(cnt_d, dim=0) - cnt_d
                tok_pos = torch.arange(tot_tok, dtype=torch.int64, device=self.device) - torch.repeat_interleave(
                    row_offs - sp_d, cnt_d, output_size=tot_tok
                )
            self.layers.dspark_store_paged_kv_prefill(
                all_kv,
                self._paged_k_list,
                self._paged_v_list,
                self.all_k_norm,
                r2t,
                cos_t,
                sin_t,
                tok_row1,
                tok_pos,
                self.local_kv_heads,
                self.head_dim,
                eps=self.rms_norm_eps,
                ptrs=self._paged_pool_ptrs,
            )
        else:
            off = 0
            for r, sp, cnt in zip(rows, starts, counts, strict=True):
                self._store_prefill_row(int(r) + 1, int(sp), target_ctx_hidden[off : off + cnt])
                off += cnt
        if sample_at is None:
            active_rows1 = [int(r) + 1 for r in rows]
            active_ends = [int(sp) + int(cnt) for sp, cnt in zip(starts, counts, strict=True)]
        else:
            active_rows1 = [int(rows[i]) + 1 for i in sample_at]
            active_ends = [int(starts[i]) + int(counts[i]) for i in sample_at]
        if not active_rows1:
            return torch.empty((0, self.gamma), dtype=torch.int64, device=self.device)
        b_act = len(active_rows1)
        act_cpu = torch.tensor([active_rows1, active_ends], dtype=torch.int64)
        act_dev = (
            act_cpu.pin_memory().to(self.device, non_blocking=True)
            if self.device.type == "cuda"
            else act_cpu.to(self.device)
        )
        rows1_t, ends_t = act_dev[0], act_dev[1]
        if self._use_paged_kv:
            if self._use_step_graphs and not self._graphs_warmed:
                self.warmup_graphs()
            if self._use_step_graphs and 0 < b_act <= _DSPARK_PREFILL_BUCKETS[-1]:
                bucket = next(c for c in _DSPARK_PREFILL_BUCKETS if c >= b_act)
                pg = self._get_prefill_graph(bucket)
                pg.rows1[:b_act].copy_(rows1_t)
                pg.anchor_tok[:b_act].copy_(sampled_tokens)
                pg.ends[:b_act].copy_(ends_t)
                if b_act < bucket:
                    pg.rows1[b_act:].zero_()
                    pg.ends[b_act:].zero_()
                pg.graph.replay()
                return pg.out_drafts[:b_act]
            return self._run_draft_block_dev(rows1_t, sampled_tokens, ends_t, None, ends_t)
        safe_r1 = rows1_t.clamp(0, self.max_rows)
        ctx_starts = self.ctx_start_dev.index_select(0, safe_r1)
        ctx_ends = torch.minimum(self.ctx_len_dev.index_select(0, safe_r1), ends_t)
        return self._run_draft_block_dev(rows1_t, sampled_tokens, ends_t, ctx_starts, ctx_ends)

    def can_step_graph(self, b: int) -> bool:
        """Whether ``step_draft`` can run purely device-resident (100% safe for ``spec.async_overlap``)."""
        return 0 < b <= _DSPARK_BUCKETS[-1]

    def step_draft(
        self,
        rows1_t: torch.Tensor,
        starts_t: torch.Tensor,
        accepts_t: torch.Tensor,
        last_tokens: torch.Tensor,
        target_ctx_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Append ``accepts[i]`` accepted verify context K/V tokens per row, then draft next ``[B, gamma]`` block."""
        b = int(rows1_t.shape[0])
        d = self.draft_tokens
        ctx_3d = target_ctx_hidden.view(b, d, self.hidden_size)
        is_fp8_ctx = target_ctx_hidden.dtype == torch.float8_e4m3fn
        ctx_sc_2d = self.layers.nvls_aux_sc_view(b * d).view(b, d) if is_fp8_ctx else None
        if self._use_step_graphs and 0 < b <= _DSPARK_BUCKETS[-1]:
            bucket = next(c for c in _DSPARK_BUCKETS if c >= b)
            gkey = (bucket, is_fp8_ctx)
            # Clone before cold graph capture so warmup's ar_res_norm cannot overwrite NVLS aux_uc aliasing ctx_3d.
            need_warm = not self._graphs_warmed
            if need_warm or gkey not in self._step_graphs or (
                self._use_paged_kv and int(getattr(self.kv_store, "generation", 0)) != self._kv_gen
            ):
                ctx_3d = ctx_3d.clone()
                if ctx_sc_2d is not None:
                    ctx_sc_2d = ctx_sc_2d.clone()
            if need_warm:
                self.warmup_graphs()
            sg = self._get_step_graph(bucket, fp8_ctx=is_fp8_ctx)
            sg.rows1[:b].copy_(rows1_t)
            sg.starts[:b].copy_(starts_t)
            sg.accepts[:b].copy_(accepts_t)
            sg.last_tok[:b].copy_(last_tokens)
            sg.ctx_hidden[:b].copy_(ctx_3d)
            if sg.ctx_sc is not None and ctx_sc_2d is not None:
                sg.ctx_sc[:b].copy_(ctx_sc_2d)
            if b < bucket:
                sg.rows1[b:].zero_()
                sg.accepts[b:].zero_()
            sg.graph.replay()
            return sg.out_drafts[:b]
        return self._step_draft_body(rows1_t, starts_t, accepts_t, last_tokens, ctx_3d, ctx_sc_2d)

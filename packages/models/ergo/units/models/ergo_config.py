"""Amazon Ergo (`ErgoForCausalLM`) geometry, state declarations, and TP=EP weight declarations.

Pure-Python shared library (not a unit) imported by ``models.ergo``, ``layers.ergo``,
``kernels.ergo``, and ``packages/models/ergo/recipe.py``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from core.contracts.model import WeightDecl
from core.contracts.state import StateDecl

KV_KIND = "kv.paged"
SWA_KIND = "swa.slots"
MXFP4_BLOCK = 32


@dataclass(frozen=True)
class ErgoConfig:
    """Target text decoder geometry of ``ErgoForCausalLM``."""

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    global_attention_every_n_layers: int
    local_attention_window: int
    rope_theta: float
    rms_norm_eps: float
    num_dense_blocks: int
    first_dense_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_intermediate_size: int
    moe_routed_scaling_factor: float
    moe_expert_output_rms_norm: bool
    tie_word_embeddings: bool
    max_position_embeddings: int
    global_attention_scale: float | None = None
    mxfp4_block_size: int = MXFP4_BLOCK

    @classmethod
    def from_hf(cls, raw: Mapping[str, Any]) -> ErgoConfig:
        d = raw.get("text_config", raw)
        g_scale = d.get("global_attention_scale")
        return cls(
            vocab_size=int(d["vocab_size"]),
            hidden_size=int(d["hidden_size"]),
            num_hidden_layers=int(d["num_hidden_layers"]),
            num_attention_heads=int(d["num_attention_heads"]),
            num_key_value_heads=int(d["num_key_value_heads"]),
            head_dim=int(d.get("head_dim", int(d["hidden_size"]) // int(d["num_attention_heads"]))),
            global_attention_every_n_layers=int(d.get("global_attention_every_n_layers", 4)),
            local_attention_window=int(d.get("local_attention_window", 512)),
            rope_theta=float(d.get("rope_theta", 1_000_000.0)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-12)),
            num_dense_blocks=int(d.get("num_dense_blocks", 1)),
            first_dense_intermediate_size=int(d.get("first_dense_intermediate_size", 32768)),
            num_experts=int(d.get("num_experts", 256)),
            num_experts_per_tok=int(d.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(d.get("moe_intermediate_size", d.get("intermediate_size", 4096))),
            shared_intermediate_size=int(d.get("shared_intermediate_size", 8192)),
            moe_routed_scaling_factor=float(d.get("moe_routed_scaling_factor", 2.0 * math.sqrt(2.0))),
            moe_expert_output_rms_norm=bool(d.get("moe_expert_output_rms_norm", True)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            max_position_embeddings=int(d.get("max_position_embeddings", 1048576)),
            global_attention_scale=float(g_scale) if g_scale is not None else None,
        )

    def is_global(self, layer: int) -> bool:
        """True for Global NoPE layers: ``(layer + 1) % global_attention_every_n_layers == 0`` (3, 7, ..., 63)."""
        n = self.global_attention_every_n_layers
        return n > 0 and (layer + 1) % n == 0

    def is_local(self, layer: int) -> bool:
        return not self.is_global(layer)

    def is_moe(self, layer: int) -> bool:
        return layer >= self.num_dense_blocks

    def local_attn_dims(self, tp_size: int) -> tuple[int, int, int]:
        """Return ``(local_q_heads, local_kv_heads, head_dim)`` for ``tp_size``."""
        if self.num_attention_heads % tp_size != 0:
            raise ValueError(f"num_attention_heads={self.num_attention_heads} not divisible by tp_size={tp_size}")
        if self.num_key_value_heads >= tp_size and self.num_key_value_heads % tp_size != 0:
            raise ValueError(f"num_key_value_heads={self.num_key_value_heads} not divisible by tp_size={tp_size}")
        return self.num_attention_heads // tp_size, max(1, self.num_key_value_heads // tp_size), self.head_dim

    def check(self, tp_size: int = 1) -> None:
        self.local_attn_dims(tp_size)
        if self.hidden_size % self.mxfp4_block_size != 0:
            raise ValueError(f"hidden_size={self.hidden_size} not divisible by {self.mxfp4_block_size}")
        if self.moe_intermediate_size % self.mxfp4_block_size != 0:
            raise ValueError(f"moe_intermediate_size={self.moe_intermediate_size} not divisible by {self.mxfp4_block_size}")
        if self.num_experts % tp_size != 0:
            raise ValueError(f"num_experts={self.num_experts} not divisible by tp_size={tp_size}")
        if self.first_dense_intermediate_size % tp_size != 0:
            raise ValueError(f"first_dense_intermediate_size={self.first_dense_intermediate_size} not divisible by {tp_size}")
        if self.shared_intermediate_size % tp_size != 0:
            raise ValueError(f"shared_intermediate_size={self.shared_intermediate_size} not divisible by {tp_size}")
        if self.vocab_size % tp_size != 0:
            raise ValueError(f"vocab_size={self.vocab_size} not divisible by tp_size={tp_size}")

    def states(
        self,
        page_size: int = 16,
        tp_size: int = 1,
        kv_dtype: str | None = "bf16",
        *,
        num_dspark_layers: int = 0,
    ) -> list[StateDecl]:
        """Declare ``kv.paged`` for Global NoPE layers (+ optional Radix-cached DSpark layers) and ``swa.slots`` for Local SWA-512 layers."""
        dtype = "bf16" if kv_dtype in (None, "", "auto", "bf16") else kv_dtype
        _, lkvh, hd = self.local_attn_dims(tp_size)
        out: list[StateDecl] = []
        for i in range(self.num_hidden_layers):
            if self.is_global(i):
                kv_spec = ((page_size, lkvh, hd), dtype)
                out.append(StateDecl(KV_KIND, i, {"k": kv_spec, "v": kv_spec}, "request", tokens_per_item=page_size))
            else:
                ring_spec = ((self.local_attention_window, lkvh, hd), dtype)
                out.append(StateDecl(SWA_KIND, i, {"k": ring_spec, "v": ring_spec}, "slot"))
        if num_dspark_layers > 0:
            dspark_spec = ((page_size, lkvh, hd), "bf16")
            for j in range(num_dspark_layers):
                out.append(
                    StateDecl(
                        KV_KIND,
                        self.num_hidden_layers + j,
                        {"k": dspark_spec, "v": dspark_spec},
                        "request",
                        tokens_per_item=page_size,
                    )
                )
        return out

    def weights(self, tp_size: int = 1, *, replicate_shared: bool = False) -> list[WeightDecl]:
        """Declare rank-local TP=EP weights matching ``Amazon-FMR/Ergo`` checkpoint names & dtypes.

        When ``replicate_shared=True``, ``shared_up_proj`` and ``shared_down_proj`` are stored unsharded
        on each rank so large steps can run data-parallel shared expert on ``T/tp`` tokens with zero NVLink AR.
        """
        self.check(tp_size)
        h = self.hidden_size
        lqh, lkvh, hd = self.local_attn_dims(tp_size)
        q_rows, kv_rows = lqh * hd, lkvh * hd
        local_e = self.num_experts // tp_size
        local_dense_i = self.first_dense_intermediate_size // tp_size
        local_shared_i = self.shared_intermediate_size if replicate_shared else (self.shared_intermediate_size // tp_size)
        local_vocab = self.vocab_size // tp_size

        def w(name: str, *shape: int, fmt: str = "bf16") -> WeightDecl:
            return WeightDecl(name, shape, fmt)

        out: list[WeightDecl] = [
            w("tok_embeddings.weight", self.vocab_size, h, fmt="f32"),
            w("norm.weight", h, fmt="f32"),
        ]
        if not self.tie_word_embeddings:
            out.append(w("output.weight", local_vocab, h, fmt="bf16"))

        for i in range(self.num_hidden_layers):
            p = f"layers.{i}."
            out += [
                w(p + "attention_norm.weight", h, fmt="f32"),
                w(p + "attention.wqkv.weight", q_rows + 2 * kv_rows, h, fmt="bf16"),
                w(p + "attention.q_norm.weight", hd, fmt="f32"),
                w(p + "attention.k_norm.weight", hd, fmt="f32"),
                w(p + "attention.wo.weight", h, q_rows, fmt="bf16"),
                w(p + "post_attention_norm.weight", h, fmt="f32"),
                w(p + "post_attention_residual.scale", h, fmt="f32"),
                w(p + "ffn_norm.weight", h, fmt="f32"),
                w(p + "post_ffn_norm.weight", h, fmt="f32"),
                w(p + "post_ffn_residual.scale", h, fmt="f32"),
            ]
            if not self.is_moe(i):
                out += [
                    w(p + "feed_forward.up.weight", local_dense_i, h, fmt="bf16"),
                    w(p + "feed_forward.down.weight", h, local_dense_i, fmt="bf16"),
                ]
            else:
                mi = self.moe_intermediate_size
                out += [
                    w(p + "feed_forward.gate_kernel", h, self.num_experts, fmt="bf16"),
                    w(p + "feed_forward.router_bias", self.num_experts, fmt="f32"),
                    w(p + "feed_forward.up_proj", local_e, mi, h // 2, fmt="u8"),
                    w(p + "feed_forward.up_proj_scale", local_e, mi, h // self.mxfp4_block_size, fmt="u8"),
                    w(p + "feed_forward.down_proj", local_e, h, mi // 2, fmt="u8"),
                    w(p + "feed_forward.down_proj_scale", local_e, h, mi // self.mxfp4_block_size, fmt="u8"),
                    w(p + "feed_forward.expert_output_norm.scale", local_e, h, fmt="f32"),
                    w(p + "feed_forward.shared_up_proj", local_shared_i, h, fmt="bf16"),
                    w(p + "feed_forward.shared_down_proj", h, local_shared_i, fmt="bf16"),
                    w(p + "feed_forward.shared_expert_output_norm.scale", h, fmt="f32"),
                ]
        return out

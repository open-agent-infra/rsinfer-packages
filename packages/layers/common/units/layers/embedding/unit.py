"""``layers.embedding``: SGLang's ``VocabParallelEmbedding`` and the LM head of its
``LogitsProcessor`` (``_compute_lm_head``) at TP1."""

from __future__ import annotations

from typing import Any

import torch


class Embedding:
    """``layers.embedding@1``."""

    def __init__(self, catalog: Any) -> None:
        self._embed_lookup = catalog.slot("embed.lookup@1")
        self._gemm_linear = catalog.slot("gemm.linear@1")

    def embed(self, input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return self._embed_lookup.run(input_ids, weight)

    def logits(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``hidden_states @ lm_head.weight.T`` in the weight's dtype."""
        x = hidden_states if hidden_states.dtype == weight.dtype else hidden_states.to(weight.dtype)
        return self._gemm_linear.run(x, weight)


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide("layers.embedding@1", Embedding(ctx.use("kernels.catalog@1")))

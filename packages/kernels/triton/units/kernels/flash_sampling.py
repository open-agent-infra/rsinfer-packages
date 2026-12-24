# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Shared FlashInfer sampler and target-only chain verification."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch

from core.common.pinned import PinnedRing
from kernels.seeded import EPS, draw_chain, parameters, renorm


class Inputs(NamedTuple):
    temperatures: torch.Tensor
    seeds: torch.Tensor
    k: torch.Tensor | None
    p: torch.Tensor | None


class CachedSampler:
    """An LRU shares identical parameter tables. Positions are always supplied by the current step."""

    def __init__(self, sampling: Any, argmax: Callable[[torch.Tensor], torch.Tensor | None] | None = None) -> None:
        self.sampling, self.argmax = sampling, argmax
        self.stage = PinnedRing()
        self.cache: OrderedDict[tuple[Any, ...], Inputs] = OrderedDict()

    def close(self) -> None:
        self.cache.clear()

    def _greedy(self, logits: torch.Tensor) -> torch.Tensor:
        if self.argmax is not None:
            fast = self.argmax(logits)
            if fast is not None:
                return fast
        return logits.argmax(-1).to(torch.int32)

    def _inputs(self, logits: torch.Tensor, temperatures: Sequence[float], top_ps: Sequence[float],
                top_ks: Sequence[int], seeds: Sequence[int], steps: int) -> Inputs:
        device, vocab = logits.device, logits.shape[-1]
        temps, ks = parameters(temperatures, top_ks, vocab)
        ps = tuple(1.0 if t < EPS else float(p) for t, p in zip(temperatures, top_ps, strict=True))
        key = device, steps, temps, ks, ps, tuple(seeds), vocab
        params = self.cache.get(key)
        if params is not None:
            self.cache.move_to_end(key)
            return params

        def upload(values: Sequence[float] | Sequence[int], dtype: torch.dtype) -> torch.Tensor:
            cpu = torch.tensor(values, dtype=dtype)
            if steps > 1:
                cpu = cpu[:, None].expand(-1, steps).contiguous().view(-1)
            return self.stage.upload(cpu, device)

        params = Inputs(upload(temps, torch.float32), self.stage.indices(seeds, device),
                        upload(ks, torch.int32) if steps == 1 or min(ks) < vocab else None,
                        upload(ps, torch.float32) if steps == 1 or min(ps) < 1.0 else None)
        self.cache[key] = params
        if len(self.cache) > 64:
            self.cache.popitem(last=False)
        return params

    def _softmax(self, logits: torch.Tensor, params: Inputs) -> torch.Tensor:
        if logits.is_cuda and logits.is_contiguous():
            return self.sampling.softmax(logits, temperature=params.temperatures)
        return torch.softmax(logits.float() / params.temperatures[:, None], dim=-1)

    def sample(self, logits: torch.Tensor, temperatures: Sequence[float], top_ps: Sequence[float],
               top_ks: Sequence[int], seeds: Sequence[int], positions: Sequence[int] | torch.Tensor) -> torch.Tensor:
        if not temperatures or all(t < EPS or k == 1 for t, k in zip(temperatures, top_ks, strict=True)):
            return self._greedy(logits)
        params = self._inputs(logits, temperatures, top_ps, top_ks, seeds, 1)
        pos = self.stage.tensor(positions, torch.int64, logits.device)
        return self.sampling.top_k_top_p_sampling_from_probs(
            self._softmax(logits, params), params.k, params.p, filter_apply_order="joint",
            deterministic=True, seed=params.seeds, offset=pos,
        ).to(torch.int32)

    def accept(self, logits: torch.Tensor, drafts: torch.Tensor, temperatures: Sequence[float],
               top_ps: Sequence[float], top_ks: Sequence[int], seeds: Sequence[int],
               starts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows, steps, vocab = logits.shape
        flat = logits.reshape(rows * steps, vocab)
        drafts = drafts.long()
        if all(t < EPS or k == 1 for t, k in zip(temperatures, top_ks, strict=True)):
            prediction = self._greedy(flat).long().view(rows, steps)
            return prediction, 1 + (drafts == prediction[:, :-1]).long().cumprod(1).sum(1)
        params = self._inputs(logits, temperatures, top_ps, top_ks, seeds, steps)
        probs = self._softmax(flat, params)
        if logits.is_cuda:
            from kernels.chain_accept import fused_chain_accept

            if params.k is not None:
                probs = self.sampling.top_k_renorm_probs(probs, params.k)
            if params.p is not None:
                probs = self.sampling.top_p_renorm_probs(probs, params.p)
            return fused_chain_accept(probs.view(rows, steps, vocab), drafts, params.seeds, starts)
        if params.k is not None or params.p is not None:
            k = params.k if params.k is not None else torch.full((rows * steps,), vocab)
            p = params.p if params.p is not None else torch.ones(rows * steps)
            probs = renorm(probs, k, p)
        return draw_chain(probs.view(rows, steps, vocab), drafts, params.seeds, starts)

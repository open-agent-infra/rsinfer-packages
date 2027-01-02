"""Rank agreement before committing group-owned mappings."""

from __future__ import annotations

import torch
import torch.distributed as dist


def group_barrier(pg: dist.ProcessGroup, device: torch.device) -> None:
    """Synchronize all ranks in ``pg`` without assuming GPU-only collective support."""
    try:
        dist.barrier(group=pg)
    except Exception:
        t = torch.zeros(1, dtype=torch.int32, device=device)
        dist.all_reduce(t, group=pg)
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def all_ranks_ok(pg: dist.ProcessGroup, local_ok: bool) -> bool:
    """Collective boolean AND across all ranks in ``pg`` so no rank diverges into a hang."""
    world = int(pg.size())
    if world <= 1:
        return bool(local_ok)
    flags: list[bool | None] = [None] * world
    dist.all_gather_object(flags, bool(local_ok), group=pg)
    return all(bool(f) for f in flags)

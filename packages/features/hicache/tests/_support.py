"""Small state stores and streams for the host cache's tests: what ``executors.pytorch`` attaches
(``StateStore``'s ``bind`` and ``capacity``, item ``i`` at row ``i + 1``) and the two ends of its
control streams, in memory."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import msgspec
import torch

from core.contracts.cache import Command, Operation, Reply
from core.contracts.state import StateDecl

PAGE = 4
PAGES, SLOTS = 32, 8
DECLS = [StateDecl("kv.paged", 1, {"k": ((PAGE, 2, 3), "f32"), "v": ((PAGE, 2, 3), "f32")}, "request", tokens_per_item=PAGE),
         StateDecl("gdn.slots", 0, {"conv": ((5, 3), "f32"), "temporal": ((2, 3, 3), "f32")}, "slot"),
         StateDecl("gdn.slots", 2, {"conv": ((5, 3), "f32"), "temporal": ((2, 3, 3), "f32")}, "slot")]


class Store:
    """One kind's buffers per layer and tensor, ``[(capacity + 1) * rows, ...]``."""

    def __init__(self, decls: list[StateDecl], capacity: int, dtype: torch.dtype = torch.float32) -> None:
        self.cap = capacity
        self.buffers = {d.layer: {name: torch.zeros(((capacity + 1) * shape[0] if d.lifetime == "request" else capacity + 1,
                                                     *(shape[1:] if d.lifetime == "request" else shape)), dtype=dtype)
                                  for name, (shape, _) in d.tensors.items()} for d in decls}

    def bind(self, layer: int) -> Any:
        tensors = self.buffers[layer]
        return SimpleNamespace(buffers=lambda: tensors)

    def capacity(self) -> int:
        return self.cap

    def item(self, i: int) -> list[torch.Tensor]:
        """Item ``i``'s rows, layer and tensor in order."""
        return [b.view(self.cap + 1, -1)[i + 1].clone() for layer in sorted(self.buffers)
                for _, b in sorted(self.buffers[layer].items())]

    def fill(self, i: int, value: float) -> None:
        for layer in self.buffers.values():
            for b in layer.values():
                b.view(self.cap + 1, -1)[i + 1] = value + torch.arange(b.view(self.cap + 1, -1).shape[1])


def stores(dtype: torch.dtype = torch.float32) -> dict[str, Store]:
    return {"kv.paged": Store([d for d in DECLS if d.kind == "kv.paged"], PAGES, dtype),
            "gdn.slots": Store([d for d in DECLS if d.kind == "gdn.slots"], SLOTS, dtype)}


@dataclass
class Pipe:
    """One stream, both ends."""

    queue: deque[bytes] = field(default_factory=deque[bytes])
    generation: int = 1

    def write(self, data: bytes, timeout: float | None = None) -> bool:
        self.queue.append(data)
        return True

    def read(self, timeout: float | None = None) -> bytes | None:
        return self.queue.popleft() if self.queue else None


@dataclass
class Weights:
    version: str = "1:/ckpt"


def command(operation: Operation, request_id: int, identity: str = "", **fields: Any) -> bytes:
    return msgspec.msgpack.encode(Command(identity, operation, request_id, **fields))


def replies(pipe: Pipe) -> list[Reply]:
    out: list[Reply] = []
    while (raw := pipe.read()) is not None:
        out.append(msgspec.msgpack.decode(raw, type=Reply))
    return out

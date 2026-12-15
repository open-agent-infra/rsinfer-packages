"""Host slots of one layout, allocated once (``DirectPool``).

One slab per pool: pinned when the device is a GPU, so copies to and from it run on a stream without
the host waiting, and the shared store can be given it once (``register_buffer``) and read and write
it in place. Each segment of the layout has a region of its own, ``[slots, segment bytes]``; slot
``s`` of the pool is row ``s`` of every region.

A slot an entry leaves (evicted, dropped) goes back to the free list only once nothing copies it any
more: copies and transfers pin the slots they use (``pin`` / ``unpin``, from any thread).
"""

from __future__ import annotations

import heapq
import threading
from collections.abc import Iterable, Sequence

import torch

from .layout import ALIGN, Layout


class DirectPool:
    def __init__(self, layout: Layout, slots: int, *, pin: bool) -> None:
        if slots < 1:
            raise ValueError(f"{layout.kind}: the host cache has room for no item of {layout.item_bytes} bytes")
        self.layout, self.slots = layout, slots
        self.offsets: list[int] = []
        size = 0
        for s in layout.segments:
            size = -(-size // ALIGN) * ALIGN
            self.offsets.append(size)
            size += slots * s.nbytes
        self.slab = torch.empty(max(size, 1), dtype=torch.uint8, pin_memory=pin)
        self.regions = [self.slab[off:off + slots * s.nbytes].view(s.dtype).view(slots, s.elements)
                        for off, s in zip(self.offsets, layout.segments, strict=True)]
        self._free = list(range(slots))
        """Free slots as a min-heap: taken lowest-first, so a batch comes out ascending and adjacent free slots form one run."""
        self._pins = [0] * slots
        self._left: set[int] = set()
        """Slots their entry left while pinned: free once unpinned."""
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return self.slab.numel()

    @property
    def free(self) -> int:
        with self._lock:
            return len(self._free)

    def take(self, n: int) -> list[int] | None:
        """``n`` free slots in ascending order, or none at all."""
        if n < 0:
            raise ValueError(f"{self.layout.kind}: negative slot count {n}")
        if n == 0:
            return []
        with self._lock:
            if len(self._free) < n:
                return None
            return [heapq.heappop(self._free) for _ in range(n)]

    def _put(self, s: int) -> None:
        # caller holds self._lock
        heapq.heappush(self._free, s)

    def give(self, slots: Iterable[int]) -> None:
        """Slots no entry holds any more."""
        with self._lock:
            for s in slots:
                if self._pins[s]:
                    self._left.add(s)
                else:
                    self._put(s)

    def pin(self, slots: Iterable[int]) -> None:
        with self._lock:
            for s in slots:
                self._pins[s] += 1

    def unpin(self, slots: Iterable[int]) -> None:
        with self._lock:
            for s in slots:
                self._pins[s] -= 1
                if not self._pins[s] and s in self._left:
                    self._left.discard(s)
                    self._put(s)

    def pinned(self) -> int:
        with self._lock:
            return sum(1 for p in self._pins if p)

    def buffers(self, slot: int) -> tuple[list[int], list[int]]:
        """Where slot ``slot`` is: one (address, size) per segment, for the shared store."""
        base = self.slab.data_ptr()
        sizes = [s.nbytes for s in self.layout.segments]
        return [base + off + slot * n for off, n in zip(self.offsets, sizes, strict=True)], sizes


def runs(slots: Sequence[int]) -> list[tuple[int, int, int]]:
    """``slots`` as runs of adjacent slots: (first slot, count, position of the first in ``slots``)."""
    out: list[tuple[int, int, int]] = []
    i = 0
    while i < len(slots):
        j = i + 1
        while j < len(slots) and slots[j] == slots[j - 1] + 1:
            j += 1
        out.append((slots[i], j - i, i))
        i = j
    return out

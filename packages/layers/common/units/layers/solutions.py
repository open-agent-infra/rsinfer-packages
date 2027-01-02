"""Compile the target's sparse solution ranges to indexed, slotted call sites."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from core.contracts.kernels import KernelFn
from core.contracts.plan import GRAPH

PHASES = ("prefill", "decode")
type Calls = Mapping[str, Mapping[str, Mapping[str, int]]]


def attribute(name: str) -> str:
    return name.replace(".", "_").replace("@", "_v")


class Buckets:
    def __init__(self, bounds: tuple[int, ...], slots: list[Any]) -> None:
        self.slots = tuple(slots)
        self.first = slots[0]
        self.index = [0]
        if len(bounds) > 1:
            for i, end in enumerate(bounds):
                self.index.extend([i] * (end + 1 - len(self.index)))

    def at(self, rows: int) -> Any:
        return self.first if len(self.slots) == 1 else self.slots[self.index[rows]]


class Kernels:
    def __init__(self, catalog: Any, config: Any, prefix: str) -> None:
        self.catalog = catalog
        self.keys = {p: f"{prefix}.{p}_backend" if config[f"{prefix}.{p}_backend"] else f"{prefix}.backend"
                     for p in PHASES}
        self.backends = {p: config[key] for p, key in self.keys.items()}
        self.calls: Calls = {}
        self.shared: frozenset[str] = frozenset()
        self.outside: frozenset[str] = frozenset()
        self.version = -1
        self._captured: dict[str, str] = {}
        self.prefill: Buckets
        self.decode: Buckets
        self.graph: Buckets

    def resolve(self, calls: Calls, shared: frozenset[str] = frozenset(), outside: frozenset[str] = frozenset()
                ) -> dict[str, dict[str, str]]:
        result: dict[str, dict[str, str]] = {}
        for table, phase in (("prefill", "prefill"), ("decode", "decode"), (GRAPH, "decode")):
            backend = self.backends[phase]
            chosen = {"backend": backend}
            definitions = calls.get(phase, {})
            bounds = self.catalog.dispatch.buckets(table, list(definitions))
            keys = tuple(map(attribute, definitions))
            functions = type("Functions", (), {"__slots__": keys + tuple("provider_" + k for k in keys)})
            slots: list[Any] = []
            for end in bounds:
                row = functions()
                for name, shape in definitions.items():
                    capture = table == GRAPH and name not in outside
                    try:
                        try:
                            selected = self.catalog.select(name, shape, backend, capture=capture, phase=table, rows=end)
                        except LookupError:
                            if name not in shared or backend == "auto":
                                raise
                            selected = self.catalog.select(name, shape, capture=capture, phase=table, rows=end)
                    except LookupError as e:
                        if table == GRAPH:
                            chosen[name] = ""
                            continue
                        raise ValueError(f"{self.keys[phase]} = {backend!r}: {e}") from None
                    setattr(row, attribute(name), self.catalog.resolve(selected.solution))
                    setattr(row, "provider_" + attribute(name), selected.solution.partition(".")[0])
                    if chosen.get(name) != "":
                        chosen[name] = selected.solution + (" (fallback)" if selected.fallback else "")
                slots.append(row)
            setattr(self, table, Buckets(bounds, slots))
            result[table] = chosen
        self.calls, self.shared, self.outside, self.version = calls, shared, outside, self.catalog.version
        self._captured = result[GRAPH]
        return result

    def optional(self, name: str, phase: str, **shape: int) -> KernelFn | None:
        backend = self.backends["decode" if phase == GRAPH else phase]
        solution = self.catalog.optional(name, shape, backend, phase)
        if solution is None:
            return None
        if phase == GRAPH:
            self._captured[name] = solution
        return self.catalog.resolve(solution)

    def workspace(self, name: str, phase: str) -> Any:
        make = self.optional(name, phase)
        return None if make is None else make()

    def at(self, phase: str, rows: int) -> Any:
        buckets = self.graph if phase == GRAPH else self.decode if phase == "decode" else self.prefill
        return buckets.at(rows)

    def __call__(self, phase: str, definition: str) -> KernelFn:
        """Diagnostic surface, including standalone catalog edits without a serving plan."""
        if self.version == -1:
            raise LookupError("no serving plan resolved")
        if self.version != self.catalog.version:
            self.resolve(self.calls, self.shared, self.outside)
        return getattr(self.at(phase, 1), attribute(definition))

"""Minimal in-process worker & driver harness for self-contained ``packages/models/ergo`` tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from core.common.ids import Identity, UnitId
from core.common.manifest import load_manifest
from core.common.result import Failed
from core.context.config import config_entries
from core.contracts.columns import Column, ragged
from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateAssign, StateCopy, StateOps, StateTrack
from core.contracts.sampling import SamplingParams
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.support import PROC
from tests.units.support.engine_tree import assembled_engine
from unit.runtime import ProcessPlan, UnitRuntime, UnitSpec

ENGINE = assembled_engine()
PAGE_SIZE = 4


def spec(uid: str) -> UnitSpec:
    return UnitSpec(load_manifest(ENGINE / Path(*uid.split(".")) / "unit.toml").unwrap())


class Worker:
    """In-process worker unit stack loaded from the assembled candidate workspace."""

    UNITS: tuple[str, ...] = ()
    DEFAULTS: dict[str, Any] = {}

    def __init__(self, hf_config: dict[str, Any], platform: Any = None, **config: Any) -> None:
        overrides: dict[str, Any] = {"model.hf_config": hf_config, **self.DEFAULTS, **config}
        self.specs = [spec(u) for u in self.UNITS]
        manifests = [load_manifest(path).unwrap() for path in sorted(ENGINE.rglob("unit.toml"))]
        entries = config_entries([s.manifest for s in self.specs], manifests, overrides)
        self.runtime = UnitRuntime(PROC, platform=platform or TorchEagerPlatform())
        loaded = self.runtime.load_process_plan(ProcessPlan(PROC, Identity("w"), self.specs, config=entries))
        if isinstance(loaded, Failed):
            self.runtime.unload_all().unwrap()
        loaded.unwrap()

    def service(self, name: str) -> Any:
        found = self.runtime.lookup(name)
        assert found is not None, self.runtime.snapshot()
        return found

    def unit(self, uid: str) -> Any:
        return self.runtime.instance(UnitId(uid))

    def close(self) -> None:
        self.runtime.unload_all().unwrap()


@dataclass
class Request:
    row: int
    request: int
    known: list[int]
    sampling: SamplingParams
    prompt_len: int = 0
    computed: int = 0
    pages: list[int] = field(default_factory=list[int])
    slot: int = 0
    in_batch: bool = False
    previous: bool = False

    @property
    def outputs(self) -> list[int]:
        return self.known[self.prompt_len:]


@dataclass
class Driver:
    """Drives an in-process ``Worker`` with scheduler-equivalent ``RowDelta`` / ``BatchPlan`` / ``StateOps``."""

    worker: Worker
    executor: Any = None
    slot_kind: str = "swa.slots"
    page_size: int = PAGE_SIZE
    requests: dict[int, Request] = field(default_factory=dict[int, Request])
    next_page: int = 0
    next_slot: int = 0
    epoch: int = 0
    full: bool = True
    removed: list[int] = field(default_factory=list[int])

    def add(self, row: int, prompt: list[int], seed: int = 0, temperature: float = 0.0) -> Request:
        r = Request(row, 100 + row, list(prompt), SamplingParams(temperature=temperature, seed=seed), len(prompt))
        r.slot, self.next_slot = self.next_slot, self.next_slot + 1
        self.requests[row] = r
        return r

    def remove(self, row: int) -> None:
        del self.requests[row]
        self.removed.append(row)

    def records(
        self,
        chunks: dict[int, int],
        copies: list[StateCopy] | None = None,
        fresh_slots: bool = True,
        track: list[StateTrack] | None = None,
    ) -> tuple[RowDelta, BatchPlan, StateOps]:
        reqs = self.requests
        rows = list(chunks)
        added = [AddedRow(r.row, r.request, r.sampling) for r in reqs.values() if self.full or not r.in_batch]
        assign: dict[str, dict[int, list[int]]] = {"kv.paged": {}, self.slot_kind: {}}
        for r in reqs.values():
            if self.full or not r.in_batch:
                if r.pages:
                    assign["kv.paged"][r.row] = list(r.pages)
                if fresh_slots or self.full:
                    assign[self.slot_kind][r.row] = [r.slot]
        tokens: list[int] = []
        prev: list[int] = []
        for row in rows:
            r, n = reqs[row], chunks[row]
            need = -(-(r.computed + n) // self.page_size) - len(r.pages)
            new = list(range(self.next_page, self.next_page + max(need, 0)))
            self.next_page += len(new)
            r.pages += new
            if new:
                assign["kv.paged"].setdefault(row, []).extend(new)
            use_previous = r.previous and n == 1 and r.computed == len(r.known) - 1
            prev.append(int(use_previous))
            if not use_previous:
                tokens += r.known[r.computed:r.computed + n]
        delta = RowDelta(added, Column.of("i32", [] if self.full else self.removed), self.full)
        state = StateOps(
            [StateAssign(kind, Column.of("i32", list(m)), *ragged("i32", m.values())) for kind, m in assign.items() if m],
            copies or [],
            track or [],
        )
        decoding = all(chunks[row] == 1 and reqs[row].computed >= len(reqs[row].known) - 1 for row in rows)
        prefilling = all(reqs[row].computed + chunks[row] <= len(reqs[row].known) for row in rows)
        plan = BatchPlan(
            Column.of("i32", rows),
            Column.of("i32", list(chunks.values())),
            Column.of("i32", [reqs[row].computed for row in rows]),
            Column.of("i64", tokens),
            Column.of("u8", prev),
            "decode" if decoding else "prefill" if prefilling else "mixed",
            0,
            prompt_lengths=Column.of("i32", [reqs[row].prompt_len for row in rows]),
        )
        return delta, plan, state

    def step(
        self,
        chunks: dict[int, int],
        copies: list[StateCopy] | None = None,
        fresh_slots: bool = True,
        track: list[StateTrack] | None = None,
    ) -> Any:
        executor = self.executor or self.worker.service("executor@1")
        delta, plan, state = self.records(chunks, copies, fresh_slots, track)
        self.epoch += 1
        result = executor.submit(self.epoch, delta, plan, state)
        if not hasattr(result, "finish"):
            return result
        self.full, self.removed = False, []
        sampled = result.finish()
        for r in self.requests.values():
            r.in_batch = True
        for row, token in zip(sampled.rows.values(), sampled.tokens.values(), strict=True):
            r = self.requests[int(row)]
            r.computed += chunks[int(row)]
            ends = r.computed >= len(r.known)
            if ends:
                r.known.append(int(token))
            r.previous = ends
        return result

    def generate(self, rows: list[int], steps: int, chunk: int | None = None) -> dict[int, list[torch.Tensor]]:
        out: dict[int, list[torch.Tensor]] = {row: [] for row in rows}
        while any(len(self.requests[row].outputs) < steps for row in rows):
            chunks = {}
            for row in rows:
                r = self.requests[row]
                if len(r.outputs) < steps:
                    left = len(r.known) - r.computed
                    chunks[row] = min(left, chunk) if chunk else left
            result = self.step(chunks)
            for i, row in enumerate(chunks):
                if self.requests[row].previous:
                    out[row].append(result.logits[i].clone())
        return out

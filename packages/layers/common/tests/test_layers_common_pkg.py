"""Standalone package verification tests for ``layers-common`` (requires only ``kernels-reference``)."""

from __future__ import annotations

from pathlib import Path

from core.common.framework import FrameworkModules
from core.common.ids import Identity, UnitId
from core.common.manifest import load_manifest
from core.contracts.kernels import Definition, Implementation, Solution
from core.kernels.unit import KernelCatalog
from core.manifest.checks import check_tree
from layers.solutions import Kernels
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.support import PROC
from tests.units.support.engine_tree import assembled_engine
from unit.runtime import ProcessPlan, UnitRuntime, UnitSpec

ENGINE = assembled_engine()
CATALOG, REFERENCE = UnitId("core.kernels"), UnitId("kernels.reference")
EMBEDDING, SAMPLER = UnitId("layers.embedding"), UnitId("layers.sampler")


def _spec(uid: UnitId) -> UnitSpec:
    return UnitSpec(load_manifest(ENGINE / Path(*uid.split(".")) / "unit.toml").unwrap())


def test_layers_solutions_follows_kernel_unit_reloads() -> None:
    cat = KernelCatalog([])
    cat.register(Definition("attn.paged@1", "", "reference.attn.paged"))
    cat.register(Implementation(Solution("reference.attn.paged", "attn.paged@1", "m:f"), lambda: "ref"))
    kernels = Kernels(cat, {"attn.backend": "auto", "attn.prefill_backend": "", "attn.decode_backend": ""}, "attn")
    kernels.resolve({"prefill": {"attn.paged@1": {}}, "decode": {"attn.paged@1": {}}})
    assert (kernels("decode", "attn.paged@1")(), cat.call("attn.paged@1", {})) == ("ref", "ref")
    undo = cat.register(Implementation(Solution("fast.attn", "attn.paged@1", "m:g"), lambda: "fast v1"))
    assert (kernels("decode", "attn.paged@1")(), cat.call("attn.paged@1", {})) == ("fast v1", "fast v1")
    undo()
    cat.register(Implementation(Solution("fast.attn", "attn.paged@1", "m:g"), lambda: "fast v2"))
    assert (kernels("prefill", "attn.paged@1")(), cat.call("attn.paged@1", {})) == ("fast v2", "fast v2")


def test_layers_common_units_load_and_pass_manifest_rules() -> None:
    errors, _ = check_tree(ENGINE, None, FrameworkModules.default())
    assert [e for e in errors if e.subject in (EMBEDDING, SAMPLER)] == []
    rt = UnitRuntime(PROC, platform=TorchEagerPlatform())
    rt.load_process_plan(
        ProcessPlan(PROC, Identity("layers-common"), [_spec(CATALOG), _spec(REFERENCE), _spec(EMBEDDING), _spec(SAMPLER)])
    ).unwrap()
    try:
        assert rt.instance(EMBEDDING) is not None
        assert rt.instance(SAMPLER) is not None
    finally:
        rt.unload_all().unwrap()

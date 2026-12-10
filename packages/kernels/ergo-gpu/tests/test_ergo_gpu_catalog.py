"""Self-contained catalog & manifest verification for ``packages/kernels/ergo-gpu``."""

from __future__ import annotations

from pathlib import Path

from core.common.framework import FrameworkModules
from core.common.ids import Identity, UnitId
from core.common.manifest import load_manifest
from core.kernels.unit import KernelCatalog
from core.manifest.checks import check_tree
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.support import PROC
from tests.units.support.engine_tree import assembled_engine
from unit.runtime import ProcessPlan, UnitRuntime, UnitSpec

ENGINE = assembled_engine()
CATALOG = UnitId("core.kernels")
REFERENCE = UnitId("kernels.reference")
ERGO_REF = UnitId("kernels.ergo")
ERGO_GPU = UnitId("kernels.ergo_gpu")


def _spec(uid: UnitId) -> UnitSpec:
    return UnitSpec(load_manifest(ENGINE / Path(*uid.split(".")) / "unit.toml").unwrap())


def test_ergo_gpu_passes_manifest_rules() -> None:
    errors, _ = check_tree(ENGINE, None, FrameworkModules.default())
    assert [e for e in errors if e.subject in (CATALOG, REFERENCE, ERGO_REF, ERGO_GPU)] == []


def test_ergo_gpu_unit_loads_and_registers_cleanly() -> None:
    rt = UnitRuntime(PROC, platform=TorchEagerPlatform())
    rt.load_process_plan(
        ProcessPlan(PROC, Identity("k"), [_spec(CATALOG), _spec(REFERENCE), _spec(ERGO_REF), _spec(ERGO_GPU)])
    ).unwrap()
    try:
        cat_unit = rt.instance(CATALOG)
        assert cat_unit is not None
        cat: KernelCatalog = getattr(cat_unit, "catalog")
        assert "kernels.ergo" in cat.sources()
        assert rt.instance(ERGO_GPU) is not None
        if any("cuda" in getattr(d, "capabilities", ()) for d in TorchEagerPlatform().devices()):
            assert "kernels.ergo_gpu" in cat.sources()
    finally:
        rt.unload_all().unwrap()

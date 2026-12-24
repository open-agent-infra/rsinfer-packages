"""Unit tests for ``kernels-cuda`` build locking and extension wiring."""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from core.common.build_lock import build_cached, build_lock
from kernels.cuda import ops as cuda_ops

KILLED_BUILDER = """
import sys, time
from pathlib import Path
from torch.utils.file_baton import FileBaton
from core.common.build_lock import build_lock

with build_lock(Path(sys.argv[1])):
    assert FileBaton(str(Path(sys.argv[1]) / "lock")).try_acquire()
    print("building", flush=True)
    time.sleep(60)
"""


def test_a_builder_killed_mid_way_leaves_no_lock_the_next_one_waits_on(tmp_path: Path) -> None:
    from tests.units.support.engine_tree import assembled_engine

    env = {**os.environ, "PYTHONPATH": str(assembled_engine())}
    builder = subprocess.Popen(
        [sys.executable, "-c", KILLED_BUILDER, str(tmp_path)],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert builder.stdout is not None and builder.stdout.readline() == "building\n"
        with open(tmp_path / ".rsinfer-build.lock", "a") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        builder.send_signal(signal.SIGKILL)
        builder.wait()
    assert (tmp_path / "lock").exists()
    with build_lock(tmp_path):
        assert not (tmp_path / "lock").exists()


def test_atomic_publication_and_cuda_ops_exports(tmp_path: Path) -> None:
    def compile_one(stage: Path) -> str:
        (stage / "test.so").write_text("compiled")
        return "stage-only"

    assert build_cached(tmp_path, "test.so", compile_one, Path.read_text) == "compiled"
    assert callable(cuda_ops.build) and callable(cuda_ops.kv_store)

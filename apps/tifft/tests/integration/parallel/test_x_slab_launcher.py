"""``python -m tifft.parallel`` on two loopback CPU ranks, started as a user starts it."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import tifft_slab_run_programs as prog
import yaml

from tidist.testing import run_ranks

LIMIT_S = 1200


@pytest.fixture(autouse=True)
def cpu_ranks(monkeypatch):
    """CPU ranks with one thread each and no kernel cache, whatever the lane sets."""
    for name in ("TI_ARCH", "NW_TIDIST_TRANSPORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TI_BACKEND", "cpu")
    monkeypatch.setenv("TI_CPU_MAX_NUM_THREADS", "1")
    monkeypatch.setenv("TI_OFFLINE_CACHE", "0")


def _loopback(target, *args, limit=LIMIT_S):
    command = [sys.executable, "-m", "tidist.loopback", "-n", "2", "--timeout", str(limit)]
    return subprocess.run(
        [*command, str(target), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=limit + 120,
    )


def _write(folder: Path, name: str, **changes) -> Path:
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(prog.deck(folder, name, (5, 4, 6), steps=1, **changes)))
    return path


def test_the_command_and_its_export_give_the_fields_of_the_manager(tmp_path):
    done = _loopback("tifft.parallel", _write(tmp_path, "launched"))
    assert done.returncode == 0, done.stderr[-8000:]
    export = subprocess.run(
        [sys.executable, "-m", "tifft.parallel.export", str(tmp_path / "launched")],
        capture_output=True,
        text=True,
        timeout=LIMIT_S,
    )
    assert export.returncode == 0, export.stderr[-4000:]
    # Taichi prints its banner on the same stream.
    assert export.stdout.splitlines()[-1] == str(tmp_path / "launched/cell_t000000.npz")
    by_rank = run_ranks(
        2,
        prog.simulate,
        prog.deck(tmp_path, "direct", (5, 4, 6), steps=1),
        ti_init_kwargs={"default_fp": ti.f64},
        timeout=LIMIT_S,
    )
    with np.load(tmp_path / "launched/cell_t000000.npz") as launched:
        for name in ("stress", "strain"):
            want = np.concatenate([history[0][name] for history, _ in by_rank])
            np.testing.assert_allclose(
                launched[name], want, rtol=0, atol=1e-12 * np.abs(want).max()
            )


def test_an_exception_on_one_rank_ends_the_job(tmp_path):
    """Rank 0 would stay blocked for an hour."""
    done = _loopback(Path(prog.__file__), _write(tmp_path, "failing"), limit=600)
    assert done.returncode == 1
    assert "tifft.parallel: exception on rank 1 of 2; aborting the job" in done.stderr
    assert "OSError: no memory left on rank 1" in done.stderr
    assert "timed out" not in done.stderr


def test_a_refused_run_exits_with_status_two(tmp_path):
    """Outside any launcher, where the process itself reports the status."""
    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")}
    path = _write(tmp_path, "one")
    done = subprocess.run(
        [sys.executable, "-m", "tifft.parallel", str(path)],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert done.returncode == 2, done.stderr[-4000:]
    assert "refused: started as one process" in done.stderr
    assert "Traceback" not in done.stderr

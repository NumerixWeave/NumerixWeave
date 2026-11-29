"""tools/element_cfl_scan.py: element eigen-scan of the explicit damage CFL constant and P-wave factor."""

from __future__ import annotations

import gc
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "tools" / "element_cfl_scan.py"

_spec = importlib.util.spec_from_file_location("element_cfl_scan", SCRIPT)
assert _spec is not None and _spec.loader is not None
scan = importlib.util.module_from_spec(_spec)
# dataclasses resolve string annotations through sys.modules.
sys.modules[_spec.name] = scan
_spec.loader.exec_module(scan)  # type: ignore[union-attr]


@pytest.fixture(scope="module")
def summaries():
    ti = pytest.importorskip("taichi")
    scan.init_taichi()
    out = {e: scan.scan_element(e, n_random=12, seed=0) for e in scan.ELEMENT_TYPES}
    yield out
    gc.collect()
    ti.reset()


def test_regular_elements_match_the_closed_forms(summaries):
    """Unit cube: lambda_max = 4 / h^2 (HEX8, either rule); regular tet: 16 / (3 h^2)."""
    assert summaries["hex8"].c_need_regular == pytest.approx(2.0, rel=1e-10)
    assert summaries["hex8r"].c_need_regular == pytest.approx(2.0, rel=1e-10)
    assert summaries["tet4"].c_need_regular == pytest.approx(8.0 / 3.0, rel=1e-10)
    # The HEX8 element bound is tight on a regular mesh.
    assert summaries["hex8"].c_need_patch == pytest.approx(2.0, rel=1e-8)


def test_strategy_damage_constants_cover_the_scan(summaries):
    for name, s in summaries.items():
        assert s.damage_margin >= 1.0, (name, s.c_need_max, s.c_need_worst_shape, s.c_code)
    # HEX8 keeps C = 6; HEX20 needs more than 6 (the cube alone needs 11.44).
    assert summaries["hex8"].c_code == 6.0
    assert summaries["hex20"].c_need_regular == pytest.approx(11.44, abs=5e-3)
    assert summaries["hex20"].c_need_regular > 6.0


def test_tet4_constant_bound(summaries):
    """TET4 C_need <= 8 for every shape (trace bound), approached by slivers."""
    s = summaries["tet4"]
    assert max(r.c_need for r in s.results) <= 8.0 + 1e-9
    assert s.c_need_max > 7.9


def test_hex20_mechanical_factor_self_check(summaries):
    """Reproduces the element-level P-wave bound behind _HEX20_CFL_LENGTH_FACTOR = 0.45."""
    s = summaries["hex20"]
    assert s.f_code == 0.45
    assert 0.45 <= s.f_mech_min < 0.55
    assert s.f_mech_patch >= 0.45
    assert all(x.ok for x in summaries.values())


def test_tet10_mechanical_factor_self_check(summaries):
    """The element-level P-wave bound behind _TET10_CFL_LENGTH_FACTOR = 0.45 (slivers ~0.51)."""
    s = summaries["tet10"]
    assert s.f_code == 0.45
    assert 0.45 <= s.f_mech_min < 0.55
    assert s.f_mech_patch >= 0.45
    assert s.ok


def test_cli_help():
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, check=True
    )
    assert "damage CFL" in out.stdout

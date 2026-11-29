"""tools/check_shape_functions.py: the SymPy reference and the check of every element."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))

import check_shape_functions as csf


@pytest.fixture(scope="module")
def syms():
    return csf.build_symbolic()


@pytest.mark.parametrize(
    "key", ["hex8", "hex20", "tet4", "tet10", "quad4", "quad8", "tri3", "tri6"]
)
def test_symbolic_basis_identities(syms, key):
    """Kronecker, partition of unity, coordinate (and quadratic) reproduction, edge midpoints."""
    assert syms[key].self_check() == []


def test_tet10_reference_derivative_is_4y(syms):
    """N_5 = 4xy (mid-edge 1-2): dN_5/dx = 4y, the entry L20261106-2e90 got wrong."""
    s = syms["tet10"]
    assert str(s.N[5]) == "4*x*y"
    assert [str(v) for v in s.dN[5]] == ["4*y", "4*x", "0"]


def _numpy_element(sym, label, mutate=None, tol=csf.TOL):
    def f(pts):
        N, dN = sym.eval(pts)
        if mutate is not None:
            mutate(pts, N, dN)
        return N, dN

    gps = sym.random_points(4, seed=9)
    return csf.CodeElement(label, sym.name, f, gps, tol=tol)


def test_correct_copy_passes(syms):
    rep = csf.check(_numpy_element(syms["hex20"], "copy"), syms["hex20"])
    assert rep.ok and rep.max_err_dN == 0.0


def test_wrong_derivative_entry_is_named(syms):
    """The old Tet10 table (dN_5/dx = 4x) is caught and reported by node and component."""

    def bug(pts, N, dN):
        dN[:, 5, 0] = 4.0 * pts[:, 0]

    rep = csf.check(_numpy_element(syms["tet10"], "tet10-bug", bug), syms["tet10"])
    assert not rep.ok
    assert len(rep.errors) == 1 and rep.errors[0].lstrip().startswith("dN_5/dx")
    assert "symbolic: 4*y" in rep.errors[0]


def test_wrong_shape_value_is_named(syms):
    def bug(pts, N, dN):
        N[:, 3] *= 1.01

    rep = csf.check(_numpy_element(syms["quad8"], "quad8-bug", bug), syms["quad8"])
    assert [e.split(":")[0] for e in rep.errors] == ["N_3"]


def test_float32_copy_needs_its_tolerance(syms):
    def to_f32(pts, N, dN):
        N[:] = N.astype(np.float32)
        dN[:] = dN.astype(np.float32)

    sym = syms["hex8"]
    assert not csf.check(_numpy_element(sym, "f32", to_f32), sym).ok
    assert csf.check(_numpy_element(sym, "f32", to_f32, tol=1e-6), sym).ok


def test_unisolvence_is_enforced():
    with pytest.raises(ValueError, match="unisolvent"):
        csf.SymbolicElement("bad", [(0, 0), (1, 0), (2, 0)], csf._complete(2, 1), "simplex")


def test_cli_checks_every_element():
    """The real elements (tifem, tiprpo, tisolvers) all match; run out of process (Taichi)."""
    src = [
        REPO_ROOT / p
        for p in ("apps/tifem/src", "libs/ticonstit/src", "libs/tisolvers/src", "libs/tiprpo/src")
    ]
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join([*map(str, src), os.environ.get("PYTHONPATH", "")])
    )
    res = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "check_shape_functions.py")],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    for label in (
        "Tet10",
        "Hex20(full)",
        "FaceQuad8(gauss)",
        "tiprpo QuadratureTable hex20",
        "P_tet10->tet4",
    ):
        assert label in res.stdout

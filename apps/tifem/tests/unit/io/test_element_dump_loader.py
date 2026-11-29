"""Element-dump loader round trip and the derived ``to_PK1`` / ``to_C_PK1`` helpers.

PK1 and C_PK1 are never stored: P = F S and A_iJkL = d_ik S_JL + F_iM F_kN C_MJNL.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tifem.IOPost.element_dump import (
    ElementDumpManager,
    iter_dumps,
    load_element_dump,
    step_metadata,
    to_C_PK1,
    to_PK1,
)
from tifem.Sim_managers.config.schema import ElementDumpConfig

NELM = 3
NGP = 4

# Voigt slot index → (i, j) under NumerixWeave tensorial convention.
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _make_F(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.eye(3) + 0.1 * rng.standard_normal((NELM, NGP, 3, 3))


def _make_PK2(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 100)
    A = rng.standard_normal((NELM, NGP, 3, 3))
    return 0.5 * (A + A.swapaxes(-1, -2))


def _make_C_PK2_symmetric(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 200)
    A = rng.standard_normal((NELM, NGP, 6, 6))
    return 0.5 * (A + A.swapaxes(-1, -2))


def _voigt_to_tensor(C6: np.ndarray) -> np.ndarray:
    """Independent tensorial-Voigt unflatten (pure index spread)."""
    shape = (*C6.shape[:-2], 3, 3, 3, 3)
    out = np.zeros(shape, dtype=C6.dtype)
    for A, (i, j) in enumerate(_PAIRS):
        for B, (k, ll) in enumerate(_PAIRS):
            v = C6[..., A, B]
            out[..., i, j, k, ll] = v
            if i != j:
                out[..., j, i, k, ll] = v
            if k != ll:
                out[..., i, j, ll, k] = v
            if i != j and k != ll:
                out[..., j, i, ll, k] = v
    return out


def test_to_PK1_is_F_dot_S():
    F, S = _make_F(2), _make_PK2(2)
    ref = np.einsum("eqiK,eqKJ->eqiJ", F, S)
    np.testing.assert_allclose(to_PK1(F, S), ref, rtol=1e-14, atol=1e-15)


def test_to_PK1_shape_mismatch_raises():
    with pytest.raises(ValueError, match="share shape"):
        to_PK1(np.zeros((2, 3, 3, 3)), np.zeros((2, 3, 3, 2)))


def test_to_C_PK1_matches_closed_form():
    F, S, C6 = _make_F(5), _make_PK2(5), _make_C_PK2_symmetric(5)
    ref = np.einsum("ik,eqJL->eqiJkL", np.eye(3), S) + np.einsum(
        "eqiM,eqkN,eqMJNL->eqiJkL", F, F, _voigt_to_tensor(C6)
    )
    np.testing.assert_allclose(to_C_PK1(F, S, C6), ref, rtol=1e-13, atol=1e-14)


def test_to_C_PK1_major_symmetric_at_identity_F():
    F = np.broadcast_to(np.eye(3), (NELM, NGP, 3, 3)).copy()
    A = to_C_PK1(F, _make_PK2(4), _make_C_PK2_symmetric(4))
    np.testing.assert_allclose(A, np.transpose(A, (0, 1, 4, 5, 2, 3)), rtol=1e-12, atol=1e-13)


def test_to_C_PK1_matches_central_difference_of_PK1():
    """A_iJkL = dP_iJ/dF_kL with S(F) = S0 + C : (E(F) - E(F0))."""
    F0 = (np.eye(3) + 0.1 * np.array([[0, 0.2, 0], [0, 0, 0.1], [0.05, 0, 0]]))[None, None]
    S0 = np.array([[120.0, 5.0, 2.0], [5.0, 80.0, 3.0], [2.0, 3.0, 100.0]])[None, None]
    rng = np.random.default_rng(12345)
    C6 = np.eye(6) * 1000.0 + 10.0 * rng.standard_normal((6, 6))
    C6 = (0.5 * (C6 + C6.T))[None, None]
    C_tensor = _voigt_to_tensor(C6)

    def P_of_F(F_in):
        dE = 0.5 * (
            np.einsum("...iJ,...iK->...JK", F_in, F_in) - np.einsum("...iJ,...iK->...JK", F0, F0)
        )
        return to_PK1(F_in, S0 + np.einsum("...IJKL,...KL->...IJ", C_tensor, dE))

    eps = 1e-6
    A_fd = np.zeros((1, 1, 3, 3, 3, 3))
    for k in range(3):
        for ll in range(3):
            dF = np.zeros_like(F0)
            dF[..., k, ll] = eps
            A_fd[..., k, ll] = (P_of_F(F0 + dF) - P_of_F(F0 - dF)) / (2.0 * eps)
    np.testing.assert_allclose(to_C_PK1(F0, S0, C6), A_fd, rtol=1e-6, atol=1e-6)


@pytest.fixture
def populated_dump(tmp_path: Path) -> tuple[Path, dict[int, dict[str, np.ndarray]]]:
    """Three-step dump (steps 2, 5, 7) and its source arrays."""
    cfg = ElementDumpConfig(
        enabled=True,
        steps=[2, 5, 7],
        quantities=["F", "PK2", "C_PK2"],
    )
    mgr = ElementDumpManager(cfg, parent_dir=tmp_path)
    source: dict[int, dict[str, np.ndarray]] = {}
    for s in [2, 5, 7]:
        arrs = {
            "F": _make_F(s),
            "PK2": _make_PK2(s),
            "C_PK2": _make_C_PK2_symmetric(s),
        }
        source[s] = arrs
        mgr.write_step(s, time=0.1 * s, arrays=arrs, dt=0.1)
    return mgr.root, source


@pytest.mark.parametrize("step", [None, 5], ids=["latest", "step5"])
def test_load_round_trips_stored_arrays(populated_dump, step):
    root, source = populated_dump
    arrs = load_element_dump(root, step=step)
    assert set(arrs) == {"F", "PK2", "C_PK2", "PK1", "C_PK1"}
    for q in ("F", "PK2", "C_PK2"):
        np.testing.assert_array_equal(arrs[q], source[step or 7][q])


def test_load_derives_requested_quantities_only(populated_dump):
    root, source = populated_dump
    src = source[5]
    assert set(load_element_dump(root, step=2, quantities=["F"])) == {"F"}
    pk1 = load_element_dump(root, step=5, quantities=["PK1"])
    assert set(pk1) == {"PK1"}
    np.testing.assert_allclose(pk1["PK1"], to_PK1(src["F"], src["PK2"]), rtol=1e-14)
    cpk1 = load_element_dump(root, step=5, quantities=["C_PK1"])["C_PK1"]
    np.testing.assert_allclose(cpk1, to_C_PK1(src["F"], src["PK2"], src["C_PK2"]), rtol=1e-13)


def test_load_errors(populated_dump, tmp_path):
    root, _ = populated_dump
    with pytest.raises(FileNotFoundError, match=r"step=99"):
        load_element_dump(root, step=99)
    with pytest.raises(ValueError, match="unknown quantity"):
        load_element_dump(root, step=2, quantities=["sigma"])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="manifest"):
        load_element_dump(empty)


def test_iter_dumps_in_step_order(populated_dump):
    root, source = populated_dump
    seen = list(iter_dumps(root, quantities=["F"]))
    assert [s for s, _ in seen] == [2, 5, 7]
    for s, arrs in seen:
        np.testing.assert_array_equal(arrs["F"], source[s]["F"])


def test_step_metadata(populated_dump):
    meta = step_metadata(populated_dump[0], step=5)
    assert meta["step"] == 5
    assert meta["time"] == pytest.approx(0.5)
    assert meta["dt"] == pytest.approx(0.1)

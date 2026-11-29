"""Composite-boxel test fixtures: capability tags and builders.

Oracle strength and discrimination power are anti-correlated. The fixture
with the cleanest analytic answer is the most symmetric, and that symmetry
is what makes lookalike operators coincide. No single fixture can be both
the oracle and the discriminator for the same quantity.

Operational form: if an assertion's failure mode is ``X`` vs lookalike
``Y``, the fixture must make ``X ≠ Y``. ``requires(name, capability)``
is an opt-in marker: a test that calls it is refused when the fixture
cannot discriminate that quantity. A test that never calls
``requires()`` is not gated.

Lives in ``tests/_helpers/`` (not ``tests/unit/``) so other tests can
import it: tests never import tests.

Intentional degeneracy is a property of the fixture and is stated on each
builder, not only in ``CERTIFIES``.

For fine-vs-coarse-vs-ComBo comparisons, ``planar_oblique`` is the primary
geometry: an axis-aligned interface is the case naive voxelization already
gets nearly right, so a ``planar_x``-only comparison understates ComBo's
advantage. Label every reported ratio by geometry class.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

FIXTURE_ROOT = (
    Path(__file__).resolve().parents[4]
    / "libs"
    / "tiprpo"
    / "tests"
    / "_fixtures"
    / "composite_boxel"
)

# ---------------------------------------------------------------------------
# Capability matrix
# ---------------------------------------------------------------------------

CERTIFIES: dict[str, frozenset[str]] = {
    "planar_x": frozenset({"analytic_laminate_modes"}),
    "planar_oblique": frozenset({"compact_k", "transpose"}),
    "four_phase_slabs": frozenset(
        {"mandel_vs_pattern2", "six_load_ceff", "bounds", "all_six_pairs"}
    ),
    "synthetic_pair_lattice": frozenset({"gather_order", "plus_minus", "recover", "route_ab"}),
    "multiphase_junction": frozenset({"voigt_fallback", "four_vs_eleven"}),
    "non_combo_two_phase": frozenset({"non_combo_regression"}),
    "reserved_id_as_standard": frozenset({"kind_not_id"}),
    "anisotropic_constituents": frozenset(),
}

DEGENERACY: dict[str, str] = {
    "planar_x": (
        "c+=1/2, n=e_x, zero normal-shear coupling. Load-bearing for the "
        "Reuss(xy,xz)/Voigt(yz) laminate oracle. Must stay symmetric."
    ),
    "planar_oblique": (
        "in-plane tilt n=(e_x+e_y)/√2 (n_z≡0; not a 3-D normal). "
        "Pattern-2 C_eff is asymmetric (‖C−Cᵀ‖≳1). Uniform c+=3/4, "
        "so reversed compact k is invisible."
    ),
    "four_phase_slabs": (
        "all six pair families (different C±) on one lattice. Homogenized "
        "C has a nonzero coupling block, so Mandel ≠ Pattern-2. Per-pair "
        "n is axis-aligned, so each stored C_eff_p2 is symmetric and "
        "cannot certify transpose."
    ),
    "synthetic_pair_lattice": ("no geometric oracle; unique c+ per voxel, two distinct normals."),
    "multiphase_junction": "includes runtime id 10 (Voigt fallback).",
    "non_combo_two_phase": "ordinary two-material elastic lattice; no bundle.",
    "reserved_id_as_standard": (
        "runtime id 4 used as a physical elastic material; kind stays standard."
    ),
    "anisotropic_constituents": (
        "UNCOVERED end-to-end. ticonstit Route B covers aniso C±; tifft "
        "gather→store→consume does not. four_phase_slabs coupling is from "
        "the laminate normal, not the constituents."
    ),
}


class FixtureCapabilityError(AssertionError):
    """Test asked a fixture to certify a quantity it cannot discriminate."""


def requires(name: str, capability: str) -> None:
    """Raise if ``name`` is not tagged to certify ``capability``."""
    tagged = CERTIFIES.get(name)
    if tagged is None:
        raise FixtureCapabilityError(f"unknown combo fixture {name!r}; known: {sorted(CERTIFIES)}")
    if capability not in tagged:
        why = DEGENERACY.get(name, "")
        raise FixtureCapabilityError(
            f"fixture {name!r} cannot certify {capability!r} "
            f"(certifies {sorted(tagged) or ['(none)']}). {why}"
        )


# ---------------------------------------------------------------------------
# Pure-numpy / JSON builders (no MaterialDomainManager)
# ---------------------------------------------------------------------------


def load_expected(name: str) -> dict[str, Any]:
    path = FIXTURE_ROOT / name / "expected.json"
    return json.loads(path.read_text(encoding="utf-8"))


def synthetic_pair_arrays() -> SimpleNamespace:
    """Unique c+ per voxel, two distinct axis normals. No analytic oracle.

    Certifies: gather_order, plus_minus, recover, route_ab.
    """
    shape = (2, 2, 2)
    c_plus = np.array([0.30, 0.11, 0.22, 0.37, 0.44, 0.58, 0.67, 0.81], dtype=np.float64).reshape(
        shape
    )
    normals = np.zeros((*shape, 3), dtype=np.float64)
    normals.reshape(-1, 3)[:4] = (1.0, 0.0, 0.0)
    normals.reshape(-1, 3)[4:] = (0.0, 1.0, 0.0)
    phases = np.full(shape, 4, dtype=np.int32)
    return SimpleNamespace(
        name="synthetic_pair_lattice",
        shape=shape,
        phases=phases,
        c_plus=c_plus,
        normal_xyz=normals,
    )


def non_combo_two_phase_phases() -> np.ndarray:
    """4³ alternating two-material elastic lattice. No bundle.

    Certifies: non_combo_regression.
    """
    phases = np.zeros((4, 4, 4), dtype=np.int32)
    phases.reshape(-1)[1::2] = 1
    return phases


def reserved_id_as_standard_phases() -> np.ndarray:
    """Mostly id 0, some voxels id 4 as an ordinary elastic material.

    Certifies: kind_not_id. Kind must stay ``standard``; do not attach.
    """
    phases = np.zeros((4, 4, 4), dtype=np.int32)
    phases.reshape(-1)[::5] = 4
    return phases


def pair_normals_from_expected(name: str) -> np.ndarray:
    expected = load_expected(name)
    if "example_per_pair" in expected:
        return np.asarray(
            [entry["normal_xyz"] for entry in expected["example_per_pair"].values()],
            dtype=np.float64,
        )
    boxels = expected.get("pair_boxels", [])
    if boxels:
        return np.asarray([b["normal_xyz"] for b in boxels], dtype=np.float64)
    n = expected.get("normal_plus_to_minus_xyz")
    if n is None:
        raise KeyError(f"{name} expected.json has no pair normals")
    return np.asarray(n, dtype=np.float64).reshape(1, 3)


def pair_c_plus_from_expected(name: str) -> np.ndarray:
    expected = load_expected(name)
    if "example_per_pair" in expected:
        return np.asarray(
            [entry["c_plus_exact"] for entry in expected["example_per_pair"].values()],
            dtype=np.float64,
        )
    boxels = expected.get("pair_boxels", [])
    if boxels:
        return np.asarray([b["c_plus_exact"] for b in boxels], dtype=np.float64)
    return np.asarray([], dtype=np.float64)


def unique_pair_codes(name: str) -> np.ndarray:
    expected = load_expected(name)
    codes = np.asarray(expected["pair_code_xyz"], dtype=np.int32)
    return np.unique(codes[codes != 255])

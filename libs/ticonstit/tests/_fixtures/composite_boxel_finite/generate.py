#!/usr/bin/env python3
"""Deterministic regenerator for the finite-strain composite-boxel local fixtures.

Ten local composite-boxel cases (see ``FIXTURE_NAMES`` in
``_helpers.combo_finite_contract``).

What this generator computes is **law-free**: macro/phase kinematics, the
phase-Jacobian admissibility interval, and the selective back-projection
algebra. None of it needs a constitutive response, so a fixture never
depends on a reference law. The material blocks carry frozen elastic
parameters and the frozen reference stress scale only.

Every quantity is either an exact literal or a closed-form function of
literals: no RNG, no timestamps, no wall-clock, no environment probing.
Running this script must rewrite every ``expected.json`` byte-identically
and reproduce ``SHA256SUMS``.

Repo APIs used (never re-derived here):

* ``ticonstit.utils.elastic_tensor.lame_from_Ev`` — (E, ν) → (λ, μ)
* ``_helpers.combo_finite_contract`` — frozen σ₀ rule, reason codes,
  option defaults, and the capability/degeneracy matrix

Usage::

    python libs/ticonstit/tests/_fixtures/composite_boxel_finite/generate.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve()
_TESTS = _HERE.parents[2]
_SRC = _TESTS.parent / "src"
for _p in (str(_SRC), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _helpers.combo_finite_contract import (
    CERTIFIES,
    DEGENERACY,
    FAILURE_REASON_CODES,
    FROZEN_LOCAL_SOLVER,
    pair_reference_stress_scale,
    reference_stress_scale_isotropic,
)

from ticonstit.utils.elastic_tensor import lame_from_Ev

ROOT = _HERE.parent


# ---------------------------------------------------------------------------
# Deterministic I/O
# ---------------------------------------------------------------------------


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return [_jsonify(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonify(v) for v in obj]
    return obj


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_jsonify(data), indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Law-free kinematics
# ---------------------------------------------------------------------------


def unit(vec) -> np.ndarray:
    n = np.asarray(vec, dtype=np.float64).reshape(3)
    return n / np.linalg.norm(n)


def phase_gradients(
    fbar: np.ndarray, a: np.ndarray, n: np.ndarray, c_plus: float
) -> tuple[np.ndarray, np.ndarray]:
    """Average-preserving phase-gradient parameterization."""
    outer = np.outer(a, n)
    return fbar + outer / c_plus, fbar - outer / (1.0 - c_plus)


def beta_geometry(fbar: np.ndarray, n_unit: np.ndarray, c_plus: float) -> dict[str, Any]:
    """Scalar admissible interval of the phase-Jacobian parameter beta."""
    q = np.linalg.inv(fbar).T @ n_unit
    eta = float(np.linalg.norm(q))
    m_beta = q / eta
    return {
        "q_xyz": q,
        "eta": eta,
        "m_beta_xyz": m_beta,
        "beta_lo": -c_plus / eta,
        "beta_hi": (1.0 - c_plus) / eta,
    }


def jacobian_sample(
    fbar: np.ndarray, a: np.ndarray, n_unit: np.ndarray, c_plus: float, geom: dict
) -> dict[str, Any]:
    """One admissibility sample, both by the determinant lemma and by direct det."""
    c_minus = 1.0 - c_plus
    j_bar = float(np.linalg.det(fbar))
    adot = float(a @ geom["q_xyz"])
    j_plus_lemma = (1.0 + adot / c_plus) * j_bar
    j_minus_lemma = (1.0 - adot / c_minus) * j_bar
    f_plus, f_minus = phase_gradients(fbar, a, n_unit, c_plus)
    beta = float(a @ geom["m_beta_xyz"])
    return {
        "a_xyz": a,
        "beta": beta,
        "admissible": bool(geom["beta_lo"] < beta < geom["beta_hi"]),
        "J_plus_lemma": j_plus_lemma,
        "J_minus_lemma": j_minus_lemma,
        "J_plus_det": float(np.linalg.det(f_plus)),
        "J_minus_det": float(np.linalg.det(f_minus)),
        "volume_average_residual": c_plus * j_plus_lemma + c_minus * j_minus_lemma - j_bar,
    }


def selective_backprojection(a0: np.ndarray, a1: np.ndarray, geom: dict) -> dict[str, Any]:
    """Selective back-projection step. Pure algebra: no constituent call."""
    m = geom["m_beta_xyz"]
    beta0 = float(a0 @ m)
    beta1 = float(a1 @ m)
    if beta1 <= geom["beta_lo"]:
        bound = "lo"
        beta_c = geom["beta_lo"]
    elif beta1 >= geom["beta_hi"]:
        bound = "hi"
        beta_c = geom["beta_hi"]
    else:
        raise AssertionError("projection fixture trial step is already admissible")
    beta_star = 0.5 * (beta0 + beta_c)
    a_star = a1 + (beta_star - beta1) * m
    perp = np.eye(3) - np.outer(m, m)
    return {
        "a0_xyz": a0,
        "a_trial_naive_xyz": a1,
        "beta0": beta0,
        "beta1": beta1,
        "violated_bound": bound,
        "beta_c": beta_c,
        "beta_star": beta_star,
        "a_star_xyz": a_star,
        "beta_star_recomputed": float(a_star @ m),
        "orthogonal_residual": float(np.linalg.norm(perp @ (a_star - a1))),
        "a_star_admissible": bool(geom["beta_lo"] < float(a_star @ m) < geom["beta_hi"]),
    }


# ---------------------------------------------------------------------------
# Material blocks
# ---------------------------------------------------------------------------


def material_from_Ev(E: float, nu: float) -> dict[str, Any]:
    lam, mu = lame_from_Ev(E, nu)
    return {
        "model": "neo_hookean_logj",
        "parameterization": "E_nu",
        "E": float(E),
        "nu": float(nu),
        "lam": float(lam),
        "mu": float(mu),
        "sigma0": reference_stress_scale_isotropic(lam, mu),
    }


def material_from_lame(lam: float, mu: float) -> dict[str, Any]:
    return {
        "model": "neo_hookean_logj",
        "parameterization": "lame",
        "E": None,
        "nu": None,
        "lam": float(lam),
        "mu": float(mu),
        "sigma0": reference_stress_scale_isotropic(lam, mu),
    }


# ---------------------------------------------------------------------------
# Record assembly
# ---------------------------------------------------------------------------


def orthonormal_pair(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors completing ``m`` to a right-handed frame."""
    seed = np.array([0.0, 0.0, 1.0]) if abs(m[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    w1 = seed - (seed @ m) * m
    w1 = w1 / np.linalg.norm(w1)
    return w1, np.cross(m, w1)


def build_record(
    *,
    name: str,
    fbar: np.ndarray,
    c_plus: float,
    normal_raw: np.ndarray,
    a_seed: np.ndarray,
    material_plus: dict[str, Any],
    material_minus: dict[str, Any],
    samples: list[np.ndarray] | None = None,
    projection_target: str | None = None,
    expected_failure: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    fbar = np.asarray(fbar, dtype=np.float64).reshape(3, 3)
    normal_raw = np.asarray(normal_raw, dtype=np.float64).reshape(3)
    n_unit = unit(normal_raw)
    j_bar = float(np.linalg.det(fbar))

    record: dict[str, Any] = {
        "fixture": name,
        "plan_section": "F0.3",
        "intentional_degeneracy": DEGENERACY[name],
        "may_certify": sorted(CERTIFIES[name]),
        "local_solver_options": dict(FROZEN_LOCAL_SOLVER),
        "inputs": {
            "F_bar": fbar,
            "c_plus": float(c_plus),
            "normal_raw_xyz": normal_raw,
            "a_seed_xyz": np.asarray(a_seed, dtype=np.float64).reshape(3),
            "material_plus": material_plus,
            "material_minus": material_minus,
        },
    }

    derived: dict[str, Any] = {
        "c_minus": 1.0 - float(c_plus),
        "normal_unit_xyz": n_unit,
        "J_bar": j_bar,
        "macro_J_valid": bool(j_bar > 0.0),
        "F_bar_asymmetry": float(np.linalg.norm(fbar - fbar.T)),
        "sigma0_pair": pair_reference_stress_scale(
            material_plus["sigma0"], material_minus["sigma0"]
        ),
    }

    if expected_failure is not None:
        record["expected_failure"] = {
            "reason": expected_failure,
            "code": FAILURE_REASON_CODES[expected_failure],
        }
        record["derived"] = derived
        record["admissibility_samples"] = []
        return record, None

    geom = beta_geometry(fbar, n_unit, c_plus)
    derived.update(geom)
    record["derived"] = derived

    if samples is None:
        scale = min(abs(geom["beta_lo"]), geom["beta_hi"])
        w1, w2 = orthonormal_pair(geom["m_beta_xyz"])
        samples = [
            np.zeros(3),
            -0.5 * scale * geom["m_beta_xyz"] + 0.3 * scale * w1,
            0.5 * scale * geom["m_beta_xyz"] + 0.3 * scale * w2,
        ]
    record["admissibility_samples"] = [
        jacobian_sample(fbar, np.asarray(s, dtype=np.float64), n_unit, c_plus, geom)
        for s in samples
    ]

    if projection_target is not None:
        scale = min(abs(geom["beta_lo"]), geom["beta_hi"])
        m = geom["m_beta_xyz"]
        w1, w2 = orthonormal_pair(m)
        beta_c = geom["beta_lo"] if projection_target == "lo" else geom["beta_hi"]
        a0 = 0.40 * beta_c * m + 0.30 * scale * w1
        a1 = 2.00 * beta_c * m + 0.30 * scale * w1 + 0.50 * scale * w2
        record["projection"] = selective_backprojection(a0, a1, geom)

    return record, geom


# ---------------------------------------------------------------------------
# The ten fixtures
# ---------------------------------------------------------------------------

_MILD_F = np.array([[1.02, 0.01, 0.00], [0.00, 1.01, 0.02], [0.01, 0.00, 0.99]], dtype=np.float64)
_CROSSING_F = np.array(
    [[1.03, 0.02, 0.00], [0.00, 1.00, 0.01], [0.01, 0.00, 1.02]], dtype=np.float64
)


def build_all() -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}

    # 1. identical phase laws
    records["identical_phases"] = build_record(
        name="identical_phases",
        fbar=np.diag([1.10, 0.98, 0.98]),
        c_plus=0.5,
        normal_raw=[1.0, 0.0, 0.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=material_from_Ev(100.0, 0.30),
        material_minus=material_from_Ev(100.0, 0.30),
    )[0]

    # 2. moderate contrast
    records["moderate_contrast"] = build_record(
        name="moderate_contrast",
        fbar=[[1.04, 0.03, -0.02], [0.01, 0.99, 0.05], [-0.03, 0.02, 1.01]],
        c_plus=0.40,
        normal_raw=[2.0, 1.0, 2.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=material_from_Ev(200.0, 0.30),
        material_minus=material_from_Ev(100.0, 0.25),
    )[0]

    # 3. high contrast
    records["high_contrast"] = build_record(
        name="high_contrast",
        fbar=[[1.06, 0.04, 0.00], [0.02, 0.97, 0.03], [0.00, -0.02, 1.02]],
        c_plus=0.50,
        normal_raw=[1.0, 2.0, 2.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=material_from_Ev(2000.0, 0.45),
        material_minus=material_from_Ev(20.0, 0.20),
    )[0]

    # 4. c+ << 1
    stiff = material_from_Ev(500.0, 0.35)
    soft = material_from_Ev(80.0, 0.25)
    thin, thin_geom = build_record(
        name="thin_plus",
        fbar=_MILD_F,
        c_plus=1.0 / 64.0,
        normal_raw=[0.0, 3.0, 4.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=stiff,
        material_minus=soft,
    )
    records["thin_plus"] = thin

    # 5. c+ ~= 1 — the EXACT complete swap of thin_plus.
    #    Same a values on purpose: the swap leaves the jump amplitude
    #    invariant, so J^+ and J^- must trade places sample by sample.
    shared_a = [np.asarray(s["a_xyz"], dtype=np.float64) for s in thin["admissibility_samples"]]
    assert thin_geom is not None
    records["thick_plus"] = build_record(
        name="thick_plus",
        fbar=_MILD_F,
        c_plus=63.0 / 64.0,
        normal_raw=[0.0, -3.0, -4.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=soft,
        material_minus=stiff,
        samples=shared_a,
    )[0]

    # 6. naive step crosses the lower bound
    records["lower_bound_crossing"] = build_record(
        name="lower_bound_crossing",
        fbar=_CROSSING_F,
        c_plus=0.25,
        normal_raw=[1.0, 2.0, 2.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=material_from_Ev(300.0, 0.32),
        material_minus=material_from_Ev(60.0, 0.24),
        projection_target="lo",
    )[0]

    # 7. naive step crosses the upper bound
    records["upper_bound_crossing"] = build_record(
        name="upper_bound_crossing",
        fbar=_CROSSING_F,
        c_plus=0.75,
        normal_raw=[1.0, 2.0, 2.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=material_from_Ev(300.0, 0.32),
        material_minus=material_from_Ev(60.0, 0.24),
        projection_target="hi",
    )[0]

    # 8. non-symmetric F_bar
    records["nonsymmetric_fbar"] = build_record(
        name="nonsymmetric_fbar",
        fbar=[[1.05, 0.20, -0.03], [-0.10, 0.98, 0.07], [0.02, -0.05, 1.02]],
        c_plus=0.35,
        normal_raw=[1.0, 1.0, 1.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=material_from_Ev(150.0, 0.28),
        material_minus=material_from_Ev(90.0, 0.33),
    )[0]

    # 9. pure shear (isochoric plane stretch); Lamé parameterization branch
    records["pure_shear_paper"] = build_record(
        name="pure_shear_paper",
        fbar=np.diag([1.25, 0.80, 1.00]),
        c_plus=0.50,
        normal_raw=[1.0, 1.0, 0.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=material_from_lame(1.0, 1.0),
        material_minus=material_from_lame(4.0, 2.0),
    )[0]

    # 10. invalid macro J (a clean reflection: det = -1 exactly)
    records["invalid_macro_j"] = build_record(
        name="invalid_macro_j",
        fbar=np.diag([1.0, 1.0, -1.0]),
        c_plus=0.50,
        normal_raw=[1.0, 0.0, 0.0],
        a_seed=[0.0, 0.0, 0.0],
        material_plus=material_from_Ev(100.0, 0.30),
        material_minus=material_from_Ev(100.0, 0.30),
        expected_failure="nonpositive_macro_J",
    )[0]

    return records


def main(target: Path = ROOT) -> None:
    records = build_all()
    if set(records) != set(CERTIFIES):
        raise SystemExit(
            f"fixture set drifted from CERTIFIES: {sorted(set(records) ^ set(CERTIFIES))}"
        )
    written: list[Path] = []
    for name, record in records.items():
        path = target / name / "expected.json"
        write_json(path, record)
        written.append(path)
        print(f"wrote {path.relative_to(target)}")

    lines = [
        f"{sha256_file(p)}  {p.relative_to(target).as_posix()}"
        for p in sorted(written, key=lambda p: p.relative_to(target).as_posix())
    ]
    (target / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"SHA256SUMS → {target / 'SHA256SUMS'}")


if __name__ == "__main__":
    main()

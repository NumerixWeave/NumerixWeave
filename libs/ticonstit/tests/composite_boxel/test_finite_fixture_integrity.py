"""Integrity of the checked-in finite composite-boxel golden fixtures.

Each derived quantity is recomputed by a route the generator did not take
(direct ``det F^±`` vs the determinant lemma, the projector form vs the
generator's update), so a generator arithmetic bug cannot pass by echoing itself.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from _helpers.combo_finite_contract import (
    CERTIFIES,
    FAILURE_REASON_CODES,
    FIXTURE_NAMES,
    FIXTURE_ROOT,
    f_bar,
    load_expected,
    pair_reference_stress_scale,
    reference_stress_scale_isotropic,
    requires,
    unit_normal,
)

from ticonstit.utils.elastic_tensor import lame_from_Ev

ATOL = 1e-13
VALID_FIXTURES = tuple(n for n in FIXTURE_NAMES if n != "invalid_macro_j")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.unit
def test_fixture_sha256sums_verify() -> None:
    """Committed fixtures are byte-pinned; the generator is reproducible."""
    listed: dict[str, str] = {}
    for line in (FIXTURE_ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        listed[rel] = digest
    assert set(listed) == {f"{n}/expected.json" for n in FIXTURE_NAMES}
    for rel, digest in listed.items():
        assert _sha256(FIXTURE_ROOT / rel) == digest, rel


@pytest.mark.unit
def test_records_carry_no_nondeterministic_keys() -> None:
    """No timestamps, no seeds, no host paths — fixtures are exact data."""
    banned = ("timestamp", "generated_at", "random", "hostname", "/users/")
    for name in FIXTURE_NAMES:
        raw = (FIXTURE_ROOT / name / "expected.json").read_text(encoding="utf-8")
        lowered = raw.lower()
        for token in banned:
            assert token not in lowered, (name, token)
        record = json.loads(raw)
        assert record["fixture"] == name
        assert record["intentional_degeneracy"].strip(), name
        assert sorted(CERTIFIES[name]) == record["may_certify"], name


@pytest.mark.unit
@pytest.mark.parametrize("name", VALID_FIXTURES)
def test_macro_inputs_are_admissible(name: str) -> None:
    record = load_expected(name)
    fbar = f_bar(record)
    n = unit_normal(record)
    c_plus = float(record["inputs"]["c_plus"])
    derived = record["derived"]

    assert 0.0 < c_plus < 1.0
    assert derived["c_minus"] == pytest.approx(1.0 - c_plus, abs=0.0)
    np.testing.assert_allclose(np.linalg.norm(n), 1.0, atol=ATOL)
    np.testing.assert_allclose(derived["J_bar"], np.linalg.det(fbar), atol=ATOL)
    assert derived["J_bar"] > 0.0
    assert derived["macro_J_valid"] is True


@pytest.mark.unit
@pytest.mark.parametrize("name", VALID_FIXTURES)
def test_beta_interval_brackets_admissible_samples(name: str) -> None:
    """``β_min = −c⁺/η``, ``β_max = c⁻/η``, zero seed admissible."""
    record = load_expected(name)
    fbar = f_bar(record)
    n = unit_normal(record)
    c_plus = float(record["inputs"]["c_plus"])
    derived = record["derived"]

    q = np.linalg.inv(fbar).T @ n
    eta = float(np.linalg.norm(q))
    np.testing.assert_allclose(derived["q_xyz"], q, atol=ATOL)
    np.testing.assert_allclose(derived["eta"], eta, atol=ATOL)
    np.testing.assert_allclose(derived["m_beta_xyz"], q / eta, atol=ATOL)
    np.testing.assert_allclose(np.linalg.norm(derived["m_beta_xyz"]), 1.0, atol=ATOL)
    np.testing.assert_allclose(derived["beta_lo"], -c_plus / eta, atol=ATOL)
    np.testing.assert_allclose(derived["beta_hi"], (1.0 - c_plus) / eta, atol=ATOL)

    # The zero seed is admissible whenever c^± > 0 and J̄ > 0.
    assert derived["beta_lo"] < 0.0 < derived["beta_hi"]
    for sample in record["admissibility_samples"]:
        assert sample["admissible"] is True, (name, sample["a_xyz"])
        assert derived["beta_lo"] < sample["beta"] < derived["beta_hi"]
    assert any(np.allclose(s["a_xyz"], 0.0) for s in record["admissibility_samples"]), name


@pytest.mark.unit
@pytest.mark.parametrize("name", VALID_FIXTURES)
def test_phase_jacobians_match_direct_determinants(name: str) -> None:
    """Matrix-determinant lemma vs a direct ``det(F^±)``, and ``c⁺J⁺ + c⁻J⁻ = J̄``."""
    record = load_expected(name)
    fbar = f_bar(record)
    n = unit_normal(record)
    c_plus = float(record["inputs"]["c_plus"])
    c_minus = 1.0 - c_plus
    j_bar = float(record["derived"]["J_bar"])

    for sample in record["admissibility_samples"]:
        a = np.asarray(sample["a_xyz"], dtype=np.float64)
        outer = np.outer(a, n)
        f_plus = fbar + outer / c_plus
        f_minus = fbar - outer / c_minus

        # Route 1: direct determinant of the reconstructed phase gradient.
        np.testing.assert_allclose(sample["J_plus_det"], np.linalg.det(f_plus), atol=ATOL)
        np.testing.assert_allclose(sample["J_minus_det"], np.linalg.det(f_minus), atol=ATOL)
        # Route 2: the matrix-determinant lemma. Independent of route 1.
        np.testing.assert_allclose(
            sample["J_plus_lemma"], sample["J_plus_det"], rtol=1e-12, atol=ATOL
        )
        np.testing.assert_allclose(
            sample["J_minus_lemma"], sample["J_minus_det"], rtol=1e-12, atol=ATOL
        )
        # Admissibility is exactly positivity of both phase Jacobians.
        assert sample["J_plus_det"] > 0.0
        assert sample["J_minus_det"] > 0.0
        # Volume average is preserved automatically.
        assert abs(sample["volume_average_residual"]) < 1e-12 * max(abs(j_bar), 1.0)
        np.testing.assert_allclose(
            c_plus * sample["J_plus_det"] + c_minus * sample["J_minus_det"],
            j_bar,
            atol=1e-12,
        )
        # Average deformation gradient identity.
        np.testing.assert_allclose(c_plus * f_plus + c_minus * f_minus, fbar, atol=ATOL)


@pytest.mark.unit
@pytest.mark.parametrize("name", VALID_FIXTURES)
def test_material_blocks_use_one_parameterization(name: str) -> None:
    """Either (E, ν) or (λ, μ), never an ambiguous mixture."""
    record = load_expected(name)
    scales = []
    for side in ("material_plus", "material_minus"):
        mat = record["inputs"][side]
        assert mat["model"] == "neo_hookean_logj"
        assert mat["parameterization"] in {"E_nu", "lame"}
        if mat["parameterization"] == "E_nu":
            assert mat["E"] is not None and mat["nu"] is not None
            lam, mu = lame_from_Ev(mat["E"], mat["nu"])
            np.testing.assert_allclose(mat["lam"], lam, atol=ATOL)
            np.testing.assert_allclose(mat["mu"], mu, atol=ATOL)
        else:
            assert mat["E"] is None and mat["nu"] is None
        assert mat["mu"] > 0.0
        np.testing.assert_allclose(
            mat["sigma0"],
            reference_stress_scale_isotropic(mat["lam"], mat["mu"]),
            atol=ATOL,
        )
        scales.append(mat["sigma0"])
    np.testing.assert_allclose(
        record["derived"]["sigma0_pair"],
        pair_reference_stress_scale(*scales),
        atol=ATOL,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "bound"),
    [("lower_bound_crossing", "lo"), ("upper_bound_crossing", "hi")],
)
def test_selective_backprojection_record_is_midpoint_and_orthogonal(name: str, bound: str) -> None:
    """``β* = (β₀+β_c)/2``, ``a* = M⊥a₁ + β*m_β``, ``a*`` admissible."""
    capability = "projection_lower_bound" if bound == "lo" else "projection_upper_bound"
    requires(name, capability)
    requires(name, "orthogonal_preservation")
    requires(name, "midpoint_rule")

    record = load_expected(name)
    derived = record["derived"]
    proj = record["projection"]
    m = np.asarray(derived["m_beta_xyz"], dtype=np.float64)
    a0 = np.asarray(proj["a0_xyz"], dtype=np.float64)
    a1 = np.asarray(proj["a_trial_naive_xyz"], dtype=np.float64)
    a_star = np.asarray(proj["a_star_xyz"], dtype=np.float64)
    beta_lo = float(derived["beta_lo"])
    beta_hi = float(derived["beta_hi"])

    # The premise: a₀ admissible, a₁ not, and on the declared side.
    assert beta_lo < float(a0 @ m) < beta_hi
    assert proj["violated_bound"] == bound
    if bound == "lo":
        assert float(a1 @ m) <= beta_lo
        assert proj["beta_c"] == pytest.approx(beta_lo, abs=0.0)
    else:
        assert float(a1 @ m) >= beta_hi
        assert proj["beta_c"] == pytest.approx(beta_hi, abs=0.0)

    # The interior midpoint rule.
    np.testing.assert_allclose(proj["beta_star"], 0.5 * (proj["beta0"] + proj["beta_c"]), atol=ATOL)
    # Projector form ``a* = M⊥ a₁ + β* m_β`` — a different expression from
    # the generator's ``a₁ + (β*−β₁) m_β``, so this is a real cross-check.
    perp = np.eye(3) - np.outer(m, m)
    np.testing.assert_allclose(a_star, perp @ a1 + proj["beta_star"] * m, atol=ATOL)
    # Only the determinant-active component moved.
    np.testing.assert_allclose(perp @ a_star, perp @ a1, atol=ATOL)
    assert proj["orthogonal_residual"] < 1e-14
    # The Newton step's orthogonal content really is non-trivial, otherwise
    # "orthogonal component preserved" would be vacuous here.
    assert np.linalg.norm(perp @ (a1 - a0)) > 1e-3 * np.linalg.norm(a1 - a0)

    # The corrected point is strictly admissible.
    assert beta_lo < float(a_star @ m) < beta_hi
    assert proj["a_star_admissible"] is True
    np.testing.assert_allclose(proj["beta_star_recomputed"], a_star @ m, atol=ATOL)

    # ... and it really does give both phases a positive Jacobian.
    fbar = f_bar(record)
    n = unit_normal(record)
    c_plus = float(record["inputs"]["c_plus"])
    outer = np.outer(a_star, n)
    assert np.linalg.det(fbar + outer / c_plus) > 0.0
    assert np.linalg.det(fbar - outer / (1.0 - c_plus)) > 0.0
    # The un-projected trial would not have.
    outer1 = np.outer(a1, n)
    naive = min(
        np.linalg.det(fbar + outer1 / c_plus),
        np.linalg.det(fbar - outer1 / (1.0 - c_plus)),
    )
    assert naive <= 0.0


@pytest.mark.unit
def test_identical_phases_has_zero_constituent_contrast() -> None:
    """The oracle degeneracy: ΔA ≡ 0, so the condensation term vanishes."""
    requires("identical_phases", "zero_jump_exactness")
    record = load_expected("identical_phases")
    plus = record["inputs"]["material_plus"]
    minus = record["inputs"]["material_minus"]
    assert plus["lam"] == minus["lam"]
    assert plus["mu"] == minus["mu"]
    assert record["inputs"]["c_plus"] == 0.5
    np.testing.assert_allclose(unit_normal(record), [1.0, 0.0, 0.0], atol=0.0)
    fbar = f_bar(record)
    np.testing.assert_allclose(fbar, np.diag(np.diag(fbar)), atol=0.0)


@pytest.mark.unit
def test_contrast_fixtures_separate_the_two_constituents() -> None:
    """moderate ≈ 2×, high ≈ 100× in E: the condensation-magnitude ladder."""
    requires("high_contrast", "condensation_magnitude")
    ratios = {}
    for name in ("moderate_contrast", "high_contrast"):
        record = load_expected(name)
        mu_plus = record["inputs"]["material_plus"]["mu"]
        mu_minus = record["inputs"]["material_minus"]["mu"]
        ratios[name] = max(mu_plus, mu_minus) / min(mu_plus, mu_minus)
    assert ratios["moderate_contrast"] > 1.5
    assert ratios["high_contrast"] > 20.0 * ratios["moderate_contrast"]
    # high_contrast is deliberately symmetric in c⁺ — that is its blind spot.
    assert load_expected("high_contrast")["inputs"]["c_plus"] == 0.5


@pytest.mark.unit
def test_thick_plus_is_the_exact_complete_swap_of_thin_plus() -> None:
    """(+,−,c⁺,n) ↔ (−,+,1−c⁺,−n) leaves ``a`` fixed and trades ``J^±``."""
    requires("thick_plus", "complete_phase_swap")
    thin = load_expected("thin_plus")
    thick = load_expected("thick_plus")

    np.testing.assert_allclose(f_bar(thick), f_bar(thin), atol=0.0)
    np.testing.assert_allclose(thick["inputs"]["c_plus"], 1.0 - thin["inputs"]["c_plus"], atol=0.0)
    np.testing.assert_allclose(unit_normal(thick), -unit_normal(thin), atol=ATOL)
    for side, other in (
        ("material_plus", "material_minus"),
        ("material_minus", "material_plus"),
    ):
        assert thick["inputs"][side]["mu"] == thin["inputs"][other]["mu"]
        assert thick["inputs"][side]["lam"] == thin["inputs"][other]["lam"]
    # σ₀ is a max over the pair, so the swap leaves it invariant.
    np.testing.assert_allclose(
        thick["derived"]["sigma0_pair"], thin["derived"]["sigma0_pair"], atol=0.0
    )
    # The interval reflects through zero.
    np.testing.assert_allclose(thick["derived"]["beta_lo"], -thin["derived"]["beta_hi"], atol=ATOL)
    np.testing.assert_allclose(thick["derived"]["beta_hi"], -thin["derived"]["beta_lo"], atol=ATOL)
    # Same jump amplitudes; J⁺ and J⁻ trade places sample by sample.
    thin_s = thin["admissibility_samples"]
    thick_s = thick["admissibility_samples"]
    assert len(thin_s) == len(thick_s) == 3
    for s_thin, s_thick in zip(thin_s, thick_s, strict=True):
        np.testing.assert_allclose(s_thick["a_xyz"], s_thin["a_xyz"], atol=0.0)
        np.testing.assert_allclose(s_thick["beta"], -s_thin["beta"], atol=ATOL)
        np.testing.assert_allclose(s_thick["J_plus_det"], s_thin["J_minus_det"], rtol=1e-12)
        np.testing.assert_allclose(s_thick["J_minus_det"], s_thin["J_plus_det"], rtol=1e-12)


@pytest.mark.unit
def test_nonsymmetric_fbar_really_is_non_symmetric() -> None:
    """A symmetrized or transposed F̄ must be loud here (and only here)."""
    requires("nonsymmetric_fbar", "no_symmetrization")
    requires("nonsymmetric_fbar", "transposed_fbar")
    record = load_expected("nonsymmetric_fbar")
    fbar = f_bar(record)
    n = unit_normal(record)
    assert float(np.linalg.norm(fbar - fbar.T)) > 0.1
    np.testing.assert_allclose(
        record["derived"]["F_bar_asymmetry"], np.linalg.norm(fbar - fbar.T), atol=ATOL
    )
    # F̄⁻ᵀn and F̄⁻¹n are genuinely different vectors, so the transpose
    # is not a free choice on this fixture.
    inv = np.linalg.inv(fbar)
    assert float(np.linalg.norm(inv.T @ n - inv @ n)) > 1e-2
    # Declared blind spot: equal normal components hide a permutation of n.
    assert len(set(np.round(n, 15).tolist())) == 1


@pytest.mark.unit
def test_pure_shear_fixture_is_exactly_isochoric() -> None:
    """J̄ ≡ 1.0 in f64, and the Lamé parameterization branch is exercised."""
    requires("pure_shear_paper", "isochoric_macro_J")
    requires("pure_shear_paper", "lame_parameterization")
    record = load_expected("pure_shear_paper")
    assert record["derived"]["J_bar"] == 1.0
    assert float(np.linalg.det(f_bar(record))) == 1.0
    for side in ("material_plus", "material_minus"):
        assert record["inputs"][side]["parameterization"] == "lame"
        assert record["inputs"][side]["E"] is None
    # Declared blind spot: n_z ≡ 0, a plane normal.
    assert unit_normal(record)[2] == 0.0


@pytest.mark.unit
def test_invalid_macro_j_fixture_carries_no_beta_interval() -> None:
    """The macro-J pre-check requires ``det F̄ > 0`` before ``q = F̄⁻ᵀn`` is ever formed."""
    requires("invalid_macro_j", "macro_J_rejection")
    record = load_expected("invalid_macro_j")
    derived = record["derived"]
    assert derived["J_bar"] == -1.0
    assert float(np.linalg.det(f_bar(record))) == -1.0
    assert derived["macro_J_valid"] is False
    for key in ("q_xyz", "eta", "m_beta_xyz", "beta_lo", "beta_hi"):
        assert key not in derived, key
    assert record["admissibility_samples"] == []
    assert record["expected_failure"] == {
        "reason": "nonpositive_macro_J",
        "code": FAILURE_REASON_CODES["nonpositive_macro_J"],
    }

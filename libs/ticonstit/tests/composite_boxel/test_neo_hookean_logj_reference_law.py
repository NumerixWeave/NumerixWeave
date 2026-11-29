"""The log-``J`` Neo-Hookean reference law: hand-written values, central differences, invariants, Taichi twin, builder.

Hand arithmetic catches a wrong-but-self-consistent ``(W, P)`` pair that finite
differences cannot; the fixtures supply sample ``F̄`` only (they are law-free).
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from _helpers.combo_finite_contract import (
    FIXTURE_NAMES,
    f_bar,
    load_expected,
)

from ticonstit.HyperElasticNeoHookeanLogJ import (
    MODEL_NAME,
    HyperElasticNeoHookeanLogJ,
)
from ticonstit.Mat_Obj_builder import build_materials
from ticonstit.utils.elastic_tensor import lame_from_Ev

from ._helpers import law_from_block

#: f64 parity tolerance for the Taichi/NumPy twins (the workspace ``ti.f64`` reference).
RTOL = 1e-10
ATOL = 1e-12

#: Central-difference agreement. ``h`` is scaled per component, so the
#: error floor is roundoff/h + O(h²) ≈ 1e-9 relative on these magnitudes.
FD_RTOL = 1e-6
FD_H = 1e-6

LAM = 57.69230769230769  # the identical_phases fixture pair (E=100, ν=0.3)
MU = 38.46153846153846

VALID_FIXTURES = tuple(n for n in FIXTURE_NAMES if n != "invalid_macro_j")


def _law(lam: float = LAM, mu: float = MU) -> HyperElasticNeoHookeanLogJ:
    return HyperElasticNeoHookeanLogJ(lam=lam, mu=mu)


def _random_admissible(rng: np.random.Generator, n: int) -> list[np.ndarray]:
    """``n`` deformation gradients with ``det F > 0``, deterministic."""
    out: list[np.ndarray] = []
    while len(out) < n:
        F = np.eye(3) + 0.25 * rng.normal(size=(3, 3))
        if np.linalg.det(F) > 0.05:
            out.append(F)
    return out


def _sample_gradients(rng: np.random.Generator) -> list[np.ndarray]:
    """Identity + seeded random + every valid fixture ``F̄``."""
    samples = [np.eye(3)]
    samples.extend(_random_admissible(rng, 6))
    samples.extend(f_bar(load_expected(name)) for name in VALID_FIXTURES)
    return samples


def _fd_stress(law: HyperElasticNeoHookeanLogJ, F: np.ndarray) -> np.ndarray:
    """``∂W/∂F`` by central differences (the PK1 oracle)."""
    out = np.zeros((3, 3))
    for k in range(3):
        for l in range(3):
            h = FD_H * max(1.0, abs(F[k, l]))
            Fp, Fm = F.copy(), F.copy()
            Fp[k, l] += h
            Fm[k, l] -= h
            out[k, l] = (law.energy(Fp) - law.energy(Fm)) / (2.0 * h)
    return out


def _fd_tangent(law: HyperElasticNeoHookeanLogJ, F: np.ndarray) -> np.ndarray:
    """``∂P/∂F`` by central differences, in the ``ijkl`` layout."""
    out = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            h = FD_H * max(1.0, abs(F[k, l]))
            Fp, Fm = F.copy(), F.copy()
            Fp[k, l] += h
            Fm[k, l] -= h
            out[:, :, k, l] = (law.stress_pk1(Fp) - law.stress_pk1(Fm)) / (2.0 * h)
    return out


@pytest.mark.unit
def test_diagonal_stretch_matches_the_boxed_equations_written_out() -> None:
    """``F = diag(2, 1, 1)``: energy, stress and tangent spelled out by hand."""
    lam, mu = 3.0, 5.0
    law = _law(lam, mu)
    F = np.diag([2.0, 1.0, 1.0])

    # J = 2 exactly, F:F = 4 + 1 + 1, F⁻ᵀ = diag(1/2, 1, 1).
    ln2 = float(np.log(2.0))
    assert law.energy(F) == pytest.approx(
        0.5 * lam * ln2 * ln2 - mu * ln2 + 0.5 * mu * (6.0 - 3.0), rel=0.0, abs=1e-13
    )

    coeff = lam * ln2 - mu  # λ ln J − μ
    P_hand = np.diag(
        [
            2.0 * mu + coeff * 0.5,
            mu + coeff,
            mu + coeff,
        ]
    )
    np.testing.assert_allclose(law.stress_pk1(F), P_hand, rtol=0.0, atol=1e-13)

    A = law.tangent_pk1(F)
    # A_0000 = μ + λ(1/2)(1/2) − coeff(1/2)(1/2)
    assert A[0, 0, 0, 0] == pytest.approx(mu + 0.25 * lam - 0.25 * coeff, abs=1e-13)
    # A_1111 = μ + λ − coeff
    assert A[1, 1, 1, 1] == pytest.approx(mu + lam - coeff, abs=1e-13)
    # A_0011 = λ (F⁻ᵀ)_00 (F⁻ᵀ)_11 = λ/2; the third term needs (F⁻ᵀ)_01 = 0.
    assert A[0, 0, 1, 1] == pytest.approx(0.5 * lam, abs=1e-13)
    # A_0101 (i=0,J=1,k=0,L=1) = μ δ_00 δ_11 + λ(F⁻ᵀ)_01(F⁻ᵀ)_01
    #                            − coeff (F⁻ᵀ)_01 (F⁻ᵀ)_01 = μ, since the
    # off-diagonal entries of the diagonal F⁻ᵀ vanish.
    assert A[0, 1, 0, 1] == pytest.approx(mu, abs=1e-13)
    # A_0110 (i=0,J=1,k=1,L=0): the μδδ term needs i==k, the λ term needs the
    # off-diagonals, so only the LAST term survives — and it pairs (i,L) with
    # (k,J): −coeff (F⁻ᵀ)_00 (F⁻ᵀ)_11 = −coeff/2.
    assert A[0, 1, 1, 0] == pytest.approx(-0.5 * coeff, abs=1e-13)


@pytest.mark.unit
def test_isochoric_simple_shear_collapses_to_the_mu_only_stress() -> None:
    """``J ≡ 1`` kills the ``λ ln J`` branch: ``P = μ(F − F⁻ᵀ)``."""
    lam, mu, gamma = 11.0, 7.0, 0.3
    law = _law(lam, mu)
    F = np.eye(3)
    F[0, 1] = gamma
    assert np.linalg.det(F) == 1.0

    assert law.energy(F) == pytest.approx(0.5 * mu * gamma * gamma, abs=1e-14)
    P_hand = np.zeros((3, 3))
    P_hand[0, 1] = mu * gamma
    P_hand[1, 0] = mu * gamma
    np.testing.assert_allclose(law.stress_pk1(F), P_hand, rtol=0.0, atol=1e-13)


@pytest.mark.unit
def test_identity_is_stress_free_and_gives_the_lame_stiffness() -> None:
    """``P(I) = 0`` and ``A(I) = μ δ_ik δ_JL + λ δ_iJ δ_kL + μ δ_iL δ_kJ``."""
    law = _law()
    np.testing.assert_allclose(law.stress_pk1(np.eye(3)), np.zeros((3, 3)), rtol=0.0, atol=1e-13)
    eye = np.eye(3)
    expected = (
        MU * np.einsum("ik,jl->ijkl", eye, eye)
        + LAM * np.einsum("ij,kl->ijkl", eye, eye)
        + MU * np.einsum("il,kj->ijkl", eye, eye)
    )
    np.testing.assert_allclose(law.tangent_pk1(np.eye(3)), expected, rtol=RTOL, atol=ATOL)


@pytest.mark.unit
def test_pk1_stress_matches_central_differences_of_the_energy() -> None:
    law = _law()
    rng = np.random.default_rng(20260819)
    for F in _sample_gradients(rng):
        P = law.stress_pk1(F)
        P_fd = _fd_stress(law, F)
        scale = max(float(np.max(np.abs(P))), 1.0)
        np.testing.assert_allclose(P, P_fd, rtol=FD_RTOL, atol=FD_RTOL * scale, err_msg=f"F=\n{F}")


@pytest.mark.unit
def test_pk1_tangent_matches_central_differences_of_the_stress() -> None:
    law = _law()
    rng = np.random.default_rng(20260819)
    for F in _sample_gradients(rng):
        A = law.tangent_pk1(F)
        A_fd = _fd_tangent(law, F)
        scale = max(float(np.max(np.abs(A))), 1.0)
        np.testing.assert_allclose(A, A_fd, rtol=FD_RTOL, atol=FD_RTOL * scale, err_msg=f"F=\n{F}")


@pytest.mark.unit
def test_tangent_has_no_minor_symmetry_but_is_pair_symmetric() -> None:
    """``A_iJkL = A_kLiJ`` (hyperelasticity) while ``A_iJkL ≠ A_JikL``."""
    law = _law()
    F = np.array([[1.1, 0.2, -0.05], [0.03, 0.95, 0.08], [-0.02, 0.04, 1.07]])
    A = law.tangent_pk1(F)
    np.testing.assert_allclose(A, np.einsum("ijkl->klij", A), rtol=RTOL, atol=ATOL)
    assert not np.allclose(A, np.einsum("ijkl->jikl", A), rtol=1e-6, atol=1e-8)


@pytest.mark.unit
def test_frame_indifference_of_energy_and_stress() -> None:
    """``W(QF) = W(F)`` and ``P(QF) = Q P(F)`` for a proper rotation Q."""
    law = _law()
    axis = np.array([0.3, -0.5, 0.81])
    axis = axis / np.linalg.norm(axis)
    angle = 0.7
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    Q = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
    assert np.linalg.det(Q) == pytest.approx(1.0, abs=1e-13)

    rng = np.random.default_rng(4242)
    for F in _random_admissible(rng, 4):
        assert law.energy(Q @ F) == pytest.approx(law.energy(F), rel=1e-12)
        np.testing.assert_allclose(
            law.stress_pk1(Q @ F), Q @ law.stress_pk1(F), rtol=1e-11, atol=1e-11
        )


@pytest.mark.unit
def test_flat81_is_the_row_major_r4_layout() -> None:
    """``A_flat[i·27 + j·9 + k·3 + l] = A_iJkL``."""
    law = _law()
    F = np.array([[1.04, 0.03, -0.02], [0.01, 0.99, 0.05], [-0.03, 0.02, 1.01]])
    flat = law.tangent_pk1_flat81(F)
    assert flat.shape == (81,)
    np.testing.assert_array_equal(flat, law.tangent_pk1(F).reshape(81))


@pytest.mark.unit
@pytest.mark.parametrize("name", VALID_FIXTURES)
def test_fixture_materials_build_and_reproduce_their_sigma0(name: str) -> None:
    """Every fixture constituent builds, in the parameterization it names."""
    record = load_expected(name)
    for side in ("material_plus", "material_minus"):
        mat = record["inputs"][side]
        assert mat["model"] == MODEL_NAME
        if mat["parameterization"] == "lame":
            law = HyperElasticNeoHookeanLogJ(lam=mat["lam"], mu=mat["mu"])
        else:
            law = HyperElasticNeoHookeanLogJ.from_E_nu(E=mat["E"], nu=mat["nu"])
            expected_lam, expected_mu = lame_from_Ev(mat["E"], mat["nu"])
            assert law.lam == pytest.approx(expected_lam, rel=RTOL)
            assert law.mu == pytest.approx(expected_mu, rel=RTOL)
        assert law.lam == pytest.approx(mat["lam"], rel=RTOL)
        assert law.mu == pytest.approx(mat["mu"], rel=RTOL)
        assert law.reference_stress_scale() == pytest.approx(mat["sigma0"], rel=RTOL)


@pytest.mark.unit
def test_host_side_gates_reject_inadmissible_inputs() -> None:
    """A ``@ti.func`` cannot raise, so every gate lives on the host."""
    law = _law()
    # det F̄ = −1 exactly — the frozen rejection fixture.
    F_bad = f_bar(load_expected("invalid_macro_j"))
    assert np.linalg.det(F_bad) < 0.0
    for method in (law.energy, law.stress_pk1, law.tangent_pk1):
        with pytest.raises(ValueError, match="det F"):
            method(F_bad)
    with pytest.raises(ValueError, match="finite"):
        law.stress_pk1(np.full((3, 3), np.nan))

    with pytest.raises(ValueError, match="mu must be positive"):
        HyperElasticNeoHookeanLogJ(lam=1.0, mu=0.0)
    with pytest.raises(ValueError, match="finite"):
        HyperElasticNeoHookeanLogJ(lam=float("inf"), mu=1.0)
    with pytest.raises(ValueError, match="P-wave"):
        HyperElasticNeoHookeanLogJ(lam=-3.0, mu=1.0)
    with pytest.raises(ValueError, match="PK1"):
        HyperElasticNeoHookeanLogJ(lam=1.0, mu=1.0, stress_measure="pk2")


def _eval_pk1_ti(law: HyperElasticNeoHookeanLogJ, F: np.ndarray):
    """Run the ``@ti.func`` through a throwaway kernel; return ``(P, flat81)``."""
    p_field = ti.field(ti.f64, shape=(3, 3))
    a_field = ti.field(ti.f64, shape=81)
    f_in = ti.Matrix.field(3, 3, ti.f64, shape=())

    @ti.kernel
    def _run():
        P, A = law.eval_pk1(f_in[None])
        for i, j in ti.ndrange(3, 3):
            p_field[i, j] = P[i, j]
        for n in range(81):
            a_field[n] = A[n]

    f_in[None] = np.ascontiguousarray(F, dtype=np.float64)
    _run()
    return p_field.to_numpy(), a_field.to_numpy()


@pytest.mark.unit
def test_taichi_twin_matches_numpy_at_every_fixture_gradient(
    skip_if_no_taichi,
) -> None:
    """f64 parity of ``(P, A_flat81)`` at every fixture ``F̄`` (contrast 1×–100×)."""
    for name in VALID_FIXTURES:
        record = load_expected(name)
        law = law_from_block(record["inputs"]["material_plus"])
        F = f_bar(record)
        P_ti, A_ti = _eval_pk1_ti(law, F)
        np.testing.assert_allclose(P_ti, law.stress_pk1(F), rtol=RTOL, atol=ATOL, err_msg=name)
        np.testing.assert_allclose(
            A_ti, law.tangent_pk1_flat81(F), rtol=RTOL, atol=ATOL, err_msg=name
        )


@pytest.mark.integration
def test_builder_accepts_both_parameterizations_and_rejects_a_mixture() -> None:
    """``lam``/``mu`` or ``E``/``nu``; a mixture is a build-time error."""
    lame = build_materials(
        [{"id": 0, "HyperElastic": {"model": MODEL_NAME, "lam": 4.0, "mu": 2.0}}],
        family="hyperelastic",
    )[0]
    assert isinstance(lame, HyperElasticNeoHookeanLogJ)
    assert (lame.lam, lame.mu) == (4.0, 2.0)

    e_nu = build_materials(
        [{"id": 3, "HyperElastic": {"model": MODEL_NAME, "E": 100.0, "nu": 0.3}}],
        family="hyperelastic",
    )[3]
    expected_lam, expected_mu = lame_from_Ev(100.0, 0.3)
    assert e_nu.lam == pytest.approx(expected_lam, rel=RTOL)
    assert e_nu.mu == pytest.approx(expected_mu, rel=RTOL)

    with pytest.raises(ValueError, match="never a mixture"):
        build_materials(
            [
                {
                    "id": 0,
                    "HyperElastic": {"model": MODEL_NAME, "E": 100.0, "mu": 2.0},
                }
            ],
            family="hyperelastic",
        )
    with pytest.raises(ValueError, match="missing required"):
        build_materials(
            [{"id": 0, "HyperElastic": {"model": MODEL_NAME, "lam": 4.0}}],
            family="hyperelastic",
        )

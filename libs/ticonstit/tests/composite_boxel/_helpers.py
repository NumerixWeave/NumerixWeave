"""Shared host helpers and cases for the composite-boxel tests."""

from __future__ import annotations

import numpy as np
from _helpers.combo_finite_contract import f_bar, load_expected

from ticonstit.CompositeBoxel import (
    FiniteCompositeBoxelResult,
    LocalSolverOptions,
    eval_composite_pair,
)
from ticonstit.HyperElasticNeoHookeanLogJ import HyperElasticNeoHookeanLogJ
from ticonstit.utils.elastic_tensor import (
    isotropic_C4,
    lame_from_Ev,
    mandel_to_tensor4,
    tensor4_to_mandel,
    voigt_pattern1_to_tensor4,
)

RTOL = 1e-10
ATOL = 1e-12


def isotropic_pair() -> tuple[np.ndarray, np.ndarray]:
    return (
        isotropic_C4(*lame_from_Ev(210.0, 0.30)),
        isotropic_C4(*lame_from_Ev(70.0, 0.22)),
    )


def random_aniso_c4(rng: np.random.Generator, *, scale: float = 1.0) -> np.ndarray:
    raw = rng.normal(size=(6, 6))
    mandel = raw @ raw.T + np.diag([20.0, 12.0, 8.0, 4.5, 3.5, 2.5]) * scale
    return mandel_to_tensor4(mandel)


def random_sym33(rng: np.random.Generator) -> np.ndarray:
    raw = rng.normal(size=(3, 3))
    return 0.5 * (raw + raw.T)


def unit(vec) -> np.ndarray:
    n = np.asarray(vec, dtype=np.float64)
    return n / np.linalg.norm(n)


def _ds_mandel(n: np.ndarray) -> np.ndarray:
    """6×3 Mandel matrix of ``a ↦ a ⊗_s n``."""
    s = np.sqrt(0.5)
    d_s = np.zeros((6, 3), dtype=np.float64)
    d_s[0, 0] = n[0]
    d_s[1, 1] = n[1]
    d_s[2, 2] = n[2]
    d_s[3, 0] = s * n[1]
    d_s[3, 1] = s * n[0]
    d_s[4, 0] = s * n[2]
    d_s[4, 2] = s * n[0]
    d_s[5, 1] = s * n[2]
    d_s[5, 2] = s * n[1]
    return d_s


def laminate_projector_mandel(n: np.ndarray) -> np.ndarray:
    """Orthogonal projector onto ``{ a ⊗_s n }`` in Mandel space."""
    d_s = _ds_mandel(n)
    gram = d_s.T @ d_s
    return d_s @ np.linalg.solve(gram, d_s.T)


def milton_laminate_C4(
    C_plus: np.ndarray,
    C_minus: np.ndarray,
    c_plus: float,
    n: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Kabel–Merkert–Schneider (2015) mixing formula, Mandel 6×6.

    Test-only. Production uses the parameter-free 3×3 condensation.

    ``[P + λ (C_lam − λ I)^{−1}]^{−1}
    = ⟨ [P + λ (C − λ I)^{−1}]^{−1} ⟩``
    """
    identity = np.eye(6, dtype=np.float64)
    projector = laminate_projector_mandel(n)

    def y_of(C4: np.ndarray) -> np.ndarray:
        C_m = tensor4_to_mandel(C4)
        inner = projector + lam * np.linalg.inv(C_m - lam * identity)
        return np.linalg.inv(inner)

    y_bar = c_plus * y_of(C_plus) + (1.0 - c_plus) * y_of(C_minus)
    y_inv = np.linalg.inv(y_bar)
    C_lam_m = lam * identity + lam * np.linalg.inv(y_inv - projector)
    return mandel_to_tensor4(0.5 * (C_lam_m + C_lam_m.T))


def comparison_lambda(*stiffnesses: np.ndarray) -> float:
    """Comparison modulus larger than every constituent Mandel eigenvalue."""
    max_eig = max(float(np.linalg.eigvalsh(tensor4_to_mandel(C4)).max()) for C4 in stiffnesses)
    return 10.0 * max(max_eig, 1.0)


def dilute_operator_B(C_plus: np.ndarray, C_minus: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Leading dilute coefficient ``B`` in ``C_eff = C⁻ + c⁺ B + O(c⁺²)``.

    ``B = ΔC − ΔC Ds A₊⁻¹ Dsᵀ ΔC`` with ``A₊ = acoustic(C⁺, n)``.
    """
    delta = C_plus - C_minus
    acoustic_plus = np.einsum("q,pqrs,s->pr", n, C_plus, n)
    left = np.einsum("ijpq,q->ijp", delta, n)
    right = np.einsum("s,rskl->rkl", n, delta)
    solved = np.linalg.solve(acoustic_plus, right.reshape(3, 9)).reshape(3, 3, 3)
    return delta - np.einsum("ijp,pkl->ijkl", left, solved)


def backus_isotropic_normal_z(
    lam_plus: float,
    mu_plus: float,
    lam_minus: float,
    mu_minus: float,
    c_plus: float,
) -> np.ndarray:
    """Backus average for isotropic layers stacked along ``e_z``."""

    def c11(lam: float, mu: float) -> float:
        return lam + 2.0 * mu

    def avg(plus: float, minus: float) -> float:
        return c_plus * plus + (1.0 - c_plus) * minus

    c33_p, c33_m = c11(lam_plus, mu_plus), c11(lam_minus, mu_minus)
    c13_p, c13_m = lam_plus, lam_minus
    c11_p, c11_m = c33_p, c33_m
    c12_p, c12_m = lam_plus, lam_minus
    inv_c33 = avg(1.0 / c33_p, 1.0 / c33_m)
    c33_s = 1.0 / inv_c33
    c13_over = avg(c13_p / c33_p, c13_m / c33_m)
    c13_s = c13_over / inv_c33
    c11_s = avg(c11_p - c13_p**2 / c33_p, c11_m - c13_m**2 / c33_m) + c13_over**2 / inv_c33
    c12_s = avg(c12_p - c13_p**2 / c33_p, c12_m - c13_m**2 / c33_m) + c13_over**2 / inv_c33
    c44_s = 1.0 / avg(1.0 / mu_plus, 1.0 / mu_minus)
    c66_s = avg(mu_plus, mu_minus)
    # Pattern-1 in (xx,yy,zz,xy,xz,yz).
    C6 = np.zeros((6, 6), dtype=np.float64)
    C6[0, 0] = C6[1, 1] = c11_s
    C6[2, 2] = c33_s
    C6[0, 1] = C6[1, 0] = c12_s
    C6[0, 2] = C6[2, 0] = c13_s
    C6[1, 2] = C6[2, 1] = c13_s
    C6[3, 3] = c66_s
    C6[4, 4] = C6[5, 5] = c44_s
    return voigt_pattern1_to_tensor4(C6)


# ---------------------------------------------------------------------------
# Finite-strain pair cases (frozen fixtures + law-derived overshoots)
# ---------------------------------------------------------------------------

#: Fixtures whose un-projected Newton converges. The two crossing fixtures
#: carry a prescribed (not law-derived) crossing step; ``invalid_macro_j`` is a
#: rejection fixture.
BENIGN_FIXTURES = (
    "identical_phases",
    "moderate_contrast",
    "high_contrast",
    "thin_plus",
    "thick_plus",
    "nonsymmetric_fbar",
    "pure_shear_paper",
)

CROSSING_FIXTURES = ("lower_bound_crossing", "upper_bound_crossing")


def law_from_block(block: dict) -> HyperElasticNeoHookeanLogJ:
    """Build the reference law in the parameterization the fixture names."""
    if block["parameterization"] == "lame":
        return HyperElasticNeoHookeanLogJ(lam=block["lam"], mu=block["mu"])
    return HyperElasticNeoHookeanLogJ.from_E_nu(E=block["E"], nu=block["nu"])


def fixture_case(name: str) -> dict:
    """``(F_bar, c_plus, normal, a_seed, law_plus, law_minus)`` from a fixture."""
    record = load_expected(name)
    inputs = record["inputs"]
    return {
        "record": record,
        "F_bar": f_bar(record),
        "c_plus": float(inputs["c_plus"]),
        "normal_xyz": np.asarray(inputs["normal_raw_xyz"], dtype=np.float64),
        "a_seed": np.asarray(inputs["a_seed_xyz"], dtype=np.float64),
        "law_plus": law_from_block(inputs["material_plus"]),
        "law_minus": law_from_block(inputs["material_minus"]),
    }


def solve_fixture(name: str, **overrides) -> FiniteCompositeBoxelResult:
    case = fixture_case(name)
    case.update(overrides)
    return eval_composite_pair(
        case["F_bar"],
        case["c_plus"],
        case["normal_xyz"],
        case["a_seed"],
        case["law_plus"],
        case["law_minus"],
        case.get("options"),
    )


class CountingLaw:
    """Reference law that counts every host evaluation."""

    requires_history = False

    def __init__(self) -> None:
        self.calls = 0
        self._inner = HyperElasticNeoHookeanLogJ(lam=1.0, mu=1.0)

    def reference_stress_scale(self) -> float:
        return self._inner.reference_stress_scale()

    def stress_pk1(self, F):
        self.calls += 1
        return self._inner.stress_pk1(F)

    def tangent_pk1_flat81(self, F):
        self.calls += 1
        return self._inner.tangent_pk1_flat81(F)


#: A thin, soft plus phase against a stiff minus phase whose *first* undamped
#: Newton step from the zero seed overshoots the lower ``β`` bound (law-derived,
#: unlike the crossing fixtures).
OVERSHOOT_CASE = {
    "E_plus": 0.1,
    "nu_plus": 0.43,
    "E_minus": 50.0,
    "nu_minus": 0.33,
    "c_plus": 0.04,
    "normal_xyz": np.array([-0.15, -0.89, 0.42]),
    "F_bar": np.array([[1.1, 0.0, 0.17], [-0.01, 0.88, 0.05], [-0.08, -0.03, 1.01]]),
}

#: The complete phase swap ``(+,−,c⁺,n) ↔ (−,+,1−c⁺,−n)`` of ``OVERSHOOT_CASE``:
#: ``m_β → −m_β`` and the interval reflects, so the same overshoot crosses the
#: **upper** bound.
OVERSHOOT_CASE_SWAPPED = {
    "E_plus": OVERSHOOT_CASE["E_minus"],
    "nu_plus": OVERSHOOT_CASE["nu_minus"],
    "E_minus": OVERSHOOT_CASE["E_plus"],
    "nu_minus": OVERSHOOT_CASE["nu_plus"],
    "c_plus": 1.0 - OVERSHOOT_CASE["c_plus"],
    "normal_xyz": -OVERSHOOT_CASE["normal_xyz"],
    "F_bar": OVERSHOOT_CASE["F_bar"],
}

#: ``(label, case, violated bound)``; ``"lo"`` is ``J⁺ → 0``, ``"hi"`` is ``J⁻ → 0``.
OVERSHOOT_CASES = (
    ("lower", OVERSHOOT_CASE, "lo"),
    ("upper", OVERSHOOT_CASE_SWAPPED, "hi"),
)


def overshoot_laws(case: dict) -> tuple[HyperElasticNeoHookeanLogJ, ...]:
    return (
        HyperElasticNeoHookeanLogJ.from_E_nu(E=case["E_plus"], nu=case["nu_plus"]),
        HyperElasticNeoHookeanLogJ.from_E_nu(E=case["E_minus"], nu=case["nu_minus"]),
    )


def solve_overshoot(case: dict, **option_overrides) -> FiniteCompositeBoxelResult:
    """Run one overshoot case; ``option_overrides`` go to ``LocalSolverOptions``."""
    law_plus, law_minus = overshoot_laws(case)
    options = LocalSolverOptions(**option_overrides) if option_overrides else None
    return eval_composite_pair(
        case["F_bar"],
        case["c_plus"],
        case["normal_xyz"],
        None,
        law_plus,
        law_minus,
        options,
    )


#: A log-J Neo-Hookean phase at ``F̄ = s·I`` whose acoustic tensor is exactly
#: rank deficient: the ``q = n/s`` eigenvalue ``μ + (λ(1 − 3 ln s) + μ)/s²``
#: vanishes for ``λ = μ(s² + 1)/(3 ln s − 1)`` (loss of strong ellipticity).
SINGULAR_K_CASE = {
    "mu": 1.0,
    "stretch": 2.0,
    "c_plus": 0.3,
    "normal_xyz": np.array([1.0, 0.0, 0.0]),
}


def singular_k_law() -> HyperElasticNeoHookeanLogJ:
    mu = SINGULAR_K_CASE["mu"]
    s = SINGULAR_K_CASE["stretch"]
    return HyperElasticNeoHookeanLogJ(lam=mu * (s * s + 1.0) / (3.0 * np.log(s) - 1.0), mu=mu)

"""A parameter change on the criteria-only routes reuses the compiled kernel.

Hill48 and Yld coefficients, the Yld exponent, the elastic constants and the values of a
typed hardening law are read from fields, so a new card is a hit in Taichi's offline
cache. Each positive case has a negative control that must compile a new kernel: the
same change with the value as a kernel constant, a hardening law that stays baked, or a
structural switch. Every case compiles twice in a fresh ``tmp_path`` cache.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row
from _helpers.offline_cache import assert_offline_cache_hit

from ticonstit.bricks.anisotropic_plasticity import AssociativeAnisotropicPlasticityBlock
from ticonstit.bricks.hencky_anisotropic import (
    HenckyAssociativePlasticityBlock,
    isotropic_hencky_raw_voigt_matrix,
)
from ticonstit.criteria import (
    Hill48Criterion,
    J2Criterion,
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
    make_criterion_param_field,
)
from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

pytestmark = pytest.mark.slow

_GOLDENS = Path(__file__).resolve().parents[5] / "tests/oracles/data"
_STRESS = np.random.default_rng(1).normal(0.0, 100.0, (8, 6))
_HILL = (0.4, 0.55, 0.5, 1.4, 1.6, 1.5)
_F_PLASTIC = np.array([[1.012, 0.004, 0.0], [0.0, 0.994, 0.002], [0.001, 0.0, 0.996]])
_DEPS_PLASTIC = np.array([4.0e-3, -1.5e-3, -1.5e-3, 1.0e-3, 0.0, 5.0e-4])


def _yld_card(name):
    with np.load(_GOLDENS / f"{name}_goldens.npz", allow_pickle=False) as golden:
        exponent = float(golden["parameters"][0])
        coefficients = tuple(float(v) for v in golden["source_coefficients"].flat)
    return exponent, coefficients


def _criterion(kind, coef_scale=1.0, exp_scale=1.0):
    if kind == "hill48":
        return Hill48Criterion(tuple(coef_scale * c for c in _HILL), ti.f64)
    exponent, coefficients = _yld_card(kind)
    coefficients = tuple(coef_scale * c for c in coefficients)
    exponent *= exp_scale
    if kind == "yld2004":
        return Yld2004Criterion(Yld2004Params(exponent, coefficients), ti.f64)
    return Yld2011Criterion(Yld2011Params(exponent, coefficients), ti.f64)


def _criterion_kernel(kind, change, *, field_row=True):
    """``value_grad`` (Yld) or ``value_grad_hess`` (Hill48) of a criterion over 8 stresses."""

    def build_and_run(value):
        scales = {"coef": (value, 1.0), "exp": (1.0, value)}[change]
        criterion = _criterion(kind, *scales)
        row = make_criterion_param_field(criterion, ti.f64)
        sigma = ti.Vector.field(6, ti.f64, shape=len(_STRESS))
        out = ti.field(ti.f64, shape=len(_STRESS))

        @ti.func
        def params():
            if ti.static(field_row):
                return row[None]
            else:
                return criterion_row(criterion)

        @ti.kernel
        def evaluate():
            for i in range(len(_STRESS)):
                if ti.static(kind == "hill48"):
                    q, n, h, _qp, _np = criterion.value_grad_hess(sigma[i], 0.0, params())
                    out[i] = q + n.sum() + h.sum()
                else:
                    q, n, _qp = criterion.value_grad(sigma[i], 0.0, params())
                    out[i] = q + n.sum()

        sigma.from_numpy(_STRESS)
        evaluate()
        return out.to_numpy()

    return build_and_run


@pytest.mark.parametrize(
    ("kind", "change", "value_b"),
    [
        ("hill48", "coef", 1.05),
        ("yld2004", "coef", 1.01),
        ("yld2004", "exp", 0.9),
        ("yld2011", "coef", 1.01),
        ("yld2011", "exp", 0.9),
    ],
)
def test_criterion_row_change_reuses_the_kernel_and_a_constant_row_does_not(
    tmp_path, kind, change, value_b
):
    assert_offline_cache_hit(_criterion_kernel(kind, change), 1.0, value_b, tmp_path / "row")
    _a, _b, added = assert_offline_cache_hit(
        _criterion_kernel(kind, change, field_row=False),
        1.0,
        value_b,
        tmp_path / "constant",
        expect_hit=False,
    )
    assert len(added) == 1, sorted(map(str, added))


@ti.data_oriented
class _BakedLinearHardening:
    """Linear hardening with Python-float values: no row, no twin, so it stays baked."""

    def __init__(self, sigma0, modulus):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        zero = peeq - peeq
        one = zero + 1.0
        value = yield_scale * (self.sigma0 + self.modulus * peeq)
        return value, one, one, yield_scale * self.modulus, zero, zero

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return yield_scale * (self.sigma0 + self.modulus * peeq), yield_scale * self.modulus

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return edot - edot

    @ti.func
    def get_dQ(self, temperature):
        return temperature - temperature


def _voce(sigma0):
    return VoceHardeningModel(
        {
            "sigma0": sigma0,
            "Q_inf": 150.0,
            "b": 12.0,
            "edot0": 1.0,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        }
    )


_K, _MU, _SIGMA0 = 160.0e3, 80.0e3, 300.0


def _hencky_kernel(change, *, hardening="voce", criterion="hill48", stress_measure=None):
    """Tangent-free Hencky PK1 entry at one plastic F; ``change`` names the varied value."""

    def build_and_run(value):
        K = _K * value if change == "K" else _K
        sigma0 = _SIGMA0 * value if change == "sigma0" else _SIGMA0
        coef = value if change == "coef" else 1.0
        measure = stress_measure(value) if stress_measure else "pk1"
        carrier = _voce(sigma0) if hardening == "voce" else _BakedLinearHardening(sigma0, 1.0e3)
        crit = _criterion("hill48", coef) if criterion == "hill48" else J2Criterion()
        block = HenckyAssociativePlasticityBlock(
            model_config={"K": K, "mu": _MU, "stress_measure": measure},
            criterion=crit,
            hardening=carrier,
            context=SimpleNamespace(ti_type=ti.f64),
        )
        F = ti.Matrix.field(3, 3, ti.f64, shape=())
        F[None] = _F_PLASTIC.tolist()
        out = ti.field(ti.f64, shape=10)

        @ti.kernel
        def evaluate():
            identity = ti.Matrix.identity(ti.f64, 3)
            state = block._default_state(F[None], identity, identity, 0.0)
            if ti.static(measure == "pk1"):
                P, _be, ep, _tau, _dg, _it, _conv, _pl = block.eval_pk1_stress_state_diagnostics(
                    state, block.criterion_params[None]
                )
                for p, q in ti.static(ti.ndrange(3, 3)):
                    out[3 * p + q] = P[p, q]
                out[9] = ep
            else:
                S, _dS, _be, ep = block.eval_pk2_state(state, block.criterion_params[None])
                for p, q in ti.static(ti.ndrange(3, 3)):
                    out[3 * p + q] = S[p, q]
                out[9] = ep

        evaluate()
        return out.to_numpy()

    return build_and_run


def test_hencky_elastic_constant_change_reuses_the_kernel(tmp_path):
    assert_offline_cache_hit(_hencky_kernel("K"), 1.0, 1.2, tmp_path / "K")
    # Negative control: the stress measure is a structural switch.
    _a, _b, added = assert_offline_cache_hit(
        _hencky_kernel("none", stress_measure=lambda v: "pk1" if v == 1.0 else "pk2"),
        1.0,
        2.0,
        tmp_path / "measure",
        expect_hit=False,
    )
    assert added


def test_hencky_typed_hardening_change_reuses_the_kernel_and_a_baked_law_does_not(tmp_path):
    assert_offline_cache_hit(_hencky_kernel("sigma0"), 1.0, 1.1, tmp_path / "voce")
    _a, _b, added = assert_offline_cache_hit(
        _hencky_kernel("sigma0", hardening="baked"),
        1.0,
        1.1,
        tmp_path / "baked",
        expect_hit=False,
    )
    assert len(added) == 1, sorted(map(str, added))


def test_hencky_hill48_coefficient_change_reuses_the_kernel(tmp_path):
    assert_offline_cache_hit(_hencky_kernel("coef"), 1.0, 1.05, tmp_path / "hill")


class _IsotropicElastic:
    def __init__(self, K, mu):
        self._matrix = isotropic_hencky_raw_voigt_matrix(K, mu)

    def raw_voigt_matrix(self):
        return self._matrix.copy()


def _small_strain_kernel(change, *, hardening="voce"):
    """Small-strain block ``update`` at one plastic increment; ``change`` names the varied value."""

    def build_and_run(value):
        K = _K * value if change == "K" else _K
        sigma0 = _SIGMA0 * value if change == "sigma0" else _SIGMA0
        coef = value if change == "coef" else 1.0
        carrier = _voce(sigma0) if hardening == "voce" else _BakedLinearHardening(sigma0, 1.0e3)
        block = AssociativeAnisotropicPlasticityBlock(
            SimpleNamespace(elastic=_IsotropicElastic(K, _MU), plastic=carrier),
            _criterion("hill48", coef),
            ti_type=ti.f64,
        )
        out = ti.field(ti.f64, shape=8)

        @ti.kernel
        def evaluate():
            deps = ti.Vector(_DEPS_PLASTIC.tolist(), ti.f64)
            result = block.update(
                ti.Vector.zero(ti.f64, 6),
                deps,
                0.0,
                1.0,
                293.0,
                1.0,
                block.criterion_params[None],
            )
            for i in ti.static(range(6)):
                out[i] = result[0][i]
            out[6] = result[1]
            out[7] = ti.cast(result[9], ti.f64)

        evaluate()
        return out.to_numpy()

    return build_and_run


def test_small_strain_elastic_and_typed_hardening_changes_reuse_the_kernel(tmp_path):
    assert_offline_cache_hit(_small_strain_kernel("K"), 1.0, 1.2, tmp_path / "K")
    assert_offline_cache_hit(_small_strain_kernel("sigma0"), 1.0, 1.1, tmp_path / "voce")
    assert_offline_cache_hit(_small_strain_kernel("coef"), 1.0, 1.05, tmp_path / "hill")
    _a, _b, added = assert_offline_cache_hit(
        _small_strain_kernel("sigma0", hardening="baked"),
        1.0,
        1.1,
        tmp_path / "baked",
        expect_hit=False,
    )
    assert len(added) == 1, sorted(map(str, added))

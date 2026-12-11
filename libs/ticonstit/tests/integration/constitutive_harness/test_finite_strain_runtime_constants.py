"""Runtime elastic and hardening constants on the Hencky block.

The block reads K, mu and the hardening values from fields, so one compiled kernel
re-carded by field writes reproduces a block built with that card. Both sides take the
same runtime path, so the comparisons are bitwise.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
from ticonstit.criteria import J2Criterion
from ticonstit.LogStrainJ2 import _LinearIsotropicHardening
from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.slow
_K_PA = 175.0e9
_MU_PA = 80.0e9
_TAUY_PA = 250.0e6
_H_PA = 1.0e9
_MPA = 1.0e-6

_STATES = [
    np.array([[1.0004, 0.0001, 0.0], [0.0, 0.9997, 0.0001], [0.0, 0.0, 1.0002]]),
    np.array([[1.00209, 0.0, 0.0], [0.0, 0.99896, 0.0], [0.0, 0.0, 0.99896]]),
    np.array([[1.06, 0.03, 0.00], [0.00, 0.97, 0.02], [0.01, 0.00, 1.02]]),
    np.array([[1.12, 0.06, 0.01], [0.0, 0.93, 0.04], [0.02, 0.0, 1.03]]),
]


@ti.data_oriented
class _FieldLinearHardening:
    """Linear isotropic hardening with its own fields and no ``runtime_twin``: stays as given."""

    def __init__(self, sigma0: float, modulus: float):
        self.sigma0_f = ti.field(ti.f64, shape=())
        self.modulus_f = ti.field(ti.f64, shape=())
        self.sigma0_f[None] = float(sigma0)
        self.modulus_f[None] = float(modulus)

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self.sigma0_f[None] + self.modulus_f[None] * peeq),
            yield_scale * self.modulus_f[None],
        )

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        value = yield_scale * (self.sigma0_f[None] + self.modulus_f[None] * peeq)
        slope = yield_scale * self.modulus_f[None]
        zero = peeq - peeq
        one = zero + 1.0
        return value, one, one, slope, zero, zero

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus_f[None]

    @ti.func
    def get_dH(self, edot):
        return edot - edot

    @ti.func
    def get_dQ(self, temperature):
        return temperature - temperature


class _Context:
    ti_type = ti.f64


def _config(scale: float, **extra) -> dict:
    return {
        "model": "HenckyAssociativePlasticity",
        "K": _K_PA * scale,
        "mu": _MU_PA * scale,
        "stress_measure": "pk1",
        "max_iter": 60,
        **extra,
    }


def _block(scale: float, hardening) -> HenckyAssociativePlasticityBlock:
    return HenckyAssociativePlasticityBlock(
        model_config=_config(scale),
        criterion=J2Criterion(),
        hardening=hardening,
        context=_Context(),
    )


def _voce(sigma0: float) -> VoceHardeningModel:
    return VoceHardeningModel(
        {
            "sigma0": sigma0,
            "Q_inf": 0.4 * sigma0,
            "b": 12.0,
            "edot0": 1.0,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        }
    )


def _drive(block) -> tuple:
    """Compile ONE kernel for ``block`` and return (kernel, output field)."""

    n = len(_STATES)
    F = ti.Matrix.field(3, 3, ti.f64, shape=n)
    for i, f in enumerate(_STATES):
        F[i] = f
    out = ti.field(ti.f64, shape=(n, 100))

    @ti.kernel
    def k():
        ti.loop_config(serialize=True)
        for i in range(n):
            identity = ti.Matrix.identity(ti.f64, 3)
            st = block._default_state(F[i], identity, identity, 0.0)
            P, dPdF, be_new, ep_new = block.eval_pk1_state(st, 0.0)
            for p, q in ti.static(ti.ndrange(3, 3)):
                out[i, 3 * p + q] = P[p, q]
                out[i, 90 + 3 * p + q] = be_new[p, q]
            for m in ti.static(range(81)):
                out[i, 9 + m] = dPdF[m]
            out[i, 99] = ep_new

    return k, out


def _run_once(block) -> np.ndarray:
    k, out = _drive(block)
    k()
    ti.sync()
    return out.to_numpy().copy()


@pytest.fixture(scope="module", autouse=True)
def _ti_session(taichi_initialized, bit_identity_init_kwargs):
    gc.collect()
    ti.init(
        arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.ERROR, **bit_identity_init_kwargs
    )
    yield
    ti.reset()


def test_elastic_and_twin_hardening_recard_reuses_the_kernel_bitwise():
    block = _block(1.0, _LinearIsotropicHardening(_TAUY_PA, _H_PA, ti.f64))
    assert block.hardening_kind == "twin"
    k, out = _drive(block)
    k()
    ti.sync()
    got_pa = out.to_numpy().copy()

    # Re-card to MPa: field writes only; the SAME compiled kernel runs again.
    block.set_elastic_constants(_K_PA * _MPA, _MU_PA * _MPA)
    block.set_hardening_constants(tauy0=_TAUY_PA * _MPA, H=_H_PA * _MPA)
    k()
    ti.sync()
    got_mpa = out.to_numpy().copy()

    want_pa = _run_once(_block(1.0, _LinearIsotropicHardening(_TAUY_PA, _H_PA, ti.f64)))
    want_mpa = _run_once(
        _block(_MPA, _LinearIsotropicHardening(_TAUY_PA * _MPA, _H_PA * _MPA, ti.f64))
    )
    np.testing.assert_array_equal(got_pa, want_pa)
    np.testing.assert_array_equal(got_mpa, want_mpa)
    assert not np.array_equal(got_pa, got_mpa)


def test_typed_law_row_recard_is_bitwise_to_a_block_built_with_the_card():
    cards = (_TAUY_PA, 1.3 * _TAUY_PA, 0.7 * _TAUY_PA)
    block = _block(1.0, _voce(cards[0]))
    assert block.hardening_kind == "row"
    k, out = _drive(block)
    results = []
    for sigma0 in cards:
        block.set_hardening_constants(sigma0=sigma0, Q_inf=0.4 * sigma0)
        k()
        ti.sync()
        results.append(out.to_numpy().copy())
    # Each comparison block compiles its own kernel, so only the last card is rebuilt.
    np.testing.assert_array_equal(results[-1], _run_once(_block(1.0, _voce(cards[-1]))))
    assert not np.array_equal(results[0], results[-1])
    with pytest.raises(ValueError, match="edot0"):
        block.set_hardening_constants(edot0=0.0)
    with pytest.raises(ValueError, match="no parameter"):
        block.set_hardening_constants(tauy0=1.0)


def test_retired_runtime_switches_are_refused():
    for key in ("runtime_constants", "runtime_hardening"):
        with pytest.raises(ValueError, match="no longer takes"):
            HenckyAssociativePlasticityBlock(
                model_config=_config(1.0, **{key: True}),
                criterion=J2Criterion(),
                hardening=_LinearIsotropicHardening(_TAUY_PA, _H_PA, ti.f64),
                context=_Context(),
            )


def test_baked_carrier_stays_as_given_and_refuses_a_recard():
    field_carrier = _FieldLinearHardening(_TAUY_PA, _H_PA)
    block = _block(1.0, field_carrier)
    assert block.hardening_kind == "baked"
    assert block.flow is field_carrier
    with pytest.raises(RuntimeError, match="baked"):
        block.set_hardening_constants(tauy0=_TAUY_PA)
    twin_block = _block(1.0, _LinearIsotropicHardening(_TAUY_PA, _H_PA, ti.f64))
    with pytest.raises(ValueError, match="finite"):
        twin_block.set_hardening_constants(H=float("nan"))
    with pytest.raises(TypeError, match="real"):
        twin_block.set_hardening_constants(tauy0=True)

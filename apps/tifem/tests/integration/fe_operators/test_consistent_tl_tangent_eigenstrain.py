"""``tl_tangent='consistent'`` with a thermal eigenstrain on the corotational TL route.

The assembled tangent is compared with central differences of the production internal force
from a hand-set accepted state: a rotated, prestressed cube, a trial with a finite spin and a
stretch, and a temperature rise of about 100 K between the committed ``EigTemp0`` and the
driving ``El_Temp0`` (thermal PDE off, so the adiabatic Gauss-point temperature drives). An
isotropic increment does not turn with the half-step rotation and adds nothing to the
derivative; an orthotropic one is ``R_half X R_half^T`` with ``X`` fixed in the committed
material frame ``EigRot0`` and adds the derivative of ``R_half``. Both are covered in the
elastic range and past yield. On the same states the ``symmetric`` tangent, which omits every
derivative of ``R_half``, stays three to seven orders above the consistent one.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SIZES = (1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)  # [m] on 0.01 m elements
_ALPHAS = (1.0e-5, 2.5e-5, -4.0e-6)  # [1/K] principal expansion of the orthotropic card
_ACTIVE: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _release_taichi():
    yield
    _ACTIVE.clear()
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _card(expansion):
    card = hw.power_law_card(0)
    card["Thermal"]["stress_free_temperature"] = hw.T0
    if expansion == "orthotropic":
        card["Thermal"]["thermal_expansion"] = 0.0
        card["Thermal"]["thermal_expansion_principal"] = list(_ALPHAS)
        card["orientation"] = {
            "palette": [
                {"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": 0.0},
                {"input_form": "euler_xyz", "ax": 0.37, "ay": -1.1, "az": 2.3},
            ],
            "assignments": [{"orient_id": 1, "regions": [0]}],
        }
    return card


def _frozen_step(expansion, tl_tangent, tmp_path_factory):
    """One live manager at a time: the previous one is dropped before Taichi is reset."""
    key = (expansion, tl_tangent)
    if _ACTIVE.get("key") == key:
        return _ACTIVE["step"]
    _ACTIVE.clear()
    out = tmp_path_factory.mktemp(f"{expansion}_{tl_tangent}")
    mesh = hw.write_hex8_cube(out / "cube.inp", 2)
    raw = hw.raw_config(mesh, out, tl_tangent=tl_tangent, materials=[_card(expansion)])
    raw["physics"]["mechanics"]["eigenstrains"] = ["thermal"]
    _ACTIVE["step"] = hw.build(raw, local_tolerance=1e-13)
    _ACTIVE["key"] = key
    return _ACTIVE["step"]


def _state(step, plastic):
    """Set the accepted state and return ``(trial displacement, start PEEQ)``.

    Accepted: a rotated, slightly strained cube with a carried stress and committed
    temperatures that vary between Gauss points. Trial: a 0.13 rad spin with a strain
    increment of 6e-3 (past yield) or 2e-4 from a hardened state (elastic).
    """
    rng = np.random.default_rng(7)
    points = step.points
    F_n = hw.rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.02 * rng.standard_normal((3, 3)))
    u0 = hw.affine_displacement(points, F_n) + 2.0e-5 * rng.standard_normal(points.shape)
    gp_shape = step.sim.Stress0.to_numpy().shape
    stress0 = np.array([3.0e8, -1.0e8, 0.5e8, 1.2e8, -0.8e8, 0.6e8]) + 3.0e7 * rng.standard_normal(
        gp_shape
    )
    strain, peeq0 = (6.0e-3, 0.0) if plastic else (2.0e-4, 0.2)
    F = hw.rotation([0.05, -0.1, 0.075]) @ (F_n + strain * rng.standard_normal((3, 3)))
    u = (
        u0
        + hw.affine_displacement(points, F)
        - hw.affine_displacement(points, F_n)
        + 0.1 * strain * hw.SIDE * rng.standard_normal(points.shape)
    )
    scalar_shape = step.sim.PEEQ0.shape
    step.set_start(u0, stress0, peeq0, 1.0e-3, hw.T0 + rng.uniform(80.0, 120.0, scalar_shape))
    eig_rot0 = None
    if step.integrators[0]._eig_rotating:
        # A different committed material frame at every Gauss point.
        eig_rot0 = np.array(
            [hw.rotation(w) for w in rng.standard_normal((int(np.prod(scalar_shape)), 3))]
        ).reshape(*scalar_shape, 3, 3)
    step.set_eigenstrain_start(hw.T0 + rng.uniform(-10.0, 10.0, scalar_shape), eig_rot0)
    return u, peeq0


def _errors(step, u):
    direction = np.random.default_rng(21).standard_normal(step.points.shape)
    return hw.directional_errors(step, u, direction, _SIZES)


@pytest.mark.parametrize("plastic", [False, True])
@pytest.mark.parametrize("expansion", ["isotropic", "orthotropic"])
def test_tangent_with_eigenstrain_matches_central_differences(tmp_path_factory, expansion, plastic):
    step = _frozen_step(expansion, "consistent", tmp_path_factory)
    (integrator,) = step.integrators
    assert integrator._eig_on and integrator._eig_rotating is (expansion == "orthotropic")
    u, peeq0 = _state(step, plastic)

    force = step.internal_force(u)
    assert float(np.mean(step.sim.PEEQ.to_numpy() > peeq0)) == float(plastic)
    errors = _errors(step, u)
    print(f"consistent, {expansion}, plastic={plastic}: FD mismatch {errors.min():.2e}")
    # Round-off plateau of the central difference.
    assert errors.min() < 5e-9, errors
    if plastic:
        assert 50.0 < errors[0] / errors[1] < 200.0, errors
    assert not step.failed()

    # The increment is active: committing the driving temperature changes the force.
    step.set_eigenstrain_start(step.sim.El_Temp0.to_numpy())
    assert np.abs(step.internal_force(u) - force).max() > 1e-3 * np.abs(force).max()


@pytest.mark.parametrize("expansion", ["isotropic", "orthotropic"])
def test_symmetric_variant_is_not_the_derivative_on_the_same_states(tmp_path_factory, expansion):
    step = _frozen_step(expansion, "symmetric", tmp_path_factory)
    for plastic in (False, True):
        u, _peeq0 = _state(step, plastic)
        errors = _errors(step, u)
        print(f"symmetric, {expansion}, plastic={plastic}: FD mismatch {errors.min():.2e}")
        assert errors.min() > 1e-5, (plastic, errors)

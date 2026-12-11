"""``tl_tangent='consistent'`` on the implicit phase-field plastic route, at fixed phase field.

``K(u) v`` from the production store / contraction kernels of ``MechanicalPFIntegrator`` is
compared with central differences of its ``Calc_Inner_Force`` at a hand-set accepted state:
finite rotation and stretch, a non-coaxial carried effective stress, plastic flow at every
Gauss point and a nodal phase field between 0.1 and 0.8 that differs from node to node. The
phase field is held while the displacement is perturbed, as in the staggered mechanical
solve. Each damage coupling of the single-field route is covered in tension and in
compression (the spall weight and the ``mean_stress_unilateral`` closure act in tension only). With
the local return converged to 1e-13 the error falls as h^2 to a round-off plateau near 1e-10.
The default tangent of the same integrator, which treats the rotations and the midpoint
kinematics as constants, stops at 1e-3 to 1e-2 on the same state and is pinned.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SIZES = (1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)  # [m] on 0.01 m elements
_ACTIVE: dict = {}

# key -> (card pf_type, deviatoric spall closure, element type, tl_tangent)
_BUILDS = {
    "asb": ("asb", "none", "hex8", "consistent"),
    "spall": ("spall", "none", "hex8", "consistent"),
    "spall_unilateral": ("spall", "mean_stress_unilateral", "hex8", "consistent"),
    "coupled_unilateral": ("coupled", "mean_stress_unilateral", "hex8", "consistent"),
    "hex20_coupled": ("coupled", "none", "hex20", "consistent"),
    "asb_symmetric": ("asb", "none", "hex8", "symmetric"),
}


@pytest.fixture(scope="module", autouse=True)
def _release_taichi():
    yield
    _ACTIVE.clear()
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _frozen_step(key, tmp_path_factory):
    """One live manager at a time: the previous one is dropped before Taichi is reset."""
    if _ACTIVE.get("key") == key:
        return _ACTIVE["step"]
    _ACTIVE.clear()
    pf_type, closure, element_type, tl_tangent = _BUILDS[key]
    out = tmp_path_factory.mktemp(key)
    if element_type == "hex20":
        mesh = hw.write_hex20_column(out / "column.inp", 2)
    else:
        mesh = hw.write_hex8_cube(out / "cube.inp", 2)
    raw = hw.raw_config(
        mesh,
        out,
        tl_tangent=tl_tangent,
        element_type=element_type,
        linear_solver="gmres" if tl_tangent == "consistent" else "cg",
        materials=[hw.phase_field_card(0, pf_type, closure)],
        phase_field=pf_type,
    )
    _ACTIVE["step"] = hw.build(raw, local_tolerance=1e-13)
    _ACTIVE["key"] = key
    return _ACTIVE["step"]


def _state(step, sign, *, elastic=False, dt=1.0e-3):
    """Set the accepted state and return ``(u, peeq0)`` for a step in tension (+1) or compression (-1).

    The accepted configuration is a rotated, strained body with nodal noise; the carried
    effective stress and the phase field vary between Gauss points and nodes. The trial adds
    a rotation and a strain increment whose volumetric part has the sign asked for, so the
    mean stress of every Gauss point is on that side of the tension switch.
    """
    rng = np.random.default_rng(7)
    points = step.points
    # Nodal noise in proportion to the body, so its strain is the same on every mesh.
    noise = np.ptp(points, axis=0).min() / hw.SIDE
    F_n = hw.rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.02 * rng.standard_normal((3, 3)))
    u0 = hw.affine_displacement(points, F_n) + 2.0e-5 * noise * rng.standard_normal(points.shape)
    gp_shape = step.sim.Stress0.to_numpy().shape
    stress0 = np.array([0.0, 0.0, 0.0, 1.2e8, -0.8e8, 0.6e8]) + 3.0e7 * rng.standard_normal(
        gp_shape
    )
    stress0[..., :3] += np.array([2.0e8, -1.5e8, -0.5e8]) + sign * 4.0e8
    strain, peeq0 = (2.0e-4, 0.05) if elastic else (6.0e-3, 0.0)
    increment = rng.standard_normal((3, 3))
    increment += (0.4 * sign - np.trace(increment) / 3.0) * np.eye(3)
    F = hw.rotation([0.05, -0.1, 0.075]) @ (F_n + strain * increment)
    u = (
        u0
        + hw.affine_displacement(points, F)
        - hw.affine_displacement(points, F_n)
        + 0.03 * strain * hw.SIDE * noise * rng.standard_normal(points.shape)
    )
    phi = 0.1 + 0.7 * rng.random(points.shape[0])
    step.set_start(u0, stress0, peeq0, dt)
    step.set_phase_field_start(stress0, phi)
    return u, peeq0


def _directions(step):
    rng = np.random.default_rng(21)
    centred = step.points - step.points.mean(axis=0)
    return {
        "random": rng.standard_normal(step.points.shape),
        "rotation": np.cross([0.3, -1.0, 0.5], centred),
    }


def _deviator(stress):
    out = stress.copy()
    out[..., :3] -= stress[..., :3].mean(axis=-1, keepdims=True)
    return out


def _check_side(step, u, peeq0, sign, plastic_fraction):
    """The trial state is on one side of the tension switch, with the expected flow."""
    step.internal_force(u)
    sim = step.sim
    mean_eff = sim.Stress_eff.to_numpy()[..., :3].mean(axis=-1)
    assert (sign * mean_eff > 5.0e7).all(), (mean_eff.min(), mean_eff.max())
    assert float(np.mean(sim.PEEQ.to_numpy() > peeq0)) == plastic_fraction


def _assert_derivative(step, u, *, second_order=True):
    worst = 0.0
    for name, direction in _directions(step).items():
        errors = hw.directional_errors(step, u, direction, _SIZES)
        # Round-off plateau of the central difference.
        assert errors.min() < 5e-9, (name, errors)
        if second_order:
            assert 50.0 < errors[0] / errors[1] < 200.0, (name, errors)
        worst = max(worst, errors.min())
    assert not step.failed()
    return worst


@pytest.mark.parametrize("key", ["asb", "spall", "spall_unilateral", "coupled_unilateral"])
@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["tension", "compression"])
def test_hex8_tangent_matches_central_differences(tmp_path_factory, key, sign):
    step = _frozen_step(key, tmp_path_factory)
    u, peeq0 = _state(step, sign)
    _check_side(step, u, peeq0, sign, 1.0)

    # What the damage does to the stress on this side of the switch.
    sim = step.sim
    stress, stress_eff = sim.Stress.to_numpy(), sim.Stress_eff.to_numpy()
    deviator_degraded = np.abs(_deviator(stress) - _deviator(stress_eff)).max() > 1e6
    mean_degraded = np.abs(stress[..., :3].mean(-1) - stress_eff[..., :3].mean(-1)).max() > 1e6
    tension = sign > 0
    pf_type, closure, _element, _tangent = _BUILDS[key]
    shear_band = pf_type in ("asb", "coupled")
    spall = pf_type in ("spall", "coupled")
    assert deviator_degraded == (shear_band or (closure == "mean_stress_unilateral" and tension))
    assert mean_degraded == (spall and tension)

    worst = _assert_derivative(step, u)
    print(f"{key} {'tension' if tension else 'compression'}: best relative error {worst:.1e}")


def test_elastic_step_of_a_damaged_body_matches_central_differences(tmp_path_factory):
    step = _frozen_step("asb", tmp_path_factory)
    u, peeq0 = _state(step, 1.0, elastic=True)
    _check_side(step, u, peeq0, 1.0, 0.0)
    worst = _assert_derivative(step, u, second_order=False)
    print(f"asb elastic: best relative error {worst:.1e}")


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["tension", "compression"])
def test_hex20_tangent_matches_central_differences(tmp_path_factory, sign):
    step = _frozen_step("hex20_coupled", tmp_path_factory)
    u, peeq0 = _state(step, sign)
    _check_side(step, u, peeq0, sign, 1.0)
    errors = hw.directional_errors(step, u, _directions(step)["random"], _SIZES)
    print(f"hex20 coupled {'tension' if sign > 0 else 'compression'}: {errors.min():.1e}")
    assert errors.min() < 5e-9, errors
    # The column is far smaller than the cube: the largest perturbation is not small on it.
    assert 50.0 < errors[1] / errors[2] < 200.0, errors
    assert not step.failed()


def test_tangent_assembly_reads_the_archive_and_writes_no_state(tmp_path_factory):
    step = _frozen_step("hex20_coupled", tmp_path_factory)
    u, _peeq0 = _state(step, 1.0)
    direction = _directions(step)["random"]
    names = ("Stress", "Stress_eff", "PEEQ", "EPrate", "El_Temp", "Phi")

    step.internal_force(u)
    archive = step.start_state()
    trial = {name: getattr(step.sim, name).to_numpy().copy() for name in names}
    step.assemble_tangent(u)
    action = step.tangent_action(direction)
    for name, value in {**archive, **trial}.items():
        np.testing.assert_array_equal(getattr(step.sim, name).to_numpy(), value)

    # A residual at another displacement leaves a different trial stress behind; the tangent
    # at ``u`` must not depend on it.
    step.internal_force(u + 1.0e-4 * direction)
    step.assemble_tangent(u)
    np.testing.assert_array_equal(step.tangent_action(direction), action)

    # The phase field is an input: another field gives another tangent.
    step.sim.Phi.from_numpy(0.5 * trial["Phi"])
    step.assemble_tangent(u)
    assert np.abs(step.tangent_action(direction) - action).max() > 1e-3 * np.abs(action).max()


# Element tangents of the default mode (K_mat with the pull-back stress modulus, plus K_geo) at
# the fixed state of ``_state(step, 1.0)``: Frobenius norm of ``Ktangent`` [N/m], sum of
# ``GlobalDiag`` [N/m] and ``d . K d`` [N m] for the random direction scaled to unit maximum
# component. The law uses the smooth rate factor ``(1 + edot/edot0)^m``.
_DEFAULT_TANGENT_REFERENCE = {
    "frobenius": 7.635272591646e09,
    "diagonal_sum": 3.839895578462e10,
    "quadratic_form": 3.485744751016e09,
}


def test_default_tangent_is_unchanged_and_is_not_the_derivative(tmp_path_factory):
    step = _frozen_step("asb_symmetric", tmp_path_factory)
    (integrator,) = step.integrators
    assert integrator._tl_tangent_consistent is False
    assert integrator._tl_Apk1 is None
    u, peeq0 = _state(step, 1.0)
    _check_side(step, u, peeq0, 1.0, 1.0)
    direction = _directions(step)["random"]
    direction = direction / np.abs(direction).max()

    step.assemble_tangent(u)
    measured = {
        "frobenius": float(np.linalg.norm(step.sim.Ktangent.to_numpy())),
        "diagonal_sum": float(step.sim.GlobalDiag.to_numpy().sum()),
        "quadratic_form": float(np.sum(direction * step.tangent_action(direction))),
    }
    print("default tangent:", {name: f"{value:.12e}" for name, value in measured.items()})
    for name, value in _DEFAULT_TANGENT_REFERENCE.items():
        assert measured[name] == pytest.approx(value, rel=1e-9), name

    errors = hw.directional_errors(step, u, direction, _SIZES)
    print(f"default tangent against central differences: {errors.min():.1e}")
    assert errors.min() > 1e-3, errors

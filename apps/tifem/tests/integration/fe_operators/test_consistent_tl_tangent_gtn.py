"""``tl_tangent='consistent'`` on the implicit classical GTN route.

``K(u) v`` from the production store / contraction kernels of the GTN integrator is compared
with central differences of its ``Calc_Inner_Force`` at a hand-set committed state: finite
rotation and stretch, a non-coaxial carried stress, plastic flow at every Gauss point, and a
porosity (0.02 to 0.10) and matrix strain that differ from point to point. The matrix is
rate dependent and strain nucleation is active; a second card adds stress nucleation, with
the threshold set by the start-of-step stress or out of reach (the increment cut). Elastic
and coalesced (frozen) points are covered as well. With the local return converged to 1e-13
the error falls as h^2 to a round-off plateau below 1e-9. The default tangent of the same
integrator, which holds the rotations and the midpoint kinematics constant and symmetrizes
the algorithmic modulus, stops near 1e-2 on the same state and is pinned unchanged.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SIZES = (1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)  # [m] on 0.01 m elements
_HEX20_SIZES = (1e-7, 1e-8, 1e-9, 1e-10, 3e-11, 1e-11)  # [m] on a 0.5 mm column
_ACTIVE: dict = {}
# Stress-nucleation Gaussian in sigma_bar + p [Pa], wide enough to act at every point.
_STRESS_NUCLEATION = {"enabled": True, "f_N": 0.04, "s_N": 2.0e8, "sig_N": 9.0e8}
_CHI_FAR = 1.0e30  # [Pa] a committed running maximum no step reaches

# key -> (stress nucleation, element type, tl_tangent)
_BUILDS = {
    "gtn": (False, "hex8", "consistent"),
    "stress_nucleation": (True, "hex8", "consistent"),
    "hex20": (True, "hex20", "consistent"),
    "gtn_symmetric": (False, "hex8", "symmetric"),
    "stress_nucleation_symmetric": (True, "hex8", "symmetric"),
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
    stress_nucleation, element_type, tl_tangent = _BUILDS[key]
    out = tmp_path_factory.mktemp(key)
    if element_type == "hex20":
        mesh = hw.write_hex20_column(out / "column.inp", 2)
    else:
        mesh = hw.write_hex8_cube(out / "cube.inp", 2)
    # The return also stops on a small Newton increment; 1e-16 leaves the residual in charge.
    card = hw.gtn_card(
        0,
        stress_nucleation=_STRESS_NUCLEATION if stress_nucleation else None,
        local_tol_res=1e-13,
        local_tol_inc=1e-16,
    )
    raw = hw.raw_config(
        mesh,
        out,
        tl_tangent=tl_tangent,
        element_type=element_type,
        linear_solver="gmres" if tl_tangent == "consistent" else "cg",
        materials=[card],
        gtn=True,
    )
    _ACTIVE["step"] = hw.build(raw)
    _ACTIVE["key"] = key
    return _ACTIVE["step"]


def _state(step, sign, *, elastic=False, running_maximum=None, frozen_fraction=0.0, dt=1.0e-3):
    """Set the committed state and return ``(u, peeq0, f0)`` for a step in tension (+1) or compression (-1).

    The committed configuration is a rotated, strained body with nodal noise; the carried
    stress, the porosity and the matrix strain vary between Gauss points. The trial adds a
    rotation and a strain increment whose volumetric part has the sign asked for.
    ``running_maximum`` is the committed stress-nucleation maximum (stress-nucleation builds
    only); ``frozen_fraction`` of the points start beyond the coalescence freeze.
    """
    rng = np.random.default_rng(7)
    points = step.points
    # Nodal noise in proportion to the body, so its strain is the same on every mesh.
    noise = np.ptp(points, axis=0).min() / hw.SIDE
    F_n = hw.rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.02 * rng.standard_normal((3, 3)))
    u0 = hw.affine_displacement(points, F_n) + 2.0e-5 * noise * rng.standard_normal(points.shape)
    gp_shape = step.sim.Stress0.to_numpy().shape
    stress0 = np.array([0.0, 0.0, 0.0, 0.6e8, -0.4e8, 0.3e8]) + 1.5e7 * rng.standard_normal(
        gp_shape
    )
    stress0[..., :3] += np.array([1.0e8, -0.7e8, -0.3e8]) + sign * 2.5e8
    strain = 1.0e-4 if elastic else 4.0e-3
    increment = rng.standard_normal((3, 3))
    increment += (0.05 * sign - np.trace(increment) / 3.0) * np.eye(3)
    F = hw.rotation([0.05, -0.1, 0.075]) @ (F_n + strain * increment)
    u = (
        u0
        + hw.affine_displacement(points, F)
        - hw.affine_displacement(points, F_n)
        + 0.03 * strain * hw.SIDE * noise * rng.standard_normal(points.shape)
    )
    f0 = 0.02 + 0.08 * rng.random(gp_shape[:2])
    peeq0 = 0.002 + 0.01 * rng.random(gp_shape[:2])
    if elastic:
        # Harder matrix: the carried stress and the small increment stay inside the surface.
        peeq0 = peeq0 + 0.05
    if frozen_fraction:
        # f = 0.24 is beyond the freeze (f* = 0.61 against 0.9 / q1 = 0.6).
        f0 = np.where(rng.random(gp_shape[:2]) < frozen_fraction, 0.24, f0)
    step.set_start(u0, stress0, peeq0, dt)
    step.set_gtn_start(f0, running_maximum)
    return u, peeq0, f0


def _directions(step):
    rng = np.random.default_rng(21)
    centred = step.points - step.points.mean(axis=0)
    return {
        "random": rng.standard_normal(step.points.shape),
        "rotation": np.cross([0.3, -1.0, 0.5], centred),
    }


def _check_flow(step, u, peeq0, sign, plastic):
    """Every point is on the side of the mean stress asked for, with the expected flow."""
    step.internal_force(u)
    sim = step.sim
    mean = sim.Hydro.to_numpy()
    assert (sign * mean > 5.0e7).all(), (mean.min(), mean.max())
    flowing = sim.PEEQ.to_numpy() > peeq0
    np.testing.assert_array_equal(flowing, np.broadcast_to(plastic, flowing.shape))


def _stress_nucleation_margin(step, u, peeq0):
    """Per-point ``u - chi_eff`` [Pa] of the stress-nucleation cut after a step to ``u``.

    ``u = sigma_bar + p`` at the end of the step and ``chi_eff = max(chi_n, sigma_bar_n + p_n)``
    with the start-of-step ``sigma_bar_n`` at zero rate, from the power-law card's constants;
    negative where the increment is cut.
    """
    law = hw.power_law_card(0)["Plastic"]
    sim = step.sim

    def flow_stress(peeq, edot):
        return (
            law["sigma0"]
            * (1.0 + peeq / law["eps0"]) ** law["n"]
            * (1.0 + np.maximum(edot, 0.0) / law["edot0"]) ** law["m"]
            * (1.0 - (hw.T0 / law["T_melt"]) ** law["k"])
        )

    p_n = sim.Stress0.to_numpy()[..., :3].mean(axis=-1)
    chi_eff = np.maximum(sim.SNUMX0.to_numpy(), flow_stress(peeq0, 0.0) + p_n)
    step.internal_force(u)
    return flow_stress(sim.PEEQ.to_numpy(), sim.EPrate.to_numpy()) + sim.Hydro.to_numpy() - chi_eff


def _assert_derivative(step, u, *, second_order=True, sizes=_SIZES):
    worst = 0.0
    for name, direction in _directions(step).items():
        errors = hw.directional_errors(step, u, direction, sizes)
        # Round-off plateau of the central difference.
        assert errors.min() < 5e-9, (name, errors)
        if second_order:
            assert 50.0 < errors[0] / errors[1] < 200.0, (name, errors)
        worst = max(worst, errors.min())
    return worst


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["tension", "compression"])
def test_hex8_tangent_matches_central_differences(tmp_path_factory, sign):
    step = _frozen_step("gtn", tmp_path_factory)
    u, peeq0, f0 = _state(step, sign)
    _check_flow(step, u, peeq0, sign, True)
    # Non-uniform porosity that the step changes at every point.
    assert np.ptp(f0) > 0.05
    assert (np.abs(step.sim.VolFrc.to_numpy() - f0) > 1e-4).all()
    worst = _assert_derivative(step, u)
    assert not step.failed()
    print(f"gtn {'tension' if sign > 0 else 'compression'}: best relative error {worst:.1e}")


@pytest.mark.parametrize("threshold", ["start_of_step_stress", "out_of_reach"])
def test_stress_nucleation_tangent_matches_central_differences(tmp_path_factory, threshold):
    """The committed maximum is below every start-of-step value (0) or never reached (1e30).

    The stress update has a kink where ``u = sigma_bar + p`` crosses the threshold, and a
    central difference that spans it is first order. A 1 us step raises ``u`` above its
    start-of-step value by at least 2.6e7 Pa at every point (the rate factor adds about 18 %
    to sigma_bar); at 1 ms some points end within 1e6 Pa of the cut, inside the reach of the
    finite-difference perturbations. The largest perturbation, 1e-6 m on 0.01 m elements (a
    strain of 1e-4), moves ``u`` by at most 1.6e7 Pa, so the differences stay on the active
    side; the 1e-5 m size of the other tests moves it by 1.7e8 Pa and is left out.
    """
    step = _frozen_step("stress_nucleation", tmp_path_factory)
    active = threshold == "start_of_step_stress"
    dt = 1.0e-6  # [s]
    u, peeq0, f0 = _state(step, 1.0, running_maximum=0.0 if active else _CHI_FAR, dt=dt)
    sizes = _SIZES[1:]
    if active:
        margin = _stress_nucleation_margin(step, u, peeq0)
        assert margin.min() > 0.0, margin.min()
        for direction in _directions(step).values():
            direction = direction / np.abs(direction).max()
            for h in (sizes[0], -sizes[0]):
                moved = _stress_nucleation_margin(step, u + h * direction, peeq0) - margin
                assert (np.abs(moved) < margin).all(), (margin / np.abs(moved)).min()
    _check_flow(step, u, peeq0, 1.0, True)
    # The step raises sigma_bar + p above its start-of-step value at every point.
    nucleated = step.sim.IsNuc.to_numpy() == 1
    assert nucleated.all() if active else not nucleated.any()
    grown = step.sim.VolFrc.to_numpy() - f0
    worst = _assert_derivative(step, u, sizes=sizes)
    assert not step.failed()
    print(f"stress nucleation, {threshold}: {worst:.1e}, mean porosity growth {grown.mean():.2e}")
    _ACTIVE[threshold] = grown.mean()
    if "start_of_step_stress" in _ACTIVE and "out_of_reach" in _ACTIVE:
        # The stress law is a visible part of the porosity update when it acts.
        assert _ACTIVE["start_of_step_stress"] > 1.5 * _ACTIVE["out_of_reach"]


def test_elastic_step_matches_central_differences(tmp_path_factory):
    step = _frozen_step("gtn", tmp_path_factory)
    u, peeq0, _f0 = _state(step, 1.0, elastic=True)
    _check_flow(step, u, peeq0, 1.0, False)
    worst = _assert_derivative(step, u, second_order=False)
    assert not step.failed()
    print(f"gtn elastic: best relative error {worst:.1e}")


def test_coalesced_points_are_differentiated_as_their_trial_stress(tmp_path_factory):
    """A point beyond the coalescence freeze returns its trial stress and raises the law's flag."""
    step = _frozen_step("gtn", tmp_path_factory)
    u, peeq0, f0 = _state(step, 1.0, frozen_fraction=0.4)
    frozen = f0 == 0.24
    assert 0.2 < frozen.mean() < 0.6
    _check_flow(step, u, peeq0, 1.0, ~frozen)
    np.testing.assert_array_equal(step.sim.VolFrc.to_numpy()[frozen], 0.24)
    worst = _assert_derivative(step, u)
    assert step.failed()
    print(f"gtn with coalesced points: best relative error {worst:.1e}")


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["tension", "compression"])
def test_hex20_tangent_matches_central_differences(tmp_path_factory, sign):
    """Stress-nucleation card on a 0.5 x 0.5 x 1 mm column, from a tensile or compressive start.

    The nodal noise is large against the mean increment on this column, and the porosity
    grows by 0.02 to 0.07 in the step; from the compressive start the mean stress relaxes to
    about zero and is not of one sign, which this law does not branch on.
    """
    step = _frozen_step("hex20", tmp_path_factory)
    u, peeq0, f0 = _state(step, sign, running_maximum=0.0)
    step.internal_force(u)
    assert (step.sim.PEEQ.to_numpy() > peeq0).all()
    assert (step.sim.VolFrc.to_numpy() - f0).min() > 0.01
    start_mean = step.sim.Stress0.to_numpy()[..., :3].mean(axis=-1)
    assert (sign * start_mean > 2.0e8).all()
    # The column is twenty times smaller than the cube, and so are the perturbations.
    errors = hw.directional_errors(step, u, _directions(step)["random"], _HEX20_SIZES)
    print(f"hex20 gtn {'tension' if sign > 0 else 'compression'}: {errors.min():.1e}")
    assert errors.min() < 5e-9, errors
    assert 50.0 < errors[0] / errors[1] < 200.0, errors
    assert not step.failed()


def test_tangent_assembly_reads_the_archive_and_writes_no_state(tmp_path_factory):
    step = _frozen_step("hex20", tmp_path_factory)
    u, _peeq0, _f0 = _state(step, 1.0, running_maximum=0.0)
    direction = _directions(step)["random"]
    names = ("Stress", "PEEQ", "VolFrc", "EPrate", "El_Temp", "Hydro", "SNUMX", "IsNuc")

    step.internal_force(u)
    archive = step.start_state()
    trial = {name: getattr(step.sim, name).to_numpy().copy() for name in names}
    step.assemble_tangent(u)
    action = step.tangent_action(direction)
    for name, value in {**archive, **trial}.items():
        np.testing.assert_array_equal(getattr(step.sim, name).to_numpy(), value)

    # A residual at another displacement leaves a different trial state behind; the tangent
    # at ``u`` must not depend on it.
    step.internal_force(u + 1.0e-4 * direction)
    assert np.abs(step.sim.VolFrc.to_numpy() - trial["VolFrc"]).max() > 1e-6
    step.assemble_tangent(u)
    np.testing.assert_array_equal(step.tangent_action(direction), action)

    # The committed porosity is an input: another field gives another tangent.
    step.set_gtn_start(0.5 * archive["VolFrc0"], 0.0)
    step.assemble_tangent(u)
    assert np.abs(step.tangent_action(direction) - action).max() > 1e-3 * np.abs(action).max()


# Element tangents of the default mode at the fixed state of ``_state(step, 1.0)`` (with
# ``running_maximum=0`` on the stress-nucleation card): Frobenius norm of ``Ktangent`` [N/m],
# sum of ``GlobalDiag`` [N/m] and ``d . K d`` [N m] for the random direction scaled to unit
# maximum component. The default-mode kernels are those from before the consistent mode
# existed on this integrator; the law uses the smooth rate factor ``(1 + edot/edot0)^m``,
# which also sets the zero-rate start-of-step value in the stress-nucleation threshold.
_DEFAULT_TANGENT_REFERENCE = {
    "gtn_symmetric": {
        "frobenius": 5.249285014723e09,
        "diagonal_sum": 3.579606151417e10,
        "quadratic_form": 4.324517063766e09,
    },
    "stress_nucleation_symmetric": {
        "frobenius": 4.831457866099e09,
        "diagonal_sum": 3.359336610679e10,
        "quadratic_form": 4.120537504517e09,
    },
}


@pytest.mark.parametrize("key", list(_DEFAULT_TANGENT_REFERENCE))
def test_default_tangent_is_unchanged_and_is_not_the_derivative(tmp_path_factory, key):
    step = _frozen_step(key, tmp_path_factory)
    (integrator,) = step.integrators
    assert integrator._tl_tangent_consistent is False
    assert integrator._tl_Apk1 is None
    stress_nucleation = _BUILDS[key][0]
    u, peeq0, _f0 = _state(step, 1.0, running_maximum=0.0 if stress_nucleation else None)
    _check_flow(step, u, peeq0, 1.0, True)
    direction = _directions(step)["random"]
    direction = direction / np.abs(direction).max()

    step.assemble_tangent(u)
    measured = {
        "frobenius": float(np.linalg.norm(step.sim.Ktangent.to_numpy())),
        "diagonal_sum": float(step.sim.GlobalDiag.to_numpy().sum()),
        "quadratic_form": float(np.sum(direction * step.tangent_action(direction))),
    }
    print("default tangent:", {name: f"{value:.12e}" for name, value in measured.items()})
    for name, value in _DEFAULT_TANGENT_REFERENCE[key].items():
        assert measured[name] == pytest.approx(value, rel=1e-9), name

    errors = hw.directional_errors(step, u, direction, _SIZES)
    print(f"default tangent against central differences: {errors.min():.1e}")
    assert errors.min() > 1e-3, errors

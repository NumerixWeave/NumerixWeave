"""``tl_tangent='consistent'`` assembles the derivative of the corotational TL internal force.

``K(u) v`` from the production store / contraction kernels is compared with central
differences of the production ``Calc_Inner_Force`` over a sweep of perturbation sizes, from
a hand-set accepted state with finite rotation, stretch and a non-coaxial carried stress.
With the local return converged to 1e-13 the error falls as h^2 to a round-off plateau near
1e-10; at the default local tolerance the plateau is the local residual of the return map.
The ``exact`` variant, on the same states, stops at 1e-3 to 1e-2. HEX8, HEX20, Tet4 and
Tet10 are checked against the same band.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SIZES = (1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)  # [m] on 0.01 m elements
_ACTIVE: dict = {}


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
    out = tmp_path_factory.mktemp(key)
    tl_tangent, tolerance = "consistent", 1e-13
    kwargs = {}
    if key in ("hex8_two_materials", "tet10_two_materials"):
        if key == "hex8_two_materials":
            mesh = hw.write_hex8_cube(out / "cube.inp", 2, material_ids=(7, 101))
        else:
            mesh = hw.write_tet_cube(out / "cube.inp", 1, quadratic=True, material_ids=(7, 101))
            kwargs["element_type"] = "tet10"
        kwargs["materials"] = [
            hw.power_law_card(101, sigma0=600.0e6, rate_exponent=0.05),
            hw.power_law_card(7),
        ]
    elif key == "hex20":
        mesh = hw.write_hex20_column(out / "column.inp", 2)
        kwargs["element_type"] = "hex20"
    elif key in ("tet4", "tet10"):
        mesh = hw.write_tet_cube(out / "cube.inp", 1, quadratic=key == "tet10")
        kwargs["element_type"] = key
    else:
        mesh = hw.write_hex8_cube(out / "cube.inp", 2)
        if key == "hex8_production_tolerance":
            tolerance = None
        elif key == "hex8_exact":
            tl_tangent = "exact"
    raw = hw.raw_config(mesh, out, tl_tangent=tl_tangent, **kwargs)
    _ACTIVE["step"] = hw.build(raw, local_tolerance=tolerance)
    _ACTIVE["key"] = key
    return _ACTIVE["step"]


def _state(step, case, dt):
    """Set the accepted state of ``case`` and return the trial displacement.

    The accepted configuration is a rotated, slightly strained cube with nodal noise and a
    carried stress that varies between Gauss points; the trial adds a rotation and a strain
    increment plus nodal noise, so no two Gauss points see the same step.
    """
    rng = np.random.default_rng(7)
    points = step.points
    F_n = hw.rotation([0.2, -0.1, 0.3]) @ (np.eye(3) + 0.02 * rng.standard_normal((3, 3)))
    u0 = hw.affine_displacement(points, F_n) + 2.0e-5 * rng.standard_normal(points.shape)
    gp_shape = step.sim.Stress0.to_numpy().shape
    stress0 = np.array([3.0e8, -1.0e8, 0.5e8, 1.2e8, -0.8e8, 0.6e8]) + 3.0e7 * rng.standard_normal(
        gp_shape
    )
    spin, strain, peeq0 = {
        "elastic_unloading": ([0.004, -0.008, 0.006], 2.0e-4, 0.05),
        "yield_transition": ([0.004, -0.008, 0.006], 8.0e-4, 0.004),
        "plastic_loading": ([0.05, -0.1, 0.075], 6.0e-3, 0.0),
        "plastic_large_rotation": ([0.3, 0.2, -0.4], 2.0e-2, 0.01),
    }[case]
    F = hw.rotation(spin) @ (F_n + strain * rng.standard_normal((3, 3)))
    u = (
        u0
        + hw.affine_displacement(points, F)
        - hw.affine_displacement(points, F_n)
        + 0.1 * strain * hw.SIDE * rng.standard_normal(points.shape)
    )
    step.set_start(u0, stress0, peeq0, dt)
    return u, peeq0


def _directions(step):
    rng = np.random.default_rng(21)
    centred = step.points - step.points.mean(axis=0)
    return {
        "random": rng.standard_normal(step.points.shape),
        "rotation": np.cross([0.3, -1.0, 0.5], centred),
        "shear": np.outer(centred[:, 2], [1.0, 0.4, 0.0]),
    }


def _plastic_fraction(step, u, peeq0):
    step.internal_force(u)
    return float(np.mean(step.sim.PEEQ.to_numpy() > peeq0))


@pytest.mark.parametrize("dt", [1.0e-3, 1.0e-1])
@pytest.mark.parametrize(
    ("case", "fraction"),
    [("elastic_unloading", 0.0), ("plastic_loading", 1.0), ("plastic_large_rotation", 1.0)],
)
def test_hex8_tangent_matches_central_differences(tmp_path_factory, case, fraction, dt):
    step = _frozen_step("hex8", tmp_path_factory)
    u, peeq0 = _state(step, case, dt)
    assert _plastic_fraction(step, u, peeq0) == fraction
    for name, direction in _directions(step).items():
        errors = hw.directional_errors(step, u, direction, _SIZES)
        # Round-off plateau of the central difference (measured 1e-10 to 1e-9).
        assert errors.min() < 5e-9, (name, errors)
        if fraction == 1.0:
            # Second-order truncation while it dominates.
            assert 50.0 < errors[0] / errors[1] < 200.0, (name, errors)
    assert not step.failed()


def test_hex8_tangent_across_the_yield_transition(tmp_path_factory):
    """With elastic and plastic Gauss points mixed, small perturbations stay on their branches."""
    step = _frozen_step("hex8", tmp_path_factory)
    u, peeq0 = _state(step, "yield_transition", 1.0e-3)
    assert 0.1 < _plastic_fraction(step, u, peeq0) < 0.9
    errors = hw.directional_errors(step, u, _directions(step)["random"], _SIZES)
    assert errors[2:].min() < 5e-9, errors


def test_tangent_assembly_reads_the_archive_and_writes_no_state(tmp_path_factory):
    step = _frozen_step("hex8", tmp_path_factory)
    u, _peeq0 = _state(step, "plastic_loading", 1.0e-3)
    direction = _directions(step)["random"]
    names = ("Stress", "PEEQ", "EPrate", "El_Temp")

    step.internal_force(u)
    archive = step.start_state()
    trial = {name: getattr(step.sim, name).to_numpy().copy() for name in names}
    step.assemble_tangent(u)
    action = step.tangent_action(direction)
    for name, value in archive.items():
        np.testing.assert_array_equal(getattr(step.sim, name).to_numpy(), value)
    for name, value in trial.items():
        np.testing.assert_array_equal(getattr(step.sim, name).to_numpy(), value)

    # A residual at another displacement leaves a different trial stress behind; the tangent
    # at ``u`` must not depend on it.
    step.internal_force(u + 1.0e-4 * direction)
    step.assemble_tangent(u)
    # Scatter-add order is not deterministic on CUDA, so the assembled action agrees to
    # round-off rather than bitwise.
    np.testing.assert_allclose(
        step.tangent_action(direction), action, rtol=1.0e-12, atol=1.0e-12 * np.abs(action).max()
    )


def test_exact_variant_is_not_the_derivative_on_the_same_state(tmp_path_factory):
    """The stretch-only variant misses the rotation and midpoint terms by 1e-3 to 1e-2."""
    step = _frozen_step("hex8_exact", tmp_path_factory)
    u, _peeq0 = _state(step, "plastic_loading", 1.0e-3)
    errors = hw.directional_errors(step, u, _directions(step)["random"], _SIZES)
    assert errors.min() > 1e-3, errors


def test_default_local_tolerance_sets_the_error_floor(tmp_path_factory):
    """At the production return-map tolerance (1e-6) the plateau is that local residual."""
    step = _frozen_step("hex8_production_tolerance", tmp_path_factory)
    u, _peeq0 = _state(step, "plastic_loading", 1.0e-3)
    errors = hw.directional_errors(step, u, _directions(step)["random"], _SIZES)
    assert errors.min() < 1e-5, errors


@pytest.mark.parametrize("case", ["elastic_unloading", "plastic_loading"])
@pytest.mark.parametrize("mesh", ["hex8_two_materials", "tet10_two_materials"])
def test_two_material_groups_match_central_differences(tmp_path_factory, mesh, case):
    step = _frozen_step(mesh, tmp_path_factory)
    first, second = step.integrators
    assert first._constit is not second._constit
    # One dP/dF field for the mesh, shared by the groups.
    assert first._tl_Apk1 is second._tl_Apk1
    assert tuple(first._tl_Apk1.shape) == (step.sim.NELM, step.sim.element.nGP)
    u, _peeq0 = _state(step, case, 1.0e-3)
    step.internal_force(u)
    for name, direction in _directions(step).items():
        errors = hw.directional_errors(step, u, direction, _SIZES)
        assert errors.min() < 5e-9, (name, errors)
    if case == "plastic_loading":
        # The two cards flow differently, so a tangent built from one law for both would fail.
        owners = [integrator._group_elem_host for integrator in step.integrators]
        peeq = step.sim.PEEQ.to_numpy()
        means = [float(peeq[ids].mean()) for ids in owners]
        assert abs(means[0] - means[1]) > 0.1 * max(means)


def test_hex20_tangent_matches_central_differences(tmp_path_factory):
    step = _frozen_step("hex20", tmp_path_factory)
    u, peeq0 = _state(step, "plastic_loading", 1.0e-3)
    assert _plastic_fraction(step, u, peeq0) == 1.0
    errors = hw.directional_errors(step, u, _directions(step)["random"], _SIZES)
    assert errors.min() < 5e-9, errors
    assert 50.0 < errors[0] / errors[1] < 200.0, errors


@pytest.mark.parametrize("case", ["plastic_loading", "plastic_large_rotation"])
@pytest.mark.parametrize("element_type", ["tet4", "tet10"])
def test_tetrahedron_tangent_matches_central_differences(tmp_path_factory, element_type, case):
    """Six Kuhn tetrahedra of one cube cell: one Gauss point each (Tet4) or four (Tet10)."""
    step = _frozen_step(element_type, tmp_path_factory)
    u, peeq0 = _state(step, case, 1.0e-3)
    assert _plastic_fraction(step, u, peeq0) == 1.0
    for name, direction in _directions(step).items():
        errors = hw.directional_errors(step, u, direction, _SIZES)
        assert errors.min() < 5e-9, (name, errors)
        assert 50.0 < errors[0] / errors[1] < 200.0, (name, errors)
    assert not step.failed()

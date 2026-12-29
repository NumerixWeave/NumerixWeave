"""The explicit step on meshes that are not stable at the default ``cfl_factor``.

A mesh one element thick has a higher largest frequency than a thick block with the same element
length, so ``dt = cfl_factor h / c`` can lie above ``2 / omega_max``. The strategy measures the
largest stable Courant number ``r`` of the assembled start mesh and steps at
``min(cfl_factor, 0.9 r)``. It measures ``r`` again on the deformed mesh once the elements have
changed shape. The reference is the dense ``M^-1/2 K M^-1/2`` built in numpy from the
element's own Gauss tables and the lumped mass of the run.
"""

from __future__ import annotations

import json
import logging
import math
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from _helpers.parallel_family import _CORNERS, write_mesh
from _helpers.stable_courant_ranks import run_bar, shear_bar, stable_length
from _helpers.stable_courant_reference import SHEARED_MAP, block, scaled_stiffness

from tidist.testing import run_ranks

H = 1.0e-3  # [m] cube edge
E_YOUNG, RHO = 200.0e9, 7850.0
V0 = 1.0e-6  # [m/s]: the motion stays linear
STEPS = 300
CORNER_SIGNS = 2.0 * np.array(_CORNERS) - 1.0
# id -> (element type, integration)
FAMILIES = {
    "hex8": ("hex8", "full"),
    "hex8_one_point": ("hex8", "reduced"),
    "hex20": ("hex20", None),
    "tet4": ("tet4", None),
    "tet10": ("tet10", None),
}


def _strategy(tmp_path, family, nu, cells, *, jitter=0.0, shape=None, scales=(1.0,), restart=None):
    """The strategy of a free elastic block at ``dt: auto`` and the default ``cfl_factor``.

    ``shape`` maps the unit cubes; card ``i`` has ``scales[i]`` times the modulus and
    the density, so all share one wave speed, and element ``e`` has card ``e % len(scales)``.
    """
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    element, integration = FAMILIES[family]
    points, conn = block(element, cells, jitter=jitter, seed=1)
    if shape is not None:
        points = points @ shape
    path = tmp_path / "block.inp"
    write_mesh(path, element, H * points, conn, 0, owners=np.arange(len(conn)) % len(scales))
    mesh = {"file": str(path), "element_type": element}
    if integration is not None:
        mesh["integration"] = integration
    config = SimConfig(
        name="stable_courant",
        mesh=mesh,
        physics={
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            }
        },
        materials=[
            {
                "id": i,
                "regions": [i],
                "type": "Elastic",
                "Elastic": {"E": scale * E_YOUNG, "nu": nu, "rho": scale * RHO},
            }
            for i, scale in enumerate(scales)
        ],
        boundary_conditions={},
        solver={
            "time": {"total": 1.0, "dt": "auto"},
            "mechanical": {"type": "explicit_central_diff"},
        },
        output={"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        optimization={"ti_type": "f64"},
        **({} if restart is None else {"restart": restart}),
    )
    assert config.solver.time.cfl_factor == 0.8
    manager = UnifiedSimManager(config=config)
    # Kept alive with the strategy: it owns the fields.
    manager.strategy._test_manager = manager
    return manager.strategy


def _exact_courant(strategy, nu, scales=1.0, *, displaced=False):
    """``2 / omega_max`` of the assembled free mesh over ``h / c``; ``scales`` may be per element.

    ``displaced``: of the deformed mesh, ``h`` being its smallest element length.
    """
    sim = strategy._sim
    young = E_YOUNG * np.asarray(scales)
    lame = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    A = scaled_stiffness(
        sim.position.to_numpy(),
        sim.ICON.to_numpy(),
        sim.element.dN_qp.to_numpy(),
        sim.element.GPs.to_numpy()[:, 3],
        sim.Mass.to_numpy(),
        lame,
        young / (2.0 * (1.0 + nu)),
        deformed=sim.position.to_numpy() + sim.Displacement.to_numpy() if displaced else None,
    )
    unit = strategy._compute_cfl_dt() / strategy._cfl_factor
    if displaced:
        unit *= strategy._min_current_dilatational_length(sim, displaced=True) / strategy._cfl_h0
    return 2.0 / math.sqrt(np.linalg.eigvalsh(A)[-1]) / unit


def _shake(strategy, steps):
    """Largest nodal speed of each step from small random velocities; stops at 1e6 ``V0``."""
    sim = strategy._sim
    velocity = V0 * np.random.default_rng(5).uniform(-1.0, 1.0, sim.position.to_numpy().shape)
    sim.Velocity.from_numpy(velocity)
    speeds = []
    for step in range(steps):
        strategy._step_count = step
        strategy._time = strategy._step().time
        speeds.append(float(np.abs(sim.Velocity.to_numpy()).max()))
        if not speeds[-1] < 1e6 * V0:
            break
    return np.array(speeds)


@pytest.mark.parametrize("nu", [0.3, 0.45])
@pytest.mark.parametrize("family", FAMILIES)
def test_thin_bar_is_stable_at_the_default_factor(
    fresh_taichi_cpu_runtime_per_test, tmp_path, family, nu
):
    """A free bar one element wide keeps the speed of a random start over 300 steps."""
    strategy = _strategy(tmp_path, family, nu, (1, 1, 4))
    strategy.initialize()
    exact = _exact_courant(strategy, nu)
    courant = strategy._stable_courant
    assert 0.97 * exact <= courant <= exact
    unit = strategy._compute_cfl_dt() / 0.8
    assert strategy._dt_base == pytest.approx(min(0.8, 0.9 * courant) * unit, rel=1e-12)
    if family.startswith("hex8"):
        assert strategy._dt_base < 0.95 * 0.8 * unit
    speeds = _shake(strategy, STEPS)
    assert len(speeds) == STEPS
    assert speeds.max() < 10.0 * V0


@pytest.mark.parametrize("family", FAMILIES)
def test_limit_of_a_distorted_block(fresh_taichi_cpu_runtime_per_test, tmp_path, family):
    strategy = _strategy(tmp_path, family, 0.45, (2, 1, 2), jitter=0.12)
    strategy.initialize()
    exact = _exact_courant(strategy, 0.45)
    assert 0.97 * exact <= strategy._stable_courant <= exact


def test_cards_in_alternating_elements(fresh_taichi_cpu_runtime_per_test, tmp_path):
    """Every element takes the moduli of its own card, whatever the order of the elements.

    The domains group the elements by card, so their ranges are not rows of the connectivity.
    """
    scales = (1.0, 0.25)
    strategy = _strategy(tmp_path, "hex8", 0.3, (1, 1, 6), scales=scales)
    strategy.initialize()
    exact = _exact_courant(strategy, 0.3, np.resize(scales, 6))
    assert 0.97 * exact <= strategy._stable_courant <= exact
    # Moduli given to the wrong elements are seen: the first three stiff, the others soft.
    assert _exact_courant(strategy, 0.3, np.repeat(scales, 3)) < 0.95 * exact


def _single_element_courant(strategy, nu):
    """``2 / omega_max`` of the first element of the mesh, free and alone, over ``h / c``."""
    sim = strategy._sim
    row = sim.ICON.to_numpy()[0]
    points = sim.position.to_numpy()[row]
    dN, gauss = sim.element.dN_qp.to_numpy(), sim.element.GPs.to_numpy()
    N = np.prod(1.0 + CORNER_SIGNS * gauss[:, None, :3], axis=2) / 8.0
    volume = gauss[:, 3] * np.abs(np.linalg.det(np.einsum("ai,gaj->gij", points, dN)))
    mass = volume @ N**2
    mass *= RHO * volume.sum() / mass.sum()
    lame = E_YOUNG * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    A = scaled_stiffness(
        points, np.arange(8)[None], dN, gauss[:, 3], mass, lame, E_YOUNG / (2.0 * (1.0 + nu))
    )
    unit = strategy._compute_cfl_dt() / strategy._cfl_factor
    return 2.0 / math.sqrt(np.linalg.eigvalsh(A)[-1]) / unit


def test_sheared_elements_lower_the_single_element_limit(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """A sheared parallelepiped allows less than the cube, with erosion and in the fallback."""
    from tifem.Sim_managers.strategies import _stable_courant

    strategy = _strategy(tmp_path, "hex8", 0.3, (3, 3, 3), shape=SHEARED_MAP)
    strategy.initialize()
    dt_cfl = strategy._compute_cfl_dt()
    single = _single_element_courant(strategy, 0.3)
    assert single == pytest.approx(0.6412, abs=1e-4)
    assert strategy._stable_courant > 1.1 * single
    integrator = strategy._erosion_assembly()
    monkeypatch.setattr(
        strategy, "_erosion_assembly", lambda: SimpleNamespace(_erosion=True, eroded=None)
    )
    assert (1.0 - 1e-3) * single <= strategy._compute_stable_courant(dt_cfl) <= single * (1 + 1e-12)
    monkeypatch.setattr(strategy, "_erosion_assembly", lambda: integrator)
    monkeypatch.setattr(_stable_courant, "_device_room_for", lambda n_bytes: False)
    assert (1.0 - 1e-3) * single <= strategy._compute_stable_courant(dt_cfl) <= single * (1 + 1e-12)
    # Moduli that cannot be read: the elements allow 0.6 at any Poisson ratio, the cube less.
    monkeypatch.setattr(_stable_courant, "pristine_isotropic_moduli", lambda *args: None)
    unknown = strategy._compute_stable_courant(dt_cfl)
    assert unknown == pytest.approx(math.sqrt(1.0 / 3.0), rel=1e-12)


@pytest.mark.parametrize("family", FAMILIES)
def test_element_bound_of_every_type(fresh_taichi_cpu_runtime_per_test, tmp_path, family):
    """The bound of the elements against the largest dense element eigenvalue."""
    from tifem.Sim_managers.strategies import _stable_courant

    strategy = _strategy(tmp_path, family, 0.3, (1, 1, 1), jitter=0.1)
    strategy.initialize()
    sim = strategy._sim
    bound = _stable_courant.element_eigenvalue_bound(sim, strategy._pristine_card_moduli())
    # The mass of a hexahedral mesh of one element is that element's own.
    exact = _exact_courant(strategy, 0.3)
    courant = 2.0 / math.sqrt(bound) / (strategy._compute_cfl_dt() / strategy._cfl_factor)
    if family.startswith("hex"):
        assert 0.97 * exact <= courant <= exact * (1.0 + 1e-12)
    else:
        # Six tetrahedra: no assembled frequency exceeds that of an element.
        assert 0.5 * exact < courant <= exact * (1.0 + 1e-12)


@pytest.mark.parametrize("nu", [0.3, 0.45])
def test_single_cube_diverges_at_the_default_factor(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch, nu
):
    """Without the measured limit the same steps blow up, so the test above can fail."""
    strategy = _strategy(tmp_path, "hex8", nu, (1, 1, 1))
    monkeypatch.setattr(strategy, "_compute_stable_courant", lambda dt: math.inf)
    strategy.initialize()
    speeds = _shake(strategy, 100)
    assert len(speeds) < 100
    assert speeds[-1] > 1e5 * V0


def test_thick_block_keeps_its_step_and_the_fallbacks_take_one_element(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch, caplog
):
    from tifem.Sim_managers.strategies import _stable_courant

    strategy = _strategy(tmp_path, "hex8", 0.3, (3, 3, 3))
    strategy.initialize()
    dt_cfl = strategy._compute_cfl_dt()
    assert strategy._stable_courant > 0.9
    assert strategy._dt_base == dt_cfl
    # One free cube: its dilatation, sqrt((1 - nu) / (1 + nu)).
    single = math.sqrt(0.7 / 1.3)
    integrator = strategy._erosion_assembly()
    # Erosion may leave single elements.
    monkeypatch.setattr(
        strategy, "_erosion_assembly", lambda: SimpleNamespace(_erosion=True, eroded=None)
    )
    assert strategy._compute_stable_courant(dt_cfl) == pytest.approx(single, rel=1e-6)
    # Hourglass control brings its own element bound.
    monkeypatch.setattr(
        strategy, "_erosion_assembly", lambda: SimpleNamespace(_hourglass_control=True)
    )
    assert strategy._compute_stable_courant(dt_cfl) == math.inf
    # No room for the work vectors.
    monkeypatch.setattr(strategy, "_erosion_assembly", lambda: integrator)
    monkeypatch.setattr(_stable_courant, "_device_room_for", lambda n_bytes: False)
    with caplog.at_level(logging.WARNING):
        assert strategy._compute_stable_courant(dt_cfl) == pytest.approx(single, rel=1e-6)
    assert "could not be estimated" in caplog.text


def test_flattened_cube_is_cut_before_its_limit(fresh_taichi_cpu_runtime_per_test, tmp_path):
    """The deformed-mesh check cuts at 0.97 of the stable Courant number, not at 0.9."""
    strategy = _strategy(tmp_path, "hex8", 0.3, (1, 1, 1))
    strategy.initialize()
    assert strategy._stable_courant == 375 / 512  # 0.7338 rounded down
    dt0 = strategy._dt_base
    sim = strategy._sim
    x = sim.position.to_numpy()
    for height, cut in ((0.94, False), (0.92, True)):
        u = np.zeros_like(x)
        u[:, 2] = (height - 1.0) * x[:, 2]
        sim.Displacement.from_numpy(u)
        strategy._step_count = 10
        strategy._refresh_deformed_cfl()
        expected = height * dt0 if cut else dt0
        assert strategy._dt_base == pytest.approx(expected, rel=1e-12)


def test_limiting_element_on_the_other_rank(tmp_path):
    """Two ranks step as the serial run although the elements that limit the step are on one.

    Rank 0's elements alone would allow a step 1.7 times that of the bar, and its shortest
    element is half as long again, so a rank that used its own estimate or its own length would
    step differently.
    """
    (serial,) = run_ranks(1, run_bar, tmp_path, ti_init_kwargs={"default_fp": ti.f64}, timeout=600)
    pieces = run_ranks(2, run_bar, tmp_path, ti_init_kwargs={"default_fp": ti.f64}, timeout=600)
    assert [p["elements"] for p in pieces] == [[0, 1], [2, 3]]
    whole = stable_length([0, 1, 2, 3], 0.29)
    assert stable_length(pieces[0]["elements"], 0.29) > 1.6 * whole
    assert stable_length(pieces[1]["elements"], 0.29) == pytest.approx(whole, rel=5e-3)
    # V / A_max: the frustum 2 -> 1.5 of length 2 on rank 0, the unit cube on rank 1.
    assert [p["own length"] for p in pieces] == pytest.approx([37.0 / 24.0, 1.0])
    assert serial["own length"] == pytest.approx(1.0)
    # The shortest element has length 1, so ``whole`` is the bar's stable Courant number; at
    # 0.8544 it lowers cfl_factor 0.8.
    assert serial["courant"] == math.floor(whole * 512) / 512
    assert 0.9 * serial["courant"] < 0.8
    speed = math.sqrt(1.2e8 * 0.71 / (1.29 * 0.42 * 2700.0))
    assert serial["dts"][0] == pytest.approx(0.9 * serial["courant"] / speed, rel=1e-10)
    scale = np.abs(serial["displacement"]).max()
    assert scale > 0.0
    assert pieces[0]["products"] == pieces[1]["products"] > 0
    # The stiffest element, the unit cube, is on rank 1 only.
    assert serial["element bound"] == pytest.approx(
        (2.0 * speed / stable_length([3], 0.29)) ** 2, rel=1e-3
    )
    assert [p["element bound"] for p in pieces] == pytest.approx([serial["element bound"]] * 2)
    for piece in pieces:
        assert piece["courant"] == serial["courant"]
        assert piece["dts"] == serial["dts"]
        np.testing.assert_allclose(
            piece["displacement"], serial["displacement"][piece["nodes"]], atol=1e-10 * scale
        )


# ---------------------------------------------------------------------------
# The deformed mesh
# ---------------------------------------------------------------------------
FLAT = np.diag([1.0, 1.0, 0.5])


def _deform(strategy, F, check):
    """Put the affine map ``F`` on the mesh and run deformed-mesh check number ``check``."""
    sim = strategy._sim
    x = sim.position.to_numpy()
    sim.Displacement.from_numpy(x @ (np.asarray(F) - np.eye(3)).T)
    strategy._step_count = 10 * check
    strategy._refresh_deformed_cfl()


def _running_courant(strategy):
    """``dt c / h`` with the smallest element length ``h`` of the deformed mesh."""
    h = strategy._min_current_dilatational_length(strategy._sim, displaced=True)
    unit = strategy._compute_cfl_dt() / strategy._cfl_factor * h / strategy._cfl_h0
    return strategy._dt_base / unit


@pytest.mark.parametrize(
    ("cells", "stale"), [((1, 1, 6), 1.16), ((4, 4, 1), 1.03)], ids=["bar", "plate"]
)
def test_flat_elements_squeezed_into_cubes(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch, cells, stale
):
    """Bricks of height 0.5 whose sides shrink from 1 to 0.5 at ``nu = 0.45``.

    The element length stays 0.5, so the value of the start mesh leaves the step where it was, 16
    (3) percent above the dense limit in the end. The measured one stays below 0.97 of it.
    """
    strategy = _strategy(tmp_path, "hex8", 0.45, cells, shape=FLAT)
    strategy.initialize()
    dt0 = strategy._dt_base
    unit = strategy._compute_cfl_dt() / 0.8
    measured = []
    remeasure = strategy._remeasure_stable_courant

    def record(*args):
        remeasure(*args)
        measured.append((strategy._shape_courant, _exact_courant(strategy, 0.45, displaced=True)))

    monkeypatch.setattr(strategy, "_remeasure_stable_courant", record)
    for check, side in enumerate(np.linspace(1.0, 0.5, 26), start=1):
        _deform(strategy, np.diag([side, side, 1.0]), check)
        exact = _exact_courant(strategy, 0.45, displaced=True)
        assert _running_courant(strategy) <= 0.98 * exact
    # The step at the value of the start mesh, on the cubes.
    assert dt0 / unit > stale * exact
    assert strategy._dt_base < 0.95 * dt0
    assert 3 <= len(measured) <= 10
    for value, reference in measured:
        assert 0.97 * reference <= value <= reference


@pytest.mark.parametrize("family", FAMILIES)
def test_measurement_on_a_deformed_mesh_of_every_type(
    fresh_taichi_cpu_runtime_per_test, tmp_path, family
):
    """A sheared, distorted block: the new value against the dense one, ``Force`` untouched."""
    strategy = _strategy(tmp_path, family, 0.3, (2, 1, 2), jitter=0.1)
    strategy.initialize()
    sim = strategy._sim
    force = np.random.default_rng(3).normal(size=sim.Force.to_numpy().shape)
    sim.Force.from_numpy(force)
    F = np.array([[1.1, 0.9, 0.0], [0.0, 0.8, 0.5], [0.0, 0.0, 0.7]])
    # A quadratic part, so that the elements deform differently.
    x = sim.position.to_numpy()
    u = x @ (F - np.eye(3)).T + 0.05 / H * x[:, [1, 2, 0]] ** 2
    sim.Displacement.from_numpy(u)
    products = strategy._stable_courant_products
    h = strategy._min_current_dilatational_length(sim, displaced=True)
    unit = strategy._compute_cfl_dt() / strategy._cfl_factor * h / strategy._cfl_h0
    strategy._remeasure_stable_courant(unit, h)
    exact = _exact_courant(strategy, 0.3, displaced=True)
    assert 0.97 * exact <= strategy._shape_courant <= exact
    assert strategy._stable_courant == min(strategy._start_stable_courant, strategy._shape_courant)
    assert strategy._stable_courant_products > products
    np.testing.assert_array_equal(sim.Force.to_numpy(), force)
    # The mesh is now the reference of the shapes, and the vectors serve the next measurement.
    assert strategy._element_shape_change(h) == pytest.approx(1.0, abs=1e-9)
    vectors = strategy._lanczos_vectors
    value = strategy._shape_courant
    strategy._remeasure_stable_courant(unit, h)
    assert strategy._lanczos_vectors is vectors
    assert strategy._shape_courant == value


@pytest.mark.parametrize("family", FAMILIES)
def test_shape_change_against_singular_values(fresh_taichi_cpu_runtime_per_test, tmp_path, family):
    """The device value against numpy, from the start mesh and from a later reference."""
    strategy = _strategy(tmp_path, family, 0.3, (2, 2, 1), jitter=0.1)
    strategy.initialize()
    sim = strategy._sim
    x, conn = sim.position.to_numpy(), sim.ICON.to_numpy()
    dN = sim.element.dN_qp.to_numpy()
    if family == "hex8_one_point":
        assert dN.shape[0] == 1
        # The 2x2x2 rule of the fully integrated element, in the node order of the mesh.
        g = CORNER_SIGNS / math.sqrt(3.0)
        factors = 1.0 + CORNER_SIGNS * g[:, None, :]
        dN = np.stack(
            [CORNER_SIGNS[:, k] * np.delete(factors, k, 2).prod(2) / 8.0 for k in range(3)], 2
        )
    rng = np.random.default_rng(2)

    def stretches(before, after):
        J0, J1 = (np.einsum("eai,gaj->egij", p[conn], dN) for p in (before, after))
        return np.linalg.svd(J1 @ np.linalg.inv(J0), compute_uv=False)

    first = x + 0.05 * H * rng.uniform(-1.0, 1.0, x.shape)
    second = first @ np.array([[1.3, 0.4, 0.0], [0.0, 0.9, 0.2], [0.0, 0.0, 0.7]])
    second += 0.03 * H * rng.uniform(-1.0, 1.0, x.shape)
    sim.Displacement.from_numpy(first - x)
    for before, after in ((x, first), (first, second)):
        sim.Displacement.from_numpy(after - x)
        s = stretches(before, after)
        for scale in (0.1, 1.5):
            expected = np.maximum(s[..., 0], scale) / s[..., 2]
            found = strategy._element_shape_change(scale * strategy._shape_length)
            assert found == pytest.approx(expected.max(), rel=1e-9)
        h = strategy._min_current_dilatational_length(sim, displaced=True)
        strategy._remeasure_stable_courant(1.0, h)


def test_rigid_motion_and_scaling_are_not_measured(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    strategy = _strategy(tmp_path, "hex8", 0.45, (1, 1, 4), jitter=0.1)
    strategy.initialize()
    dt0 = strategy._dt_base

    def refuse(*args):
        raise AssertionError("measured again")

    monkeypatch.setattr(strategy, "_remeasure_stable_courant", refuse)
    axis = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    cross = np.cross(np.eye(3), axis)
    for check, angle in enumerate(np.linspace(0.0, 3.0, 7), start=1):
        rotation = np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross
        _deform(strategy, rotation, check)
        assert strategy._dt_base == dt0
    for check, size in enumerate(np.linspace(1.0, 0.4, 31), start=8):
        _deform(strategy, size * rotation, check)
        assert _running_courant(strategy) <= 0.97 * strategy._stable_courant * (1 + 1e-12)
    assert strategy._dt_base < 0.5 * dt0
    assert strategy._stable_courant == strategy._start_stable_courant


def _states(strategy, steps):
    """The nodal state of a short run, bit for bit."""
    _shake(strategy, steps)
    sim = strategy._sim
    names = ("Displacement", "Velocity", "Acceleration", "Force", "Stress")
    return {name: getattr(sim, name).to_numpy() for name in names} | {"dt": strategy._dt_base}


def test_a_measurement_changes_no_state(fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch):
    """The same run without the check, with a check that never measures, and measured each time.

    On a thick block at ``nu = 0.3`` the measured value does not limit the step, so all three
    must agree bit for bit. The second one shows that a run without a measurement is unchanged.
    One thread, so that the force assembly adds in the same order each time.
    """
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu, cpu_max_num_threads=1)
    runs, products = {}, {}
    for case in ("no check", "check", "always"):
        directory = tmp_path / case.replace(" ", "_")
        directory.mkdir()
        strategy = _strategy(directory, "hex8", 0.3, (3, 3, 3))
        strategy.initialize()
        if case == "no check":
            monkeypatch.setattr(strategy, "_follow_element_shape", lambda h, step: False)
        elif case == "always":
            monkeypatch.setattr(strategy, "_element_shape_change", lambda h: 10.0)
        start = strategy._stable_courant_products
        runs[case] = _states(strategy, 41)
        products[case] = strategy._stable_courant_products - start
        assert (strategy._shape_reference is not None) == (case == "always")
        assert (strategy._lanczos_vectors is not None) == (case == "always")
    assert products["no check"] == products["check"] == 0
    assert products["always"] >= 4 * 30
    for case in ("check", "always"):
        for name, reference in runs["no check"].items():
            np.testing.assert_array_equal(runs[case][name], reference, err_msg=f"{case} {name}")


def test_erosion_bounds_the_live_elements_of_the_deformed_mesh(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """With erosion the live elements are bounded one by one; a deleted one does not count."""
    strategy = _strategy(tmp_path, "hex8", 0.3, (1, 1, 3))
    strategy.initialize()
    sim = strategy._sim
    eroded = ti.field(ti.i8, shape=3)
    latch = SimpleNamespace(_erosion=True, _ero_pressure_only=False, eroded=eroded)
    monkeypatch.setattr(strategy, "_erosion_assembly", lambda: latch)
    # The layers have the heights 1, 1 and, sheared by 1.5, 1.
    x = sim.position.to_numpy()
    u = np.zeros_like(x)
    u[x[:, 2] > 2.5 * H, 0] = 1.5 * H
    sim.Displacement.from_numpy(u)
    products = strategy._stable_courant_products
    values, changes = [], []
    last = int(np.argmax(x[sim.ICON.to_numpy()].mean(axis=1)[:, 2]))
    for state in (0, 1):
        eroded[last] = state
        h = strategy._min_current_dilatational_length(sim, displaced=True)
        unit = strategy._cfl_dt_mech0 / strategy._cfl_start_courant * h / strategy._cfl_h0
        changes.append(strategy._element_shape_change(h))
        values.append(
            strategy._free_element_courant(unit, strategy._start_card_moduli, displaced=True)
        )
        eroded_only = values[-1] * unit
        # Every arrangement of the live elements stays below the bound of single ones.
        rows = sim.ICON.to_numpy()[[e for e in range(3) if not eroded[e]]]
        assert eroded_only <= _live_limit(strategy, rows, 0.3) * (1.0 + 1e-12)
    assert changes[0] > 1.5
    assert changes[1] == pytest.approx(1.0, abs=1e-9)
    assert values[1] == pytest.approx(math.sqrt(0.7 / 1.3), rel=1e-6)
    strategy._remeasure_stable_courant(unit, h)
    assert strategy._stable_courant == values[1]
    # Neither the matrix products nor their vectors are needed.
    assert strategy._stable_courant_products == products
    assert strategy._lanczos_vectors is None


def _live_limit(strategy, rows, nu):
    """``2 / omega_max`` [s] of the elements ``rows`` on the deformed mesh, each with its mass."""
    sim = strategy._sim
    points = sim.position.to_numpy()
    now = points + sim.Displacement.to_numpy()
    nodes, local = np.unique(rows, return_inverse=True)
    local = local.reshape(rows.shape)
    # Unit cubes at the start: an eighth of the element's mass on each node.
    mass = np.bincount(local.ravel(), minlength=len(nodes)) * RHO * H**3 / 8.0
    lame = E_YOUNG * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    A = scaled_stiffness(
        points[nodes],
        local,
        sim.element.dN_qp.to_numpy(),
        sim.element.GPs.to_numpy()[:, 3],
        mass,
        lame,
        E_YOUNG / (2.0 * (1.0 + nu)),
        deformed=now[nodes],
    )
    return 2.0 / math.sqrt(np.linalg.eigvalsh(A)[-1])


def test_no_room_on_the_deformed_mesh(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch, caplog
):
    """Without device memory the single elements bound the step, at every check, warned once."""
    from tifem.Sim_managers.strategies import _stable_courant

    strategy = _strategy(tmp_path, "hex8", 0.45, (1, 1, 4), shape=FLAT)
    strategy.initialize()
    monkeypatch.setattr(_stable_courant, "_device_room_for", lambda n_bytes: False)
    with caplog.at_level(logging.WARNING):
        for check, side in enumerate(np.linspace(1.0, 0.5, 26), start=1):
            _deform(strategy, np.diag([side, side, 1.0]), check)
            assert _running_courant(strategy) <= _exact_courant(strategy, 0.45, displaced=True)
    assert caplog.text.count("deformed mesh could not be estimated") == 1
    assert strategy._stable_courant == pytest.approx(math.sqrt(0.55 / 1.45), rel=1e-6)
    assert strategy._shape_reference is None
    assert strategy._shape_courant == strategy._start_stable_courant
    # Back at the start shape nothing is left to measure.
    monkeypatch.setattr(strategy, "_remeasure_stable_courant", None)
    _deform(strategy, np.eye(3), 27)


@pytest.mark.parametrize("old_checkpoint", [False, True])
def test_restart_continues_the_measurements(
    fresh_taichi_cpu_runtime_per_test, tmp_path, old_checkpoint
):
    """The restarted run measures at the same checks and gets the same values, bit for bit.

    A checkpoint from before the measurements on deformed meshes restarts from the value and the
    shapes of the start mesh, so its next check measures.
    """
    directory = tmp_path / "checkpoints"
    first = _strategy(
        tmp_path,
        "hex8",
        0.45,
        (1, 1, 6),
        shape=FLAT,
        restart={"checkpoint_frequency": 1, "checkpoint_directory": str(directory)},
    )
    first.initialize()
    sides = np.linspace(1.0, 0.5, 26)
    maps = [np.diag([side, side, 1.0]) for side in sides]
    for check in range(1, 17):
        _deform(first, maps[check - 1], check)
    assert first._shape_reference is not None
    assert first._shape_courant < first._start_stable_courant
    # The last check before the checkpoint did not measure: the reference is an older mesh.
    assert first._element_shape_change(first._shape_length) > 1.01
    first._checkpoint_save(160)
    path = directory / "step_00000160"
    if old_checkpoint:
        metadata = json.loads((path / "metadata.json").read_text())
        for name in ("_stable_courant", "_shape_courant", "_shape_length"):
            del metadata["controls"][name]
        del metadata["control_names"]
        (path / "metadata.json").write_text(json.dumps(metadata))
        with np.load(path / "fields.npz") as data:
            arrays = {name: data[name] for name in data.files}
        del arrays["stable_courant_displacement"]
        np.savez_compressed(path / "fields.npz", **arrays)
    (tmp_path / "second").mkdir()
    second = _strategy(
        tmp_path / "second",
        "hex8",
        0.45,
        (1, 1, 6),
        shape=FLAT,
        restart={
            "restart_from": str(directory),
            "checkpoint_directory": str(tmp_path / "other"),
        },
    )
    second.initialize()
    second._checkpoint_load()

    def controls(strategy):
        names = ("_dt_base", "_stable_courant", "_shape_courant", "_shape_length")
        return [getattr(strategy, name) for name in names]

    if old_checkpoint:
        assert second._shape_reference is None
        assert second._stable_courant == second._start_stable_courant
        assert second._dt_base == first._dt_base
        products = second._stable_courant_products
        _deform(second, maps[16], 17)
        assert second._stable_courant_products > products
        assert _running_courant(second) <= _exact_courant(second, 0.45, displaced=True)
        return
    assert controls(second) == controls(first)
    np.testing.assert_array_equal(
        second._shape_reference.to_numpy(), first._shape_reference.to_numpy()
    )
    for check in range(17, 27):
        for strategy in (first, second):
            _deform(strategy, maps[check - 1], check)
        assert controls(second) == controls(first)
    assert first._stable_courant < 0.8


def test_two_ranks_measure_the_sheared_bar_as_the_serial_run(tmp_path):
    """The check between two steps: one decision and one value on every rank."""
    shear = 0.8
    options = {"ti_init_kwargs": {"default_fp": ti.f64}, "timeout": 600}
    (serial,) = run_ranks(1, shear_bar, tmp_path, shear, **options)
    pieces = run_ranks(2, shear_bar, tmp_path, shear, **options)
    assert serial["measured"]
    assert serial["products"] > serial["start"][1]
    # Simple shear by g has the largest and smallest stretch s and 1 / s, s - 1 / s = g.
    stretch = (shear + math.sqrt(shear**2 + 4.0)) / 2.0
    assert serial["change"] == pytest.approx(stretch**2, rel=1e-9)
    exact = stable_length([0, 1, 2, 3], 0.29, shear) / serial["h"]
    assert 0.97 * exact <= serial["courants"][0] <= exact
    assert serial["force kept"]
    for piece in pieces:
        assert piece["measured"]
        assert piece["force kept"]
        assert piece["courants"] == serial["courants"]
        assert piece["change"] == pytest.approx(serial["change"], rel=1e-12)
        assert piece["dt"] == pytest.approx(serial["dt"], rel=1e-12)
    assert pieces[0]["dt"] == pieces[1]["dt"]
    assert pieces[0]["products"] == pieces[1]["products"]

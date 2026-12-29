"""ExplicitDynamicStrategy CFL dt: pristine-property limit, rescaled on the deformed TL mesh.

The small-strain route keeps the initial dt; the total-Lagrangian route drops it to the
deformed-mesh P-wave limit once the running dt reaches a Courant number of 0.9 on the smallest
current element length. The viscous-damage limit keeps its reference value.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tifem.Sim_managers.strategies.base import ExplicitDtCollapse
from tifem.Sim_managers.strategies.explicit_dynamic import (
    ExplicitDynamicStrategy,
)


def _make_config(
    *,
    total: float = 1.0,
    dt: float | str = "auto",
    n_steps: int | None = None,
    cfl_factor: float = 0.8,
) -> SimpleNamespace:
    """Build config namespace for explicit dynamic strategy."""
    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=total,
                dt=dt,
                n_steps=n_steps,
                cfl_factor=cfl_factor,
                adaptive=False,
            ),
            mechanical=SimpleNamespace(
                type="explicit_central_diff",
            ),
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(
                enabled=True,
                analysis_type="explicit_dynamic",
            ),
            damage=SimpleNamespace(model="phase_field", enabled=True),
            thermal=None,
        ),
        output=SimpleNamespace(
            directory="/tmp/test_cfl",
            frequency=100,
            fields=["displacement", "velocity"],
            format="npy",
        ),
    )


def _make_sim(
    *,
    dim: int = 3,
    n_nodes: int = 8,
    h_min: float = 0.01,
) -> MagicMock:
    """Create mock sim for explicit dynamics."""
    sim = MagicMock()
    sim.h_min = h_min

    # Remove auto-generated compute_dt_CFL so we use the fallback path
    del sim.compute_dt_CFL

    # Displacement, velocity, acceleration
    for name in ["Displacement", "Displacement0"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    for name in ["Velocity", "Velocity0"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    acc_field = MagicMock()
    acc_field.to_numpy.return_value = np.zeros((n_nodes, dim))
    sim.Acceleration = acc_field

    # Force, Mass
    force_field = MagicMock()
    force_field.to_numpy.return_value = np.zeros((n_nodes, dim))
    force_field.fill = MagicMock()
    sim.Force = force_field

    mass_field = MagicMock()
    mass_field.to_numpy.return_value = np.ones(n_nodes) * 1.0
    sim.Mass = mass_field

    # Stress, Strain
    for name in ["Stress", "Strain"]:
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)

    # Mock swap kernel
    sim.Swap = MagicMock()

    return sim


def _make_components(
    sim: MagicMock,
    *,
    E: float = 210000.0,
    nu: float = 0.3,
    rho: float = 7850.0,
) -> SimpleNamespace:
    """Build components with material properties."""
    mech_op = MagicMock()
    mech_op.sim = sim
    mech_op.compute_lumped_mass.return_value = np.ones(sim.Displacement.to_numpy().size)
    mech_op.integrator = MagicMock()

    return SimpleNamespace(
        fe_operators={"mechanical": mech_op},
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(),
        materials={
            0: SimpleNamespace(E=E, nu=nu, rho=rho),
        },
    )


def _expected_cfl_dt(
    E: float = 210000.0,
    nu: float = 0.3,
    rho: float = 7850.0,
    h_min: float = 0.01,
    cfl_factor: float = 0.8,
) -> float:
    """Compute expected CFL dt analytically from pristine properties."""
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    c_p = math.sqrt((lam + 2 * mu) / rho)
    return cfl_factor * h_min / c_p


def _init_strategy(config, sim, components):
    """Create and initialize an ExplicitDynamicStrategy."""
    strategy = ExplicitDynamicStrategy(config, components)
    strategy.initialize()
    return strategy


@pytest.mark.parametrize(
    ("E", "nu", "rho", "cfl_factor"),
    [
        (210000.0, 0.3, 7850.0, 0.8),
        (210000.0, 0.3, 7850.0, 0.5),
        (70000.0, 0.33, 2700.0, 0.8),
        (400000.0, 0.28, 19300.0, 0.95),
    ],
)
def test_fallback_cfl_dt_is_factor_h_over_p_wave_speed(E, nu, rho, cfl_factor):
    sim = _make_sim(h_min=0.01)
    strategy = _init_strategy(
        _make_config(cfl_factor=cfl_factor), sim, _make_components(sim, E=E, nu=nu, rho=rho)
    )
    expected = _expected_cfl_dt(E=E, nu=nu, rho=rho, h_min=0.01, cfl_factor=cfl_factor)
    assert strategy._compute_cfl_dt() == pytest.approx(expected, rel=1e-10)


def test_sim_cfl_used_directly_without_reading_damage():
    sim = _make_sim()
    sim.compute_dt_CFL = MagicMock(return_value=5.0e-8)
    damage_field = MagicMock()
    damage_field.to_numpy.return_value = np.ones(8) * 0.5
    sim.Damage = damage_field
    strategy = _init_strategy(_make_config(), sim, _make_components(sim))

    assert strategy._compute_cfl_dt() == pytest.approx(5.0e-8, rel=1e-10)
    damage_field.to_numpy.assert_not_called()


@pytest.mark.parametrize("config_dt", ["auto", 1e-10, 1.0])
def test_initial_dt_is_min_of_config_and_cfl(config_dt):
    sim = _make_sim()
    strategy = _init_strategy(_make_config(dt=config_dt), sim, _make_components(sim))
    cfl = _expected_cfl_dt()
    expected = cfl if config_dt == "auto" else min(config_dt, cfl)
    assert strategy._dt == pytest.approx(expected, rel=1e-10)


def test_dt_constant_and_damage_never_read_while_stepping():
    sim = _make_sim()
    damage_field = MagicMock()
    damage_field.to_numpy.return_value = np.zeros(8)
    sim.Damage = damage_field
    strategy = _init_strategy(_make_config(), sim, _make_components(sim))
    dt_initial = strategy._dt
    damage_field.to_numpy.reset_mock()

    for _ in range(20):
        strategy._step()
        assert strategy._dt == pytest.approx(dt_initial, rel=1e-15)
    damage_field.to_numpy.assert_not_called()


def test_initialize_without_a_material_wave_speed_is_a_config_error():
    sim = _make_sim()
    comp = _make_components(sim)
    comp.materials = {}
    with pytest.raises(ValueError, match="no material card owning elements"):
        _init_strategy(_make_config(), sim, comp)

    comp.materials = {0: SimpleNamespace(E=210000.0, nu=0.3)}
    with pytest.raises(ValueError, match=r"material card id=0 .*positive density"):
        _init_strategy(_make_config(), sim, comp)


# ---------------------------------------------------------------------------
# Deformed-mesh CFL (total Lagrangian)
# ---------------------------------------------------------------------------
_EDGE = 1.0e-3  # cube edge [m]
_CUBE = (
    np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    * _EDGE
)


def _cube_strategy(formulation: str, dt_damage: float | None = None):
    """One HEX8 cube (no ``sim.h_min``), dt_mech = dt_base = 1 us, live displacement array."""
    u = np.zeros((8, 3))
    sim = SimpleNamespace(
        position=SimpleNamespace(to_numpy=lambda: _CUBE.copy()),
        ICON=SimpleNamespace(to_numpy=lambda: np.arange(8)[None, :]),
        Displacement=SimpleNamespace(to_numpy=lambda: u.copy()),
    )
    config = _make_config()
    config.physics.mechanics.formulation = formulation
    comp = _make_components(MagicMock())
    strategy = ExplicitDynamicStrategy(config, comp)
    strategy._mech_op = comp.fe_operators["mechanical"]
    strategy._sim = sim
    strategy._dt_base = 1.0e-6 if dt_damage is None else min(1.0e-6, dt_damage)
    strategy._start_deformed_cfl(1.0e-6, dt_damage)
    strategy._start_dt_floor()
    return strategy, u


def _compress_z(u: np.ndarray, stretch: float) -> None:
    """Uniaxial compression: the top face moves to ``stretch * edge``."""
    u[:] = 0.0
    u[4:, 2] = (stretch - 1.0) * _EDGE


def test_tl_dt_follows_the_compressed_element_length():
    strategy, u = _cube_strategy("total_lagrangian")
    _compress_z(u, 0.5)  # h_min / h0 = 0.5
    strategy._step_count = 10
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(0.5e-6, rel=1e-12)
    # Only shrinks: unloading back to the reference shape keeps the smaller dt.
    _compress_z(u, 1.0)
    strategy._step_count = 20
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(0.5e-6, rel=1e-12)


def test_tl_dt_keeps_its_value_below_the_courant_threshold():
    # cfl_factor 0.8: at h / h0 = 0.95 the running dt sits at Courant 0.8 / 0.95 = 0.84 < 0.9.
    strategy, u = _cube_strategy("total_lagrangian")
    _compress_z(u, 0.95)
    strategy._step_count = 10
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(1.0e-6, rel=1e-15)


def test_tl_dt_drops_once_the_courant_threshold_is_crossed():
    # At h / h0 = 0.85 the running dt would sit at Courant 0.8 / 0.85 = 0.94 > 0.9.
    strategy, u = _cube_strategy("total_lagrangian")
    _compress_z(u, 0.85)
    strategy._step_count = 10
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(0.85e-6, rel=1e-12)


def test_tl_dt_is_refreshed_only_on_the_check_interval():
    strategy, u = _cube_strategy("total_lagrangian")
    _compress_z(u, 0.5)
    strategy._step_count = 7
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(1.0e-6, rel=1e-15)


def test_damage_limit_keeps_its_reference_value_and_the_p_wave_limit_governs():
    # The phase-field operator is assembled on the reference mesh, so the diffusion limit
    # 0.8 us does not follow h: at h / h0 = 0.5 the P-wave limit 0.5 us governs.
    strategy, u = _cube_strategy("total_lagrangian", dt_damage=0.8e-6)
    _compress_z(u, 0.5)
    strategy._step_count = 10
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(0.5e-6, rel=1e-12)
    limits = strategy._cfl_last
    assert limits.ratio == pytest.approx(0.5, rel=1e-12)
    assert limits.dt_mech == pytest.approx(0.5e-6, rel=1e-12)
    assert limits.dt_diffusion == 0.8e-6
    assert limits.dt_limit == pytest.approx(0.5e-6, rel=1e-12)


def test_reference_damage_limit_governs_until_the_p_wave_limit_crosses_it():
    # dt_damage0 = 0.3 us governs from the start (dt_base = 0.3 us). It stays while the P-wave
    # limit 1 us x h / h0 is above it, and while the running 0.3 us stays below Courant 0.9 of
    # the P-wave stability length (cfl 0.8: a cut needs 0.3 us > 0.9 / 0.8 x 1 us x h / h0,
    # i.e. h / h0 < 0.2667); at h / h0 = 0.25 the P-wave limit 0.25 us takes over.
    strategy, u = _cube_strategy("total_lagrangian", dt_damage=0.3e-6)
    for step, (stretch, dt_mech, dt_expected) in enumerate(
        [(0.5, 0.5e-6, 0.3e-6), (0.35, 0.35e-6, 0.3e-6), (0.28, 0.28e-6, 0.3e-6)], start=1
    ):
        _compress_z(u, stretch)
        strategy._step_count = 10 * step
        assert strategy._resolve_explicit_dt(0.0) == pytest.approx(dt_expected, rel=1e-12)
        assert strategy._cfl_last.dt_mech == pytest.approx(dt_mech, rel=1e-12)
        assert strategy._cfl_last.dt_diffusion == 0.3e-6
        assert strategy._cfl_last.dt_limit == pytest.approx(min(dt_mech, 0.3e-6), rel=1e-12)
    _compress_z(u, 0.25)
    strategy._step_count = 40
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(0.25e-6, rel=1e-12)
    assert strategy._cfl_last.dt_limit == pytest.approx(0.25e-6, rel=1e-12)


def test_small_strain_dt_ignores_the_displacement():
    strategy, u = _cube_strategy("small_strain")
    _compress_z(u, 0.5)
    strategy._step_count = 10
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(1.0e-6, rel=1e-15)


# ---------------------------------------------------------------------------
# Collapse: a dt that follows an element closing at a finite speed
# ---------------------------------------------------------------------------
def _close_at_constant_speed(strategy, u, speed: float, max_steps: int) -> list[float]:
    """Step the time with the resolved dt while the top face closes at ``speed`` [m/s]."""
    t = 0.0
    times = []
    for step in range(1, max_steps + 1):
        _compress_z(u, 1.0 - speed * t / _EDGE)
        strategy._step_count = step - 1
        strategy._time = t
        t += strategy._resolve_explicit_dt(t)
        times.append(t)
    return times


def test_dt_following_a_collapsing_element_stops_at_the_floor():
    # dt ~ h and h = h0 - v t: dt shrinks geometrically and t never reaches t* = h0 / v = 20 us
    # (fem/12 hex20_contact: 894k steps at t = 8.9959 us). The floor (default min_dt_ratio 5e-4 of the
    # initial dt) stops the run with the governing bound and the element named.
    strategy, u = _cube_strategy("total_lagrangian")
    t_star = _EDGE / 50.0
    with pytest.raises(ExplicitDtCollapse, match=r"P-wave bound\) is set by element 0") as err:
        _close_at_constant_speed(strategy, u, 50.0, max_steps=20000)
    assert "min_dt_ratio = 0.0005" in str(err.value)
    assert "the stable dt (governing bound: P-wave) fell to" in str(err.value)
    assert strategy._dt_base >= 1.0e-12  # the cut below the floor was refused
    assert strategy._time < t_star


def test_dt_floor_default_matches_the_schema():
    from tifem.Sim_managers.config.schema import TimeConfig
    from tifem.Sim_managers.strategies.explicit_dynamic import _MIN_DT_RATIO

    base = {"total": 1.0e-6, "dt": 1.0e-9}
    assert TimeConfig(**base).min_dt_ratio == 5.0e-4
    assert TimeConfig(**base).min_dt_ratio == _MIN_DT_RATIO
    # A configured value is kept.
    assert TimeConfig(**base, min_dt_ratio=1.0e-6).min_dt_ratio == 1.0e-6


def test_dt_floor_follows_min_dt_ratio():
    strategy, u = _cube_strategy("total_lagrangian")
    strategy.config.solver.time.min_dt_ratio = 0.05
    strategy._start_dt_floor()
    _compress_z(u, 0.1)  # dt limit 0.1 us >= floor 0.05 us
    strategy._step_count = 10
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(0.1e-6, rel=1e-12)
    _compress_z(u, 0.04)  # 0.04 us < floor
    strategy._step_count = 20
    with pytest.raises(ExplicitDtCollapse, match="P-wave"):
        strategy._resolve_explicit_dt(0.0)


@pytest.mark.parametrize("restored_dt", [0.2e-6, 0.1e-6])
def test_a_raised_dt_floor_stops_a_restart_whose_step_needs_no_cut(restored_dt):
    """The restored step is within the limit of the restored mesh, 0.2 us, and that limit is
    below the new floor: no later rescale would see it while the step stays."""
    strategy, u = _cube_strategy("total_lagrangian")
    strategy._dt_base = restored_dt
    _compress_z(u, 0.2)
    strategy._keep_stricter_step((41, 3.0e-6, restored_dt))
    assert strategy._dt_base == pytest.approx(restored_dt, rel=1e-12)
    strategy.config.solver.time.min_dt_ratio = 0.5
    strategy._dt_base = 1.0e-6
    strategy._start_dt_floor()
    strategy._dt_base = restored_dt
    with pytest.raises(ExplicitDtCollapse, match=r"at step 42 \(t = 3\.0+e-06 s\).*P-wave"):
        strategy._keep_stricter_step((41, 3.0e-6, restored_dt))


def test_regrow_restores_dt_once_the_collapsed_element_is_gone():
    strategy, u = _cube_strategy("total_lagrangian")
    _compress_z(u, 0.5)
    strategy._step_count = 10
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(0.5e-6, rel=1e-12)
    # Further compression: regrow never lowers dt.
    _compress_z(u, 0.3)
    strategy._regrow_deformed_cfl()
    assert strategy._dt_base == pytest.approx(0.5e-6, rel=1e-12)
    # The element that set dt is gone (here: back to its reference length): dt grows back to
    # the limit of the current mesh, capped at the initial dt.
    _compress_z(u, 0.8)
    strategy._regrow_deformed_cfl()
    assert strategy._dt_base == pytest.approx(0.8e-6, rel=1e-12)
    _compress_z(u, 1.0)
    strategy._regrow_deformed_cfl()
    assert strategy._dt_base == pytest.approx(1.0e-6, rel=1e-12)


def test_regrow_is_capped_by_the_reference_damage_limit():
    # dt_damage0 = 0.6 us: the cut at h / h0 = 0.5 follows the P-wave limit 0.5 us; once the
    # element is back at h / h0 = 0.8 dt regrows to min(initial 0.6, P-wave 0.8, diffusion 0.6).
    strategy, u = _cube_strategy("total_lagrangian", dt_damage=0.6e-6)
    _compress_z(u, 0.5)
    strategy._step_count = 10
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(0.5e-6, rel=1e-12)
    _compress_z(u, 0.8)
    strategy._regrow_deformed_cfl()
    assert strategy._dt_base == pytest.approx(0.6e-6, rel=1e-12)
    assert strategy._cfl_last.dt_mech == pytest.approx(0.8e-6, rel=1e-12)
    assert strategy._cfl_last.dt_diffusion == 0.6e-6


# Deformed-mesh CFL length on Taichi fields: one device reduction, no array read back
# ---------------------------------------------------------------------------
def _distorted_grid(n: int, nverts: int, seed: int = 0):
    """Nodes, connectivity (``nverts`` per element) and a random displacement of an n^3 grid.

    HEX20 / TET10 rows repeat corner ids in their midside slots: the length reads corners only.
    """
    rng = np.random.default_rng(seed)
    X = np.stack(np.meshgrid(*[np.arange(n + 1.0)] * 3, indexing="ij"), -1).reshape(-1, 3) * 1e-5
    i, j, k = (a.ravel() for a in np.meshgrid(*[np.arange(n)] * 3, indexing="ij"))

    def nid(a, b, c):
        return (a * (n + 1) + b) * (n + 1) + c

    hexes = np.stack(
        [
            nid(i, j, k),
            nid(i + 1, j, k),
            nid(i + 1, j + 1, k),
            nid(i, j + 1, k),
            nid(i, j, k + 1),
            nid(i + 1, j, k + 1),
            nid(i + 1, j + 1, k + 1),
            nid(i, j + 1, k + 1),
        ],
        axis=1,
    )
    tets = np.concatenate(
        [
            hexes[:, c]
            for c in ([0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6])
        ]
    )
    conn = {
        8: hexes,
        20: np.concatenate([hexes, hexes, hexes[:, :4]], axis=1),
        4: tets,
        10: np.concatenate([tets, tets, tets[:, :2]], axis=1),
    }[nverts]
    u = rng.normal(scale=1.5e-6, size=X.shape)
    return X, conn, u


def _field_strategy(X, conn, u, eroded=None, pressure_only=False):
    """Strategy over f64 / i32 Taichi fields (``position``, ``Displacement``, ``ICON``)."""
    import taichi as ti

    position = ti.Vector.field(3, ti.f64, shape=X.shape[0])
    position.from_numpy(X)
    disp = ti.Vector.field(3, ti.f64, shape=X.shape[0])
    disp.from_numpy(u)
    icon = ti.field(ti.i32, shape=conn.shape)
    icon.from_numpy(conn.astype(np.int32))
    sim = SimpleNamespace(position=position, Displacement=disp, ICON=icon)
    integrator = SimpleNamespace(_erosion=False)
    if eroded is not None:
        latch = ti.field(ti.i8, shape=conn.shape[0])
        latch.from_numpy(eroded.astype(np.int8))
        deleted = (eroded == 2) if pressure_only else (eroded != 0)
        integrator = SimpleNamespace(
            _erosion=True,
            eroded=latch,
            _ero_pressure_only=pressure_only,
            erosion_deleted_mask=lambda: deleted,
        )
    config = _make_config()
    config.physics.mechanics.formulation = "total_lagrangian"
    comp = _make_components(MagicMock())
    strategy = ExplicitDynamicStrategy(config, comp)
    strategy._mech_op = SimpleNamespace(integrator=integrator)
    strategy._sim = sim
    return strategy, sim


@pytest.mark.parametrize("nverts", [8, 20, 4, 10])
@pytest.mark.parametrize("erosion", [None, "delete", "compression_only"])
def test_device_min_length_matches_the_numpy_form(nverts, erosion):
    X, conn, u = _distorted_grid(5, nverts)
    eroded = None
    if erosion is not None:
        eroded = np.random.default_rng(1).integers(0, 3, conn.shape[0])
    strategy, sim = _field_strategy(X, conn, u, eroded, erosion == "compression_only")
    for displaced in (False, True):
        h_dev = strategy._min_current_dilatational_length(sim, displaced=displaced)
        X_ref = X + u if displaced else X
        h_ref = strategy._min_dilatational_length(
            SimpleNamespace(ICON=SimpleNamespace(to_numpy=lambda: conn)), X_ref
        )
        # det by cofactors (device) vs LU (numpy): equal to rounding.
        assert h_dev == pytest.approx(h_ref, rel=1e-12)


def test_tl_refresh_on_device_fields_reads_no_array_back(monkeypatch):
    # The 2.95 M-element fem/26 shell spent ~10 s per refresh reading X, u and the
    # connectivity back for a numpy length: the device route reads one scalar.
    from taichi.lang.field import Field

    strategy, sim = _field_strategy(_CUBE, np.arange(8)[None, :], np.zeros((8, 3)))
    strategy._dt_base = 1.0e-6
    strategy._start_deformed_cfl(1.0e-6, None)
    assert strategy._cfl_h0 == pytest.approx(_EDGE, rel=1e-12)
    u = np.zeros((8, 3))
    _compress_z(u, 0.5)
    sim.Displacement.from_numpy(u)

    def no_read_back(self, *args, **kwargs):
        raise AssertionError(f"{self} read back to the host in the CFL refresh")

    monkeypatch.setattr(Field, "to_numpy", no_read_back)
    strategy._step_count = 10
    assert strategy._resolve_explicit_dt(0.0) == pytest.approx(0.5e-6, rel=1e-12)


@pytest.mark.parametrize("nverts", [8, 20, 4, 10])
@pytest.mark.parametrize("erosion", ["delete", "compression_only"])
def test_regrow_on_device_fields_matches_the_numpy_length(monkeypatch, nverts, erosion):
    # After a collapse erosion the regrown step is min(initial dt, dt_mech0 * h / h0), h the
    # smallest live length on X + u. The device reduction gives the numpy h to rounding and
    # reads no array back to the host.
    from taichi.lang.field import Field

    X, conn, u = _distorted_grid(4, nverts, seed=3)
    eroded = np.random.default_rng(2).integers(0, 3, conn.shape[0])
    strategy, _ = _field_strategy(X, conn, u, eroded, erosion == "compression_only")
    dt_mech0, dt_initial = 1.0e-6, 2.0e-6
    strategy._start_deformed_cfl(dt_mech0, None)
    h0 = strategy._cfl_h0
    h_ref = strategy._min_dilatational_length(
        SimpleNamespace(ICON=SimpleNamespace(to_numpy=lambda: conn)), X + u
    )
    expected = min(dt_initial, dt_mech0 * h_ref / h0)
    strategy._dt_initial = dt_initial
    strategy._dt_base = 1.0e-12

    def no_read_back(self, *args, **kwargs):
        raise AssertionError(f"{self} read back to the host in the CFL regrow")

    monkeypatch.setattr(Field, "to_numpy", no_read_back)
    strategy._regrow_deformed_cfl()
    assert strategy._dt_base == pytest.approx(expected, rel=1e-12)
    assert strategy._cfl_last.ratio == pytest.approx(h_ref / h0, rel=1e-12)


def test_regrow_keeps_dt_when_no_live_element_is_left():
    X, conn, u = _distorted_grid(2, 8)
    strategy, _ = _field_strategy(X, conn, u, np.zeros(conn.shape[0], dtype=int))
    strategy._start_deformed_cfl(1.0e-6, None)
    # Every element deleted: the device reduction returns its identity, which means no length.
    strategy._mech_op.integrator.eroded.from_numpy(np.ones(conn.shape[0], dtype=np.int8))
    strategy._dt_initial = 1.0e-6
    strategy._dt_base = 1.0e-9
    strategy._cfl_last = None
    strategy._regrow_deformed_cfl()
    assert strategy._dt_base == 1.0e-9
    assert strategy._cfl_last is None


# ---------------------------------------------------------------------------
# Anisotropic stiffness: rotation-invariant upper bound on the wave speed
# ---------------------------------------------------------------------------
_ORTHOTROPIC_VOIGT = 1e9 * np.array(
    [
        [143.5, 4.0, 4.0, 0.0, 0.0, 0.0],
        [4.0, 11.4, 4.6, 0.0, 0.0, 0.0],
        [4.0, 4.6, 11.4, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 4.5, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 4.5],
    ]
)


def _anisotropic_material(rho: float) -> SimpleNamespace:
    """A material object shaped like ``constitutive_model`` over ``ElasticAnisotropic``."""
    from ticonstit.utils.elastic_tensor import voigt_pattern1_to_tensor4

    elastic = SimpleNamespace(rho=rho, C4_tensor_np=voigt_pattern1_to_tensor4(_ORTHOTROPIC_VOIGT))
    return SimpleNamespace(StressModel=SimpleNamespace(elastic=elastic))


def test_anisotropic_wave_speed_is_the_stiffness_bound():
    from ticonstit.utils.elastic_tensor import max_wave_speed_bound

    strategy = ExplicitDynamicStrategy(_make_config(), _make_components(MagicMock()))
    material = _anisotropic_material(1600.0)
    expected = max_wave_speed_bound(material.StressModel.elastic.C4_tensor_np, 1600.0)
    assert strategy._estimate_material_wave_speed(material) == expected
    # Fibre-direction longitudinal speed sqrt(C_1111 / rho) is within 1 % of the bound.
    assert expected == pytest.approx(math.sqrt(143.5e9 / 1600.0), rel=1e-2)
    assert expected >= math.sqrt(143.5e9 / 1600.0)
    # The card's Physical.rho is read when the elastic law carries no density.
    unset = _anisotropic_material(0.0)
    assert strategy._estimate_material_wave_speed(unset, physical_rho=1600.0) == expected


def test_isotropic_and_anisotropic_cards_take_the_faster_card():
    sim = _make_sim(h_min=0.01)
    comp = _make_components(sim)
    comp.materials[1] = _anisotropic_material(1600.0)
    strategy = ExplicitDynamicStrategy(_make_config(), comp)
    strategy._mech_op = comp.fe_operators["mechanical"]
    strategy._sim = sim
    strategy._cfl_factor = 0.8
    speed = strategy._estimate_material_wave_speed(comp.materials[1])
    assert speed > math.sqrt((210000.0 * 0.3 / (1.3 * 0.4) + 210000.0 / 1.3) / 7850.0)
    assert strategy._compute_cfl_dt() == pytest.approx(0.8 * 0.01 / speed, rel=1e-12)

"""Rollers through real managers on small HEX8 blocks.

The operator matvec against differences of the residual (both mechanical operators), the Jacobi
diagonal and its lift-off, a constrained Krylov solve under a skew roller, the explicit start
state and stable step, and decks with rollers run through the manager with their roller history.
"""

import math

import numpy as np
import pytest
import taichi as ti
from _helpers.roller_decks import (
    build_manager,
    deck,
    elastic,
    fixed,
    graded_mesh,
    history_rows,
    mechanical,
    near,
    nodal_mass,
    ramp,
    roller,
    rollers_of,
    sim_of,
    unprojected_residual,
)

R = 3.0
PENALTY = 1.0e3


def _block(nx=2, nz=1):
    """``nx x 1 x nz`` unit-cube block; regions 1 (x < 1) and 2 (x > 1)."""
    return graded_mesh(
        np.arange(nx + 1, dtype=float),
        [0.0, 1.0],
        np.linspace(0.0, 1.0, nz + 1),
        {"bottom": near(2, 0.0), "top": near(2, 1.0)},
        regions=lambda c: np.where(c[:, 0] < 1.0, 1, 2),
    )


def _nose(*, axis=(0.0, 1.0, 0.0), x=1.0, penalty=PENALTY, amplitude=None):
    return roller(
        "nose",
        "top",
        axis=axis,
        radius=R,
        center=(x, 0.5, 1.0 + R + 0.5),
        penalty=penalty,
        travel=(0.0, 0.0, -1.0),
        amplitude=amplitude,
    )


_ROUTES = {
    "single": ([elastic(0, [1, 2], 1000.0)], "MechanicalOperatorPartial"),
    "grouped": (
        [elastic(0, [1], 1000.0), elastic(1, [2], 1500.0, nu=0.25)],
        "GroupedMechanicalOperator",
    ),
}


def _like(field):
    return ti.Vector.field(3, field.dtype, shape=field.shape)


def _quasi_static(tmp_path, monkeypatch, route="single", *, nose=None, dirichlet=None):
    materials, operator_name = _ROUTES[route]
    mesh = _block()
    raw = deck(
        tmp_path,
        rollers=[nose or _nose()],
        dirichlet=dirichlet or [fixed("bottom")],
        materials=materials,
    )
    manager = build_manager(monkeypatch, mesh, raw)
    assert type(mechanical(manager)).__name__ == operator_name
    manager.strategy.initialize()
    return manager, mesh


@pytest.mark.parametrize("route", list(_ROUTES))
def test_matvec_matches_central_differences_of_the_residual(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch, route
):
    """``apply_A`` (bulk plus the roller's ``K_c``) against differences of ``assemble_residual``."""
    manager, mesh = _quasi_static(tmp_path, monkeypatch, route)
    sim = sim_of(manager)
    rollers = rollers_of(manager)
    rollers.amp.from_numpy(np.array([0.05]))

    rng = np.random.default_rng(7)
    n = int(sim.Nnodes)
    free = np.ones((n, 3))
    free[mesh.point_sets["bottom"]] = 0.0
    u0 = 1.0e-3 * rng.standard_normal((n, 3)) * free
    v = rng.standard_normal((n, 3)) * free
    v /= np.linalg.norm(v)

    assemble_tangent, eval_residual, jvp = manager.strategy._newton_callbacks(None)

    def residual(u):
        sim.Displacement.from_numpy(u)
        eval_residual()
        return np.asarray(sim.Force.to_numpy(), dtype=np.float64).copy()

    residual(u0)
    assemble_tangent()
    assert rollers.diagnostics()["n_active"].tolist() == [2]
    direction = _like(sim.Force)
    direction.from_numpy(v)
    out = _like(sim.Force)
    jvp(out, direction)
    Av = out.to_numpy()

    h = 1.0e-6 * R
    fd = (residual(u0 + h * v) - residual(u0 - h * v)) / (2.0 * h)
    assert np.linalg.norm(fd - Av) <= 1.0e-6 * np.linalg.norm(Av)


def test_jacobi_diagonal_through_the_operator_and_lift_off(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """``GlobalDiag`` gains ``k n_c^2`` on the tangent set once per update and nothing after
    lift-off; the point-Jacobi action then equals the bulk-only one."""
    manager, _ = _quasi_static(tmp_path, monkeypatch)
    sim = sim_of(manager)
    op = mechanical(manager)
    rollers = rollers_of(manager)
    assemble_tangent, eval_residual, _ = manager.strategy._newton_callbacks(None)
    k = PENALTY * 0.5  # tributary area of the two touching nodes

    def diagonal():
        return np.asarray(sim.GlobalDiag.to_numpy(), dtype=np.float64).copy()

    rng = np.random.default_rng(3)
    r = _like(sim.Force)
    r.from_numpy(rng.standard_normal((int(sim.Nnodes), 3)))
    z = _like(sim.Force)

    def precond():
        op.apply_precond(r, sim, z)
        return z.to_numpy().copy()

    sim.Displacement.fill(0.0)
    rollers.amp.from_numpy(np.array([0.05]))
    eval_residual()
    assemble_tangent()
    d_contact = diagonal()
    expected = np.zeros_like(d_contact)
    np.add.at(expected, rollers.cand_node.to_numpy(), rollers.diag_kn.to_numpy())
    assemble_tangent()
    np.testing.assert_allclose(diagonal(), d_contact, rtol=0, atol=1e-12 * k)

    rollers.amp.from_numpy(np.array([-0.05]))  # the roller lifts off
    eval_residual()
    assemble_tangent()
    d_lift = diagonal()
    z_lift = precond()

    loads = op.bc_context.loads
    loads.remove(rollers)
    try:
        op.update_operator(None, policy={"force": True})
        d_bulk = diagonal()
        z_bulk = precond()
    finally:
        loads.append(rollers)

    touched = np.flatnonzero(np.any(expected != 0.0, axis=1))
    assert touched.size == 2
    np.testing.assert_allclose(expected[touched], [[0.0, 0.0, k]] * 2, rtol=1e-12)
    np.testing.assert_allclose(d_contact - d_bulk, expected, rtol=0, atol=1e-12 * k)
    np.testing.assert_allclose(d_lift, d_bulk, rtol=0, atol=1e-12 * k)
    np.testing.assert_allclose(z_lift, z_bulk, rtol=1e-12, atol=0)


def test_skew_roller_keeps_constrained_components_zero(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """GMRES with point Jacobi on the projected operator: a skew roller normal on nodes with a
    constrained component leaves the Krylov solution zero on every constrained component."""
    manager, mesh = _quasi_static(
        tmp_path,
        monkeypatch,
        nose=_nose(axis=(1.0, 0.4, 0.0)),
        dirichlet=[fixed("bottom"), fixed("top", ("y",))],
    )
    sim = sim_of(manager)
    rollers = rollers_of(manager)
    rollers.amp.from_numpy(np.array([0.05]))
    constraints = manager.strategy._get_constraints()
    mask = np.asarray(constraints.mask.to_numpy()) != 0

    # The active nodes have normals with three nonzero components and a constrained y.
    e = rollers.axis.to_numpy()[0]
    c = rollers.centres()[0]
    x = mesh.XYZnp[mesh.point_sets["top"]]
    rvec = (x - c) - np.outer((x - c) @ e, e)
    rho = np.linalg.norm(rvec, axis=1)
    normals = rvec / rho[:, None]
    active = rho < R
    assert active.any()
    assert np.all(np.abs(normals[active]) > 1e-3)
    assert np.all(mask[mesh.point_sets["top"][active], 1])

    assemble_tangent, eval_residual, jvp = manager.strategy._newton_callbacks(constraints)
    nonlinear = manager.components.solvers.nonlinear
    nonlinear.set_residual(eval_residual)
    nonlinear.set_jacobian_vector_product(jvp)
    nonlinear.set_tangent_assembler(assemble_tangent)
    constraints.apply_state(sim.Displacement, None)
    eval_residual()

    rhs = _like(sim.Force)
    rhs.from_numpy(np.random.default_rng(11).standard_normal((int(sim.Nnodes), 3)))
    constraints.project_free(rhs, rhs)
    rhs_np = rhs.to_numpy().copy()
    out = _like(sim.Force)
    info = nonlinear.solve_linearized(
        sim.Displacement,
        sim.Force,
        rhs,
        out,
        atol=1e-10 * np.linalg.norm(rhs_np),
        maxiter=2000,
    )
    assert info["krylov_info"] == 0
    solution = out.to_numpy()
    assert np.all(solution[mask] == 0.0)
    check = _like(sim.Force)
    jvp(check, out)
    assert np.linalg.norm(check.to_numpy() - rhs_np) <= 1e-8 * np.linalg.norm(rhs_np)


def _explicit(
    tmp_path, monkeypatch, *, penalty=PENALTY, amplitude=None, n_steps=None, history_every=None
):
    mesh = _block()
    raw = deck(
        tmp_path,
        rollers=[_nose(penalty=penalty, amplitude=amplitude)],
        dirichlet=[fixed("bottom")],
        materials=[elastic(0, [1, 2], 1000.0)],
        explicit=True,
        n_steps=n_steps,
    )
    if history_every is not None:
        raw["contact"]["history_every"] = history_every
    return build_manager(monkeypatch, mesh, raw), mesh


def test_explicit_start_uses_the_amplitude_at_time_zero(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """A curve that starts at 0.02 places the roller there before the start force is
    evaluated, so the start acceleration is the contact force over the lumped mass."""
    manager, _ = _explicit(tmp_path, monkeypatch, amplitude=ramp(0.02, 0.05))
    rollers = rollers_of(manager)
    assert rollers.amp.to_numpy()[0] == pytest.approx(0.02, rel=1e-15)

    manager.strategy.initialize()
    sim = sim_of(manager)
    work = _like(sim.Force)
    rollers.assemble_fext(None, work, add=False)
    force = work.to_numpy()
    touched = np.any(force != 0.0, axis=1)
    assert touched.sum() == 2
    mass = nodal_mass(manager)
    acceleration = np.asarray(sim.Acceleration.to_numpy(), dtype=np.float64)
    np.testing.assert_allclose(
        acceleration[touched], force[touched] / mass[touched, None], rtol=1e-10, atol=0
    )


def test_explicit_start_leaves_the_roller_reactions_stale(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """The start-force evaluation assembles the rollers, then the start-state guard writes the
    reaction fields back to zero: reading them before the first step must raise."""
    manager, _ = _explicit(tmp_path, monkeypatch, amplitude=ramp(0.02, 0.05))
    rollers = rollers_of(manager)
    manager.strategy.initialize()
    with pytest.raises(RuntimeError, match="stale"):
        rollers.reactions()
    with pytest.raises(RuntimeError, match="stale"):
        rollers.history_summary()


def test_explicit_step_falls_with_the_penalty(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """``omega_c^2 = max_i k_i / m_i`` and ``dt = C dt_b / sqrt(1 + (omega_c dt_b / 2)^2)``.

    ``dt_b = h / c`` and ``C`` is the Courant number of the P-wave step: ``cfl_factor``, or 0.9 of
    the largest stable one where that is less, as on this block one element thick.
    """
    from tifem.Sim_managers.factories.contact_factory import tributary_areas

    steps = {}
    for penalty in (1.0e2, 1.0e5):
        manager, mesh = _explicit(tmp_path / f"p{penalty:g}", monkeypatch, penalty=penalty)
        strategy = manager.strategy
        strategy.initialize()
        top = mesh.point_sets["top"]
        conn = mesh.El_dict["hexahedron"]["connectivity"]
        k = penalty * tributary_areas(conn, mesh.XYZnp, top)
        omega_sq = float(np.max(k / nodal_mass(manager)[top]))
        assert strategy._roller_omega_sq == pytest.approx(omega_sq, rel=1e-12)
        courant = min(strategy._cfl_factor, 0.9 * strategy._stable_courant)
        dt_b = strategy._compute_cfl_dt() / strategy._cfl_factor
        expected = courant * dt_b / math.sqrt(1.0 + 0.25 * omega_sq * dt_b * dt_b)
        assert strategy._dt_base == pytest.approx(min(1.0, expected), rel=1e-12)
        steps[penalty] = strategy._dt_base
    assert steps[1.0e5] < steps[1.0e2]


def test_roller_deck_runs_through_the_manager_with_its_history(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """Config to manager for ``contact.rollers``: a Newton run writes one history row per
    accepted step, and the actuator load equals the base reaction."""
    mesh = graded_mesh(
        np.arange(5, dtype=float),
        [0.0, 1.0],
        [0.0, 0.5, 1.0],
        {"bottom": near(2, 0.0), "top": near(2, 1.0)},
    )
    raw = deck(
        tmp_path,
        rollers=[_nose(x=2.0, amplitude=ramp(0.0, 0.02))],
        dirichlet=[fixed("bottom")],
        n_steps=2,
        dt=0.5,
    )
    manager = build_manager(monkeypatch, mesh, raw)
    manager.run()

    rows = history_rows(tmp_path / "out")
    assert [row["step"] for row in rows] == ["0", "1"]
    loads = [float(row["P"]) for row in rows]
    assert 0.0 < loads[0] < loads[1]
    assert all(int(row["nose_n_active"]) >= 1 for row in rows)
    assert all(row["lam"] == "" for row in rows)

    # P = F . d / |d| = -F_z; the base carries sum_base (f_int - f_ext)_z = -F_z at equilibrium.
    residual = unprojected_residual(manager)
    base = residual[mesh.point_sets["bottom"], 2].sum()
    assert base == pytest.approx(loads[-1], rel=1e-6)


def test_explicit_roller_run_writes_a_row_per_step(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    manager, _ = _explicit(
        tmp_path, monkeypatch, amplitude=ramp(0.0, 1.0e-3), n_steps=4, history_every=1
    )
    manager.run()
    rows = history_rows(tmp_path / "out")
    assert [row["step"] for row in rows] == ["0", "1", "2", "3"]
    assert float(rows[-1]["nose_cz"]) < float(rows[0]["nose_cz"])


@pytest.mark.parametrize(
    ("history_every", "n_steps", "written"),
    [(None, 4, ["0", "3"]), (4, 6, ["0", "4", "5"]), (2, 5, ["0", "2", "4"])],
)
def test_explicit_roller_history_samples_steps(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch, history_every, n_steps, written
):
    """Explicit runs write every ``history_every`` steps (default 10) plus the first and the
    last; the last row holds the state of the last step."""
    manager, _ = _explicit(
        tmp_path,
        monkeypatch,
        amplitude=ramp(0.0, 1.0e-3),
        n_steps=n_steps,
        history_every=history_every,
    )
    manager.run()
    rows = history_rows(tmp_path / "out")
    assert [row["step"] for row in rows] == written
    rollers = rollers_of(manager)
    np.testing.assert_allclose(
        float(rows[-1]["nose_cz"]), rollers.centres()[0][2], rtol=1e-12, atol=0
    )


def test_checkpoint_boundary_hash_covers_the_rollers(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """A restart with other rollers is refused like one with other boundary conditions; the
    history cadence is output only and does not count."""
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout

    def boundary_hash(name, *, penalty=PENALTY, history_every=None):
        raw = deck(
            tmp_path / name,
            rollers=[_nose(penalty=penalty)],
            dirichlet=[fixed("bottom")],
            materials=[elastic(0, [1, 2], 1000.0)],
        )
        if history_every is not None:
            raw["contact"]["history_every"] = history_every
        manager = build_manager(monkeypatch, _block(), raw)
        layout = CheckpointLayout.from_components(manager.config, manager.components)
        assert not layout.homogeneous
        return layout.identity["boundary_hash"]

    base = boundary_hash("base")
    assert boundary_hash("penalty", penalty=2.0 * PENALTY) != base
    assert boundary_hash("cadence", history_every=3) == base


def test_a_restart_with_other_roller_nodes_under_the_same_name_is_refused(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    folder = tmp_path / "checkpoints"

    def manager(mesh, **restart):
        raw = deck(
            tmp_path,
            rollers=[_nose(amplitude=ramp(0.0, 1.0e-3))],
            dirichlet=[fixed("bottom")],
            materials=[elastic(0, [1, 2], 1000.0)],
            explicit=True,
            n_steps=3,
        )
        raw["restart"] = {"checkpoint_directory": str(folder), **restart}
        return build_manager(monkeypatch, mesh, raw)

    manager(_block(), checkpoint_frequency=1).run()

    same = manager(_block(), restart_from=str(folder))
    same.strategy.initialize()
    assert same.strategy._checkpoint_load()[0] == 2

    other = _block()
    top = other.point_sets["top"]
    other.point_sets["top"] = top[other.XYZnp[top, 0] < 1.5]  # one of the two top faces
    changed = manager(other, restart_from=str(folder))
    changed.strategy.initialize()
    named = r"the nodes of contact\.rollers\[0\] \(roller, region 'top'\) differ"
    with pytest.raises(ValueError, match=named):
        changed.strategy._checkpoint_load()


def test_restart_appends_to_the_roller_history(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """The file that ``RollerHistoryWriter`` starts for this run's rollers is one it appends to."""
    from tifem.Sim_managers.strategies._csv_resume import kept_csv_rows
    from tifem.Sim_managers.strategies._roller_history import (
        RollerHistoryWriter,
        roller_history_fields,
    )

    manager, _ = _quasi_static(tmp_path, monkeypatch)
    path = tmp_path / "roller_history.csv"
    rollers = rollers_of(manager)
    RollerHistoryWriter(path, rollers).close()
    header = path.read_text(encoding="utf-8")
    with kept_csv_rows([(path, roller_history_fields(rollers), "time", 1.0)]) as kept:
        pass
    assert kept == {path}
    RollerHistoryWriter(path, rollers, append=True).close()
    assert path.read_text(encoding="utf-8") == header


def test_nodes_reaching_the_axis_stop_a_time_step(
    fresh_taichi_cpu_runtime_per_test, tmp_path, monkeypatch
):
    """Under time stepping a node on the roller axis raises in the residual assembly."""
    manager, _ = _quasi_static(tmp_path, monkeypatch)
    sim = sim_of(manager)
    rollers = rollers_of(manager)
    # Move the axis onto the touching nodes (at x = 1, z = 1).
    rollers.amp.from_numpy(np.array([R]))
    _, eval_residual, _ = manager.strategy._newton_callbacks(None)
    sim.Displacement.fill(0.0)
    with pytest.raises(RuntimeError, match="roller axis"):
        eval_residual()

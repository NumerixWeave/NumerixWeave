"""Explicit dynamics starts from the consistent acceleration ``a_0 = M^-1 (f_ext(0) - f_int(u_0))``.

A 1 x 1 x 3 HEX8 bar (1 mm cubes), bottom face held, loaded from ``t = 0`` by a nodal traction
on the top face or a nodal body force on every node:

* the first steps of the plain explicit strategy agree, to 1e-10, with an independent NumPy
  velocity-Verlet chain ``u_1 = u_0 + dt v_0 + dt^2 a_0 / 2``, ``v_1 = v_0 + dt (a_0 + a_1) / 2``
  of the same lumped system started from the consistent ``a_0`` (the chain takes the internal
  force and the lumped mass from a second, separately built model of the bar); a start from
  ``a_0 = 0`` misses the velocity by ``dt a_0 / 2`` and fails;
* the thermo-mechanical stagger with an inert thermal coupling gives the plain run bitwise;
* every explicit route (plain, grouped, phase field, forward-Euler phase field, GTN and the stagger)
  starts from ``a_0 = f_ext / M`` on the free DOFs of the
  stress-free bar and from zero on the held ones; mixed (mesh-selected) elements have no
  explicit route, which is refused at build;
* the start evaluation of ``f_int(u_0)`` commits no history: from a stretched start state,
  where the stress update moves plastic strain, porosity or the phase-field drive, every
  allocated state field after the start equals the one before it bitwise (the acceleration and
  the force excepted);
* a restart does not evaluate the start again: it takes the checkpointed acceleration and
  continues the uninterrupted run;
* the guard's device clones and its host copies (the path it falls back to when the device has
  no room) leave the same state, bit for bit, through the start and the first steps; when the
  start evaluation raises, the clone tree is freed and the state is restored.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

NZ = 3
RHO = 7850.0  # [kg/m^3]
E_YOUNG = 200.0e9  # [Pa]
DT = 1.0e-8  # [s], below the HEX8 P-wave limit h / c ~ 1.7e-7 s
NSTEPS = 6
TRACTION = 2.0e3  # nodal force on each top node [N]
BODY = (300.0, -200.0, -1.0e3)  # nodal body force on every node [N]

_INERT_THERMAL = {
    "thermal_expansion": 0.0,
    "specific_heat": 460.0,
    "QT_factor": 0.0,
    "conductivity": 45.0,
}
_THERMAL_SOLVER = {
    "type": "implicit",
    "linear_solver": "cg",
    "preconditioner": "diagonal",
    "rtol": 1e-13,
    "maxiter": 2000,
}
_EXPLICIT = {"mechanical": {"type": "explicit_central_diff"}}
_POWERLAW = {
    "type": "PowerLawModel",
    "Plastic": {
        "sigma0": 50.0e6,
        "eps0": 1.0e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 0.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
}
_SPALL = {
    "type": "JohnsonCook",
    "Plastic": {
        "A": 792.0e6,
        "B": 510.0e6,
        "n": 0.26,
        "C": 0.014,
        "m": 1.03,
        "edot0": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
    "PF_model": {
        "pf_type": "spall",
        "params": {
            "model": "zhang_spall_pfczm",
            "Gf": 2.7e3,
            "ft": 1.0e9,
            "b": 5.0e-4,
            "volumetric_tangent": "elastic_bulk",
            "kappa": 1.0e-8,
            "eta_d": 1.0e-6,
        },
    },
}
_GTN = {
    "type": "VoceHardening",
    "Plastic": {
        "sigma0": 50.0e6,
        "Q_inf": 200.0e6,
        "b": 10.0,
        "m": 0.0,
        "edot0": 1.0,
        "alpha": 0.0,
        "T_ref": 293.0,
    },
    "GTN": {
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.15,
        "ff": 0.25,
        "f_N": 0.04,
        "nucleation_strain": 0.0,
        "gaussian_width": 0.1,
        "initial_void_fraction": 0.001,
    },
}
_PF_HISTORY = {
    "enabled": True,
    "model": "phase_field",
    "coupling": "staggered",
    "pf_type": "spall",
    "solver_approach": "history",
    "pf_viscosity": 0.0,
}
_PF_SOLVER = {
    "type": "staggered_iteration",
    "max_stagger": 1,
    "stagger_tol": 1.0e-4,
    "phi_solver": {"type": "fista", "rtol": 1.0e-5, "maxiter": 500, "preconditioner": "diagonal"},
}

# id -> (cards, damage, solver extras, thermal, formulation, strategy class name)
ROUTES = {
    "plain_elastic": ([{"type": "Elastic"}], None, {}, False, None, "ExplicitDynamicStrategy"),
    "plain_powerlaw": ([_POWERLAW], None, {}, False, None, "ExplicitDynamicStrategy"),
    "grouped": (
        [_POWERLAW, {**_POWERLAW, "rho": 2.0 * RHO}],
        None,
        {},
        False,
        "small_strain",
        "ExplicitDynamicStrategy",
    ),
    "phase_field": (
        [_SPALL],
        _PF_HISTORY,
        {"damage": _PF_SOLVER},
        False,
        None,
        "ExplicitDynamicPFFStrategy",
    ),
    "forward_euler_phase_field": (
        [_SPALL],
        {**_PF_HISTORY, "solver_approach": "explicit", "pf_viscosity": 1.0e-7},
        {},
        False,
        None,
        "ExplicitForwardEulerPFFStrategy",
    ),
    "gtn": (
        [_GTN],
        {"enabled": True, "model": "gtn"},
        {},
        False,
        None,
        "ExplicitDynamicGTNStrategy",
    ),
    "staggered": (
        [_POWERLAW],
        None,
        {"thermal": _THERMAL_SOLVER},
        True,
        None,
        "StaggeredMultiPhysicsStrategy",
    ),
}


def _loads(kind):
    if kind == "traction":
        return [{"type": "traction", "region": "zN", "value": [0.0, 0.0, TRACTION]}]
    return [{"type": "body_force", "region": "nodes", "value": list(BODY)}]


def _write_bar(path, n_regions):
    nodes = [(i, j, k) for k in range(NZ + 1) for j in range(2) for i in range(2)]
    idx = {n: m + 1 for m, n in enumerate(nodes)}
    lines = ["*NODE"] + [f"{idx[n]}, {n[0]}.0, {n[1]}.0, {n[2]}.0" for n in nodes]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(NZ):
        conn = [(0, 0, e), (1, 0, e), (1, 1, e), (0, 1, e)]
        conn += [(0, 0, e + 1), (1, 0, e + 1), (1, 1, e + 1), (0, 1, e + 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(idx[c]) for c in conn))
    if n_regions == 1:
        lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(NZ))]
    else:
        lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(NZ - 1))]
        lines += ["*ELSET, ELSET=1", str(NZ)]
    for name, ids in {
        "nodes": [idx[n] for n in nodes],
        "z0": [idx[n] for n in nodes if n[2] == 0],
        "zN": [idx[n] for n in nodes if n[2] == NZ],
    }.items():
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, sorted(ids)))]
    path.write_text("\n".join(lines) + "\n")
    return path


def _manager(tmp_path, route_id, load, *, restart=None, dirichlet=None):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    cards, damage, solver_extra, thermal, formulation, expected = ROUTES[route_id]
    tmp_path.mkdir(parents=True, exist_ok=True)
    materials = []
    for i, card in enumerate(cards):
        card = deepcopy(card)
        rho = card.pop("rho", RHO)
        card.update(Elastic={"E": E_YOUNG, "nu": 0.3, "rho": rho}, Thermal=dict(_INERT_THERMAL))
        materials.append({"id": i, "regions": [i], **card})
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": formulation or "total_lagrangian",
            "analysis_type": "explicit_dynamic",
        }
    }
    if damage is not None:
        physics["damage"] = deepcopy(damage)
    if thermal:
        physics["thermal"] = {
            "enabled": True,
            "coupling": "staggered",
            "initial_temperature": 293.15,
        }
    held = {"field": "displacement", "region": "z0", "components": ["x", "y", "z"], "value": 0.0}
    raw = {
        "name": "explicit_start_acceleration",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {
            "file": str(_write_bar(tmp_path / "bar.inp", len(materials))),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1e-3,
        },
        "physics": physics,
        "materials": materials,
        "boundary_conditions": {
            "dirichlet": [held] if dirichlet is None else deepcopy(dirichlet),
            "loads": _loads(load) if load is not None else [],
        },
        "solver": {
            # The end time lies beyond the compared steps, so no step is clipped onto it.
            "time": {"total": DT * (NSTEPS + 10), "dt": DT, "cfl_factor": 0.8},
            **deepcopy(_EXPLICIT),
            **deepcopy(solver_extra),
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    if restart is not None:
        raw["restart"] = restart
    manager = UnifiedSimManager(config=SimConfig(**raw))
    assert type(manager.strategy).__name__ == expected
    return manager


def _stepper(strategy):
    """The strategy that owns the explicit step (the strategy itself on the plain routes)."""
    for owner in ("_mech_sub", "_sub_solver"):
        sub = getattr(strategy, owner, None)
        if sub is not None:
            return sub.explicit_stepper
    return strategy


def _held_mask(sim):
    z = sim.position.to_numpy()[:, 2]
    return np.isclose(z, 0.0)


def _external_force(sim, load):
    """The authored nodal load vector ``f_ext`` [N], ``(nnodes, 3)``."""
    z = sim.position.to_numpy()[:, 2]
    f = np.zeros((z.size, 3))
    if load == "traction":
        f[np.isclose(z, z.max()), 2] = TRACTION
    else:
        f[:] = BODY
    return f


def _history(manager, n=NSTEPS):
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    states = [_state(sim, 0.0, 0.0)]
    for step in range(1, n + 1):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        states.append(_state(sim, result.time, result.dt))
    return states


def _state(sim, time, dt):
    return {
        "Displacement": sim.Displacement.to_numpy().copy(),
        "Velocity": sim.Velocity.to_numpy().copy(),
        "Acceleration": sim.Acceleration.to_numpy().copy(),
        "Stress": sim.Stress.to_numpy().copy(),
        "time": time,
        "dt": dt,
    }


def _reference_chain(tmp_path, load, dts, *, consistent=True):
    """Velocity Verlet of the lumped bar in NumPy; ``f_int`` from a second model of the bar.

    The second model is the elastic bar of the plain route, built separately; its stress update
    and force assembly (stateless for the elastic card) give ``F = f_int(u) - f_ext`` for any
    ``u`` written to its displacement, and its operator gives the lumped mass. Held DOFs stay at
    rest.
    """
    manager = _manager(tmp_path, "plain_elastic", load)
    strategy = manager.strategy
    strategy._mech_op = manager.components.fe_operators["mechanical"]
    strategy._sim = sim = strategy._mech_op.sim
    mass = np.asarray(strategy._mech_op.compute_lumped_mass(), dtype=np.float64).reshape(-1, 3)
    held = _held_mask(sim)

    def residual(u, dt):
        sim.Displacement.from_numpy(u)
        strategy.dt = dt
        strategy._update_stress()
        strategy._assemble_internal_forces()
        return sim.Force.to_numpy().astype(np.float64)

    u = np.zeros_like(mass)
    v = np.zeros_like(mass)
    a = -residual(u, dts[0]) / mass if consistent else np.zeros_like(mass)
    a[held] = 0.0
    chain = [{"Displacement": u.copy(), "Velocity": v.copy(), "Acceleration": a.copy()}]
    for dt in dts:
        u = u + dt * v + 0.5 * dt * dt * a
        u[held] = 0.0
        a_new = -residual(u, dt) / mass
        a_new[held] = 0.0
        v = v + 0.5 * dt * (a + a_new)
        v[held] = 0.0
        a = a_new
        chain.append({"Displacement": u.copy(), "Velocity": v.copy(), "Acceleration": a.copy()})
    return chain


def _assert_matches_chain(run, chain, rtol):
    for n, (got, ref) in enumerate(zip(run, chain, strict=True)):
        for name in ("Displacement", "Velocity", "Acceleration"):
            scale = float(np.abs(ref[name]).max())
            np.testing.assert_allclose(
                got[name], ref[name], rtol=0.0, atol=rtol * scale, err_msg=f"{name}, step {n}"
            )


@pytest.mark.parametrize("load", ["traction", "body_force"])
def test_plain_explicit_follows_the_consistent_velocity_verlet_chain(tmp_path, load):
    run = _history(_manager(tmp_path / "plain", "plain_elastic", load))
    dts = [state["dt"] for state in run[1:]]
    assert dts == [DT] * NSTEPS
    chain = _reference_chain(tmp_path / "reference", load, dts)
    # The loaded bar moves from the first step on.
    assert np.abs(run[1]["Displacement"]).max() > 0.0
    _assert_matches_chain(run, chain, 1e-10)

    # The chain started from a_0 = 0 is a different run, which this comparison rejects.
    lagging = _reference_chain(tmp_path / "lagging", load, dts, consistent=False)
    with pytest.raises(AssertionError):
        _assert_matches_chain(run, lagging, 1e-10)


@pytest.mark.parametrize("load", ["traction", "body_force"])
def test_inert_stagger_starts_and_steps_like_plain_explicit(tmp_path, load, bit_identity_cpu):
    plain = _history(_manager(tmp_path / "plain", "plain_powerlaw", load))
    stagger = _history(_manager(tmp_path / "stagger", "staggered", load))
    assert np.abs(plain[0]["Acceleration"]).max() > 0.0
    for n, (ref, got) in enumerate(zip(plain, stagger, strict=True)):
        assert got["time"] == ref["time"]
        for name in ("Displacement", "Velocity", "Acceleration", "Stress"):
            np.testing.assert_array_equal(got[name], ref[name], err_msg=f"{name} at step {n}")


@pytest.mark.parametrize("route_id", [r for r in ROUTES if r != "plain_elastic"])
def test_every_explicit_route_starts_from_f_ext_over_m(tmp_path, route_id):
    manager = _manager(tmp_path, route_id, "body_force")
    strategy = manager.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    mass = np.asarray(_stepper(strategy)._lumped_mass, dtype=np.float64).reshape(-1, 3)
    expected = _external_force(sim, "body_force") / mass
    expected[_held_mask(sim)] = 0.0
    np.testing.assert_allclose(sim.Acceleration.to_numpy(), expected, rtol=1e-12, atol=0.0)


# The stretch puts the start state far above yield, so the stress update moves the history.
_STRETCH = 2.0e-2


@pytest.mark.parametrize(
    ("route_id", "moved"),
    [
        ("plain_powerlaw", "PEEQ"),
        ("grouped", "PEEQ"),
        ("phase_field", "PEEQ"),
        ("forward_euler_phase_field", "PEEQ"),
        ("gtn", "VolFrc"),
    ],
)
def test_the_start_evaluation_commits_no_history(tmp_path, route_id, moved):
    from tifem.Sim_managers.allocation.field_allocator import FieldSet

    manager = _manager(tmp_path, route_id, "traction")
    strategy = manager.strategy
    strategy.initialize()
    stepper = _stepper(strategy)
    sim = stepper._sim
    fields = manager.components.fields
    assert isinstance(fields, FieldSet)

    u = sim.Displacement.to_numpy()
    u[:, 2] = _STRETCH * sim.position.to_numpy()[:, 2]
    sim.Displacement.from_numpy(u)
    names = sorted(fields.field_names - {"Acceleration", "Force"})
    before = {name: fields.get(name).to_numpy().copy() for name in names}

    stepper._start_acceleration()

    for name in names:
        np.testing.assert_array_equal(fields.get(name).to_numpy(), before[name], err_msg=name)
    assert np.abs(sim.Acceleration.to_numpy()).max() > 0.0

    # Without the guard the same evaluation does move the history: the check above has teeth.
    stepper._evaluate_start_force()
    assert not np.array_equal(fields.get(moved).to_numpy(), before[moved]), moved


@pytest.mark.parametrize("route_id", ["plain_powerlaw", "gtn"])
def test_a_failed_start_evaluation_raises_with_the_state_restored(tmp_path, route_id):
    """A start evaluation whose force is nonfinite stops the run at t = 0, state as before.

    The fault is injected after the real evaluation: it also moves the plastic history, which
    the guard writes back before the error is raised, and the force is put back too. The start
    acceleration is never written.
    """
    manager = _manager(tmp_path, route_id, "traction")
    strategy = manager.strategy
    stepper = _stepper(strategy)
    fields = manager.components.fields
    evaluate = stepper._evaluate_start_force
    before = {}

    def failing():
        before.update({n: fields.get(n).to_numpy().copy() for n in fields.field_names})
        evaluate()
        sim = stepper._sim
        peeq = sim.PEEQ.to_numpy()
        sim.PEEQ.from_numpy(peeq + 1.0)
        force = sim.Force.to_numpy()
        force[0, 0] = np.nan
        sim.Force.from_numpy(force)

    stepper._evaluate_start_force = failing
    with pytest.raises(
        RuntimeError, match=r"start-acceleration evaluation at t = 0 failed \(nonfinite internal"
    ):
        strategy.initialize()
    for name in sorted(fields.field_names):
        np.testing.assert_array_equal(fields.get(name).to_numpy(), before[name], err_msg=name)


def test_unloaded_stress_free_start_keeps_zero_acceleration_bits(tmp_path):
    manager = _manager(tmp_path, "plain_powerlaw", None)
    strategy = manager.strategy
    strategy.initialize()
    acceleration = strategy._get_sim().Acceleration.to_numpy()
    assert acceleration.tobytes() == np.zeros_like(acceleration).tobytes()


@pytest.mark.parametrize("route_id", ["plain_powerlaw", "staggered"])
def test_restart_takes_the_checkpointed_acceleration(tmp_path, route_id):
    checkpoint_step = 8
    checkpoints = tmp_path / "checkpoints"
    first = _manager(
        tmp_path / "first",
        route_id,
        "traction",
        restart={"checkpoint_frequency": checkpoint_step, "checkpoint_directory": str(checkpoints)},
    ).strategy
    saved = {}
    save = first._checkpoint_save

    def recording_save(step):
        if step == checkpoint_step:
            saved["Acceleration"] = first._get_sim().Acceleration.to_numpy().copy()
        save(step)

    first._checkpoint_save = recording_save
    first.execute()
    uninterrupted = _state(first._get_sim(), first.time, 0.0)

    resumed = _manager(
        tmp_path / "resumed",
        route_id,
        "traction",
        restart={
            "restart_from": str(checkpoints),
            "restart_step": checkpoint_step,
            "checkpoint_directory": str(tmp_path / "checkpoints_b"),
        },
    ).strategy
    from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy

    evaluations = []

    original = ExplicitDynamicStrategy._evaluate_start_force

    def counting(self):
        evaluations.append(type(self).__name__)
        original(self)

    ExplicitDynamicStrategy._evaluate_start_force = counting
    restored = {}
    load = resumed._checkpoint_load

    def recording_load():
        result = load()
        restored["Acceleration"] = resumed._get_sim().Acceleration.to_numpy().copy()
        return result

    resumed._checkpoint_load = recording_load
    try:
        resumed.execute()
    finally:
        ExplicitDynamicStrategy._evaluate_start_force = original

    assert evaluations == []
    np.testing.assert_array_equal(restored["Acceleration"], saved["Acceleration"])
    assert resumed.time == first.time
    sim = resumed._get_sim()
    for name in ("Displacement", "Velocity", "Acceleration", "Stress"):
        reference = uninterrupted[name]
        scale = max(float(np.abs(reference).max()), 1e-300)
        np.testing.assert_allclose(
            getattr(sim, name).to_numpy(), reference, rtol=0.0, atol=1e-10 * scale, err_msg=name
        )


def test_mesh_selected_mixed_elements_have_no_explicit_route(tmp_path):
    """A mixed HEX8 + TET4 mesh has no explicit route to seed: it is refused at build.

    Mesh-selected (mixed) elements run quasi-static mechanics only, so the start acceleration
    has no mixed-element case to cover.
    """
    import meshio

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    hexa = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)], dtype=float)
    tet = np.array([[3, 0, 0], [4, 0, 0], [3, 1, 0], [3, 0, 1]], dtype=float)
    mesh_path = tmp_path / "mixed.inp"
    meshio.write(
        mesh_path,
        meshio.Mesh(
            np.vstack((hexa, tet)),
            [
                ("hexahedron", np.array([[0, 1, 3, 2, 4, 5, 7, 6]])),
                ("tetra", np.array([[8, 9, 10, 11]])),
            ],
            point_sets={"held": np.array([0, 1, 2, 3, 8, 9, 10])},
            cell_sets={
                "10": [np.array([0]), np.empty(0, dtype=int)],
                "20": [np.empty(0, dtype=int), np.array([0])],
            },
        ),
    )
    raw = {
        "name": "mixed_explicit",
        "mesh": {"file": str(mesh_path), "element_type": "mesh", "integration": "full"},
        "physics": {
            "mechanics": {"formulation": "small_strain", "analysis_type": "explicit_dynamic"}
        },
        "materials": [
            {
                "id": 7,
                "regions": [10, 20],
                "type": "Elastic",
                "Elastic": {"E": E_YOUNG, "nu": 0.3, "rho": RHO},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "held", "components": ["z"], "value": 0.0}
            ],
            "loads": [{"type": "body_force", "region": "held", "value": [0.0, 0.0, 1.0]}],
        },
        "solver": {"time": {"total": 1e-6, "dt": "auto"}, **deepcopy(_EXPLICIT)},
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64", "field_allocation": "global"},
    }
    with pytest.raises(NotImplementedError, match="quasi-static mechanics"):
        UnifiedSimManager(config=SimConfig(**raw))


def _spy_guard_modes(monkeypatch, *, force_host):
    """Record the path of every ``StartStateGuard.take``; force the host path if asked."""
    from tifem.Sim_managers.strategies._initial_state import StartStateGuard

    modes = []
    take = StartStateGuard.take

    def recording_take(self):
        take(self)
        modes.append(self.mode)

    monkeypatch.setattr(StartStateGuard, "take", recording_take)
    if force_host:
        monkeypatch.setattr(StartStateGuard, "_plan", lambda self: ("host", "forced", None))
    return modes


def _guarded_start_and_steps(tmp_path, route_id):
    """Initialise, stretch the start state, run the guarded start again, take NSTEPS steps."""
    manager = _manager(tmp_path, route_id, "traction")
    strategy = manager.strategy
    strategy.initialize()
    stepper = _stepper(strategy)
    sim = stepper._sim
    u = sim.Displacement.to_numpy()
    u[:, 2] = _STRETCH * sim.position.to_numpy()[:, 2]
    sim.Displacement.from_numpy(u)
    # From the stretched state the evaluation moves the history, so the restore has work to do.
    stepper._start_acceleration()
    for step in range(1, NSTEPS + 1):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
    fields = manager.components.fields
    return {name: fields.get(name).to_numpy().tobytes() for name in sorted(fields.field_names)}


@pytest.mark.parametrize("route_id", ["plain_powerlaw", "forward_euler_phase_field"])
def test_device_clones_and_host_copies_give_the_same_state_bitwise(
    tmp_path, monkeypatch, fresh_taichi_cpu_runtime_per_test, route_id, bit_identity_init_kwargs
):
    """The host-copy path is the guard's earlier behaviour; the device path must match it."""
    ti = fresh_taichi_cpu_runtime_per_test
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, cpu_max_num_threads=1, **bit_identity_init_kwargs)

    device_modes = _spy_guard_modes(monkeypatch, force_host=False)
    device = _guarded_start_and_steps(tmp_path / "device", route_id)
    monkeypatch.undo()
    host_modes = _spy_guard_modes(monkeypatch, force_host=True)
    host = _guarded_start_and_steps(tmp_path / "host", route_id)

    assert device_modes == ["device", "device"]
    assert host_modes == ["host", "host"]
    assert device.keys() == host.keys()
    differing = [name for name in device if device[name] != host[name]]
    assert differing == []


def test_the_clone_tree_is_freed_when_the_start_evaluation_raises(tmp_path):
    from tisolvers.utils.snode_trees import snode_trees_in_use

    manager = _manager(tmp_path, "plain_powerlaw", "traction")
    strategy = manager.strategy
    stepper = _stepper(strategy)
    fields = manager.components.fields
    evaluate = stepper._evaluate_start_force
    before = {}
    trees_while_guarded = []

    def failing():
        before.update({n: fields.get(n).to_numpy().copy() for n in fields.field_names})
        evaluate()
        sim = stepper._sim
        sim.PEEQ.from_numpy(sim.PEEQ.to_numpy() + 1.0)
        trees_while_guarded.append(snode_trees_in_use())
        raise RuntimeError("injected start failure")

    stepper._evaluate_start_force = failing
    with pytest.raises(RuntimeError, match="injected start failure"):
        strategy.initialize()
    assert snode_trees_in_use() == trees_while_guarded[0] - 1
    # The guard keeps the force and the acceleration, which the caller owns.
    for name in sorted(fields.field_names - {"Acceleration", "Force"}):
        np.testing.assert_array_equal(fields.get(name).to_numpy(), before[name], err_msg=name)


def test_the_clone_tree_is_freed_when_the_force_snapshot_after_the_take_raises(
    tmp_path, monkeypatch
):
    """A failure between ``take`` and the evaluation (the ``Force`` snapshot) must still release."""
    from tifem.Sim_managers.strategies._initial_state import StartStateGuard
    from tisolvers.utils.snode_trees import snode_trees_in_use

    manager = _manager(tmp_path, "plain_powerlaw", "traction")
    strategy = manager.strategy
    stepper = _stepper(strategy)
    original_take = StartStateGuard.take
    trees = {}

    def failing_to_numpy():
        raise RuntimeError("injected force snapshot failure")

    def take_then_break_force_read(self):
        trees["before"] = snode_trees_in_use()
        original_take(self)
        trees["guarded"] = snode_trees_in_use()
        # The read that follows the take is the one that fails; earlier reads are untouched.
        monkeypatch.setattr(stepper._sim.Force, "to_numpy", failing_to_numpy, raising=False)

    monkeypatch.setattr(StartStateGuard, "take", take_then_break_force_read)
    with pytest.raises(RuntimeError, match="injected force snapshot failure"):
        strategy.initialize()
    assert trees["guarded"] == trees["before"] + 1
    assert snode_trees_in_use() == trees["before"]

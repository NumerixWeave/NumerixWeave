"""The quasi-static thermo-mechanical stagger stops on a relative displacement change.

The displacement measure is ``||u_k - u_(k-1)|| / max(||u_k||, 1e-6 * D * sqrt(n))`` (nodal L2
norms, ``n`` nodes, ``D`` the diagonal of the reference bounding box) against
``solver.mechanical.stagger_tol``; the phase-field change stays absolute under
``solver.damage.stagger_tol``.

* A free HEX8 bar with thermal eigenstrain, cooled from one end (f64, CPU), converges in a few
  passes per step under the default tolerances.
* Unit invariance: the same bar in millimetres (coordinates times 1000, conductivity times 1e6
  so the diffusion is unchanged) stops after the same number of passes at every step, with
  the temperature unchanged and the displacement 1000 times larger.
* A body at rest (uniform temperature at the stress-free value) converges on the first check.
* The measure itself does not depend on the number of nodes or the length unit, and the floor
  absorbs round-off displacements of a body at rest.
* ``solver.thermal.on_stagger_failure`` on a cooled free bar with a rate-form plastic card and
  ``max_stagger: 2`` (a moving step needs three passes): ``accept_last`` reports every step
  unconverged and commits it, so every old-state archive equals its current field and the next
  step starts from the kept pass; the default ``raise`` stops at step 1 with the pass count, the
  displacement change against its tolerance and the key that keeps the step. Cut-back is on by
  default but does not apply to this route.
* A small-strain plastic tangent is rebuilt on every pass (one assembly per pass): a pulled
  two-element bar that flows converges on both steps within the default ten passes. With the
  first pass's tangent reused, step 1 contracted by about 0.57 per pass and step 2 diverged.
* A phase-field-degraded small-strain stiffness is rebuilt on every pass too: it reads the
  current phase field (a clamped bar with spall damage, cooled from one end).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

from tifem.Sim_managers.allocation.field_registry import get_old_state_pairs
from tifem.Sim_managers.config import predicates

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

ALPHA = 1.2e-5  # [1/K]
NX = 4
STEPS = 3
T_REF = 300.0  # [K]


def _run(tmp_path, *, length_scale=1.0, cold_end=True):
    """Step the bar ``STEPS`` times; return passes, temperatures and displacements per step."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = eb.write_bar(tmp_path / "bar.inp", (0,) * NX)
    bcs = list(eb.dirichlet("free", NX))
    if cold_end:
        bcs.append({"field": "temperature", "region": "x0", "value": T_REF - 100.0})
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(0, alpha=ALPHA, t_sf=T_REF)],
        bcs,
        t0=T_REF,
        steps=STEPS,
    )
    raw["mesh"]["scale_factor"] = length_scale
    # Same diffusivity in the scaled length unit: conductivity [W / (unit K)] times scale^2.
    raw["materials"][0]["Thermal"]["conductivity"] = eb.K_TH * length_scale**2
    # Steps of 1e5 s: the diffusion length of each step is about the bar length.
    raw["solver"]["time"] = {"total": STEPS * 1.0e5, "dt": 1.0e5}
    # Default stagger tolerances on every field.
    raw["solver"].pop("damage")
    raw["solver"]["mechanical"].pop("stagger_tol")
    mgr = eb.build(raw)
    strategy = mgr.strategy
    strategy.initialize()
    sim = strategy._sim
    passes, temperature, displacement = [], [], []
    for step in range(1, STEPS + 1):
        strategy._step_count = step
        result = strategy._step()
        assert result.converged, f"step {step} did not converge in {result.iterations} passes"
        strategy._time = result.time
        passes.append(result.iterations)
        temperature.append(sim.Temperature.to_numpy().copy())
        displacement.append(sim.Displacement.to_numpy().copy())
    return strategy, passes, temperature, displacement


def test_cooled_bar_converges_in_a_few_passes(tmp_path):
    strategy, passes, _, displacement = _run(tmp_path)
    assert strategy._mech_tol == pytest.approx(1.0e-6)
    assert all(2 <= n <= 4 for n in passes), passes
    # The cold end keeps contracting the bar: the displacement changes at every step.
    norms = [float(np.linalg.norm(u)) for u in displacement]
    assert norms[0] > 0.0 and norms[1] > norms[0] and norms[2] > norms[1]


def test_stop_does_not_depend_on_the_length_unit(tmp_path):
    _, passes, temperature, displacement = _run(tmp_path / "m")
    _, passes_mm, temperature_mm, displacement_mm = _run(tmp_path / "mm", length_scale=1.0e3)
    assert passes_mm == passes
    for n in range(STEPS):
        np.testing.assert_allclose(temperature_mm[n], temperature[n], rtol=1e-10)
        scale = np.abs(displacement[n]).max()
        assert scale > 0.0
        np.testing.assert_allclose(
            displacement_mm[n], 1.0e3 * displacement[n], rtol=0, atol=1e-9 * 1.0e3 * scale
        )


def test_body_at_rest_converges_on_the_first_check(tmp_path):
    _, passes, temperature, displacement = _run(tmp_path, cold_end=False)
    assert passes == [1] * STEPS
    for n in range(STEPS):
        np.testing.assert_allclose(temperature[n], T_REF, rtol=1e-12)
        assert np.abs(displacement[n]).max() < 1.0e-12


def _bare_strategy(xyz):
    """A strategy shell that only runs the convergence check, on mesh coordinates ``xyz``."""
    from tifem.Sim_managers.strategies.staggered import StaggeredMultiPhysicsStrategy

    strategy = StaggeredMultiPhysicsStrategy.__new__(StaggeredMultiPhysicsStrategy)
    strategy._components = SimpleNamespace(mesh=SimpleNamespace(XYZnp=xyz))
    strategy._sim = None
    strategy._stagger_tol = strategy._thermal_tol = 1.0
    strategy._displacement_floor = 1.0e-6 * strategy._reference_diagonal()
    return strategy


def _box(n_side, length):
    g = np.linspace(0.0, length, n_side)
    return np.array([(x, y, z) for x in g for y in g for z in g])


def test_relative_measure_is_independent_of_mesh_size_and_length_unit():
    """Same per-node displacement on 8 or 64 nodes, in metres or millimetres."""
    outcomes = set()
    for n_side in (2, 4):
        for length in (1.0, 1.0e3):
            strategy = _bare_strategy(_box(n_side, length))
            assert strategy._reference_diagonal() == pytest.approx(length * np.sqrt(3.0))
            n = n_side**3
            old = {"displacement": np.full((n, 3), 2.0e-3 * length)}
            new = {"displacement": old["displacement"] * (1.0 + 1.0e-6)}
            for tol, expected in ((1.1e-6, True), (0.9e-6, False)):
                strategy._mech_tol = tol
                outcomes.add(strategy._check_stagger_convergence(new, old) is expected)
    assert outcomes == {True}


def test_floor_absorbs_round_off_of_a_body_at_rest():
    """Round-off displacements are measured against 1e-6 * D per node, not against themselves."""
    for length in (1.0, 1.0e3):
        strategy = _bare_strategy(_box(2, length))
        strategy._mech_tol = 1.0e-6
        diagonal = length * np.sqrt(3.0)
        rest = {"displacement": np.zeros((8, 3))}
        per_node = np.array([1.0, 0.0, 0.0])
        noise = {"displacement": np.tile(1.0e-15 * diagonal * per_node, (8, 1))}
        assert strategy._check_stagger_convergence(noise, rest)
        # The floor ends at a per-node displacement of 1e-6 * D: a change of 1.1e-12 * D on a
        # body that small is a real change under a 1e-6 tolerance.
        moved = {"displacement": np.tile(1.1e-12 * diagonal * per_node, (8, 1))}
        assert not strategy._check_stagger_convergence(moved, rest)
        settled = {"displacement": np.tile(0.9e-12 * diagonal * per_node, (8, 1))}
        assert strategy._check_stagger_convergence(settled, rest)


def test_without_mesh_coordinates_a_zero_field_converges_and_any_motion_does_not():
    strategy = _bare_strategy(None)
    strategy._mech_tol = 1.0e-6
    assert strategy._displacement_floor == 0.0
    rest = {"displacement": np.zeros((8, 3))}
    assert strategy._check_stagger_convergence({"displacement": np.zeros((8, 3))}, rest)
    assert not strategy._check_stagger_convergence({"displacement": np.full((8, 3), 1e-30)}, rest)


# Yield stress far above every thermal stress here: the return map stays elastic.
ELASTIC_POWER_LAW = {
    "sigma0": 5.0e10,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}


def _policy_raw(tmp_path, policy=None):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0,) * NX)
    bcs = [
        *eb.dirichlet("free", NX),
        {"field": "temperature", "region": "x0", "value": T_REF - 100.0},
    ]
    card = eb.card(0, kind="PowerLawModel", plastic=dict(ELASTIC_POWER_LAW), t_sf=T_REF)
    card["Thermal"]["QT_factor"] = 0.0
    raw = eb.bar_config(mesh, tmp_path / "out", [card], bcs, t0=T_REF, steps=STEPS)
    # Steps of 1e5 s: the diffusion length of each step is about the bar length.
    raw["solver"]["time"] = {"total": STEPS * 1.0e5, "dt": 1.0e5}
    raw["solver"]["mechanical"]["stagger_tol"] = 1.0e-6
    raw["solver"]["damage"]["max_stagger"] = 2
    if policy is not None:
        raw["solver"]["thermal"]["on_stagger_failure"] = policy
    return raw


def _old_state_pairs(config):
    return get_old_state_pairs(
        config.physics,
        has_plasticity=predicates.has_plasticity(config),
        has_finite_strain_plasticity=predicates.has_finite_strain_plasticity(config),
        pf_drive_fields=predicates.pf_drive_field_names(config),
        eigenstrain_rotation=predicates.uses_rate_form_eigenstrain_rotation(config),
    )


def test_accept_last_commits_every_kept_step(tmp_path):
    mgr = eb.build(_policy_raw(tmp_path, "accept_last"))
    strategy = mgr.strategy
    strategy.initialize()
    pairs = _old_state_pairs(mgr.config)
    names = {current for current, _ in pairs}
    assert {"Displacement", "Stress", "Strain", "EigTemp", "Temperature"} <= names
    kept = None
    for step in range(1, STEPS + 1):
        strategy._step_count = step
        if kept is not None:
            # The next step starts from the committed pass.
            for current, old in pairs:
                np.testing.assert_array_equal(mgr.fields.to_original_numpy(old), kept[current])
        result = strategy._step()
        strategy._time = result.time
        assert result.converged is False
        assert result.solver_failed is False
        assert result.iterations == 2
        assert result.metadata["stagger"]["changes"]["displacement"] > 1.0e-6
        for current, old in pairs:
            np.testing.assert_array_equal(
                mgr.fields.to_original_numpy(old),
                mgr.fields.to_original_numpy(current),
                err_msg=f"step {step}: {old} was not committed",
            )
        kept = {current: mgr.fields.to_original_numpy(current) for current in names}
    # The cold end keeps contracting the bar.
    assert np.abs(kept["Displacement"]).max() > 0.0


def test_default_raises_at_the_first_exhausted_step_without_cutback(tmp_path):
    mgr = eb.build(_policy_raw(tmp_path))
    assert mgr.config.solver.thermal.on_stagger_failure == "raise"
    assert mgr.config.solver.time.cutback.enabled is True
    assert mgr.strategy._cutback_config() is None
    with pytest.raises(RuntimeError) as info:
        mgr.run()
    message = str(info.value)
    for text in (
        "step 1 (t=100000, dt=100000)",
        "after 2 passes (solver.damage.max_stagger=2)",
        "displacement",
        "solver.mechanical.stagger_tol",
        "solver.thermal.on_stagger_failure: accept_last",
    ):
        assert text in message, message
    # Nothing of the failed step was committed.
    sim = eb.mech_sim(mgr)
    assert np.all(sim.Displacement0.to_numpy() == 0.0)
    assert np.abs(sim.Displacement.to_numpy()).max() > 0.0


FLOWING = {
    "sigma0": 3.0e8,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}


def test_every_pass_rebuilds_the_tangent_and_both_steps_converge(tmp_path):
    card = eb.card(0, kind="PowerLawModel", plastic=dict(FLOWING), alpha=0.0, t_sf=None)
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [card],
        eb.dirichlet("pulled", 2, end=0.008),
        eigenstrains=(),
        t0=300.0,
        steps=2,
    )
    raw["solver"].pop("damage")  # the default pass budget
    mgr = eb.build(raw)
    strategy = mgr.strategy
    strategy.initialize()
    assert strategy._max_stagger == 10
    op = strategy._mech_op
    for step in (1, 2):
        strategy._step_count = step
        before = op.tangent_revision
        result = strategy._step()
        strategy._time = result.time
        assert result.converged, f"step {step}: {result.iterations} passes"
        assert op.tangent_revision - before == result.iterations
    assert mgr.fields.to_original_numpy("PEEQ").max() > 1e-3  # it flowed


def test_every_pass_rebuilds_a_phase_field_degraded_small_strain_tangent(tmp_path):
    """The degraded-elastic stiffness reads the current phase field, so it is rebuilt per pass.

    A clamped small-strain bar with spall damage, cooled from one end.
    """
    pf = {
        "pf_type": "spall",
        "params": {
            "Gc": 2.7e3,
            "ell": 0.5,
            "kappa": 1.0e-8,
            "xi": 0.0,
            "m": 2.0,
            "a1": 1.0,
            "a2": 0.0,
            "eta_d": 0.0,
        },
    }
    damage = {
        "enabled": True,
        "model": "phase_field",
        "coupling": "staggered",
        "pf_type": "spall",
        "solver_approach": "history",
        "pf_viscosity": 0.0,
    }
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    bcs = [
        *eb.dirichlet("clamped", 2),
        {"field": "temperature", "region": "x0", "value": T_REF - 200.0},
    ]
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(0, alpha=ALPHA, t_sf=T_REF, pf=pf)],
        bcs,
        t0=T_REF,
        damage=damage,
        steps=2,
    )
    raw["solver"]["time"] = {"total": 2.0e4, "dt": 1.0e4}
    mgr = eb.build(raw)
    strategy = mgr.strategy
    strategy.initialize()
    op = strategy._mech_op
    assert op.is_small_strain
    passes = 0
    before = op.tangent_revision
    for step in (1, 2):
        strategy._step_count = step
        result = strategy._step()
        strategy._time = result.time
        assert result.converged
        passes += result.iterations
    assert passes > 2
    assert op.tangent_revision - before == passes

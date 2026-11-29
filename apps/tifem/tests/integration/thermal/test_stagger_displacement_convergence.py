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
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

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

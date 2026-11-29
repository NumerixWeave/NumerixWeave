"""The quasi-static thermo-mechanical stagger stops on a relative temperature change.

A free HEX8 bar with thermal eigenstrain conducts heat from a cold end (f64, CPU). Each pass of
the quasi-static stagger solves mechanics, then a backward-Euler thermal correction; the
temperature measure is ``||T_k - T_(k-1)|| / max(||T_k||, 1 K * sqrt(n))`` against
``solver.thermal.stagger_tol``, separate from the linear solve's ``rtol``.

* A tight tolerance converges: with ``rtol = 1e-13`` and ``stagger_tol = 1e-12`` every step
  stops within five passes (four here; the relative displacement check against
  ``solver.mechanical.stagger_tol = 1e-10`` sets the count). The former measure compared the
  absolute change in kelvin with ``rtol``; the round-off of ~300 K values stayed above 1e-13 K
  and no step converged.
* Scale invariance: the same problem with every temperature ten times larger (initial, held and
  stress-free temperatures; the expansion coefficient a tenth) has the same mechanics and a
  temperature field exactly ten times larger, and stops after the same number of passes at
  every step.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

ALPHA = 1.2e-5  # [1/K]
NX = 4
STEPS = 3


def _run(tmp_path, *, scale=1.0, stagger_tol=1.0e-12):
    t_ref = 300.0 * scale
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = eb.write_bar(tmp_path / "bar.inp", (0,) * NX)
    bcs = [
        *eb.dirichlet("free", NX),
        {"field": "temperature", "region": "x0", "value": t_ref - 100.0 * scale},
    ]
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(0, alpha=ALPHA / scale, t_sf=t_ref)],
        bcs,
        t0=t_ref,
        steps=STEPS,
    )
    # Steps of 1e5 s: the diffusion length of each step is about 1 m, so every node moves.
    raw["solver"]["time"] = {"total": STEPS * 1.0e5, "dt": 1.0e5}
    raw["solver"]["thermal"]["rtol"] = 1.0e-13
    raw["solver"]["thermal"]["stagger_tol"] = stagger_tol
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
    return passes, temperature, displacement


def test_tight_stagger_tolerance_converges_in_bounded_passes(tmp_path):
    passes, temperature, _ = _run(tmp_path)
    assert all(2 <= n <= 5 for n in passes), passes
    # The cold end keeps cooling the bar: the temperature field changes at every step.
    means = [float(t.mean()) for t in temperature]
    assert means[0] < 300.0 and means[1] < means[0] and means[2] < means[1]


def test_stop_does_not_depend_on_the_temperature_scale(tmp_path):
    passes, temperature, displacement = _run(tmp_path / "300K")
    passes_10, temperature_10, displacement_10 = _run(tmp_path / "3000K", scale=10.0)
    assert passes_10 == passes
    for n in range(STEPS):
        np.testing.assert_allclose(temperature_10[n], 10.0 * temperature[n], rtol=1e-12)
        scale = np.abs(displacement[n]).max()
        assert scale > 0.0
        np.testing.assert_allclose(displacement_10[n], displacement[n], rtol=0, atol=1e-9 * scale)


def test_relative_measure_is_independent_of_mesh_size_and_scale():
    """The measure itself: same per-node change on 8 or 64 nodes, at 300 K or 3000 K."""
    from types import SimpleNamespace

    from tifem.Sim_managers.strategies.staggered import StaggeredMultiPhysicsStrategy

    strategy = StaggeredMultiPhysicsStrategy.__new__(StaggeredMultiPhysicsStrategy)
    strategy._mech_tol = strategy._stagger_tol = 1.0
    strategy._sim = SimpleNamespace()
    outcomes = set()
    for n in (8, 64):
        for scale in (1.0, 10.0):
            old = {"temperature": np.full(n, 300.0 * scale)}
            new = {"temperature": old["temperature"] + 3.0e-4 * scale}
            for tol, expected in ((1.1e-6, True), (0.9e-6, False)):
                strategy._thermal_tol = tol
                outcomes.add(strategy._check_stagger_convergence(new, old) is expected)
    assert outcomes == {True}
    # A field at 0 K is measured against the 1 K-per-node floor.
    strategy._thermal_tol = 1.1e-6
    zero = {"temperature": np.zeros(8)}
    assert strategy._check_stagger_convergence({"temperature": np.full(8, 1.0e-6)}, zero)
    assert not strategy._check_stagger_convergence({"temperature": np.full(8, 1.2e-6)}, zero)

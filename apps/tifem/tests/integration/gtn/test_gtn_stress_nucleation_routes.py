"""Classical GTN stress nucleation through ``UnifiedSimManager`` on the single-material routes.

The column of ``_helpers.gtn_stress_nucleation_rig`` is loaded in uniaxial strain with
``q2 = 0`` and no strain nucleation, so ``f - f0`` is the stress-nucleated porosity alone.
Over a monotonic path it converges at first order to the exact integral of the Gaussian
rate ``B(u)`` in the driver ``u = sigma_bar + p`` (``SNUMX`` is the running maximum of
``u``); on a load-unload-reload path it stays flat until ``u`` passes its previous peak.
The running maximum survives step rejection, cut-back and checkpoint/restart.

``explicit_dynamic_thermal`` is explicit mechanics coupled to the heat equation
(``StaggeredMultiPhysicsStrategy``): its mechanical step is the explicit GTN strategy's, so it
meets the same references.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import gtn_stress_nucleation_rig as rig

from tifem.Sim_managers.strategies.base import StepResult

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_ROUTES = ("explicit_dynamic", "quasi_static", "explicit_dynamic_thermal")
_MONOTONIC = [(0.0, 0.0), (1.0, 0.01)]
_CYCLE = [(0.0, 0.0), (0.4, 0.005), (0.6, 0.003), (1.0, 0.01)]


def _ncdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _exact_nucleated(u_end):
    """Exact integral of B du from the initial threshold sigma_bar(0) + p(0) = sigma0."""
    p = rig.STRESS_NUCLEATION
    return p["f_N"] * (
        _ncdf((u_end - p["sig_N"]) / p["s_N"]) - _ncdf((rig.SIGMA0 - p["sig_N"]) / p["s_N"])
    )


def _route(route):
    """``rig.build`` keywords of a route id."""
    if route == "explicit_dynamic_thermal":
        return {"analysis": "explicit_dynamic", "thermal": True}
    return {"analysis": route}


def _run(tmp_path, analysis, table, n, **kwargs):
    manager = rig.build(tmp_path, **_route(analysis), strain_table=table, dt=1.0 / n, **kwargs)
    manager.strategy.initialize()
    history = [rig.gp_state(manager)]
    for _ in range(n):
        rig.step(manager)
        history.append(rig.gp_state(manager))
    return manager, history


@pytest.mark.parametrize("analysis", _ROUTES)
def test_monotonic_stress_nucleation_converges_to_the_gaussian_integral(tmp_path, analysis):
    errors = []
    for n in (40, 80, 160):
        manager, history = _run(tmp_path / str(n), analysis, _MONOTONIC, n)
        final = history[-1]
        f, chi = final["VolFrc"], final["SNUMX"]
        # Homogeneous column: every Gauss point carries the same state.
        np.testing.assert_allclose(f, f[0, 0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(chi, chi[0, 0], rtol=1e-12)
        assert np.all(np.diff([h["VolFrc"][0, 0] for h in history]) >= 0.0)
        # The driver ends well above the Gaussian, so the whole fraction is nucleated.
        exact = _exact_nucleated(float(chi[0, 0]))
        assert exact == pytest.approx(rig.STRESS_NUCLEATION["f_N"], rel=1e-9)
        errors.append(abs(float(f[0, 0]) - rig.F0 - exact))
        output = manager.strategy._get_output_fields()
        np.testing.assert_array_equal(output["snumx"], manager.SNUMX.to_numpy())
    assert errors[-1] < 2e-3 * rig.STRESS_NUCLEATION["f_N"], errors
    # First order: halving the step roughly halves the error.
    assert errors[1] / errors[0] < 0.6 and errors[2] / errors[1] < 0.6, errors


@pytest.mark.parametrize("analysis", _ROUTES)
def test_porosity_is_flat_until_the_driver_passes_its_previous_peak(tmp_path, analysis):
    n = 100
    _, history = _run(tmp_path, analysis, _CYCLE, n)
    f = np.array([h["VolFrc"][0, 0] for h in history])
    chi = np.array([h["SNUMX"][0, 0] for h in history])
    df = np.diff(f)
    assert df.min() == 0.0
    assert np.all(np.diff(chi) >= 0.0)
    # Every step that leaves the running maximum unchanged leaves the porosity unchanged.
    flat = np.diff(chi) == 0.0
    assert flat.sum() > 20
    np.testing.assert_array_equal(df[flat], 0.0)
    # Loading to t = 0.4 nucleated part of the Gaussian, the reload resumed above it.
    peak_step = 40
    assert 1e-3 < f[peak_step] - rig.F0 < 0.039
    resumed = int(np.flatnonzero(np.diff(chi)[peak_step:] > 0.0)[0]) + peak_step
    assert resumed > 60
    assert np.all(f[peak_step : resumed + 1] == f[peak_step])
    assert f[-1] - rig.F0 == pytest.approx(rig.STRESS_NUCLEATION["f_N"], rel=0.05)


@pytest.mark.parametrize("analysis", _ROUTES)
@pytest.mark.bit_identity
def test_disabled_block_matches_an_absent_block_bitwise(tmp_path, analysis):
    runs = {}
    for label, block in (("absent", None), ("disabled", {"enabled": False})):
        manager, _ = _run(tmp_path / label, analysis, _MONOTONIC, 20, stress_nucleation=block)
        assert not manager._materials[1].stress_nucleation
        runs[label] = rig.gp_state(manager)
    for name, value in runs["absent"].items():
        np.testing.assert_array_equal(runs["disabled"][name], value, err_msg=name)
    # No stress nucleation and no strain nucleation at q2 = 0: the porosity is unchanged.
    np.testing.assert_array_equal(runs["absent"]["VolFrc"], rig.F0)


def _has_field(manager, name):
    return manager.fields.has_field(name)


def _checkpointed_state(manager, names):
    """The run's fields ``names`` (as the checkpoint archive names them), on the host."""
    return {name: manager.fields.get(name).to_numpy().copy() for name in names}


@pytest.mark.parametrize("analysis", _ROUTES)
def test_restart_restores_and_continues_the_running_maximum(tmp_path, analysis):
    n, first = 40, 25
    checkpoint = tmp_path / "checkpoint"
    # The explicit checkpoint refuses time-varying prescribed motion: drive it by a constant
    # velocity (a monotonic path); the quasi-static run takes the unload-reload table.
    kwargs = {**_route(analysis), "dt": 1.0 / n}
    if kwargs["analysis"] == "explicit_dynamic":
        kwargs.update(strain_table=_MONOTONIC, strain_rate=0.01)
    else:
        kwargs.update(strain_table=_CYCLE)
    source = rig.build(
        tmp_path / "source",
        restart={"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint)},
        **kwargs,
    )
    strategy = source.strategy
    strategy.initialize()
    for _ in range(first):
        rig.step(source)
    nucleated = source.VolFrc.to_numpy() - rig.F0
    assert np.all(nucleated > 1e-3)  # restart past the first nucleation
    if analysis == "quasi_static":
        np.testing.assert_array_equal(source.SNUMX0.to_numpy(), source.SNUMX.to_numpy())
    strategy._checkpoint_save(first)
    with np.load(checkpoint / f"step_{first:08d}" / "fields.npz", allow_pickle=False) as archive:
        names = sorted(name for name in archive.files if _has_field(source, name))
        assert "SNUMX" in names and ("SNUMX0" in names) == (analysis == "quasi_static")
        assert "IsNuc" in names and "VolFrc" in names
        for name in names:
            np.testing.assert_array_equal(
                archive[name], source.fields.to_original_numpy(name), err_msg=name
            )
    saved = _checkpointed_state(source, names)

    target = rig.build(tmp_path / "target", restart={"restart_from": str(checkpoint)}, **kwargs)
    target.strategy.initialize()
    step, time, dt = target.strategy._checkpoint_load()
    assert step == first
    restored = _checkpointed_state(target, names)
    assert restored.keys() == saved.keys()
    for name, value in saved.items():
        np.testing.assert_array_equal(restored[name], value, err_msg=name)
    target.strategy._time, target.strategy._step_count = time, step
    target.strategy.dt = dt
    for _ in range(n - first):
        rig.step(source)
        rig.step(target)
    reference, continued = rig.gp_state(source), rig.gp_state(target)
    for name, value in reference.items():
        scale = max(float(np.abs(value).max()), 1.0)
        np.testing.assert_allclose(
            continued[name] / scale, value / scale, rtol=0, atol=1e-12, err_msg=name
        )
        if not np.array_equal(continued[name], value):
            print(
                f"{analysis}: continued {name} differs by {np.abs(continued[name] - value).max():.3e}"
            )
    assert float(reference["VolFrc"][0, 0]) - rig.F0 > 0.03


def test_implicit_cutback_restores_the_committed_running_maximum(tmp_path, monkeypatch):
    n = 40
    manager = rig.build(
        tmp_path, analysis="quasi_static", strain_table=_MONOTONIC, dt=1.0 / n, cutback=True
    )
    strategy = manager.strategy
    strategy.initialize()
    for _ in range(12):
        rig.step(manager)
    assert np.all(manager.VolFrc.to_numpy() > rig.F0)
    names = ("SNUMX", "SNUMX0", "VolFrc", "VolFrc0", "Stress", "Stress0", "PEEQ", "PEEQ0")
    before = {name: getattr(manager, name).to_numpy().copy() for name in names}

    # The first attempt runs the real step (which commits SNUMX0) and is then reported as
    # a failed solve, so the cut-back must restore both the live and the committed maximum.
    actual = strategy._step
    attempts = []

    def failing_first(*args, **kwargs):
        if len(attempts) == 1:  # the retry starts from the accepted state
            for name, value in before.items():
                np.testing.assert_array_equal(getattr(manager, name).to_numpy(), value, name)
        result = actual(*args, **kwargs)
        attempts.append(result.dt)
        if len(attempts) == 1:
            assert np.any(manager.SNUMX0.to_numpy() != before["SNUMX0"])
            return StepResult(
                step=result.step,
                time=result.time,
                dt=result.dt,
                converged=False,
                residual_norm=float("inf"),
                solver_failed=True,
            )
        return result

    monkeypatch.setattr(strategy, "_step", failing_first)
    rig.step(manager)
    assert len(attempts) == 3 and attempts[1] == pytest.approx(attempts[0] / 2)
    np.testing.assert_array_equal(manager.SNUMX0.to_numpy(), manager.SNUMX.to_numpy())
    assert np.all(manager.SNUMX.to_numpy() > before["SNUMX"])


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
def test_thermal_stagger_carries_the_committed_running_maximum(tmp_path, analysis):
    """The thermo-mechanical stagger reaches the same GTN kernels and commits SNUMX0.

    ``implicit_dynamic`` with GTN is reachable only through this stagger. The free middle
    plane oscillates there, so the driver rises and falls within the run.
    """
    n = 40
    manager = rig.build(
        tmp_path, analysis=analysis, strain_table=_MONOTONIC, dt=1.0 / n, thermal=True
    )
    assert type(manager.strategy).__name__ == "StaggeredMultiPhysicsStrategy"
    manager.strategy.initialize()
    f = [manager.VolFrc.to_numpy().copy()]
    chi = [manager.SNUMX.to_numpy().copy()]
    for _ in range(n):
        rig.step(manager)
        np.testing.assert_array_equal(manager.SNUMX0.to_numpy(), manager.SNUMX.to_numpy())
        np.testing.assert_array_equal(manager.VolFrc0.to_numpy(), manager.VolFrc.to_numpy())
        f.append(manager.VolFrc.to_numpy().copy())
        chi.append(manager.SNUMX.to_numpy().copy())
    f, chi = np.array(f), np.array(chi)
    assert np.all(np.diff(f, axis=0) >= 0.0)
    assert np.all(np.diff(chi, axis=0) >= 0.0)
    flat = np.diff(chi, axis=0) == 0.0
    np.testing.assert_array_equal(np.diff(f, axis=0)[flat], 0.0)
    assert np.all(f[-1] - rig.F0 > 1e-3)

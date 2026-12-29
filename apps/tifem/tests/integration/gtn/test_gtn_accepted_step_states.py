"""What an implicit step with a classical GTN card may accept.

* A step whose final state holds a failed local return goes the way of a failed solve: it is
  cut, or the run stops with the cut-back off. A failure at an earlier Newton iterate is
  no failure of the step. Routes: quasi-static, and with the heat equation the quasi-static
  stagger and implicit dynamics.
* A coalesced point is solved on its limit yield surface. It is no failure, with one card and
  with several.

The failures are marked on the integrator's flag after a real assembly, so every other part of
the step is the production path. The columns are loaded in uniaxial strain, in MPa.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import gtn_stress_nucleation_rig as rig
from _helpers.layered_column import column_manager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_STEPS = 10
_ROUTES = {
    "quasi_static": {"analysis": "quasi_static"},
    "quasi_static_thermal": {"analysis": "quasi_static", "thermal": True},
    "implicit_dynamic_thermal": {"analysis": "implicit_dynamic", "thermal": True},
}
_ARCHIVED = ("Stress0", "PEEQ0", "VolFrc0")


def _column(directory, route="quasi_static", *, strain=0.01, cutback=True):
    """The two-element column with dilatant GTN flow, initialized."""
    manager = rig.build(
        directory,
        **_ROUTES[route],
        strain_table=[(0.0, 0.0), (1.0, strain)],
        dt=1.0 / _STEPS,
        stress_nucleation=None,
        gtn={"q2": 1.0},
        cutback=cutback,
    )
    manager.strategy.initialize()
    return manager


def _mark_failures(manager, monkeypatch, fails):
    """Set the failure flag after each assembly for which ``fails(number)`` holds.

    Returns the list of assembly numbers seen, which starts at 1.
    """
    integrator = manager.components.fe_operators["mechanical"].integrator
    assemble = integrator.Calc_Inner_Force
    seen = []

    def marked():
        assemble()
        seen.append(len(seen) + 1)
        if fails(seen[-1]):
            integrator.accepted_return_flag()[None] = 1

    monkeypatch.setattr(integrator, "Calc_Inner_Force", marked)
    return seen


def _archived(manager):
    return {name: getattr(manager, name).to_numpy().copy() for name in _ARCHIVED}


@pytest.mark.parametrize("route", list(_ROUTES))
def test_a_failed_return_in_the_accepted_state_cuts_the_step(tmp_path, monkeypatch, route):
    manager = _column(tmp_path, route)
    strategy = manager.strategy
    first = rig.step(manager)
    assert first.metadata["cutback"]["cuts"] == 0
    nominal = float(strategy._dt)
    _mark_failures(manager, monkeypatch, lambda _number: strategy._dt > 0.75 * nominal)
    result = rig.step(manager)
    assert result.time == pytest.approx(2 * nominal)
    assert (result.metadata["cutback"]["cuts"], result.metadata["cutback"]["substeps"]) == (1, 2)
    np.testing.assert_array_equal(manager.PEEQ0.to_numpy(), manager.PEEQ.to_numpy())


@pytest.mark.parametrize("route", list(_ROUTES))
def test_a_failed_return_stops_a_run_without_cutback(tmp_path, monkeypatch, route):
    """Nothing is archived, and the message names the key that retries the step."""
    manager = _column(tmp_path, route, cutback=False)
    rig.step(manager)
    before = _archived(manager)
    _mark_failures(manager, monkeypatch, lambda _number: True)
    with pytest.raises(RuntimeError, match="local GTN return failed") as info:
        rig.step(manager)
    assert "solver.time.cutback.enabled: true" in str(info.value)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(manager, name).to_numpy(), value, err_msg=name)


def test_a_failed_return_at_an_earlier_iterate_is_no_failure(tmp_path, monkeypatch):
    manager = _column(tmp_path)
    rig.step(manager)
    seen = _mark_failures(manager, monkeypatch, lambda number: number == 1)
    result = rig.step(manager)
    assert len(seen) > 1
    assert result.metadata["cutback"]["cuts"] == 0


def test_solve_static_reports_a_failed_return(tmp_path, monkeypatch):
    manager = _column(tmp_path)
    rig.step(manager)
    # A cold start under the next load: a start at equilibrium would leave only round-off.
    time = manager.strategy._time + float(manager.strategy._dt)
    assert manager.solve_static(t=time).converged
    with monkeypatch.context() as patch:
        _mark_failures(manager, patch, lambda _number: True)
        failed = manager.solve_static(t=time)
    assert not failed.converged and failed.metadata["status"] == "material_failure"
    assert manager.solve_static(t=time).converged


def test_the_newton_warning_names_the_step_of_the_other_messages(tmp_path, monkeypatch, caplog):
    manager = _column(tmp_path)
    strategy = manager.strategy
    nominal = float(strategy._dt)
    _mark_failures(manager, monkeypatch, lambda _number: strategy._dt > 0.75 * nominal)
    with caplog.at_level("WARNING"):
        strategy._advance_execution_step(0)
    messages = [record.getMessage() for record in caplog.records]
    assert any(text.startswith("Newton did not converge at step 1,") for text in messages)
    assert any(text.startswith("Step 1: ") and "rolled back" in text for text in messages)
    assert not any("step 2" in text for text in messages)


def test_a_large_step_ends_on_the_yield_surface(tmp_path):
    """One element stretched by 3.4 % in one step, laterally held.

    The mean stress a void volume fraction of 0.001 can carry is about 4.3 flow stresses, and
    it falls as the void grows. An accepted wrong root had an axial stress of 9075 MPa. The
    effective porosity, equal to the porosity below coalescence, is written with the state.
    """
    card = {
        "type": "PowerLawModel",
        "Elastic": {"E": 200.0e3, "nu": 0.3, "rho": 7.85e-9},
        "Plastic": {
            "sigma0": 350.0,
            "eps0": (350.0 / 900.0) ** (1.0 / 0.15),
            "n": 0.15,
            "edot0": 1.0,
            "m": 0.0,
            "k": 0.0,
            "T_melt": 1800.0,
        },
        "Thermal": {"specific_heat": 4.6e8, "QT_factor": 0.0},
        "GTN": {
            "q1": 1.5,
            "q2": 1.0,
            "fc": 0.12,
            "ff": 0.25,
            "f_N": 0.0,
            "initial_void_fraction": 0.001,
            "update_flag": "implicit",
        },
    }
    end = {"type": "ramp", "start": 0.0, "end": 0.0337, "t_start": 0.0, "t_end": 1.0}
    manager = _prescribed(tmp_path, {1: card}, (1,), [0.0, end])
    manager.strategy.initialize()
    result = manager.strategy._advance()
    assert result.converged and result.time == 1.0
    stress = manager.Stress.to_numpy()
    assert 0.0 < stress[..., 2].max() < 2000.0
    porosity = manager.VolFrc.to_numpy()
    assert manager.PEEQ.to_numpy().min() > 0.0
    assert porosity.min() > 0.02 and porosity.max() < 0.12  # grown, below coalescence
    np.testing.assert_allclose(manager.Fstar.to_numpy(), porosity, rtol=1e-14)


def _prescribed(directory, cards, owners, heights):
    """A column whose node planes have the axial displacements ``heights``, for one step."""
    held = {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}
    planes = [
        {"field": "displacement", "region": f"z{level}", "components": ["z"], "value": value}
        for level, value in enumerate(heights)
    ]
    return column_manager(
        directory,
        cards,
        owners,
        analysis="quasi_static",
        formulation="total_lagrangian",
        dirichlet=[held, *planes],
        time={"total": 1.0, "dt": 1.0},
        mechanical={"rtol": 1e-10, "atol": 1e-10, "load_predictor": "none", "maxiter": 40},
        damage={"enabled": True, "model": "gtn"},
    )


def _coalesce(manager, porosity=0.24):
    """Set the start-of-step porosity above the limit (0.2371 for fc = 0.15, ff = 0.25)."""
    for name in ("VolFrc", "VolFrc0"):
        getattr(manager, name).fill(porosity)


# Bound of the axial stress on the limit surface, over the flow stress: |p| <= 0.0703 and
# q <= 0.1 give at most 0.137 for the sum p + 2 q / 3.
_REST_STRENGTH = 0.138


def test_a_coalesced_column_carries_only_its_rest_strength(tmp_path):
    manager = _column(tmp_path)
    _coalesce(manager)
    for _ in range(2):
        result = rig.step(manager)
        flow = rig.SIGMA0 * (1.0 + manager.PEEQ0.to_numpy().max() / rig.EPS0)
        assert result.metadata["cutback"]["cuts"] == 0
        axial = manager.Stress.to_numpy()[..., 2]
        assert axial.min() > 0.0 and axial.max() <= _REST_STRENGTH * flow
        np.testing.assert_allclose(manager.VolFrc.to_numpy(), 0.24, rtol=1e-14)


def test_a_coalesced_card_does_not_reject_a_run_with_several_cards(tmp_path):
    elastic, porous = 7, 55
    card = {
        "type": "PowerLawModel",
        "Elastic": {"E": rig.E, "nu": rig.NU, "rho": rig.RHO},
        "Plastic": {
            "sigma0": rig.SIGMA0,
            "eps0": rig.EPS0,
            "n": rig.HARD_N,
            "edot0": 1.0,
            "m": 0.0,
            "k": 0.0,
            "T_melt": 1793.0,
        },
        "Thermal": {"specific_heat": 0.5, "QT_factor": 0.0},
        "GTN": {
            "q1": 1.5,
            "q2": 1.0,
            "fc": 0.15,
            "ff": 0.25,
            "f_N": 0.0,
            "initial_void_fraction": rig.F0,
            "update_flag": "implicit",
        },
    }
    cards = {
        elastic: {"type": "Elastic", "Elastic": {"E": 1.1e5, "nu": 0.21, "rho": 6000.0}},
        porous: card,
    }
    ramps = [
        {"type": "ramp", "start": 0.0, "end": 0.004 * level, "t_start": 0.0, "t_end": 1.0}
        for level in range(3)
    ]
    manager = _prescribed(tmp_path, cards, (elastic, porous), ramps)
    manager.strategy.initialize()
    _coalesce(manager)
    result = manager.strategy._advance()
    assert result.converged and result.metadata["cutback"]["cuts"] == 0
    axial = manager.fields.to_original_numpy("Stress")[1, :, 2]
    flow = rig.SIGMA0 * (1.0 + manager.fields.to_original_numpy("PEEQ")[1].max() / rig.EPS0)
    assert axial.min() > 0.0 and axial.max() <= _REST_STRENGTH * flow

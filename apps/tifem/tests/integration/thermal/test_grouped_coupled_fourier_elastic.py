"""Checked grouped mechanics–Fourier step with an Elastic owner beside a PowerLaw owner.

The fixture is the two-owner bar of ``test_grouped_coupled_fourier.py`` with owner 7 turned
into an Elastic card of the same density, heat capacity and conductivity. The Elastic owner
runs the constant elastic integrator, reports no return-map flag and produces no heat; the
checked step must still take one coupled trial per step, and every step must satisfy the
same per-step heat oracle: a backward-Euler, lumped-capacity 1-D solution driven by the
plastic work of the PowerLaw owner.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as ElasticIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as PlasticIntegrator,
)
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_spec = importlib.util.spec_from_file_location(
    "_grouped_coupled_fourier_fixture", Path(__file__).with_name("test_grouped_coupled_fourier.py")
)
assert _spec is not None and _spec.loader is not None
coupled = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(coupled)
pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_ELASTIC_OWNER = coupled.OWNERS[0]


def _elastic_card(raw):
    index = next(i for i, card in enumerate(raw["materials"]) if card["id"] == _ELASTIC_OWNER)
    plastic = raw["materials"][index]
    raw["materials"][index] = {
        "id": _ELASTIC_OWNER,
        "regions": plastic["regions"],
        "type": "Elastic",
        "Elastic": {"E": 1.3e11, "nu": 0.27, "rho": plastic["Elastic"]["rho"]},
        "Thermal": {
            "specific_heat": plastic["Thermal"]["specific_heat"],
            "conductivity": plastic["Thermal"]["conductivity"],
            "thermal_expansion": 0.0,
        },
    }


def _element_loads(manager, owners):
    """Nodal heat loads per step from the observed plastic power, as the oracle builds them."""
    quadrature = manager.element.GPs.to_numpy()
    weight = manager.Vol0.to_numpy() * quadrature[:, 3]
    fraction = 0.5 * (1.0 + quadrature[:, 0])
    heat_fraction = coupled.HEATING[[coupled.OWNERS.index(owner) for owner in owners], None]
    peeq_old = manager.PEEQ.to_numpy()

    def load():
        nonlocal peeq_old
        peeq = manager.PEEQ.to_numpy()
        vm = coupled.fixture._von_mises(manager.Stress.to_numpy())
        power = heat_fraction * vm * (peeq - peeq_old) / coupled.DT * weight
        peeq_old = peeq
        nodal = np.zeros(len(owners) + 1)
        for e, local in enumerate(power):
            nodal[e] += np.dot(1.0 - fraction, local)
            nodal[e + 1] += np.dot(fraction, local)
        return nodal

    return load


@pytest.mark.parametrize("order", ["original", "reversed"])
def test_elastic_owner_keeps_the_checked_heat_balance(
    tmp_path, monkeypatch, record_property, order
):
    owners = list(coupled.OWNERS)
    path, _ = coupled._configure(
        tmp_path, owners if order == "original" else owners[::-1], owner_sequence=owners
    )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    _elastic_card(raw)
    path.write_text(yaml.safe_dump(raw))
    manager = UnifiedSimManager(config_path=path)
    assert manager.components.fe_operators["thermal"].integrator.has_checked_trial
    mechanical = manager.components.fe_operators["mechanical"]
    assert sorted(type(sub.integrator).__name__ for sub in mechanical.group_operators) == sorted(
        [ElasticIntegrator.__name__, PlasticIntegrator.__name__]
    )
    assert (
        sum(isinstance(sub.integrator, ElasticIntegrator) for sub in mechanical.group_operators)
        == 1
    )
    assert len(mechanical.trial_state_fields()) == 1
    strategy = manager.strategy

    check = coupled._thermal_oracle(manager, owners)
    load = _element_loads(manager, owners)
    # The same heat in a bar whose owners' thermal properties are exchanged.
    capacity, effective = coupled._thermal_reference(owners[::-1])
    swapped = np.full(len(owners) + 1, coupled.T0)
    levels = np.rint(manager.position.to_numpy()[:, 0] / (coupled.fixture.H_MM * 1.0e-3)).astype(
        int
    )
    elastic_element = owners.index(_ELASTIC_OWNER)
    advance = strategy._advance
    heat = []
    margin = []

    def capture():
        nonlocal swapped
        result = advance()
        assert result.converged
        nodal = load()
        actual, step_heat = check()
        heat.append(step_heat)
        swapped = np.linalg.solve(effective, capacity * swapped + coupled.DT * nodal)
        margin.append(np.abs(swapped[levels] - actual).max() / np.abs(actual - coupled.T0).max())
        return result

    monkeypatch.setattr(strategy, "_advance", capture)
    manager.run()
    assert len(heat) == coupled.STEPS
    assert strategy.time == pytest.approx(coupled.STEPS * coupled.DT)
    total = np.sum(heat, axis=0)
    assert total[elastic_element] == 0.0 and np.all(np.delete(total, elastic_element) > 0.0)
    np.testing.assert_array_equal(manager.PEEQ.to_numpy()[elastic_element], 0.0)
    # Conduction heated the Elastic owner's far end.
    far = levels == (0 if elastic_element == 0 else len(owners))
    assert manager.Temperature.to_numpy()[far].min() > coupled.T0
    record_property("swap_margin", float(max(margin)))
    assert max(margin) > 1.0e-3

"""``optimization.native_gtn_tangent_store`` and ``optimization.native_generalized_gtn_lu``.

Both default off, are experimental (validation names each path without the run-level opt-in)
and are applied by the operator factory to the matching GTN integrators only.
"""

import logging
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from ticonstit.GTN.generalized_stress_return import GeneralizedGTNReturn
from tifem.FE_integrators.FE_integrator_Disp_Generalized_GTN import (
    GroupedExplicitGeneralizedGTNIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_Generalized_GTN import (
    MechanicalIntegrator as GeneralizedGTNIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_GTN import (
    GroupedExplicitGTNIntegrator,
    GroupedImplicitGTNIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_GTN import MechanicalIntegrator as GTNIntegrator
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as PlasticIntegrator,
)
from tifem.Sim_managers.config.schema import OptimizationConfig, SimConfig
from tifem.Sim_managers.factories.operator_factory import _enable_native_gtn_paths

SWITCHES = ("native_gtn_tangent_store", "native_generalized_gtn_lu")


def _config() -> dict:
    return {
        "name": "native_gtn_switches",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {"mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"}},
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ]
        },
        "solver": {"time": {"total": 1.0, "dt": 0.001}},
    }


@pytest.mark.parametrize("name", SWITCHES)
def test_switch_defaults_off(name):
    assert getattr(OptimizationConfig(), name) is False
    assert getattr(SimConfig.model_validate(_config()).optimization, name) is False


@pytest.mark.parametrize("name", SWITCHES)
def test_switch_needs_the_experimental_opt_in_and_names_itself(name):
    raw = _config()
    raw["optimization"] = {name: True}
    with pytest.raises(ValidationError, match="allow_experimental: true") as exc:
        SimConfig.model_validate(raw)
    assert name in str(exc.value)
    raw["allow_experimental"] = True
    assert getattr(SimConfig.model_validate(raw).optimization, name) is True


def test_switches_are_booleans():
    with pytest.raises(ValidationError):
        OptimizationConfig(native_gtn_tangent_store="native")


def _bare(cls, **attributes):
    """An instance without ``__init__``: the factory reads only its class and attributes."""
    instance = object.__new__(cls)
    for name, value in attributes.items():
        setattr(instance, name, value)
    return instance


def _options(store=False, lu=False):
    return SimpleNamespace(
        optimization=SimpleNamespace(native_gtn_tangent_store=store, native_generalized_gtn_lu=lu)
    )


def _generalized(cls, attribute):
    core = _bare(GeneralizedGTNReturn, native_lu9=False)
    integrator = _bare(cls, **{attribute: SimpleNamespace(core=core)})
    return integrator, core


def _grouped(*integrators):
    return SimpleNamespace(
        group_operators=tuple(SimpleNamespace(integrator=i) for i in integrators)
    )


def test_tangent_store_switch_arms_classical_gtn_only():
    classical = [_bare(cls) for cls in (GTNIntegrator, GroupedExplicitGTNIntegrator)]
    classical.append(_bare(GroupedImplicitGTNIntegrator))
    plastic = _bare(PlasticIntegrator)
    generalized, core = _generalized(GeneralizedGTNIntegrator, "_porous")
    armed = _enable_native_gtn_paths(
        _options(store=True), None, _grouped(*classical, plastic, generalized)
    )
    assert armed == ["native_gtn_tangent_store"]
    assert all(i._native_tangent_store_opt_in is True for i in classical)
    assert plastic._native_tangent_store_opt_in is False
    assert generalized._native_tangent_store_opt_in is False
    assert core.native_lu9 is False


@pytest.mark.parametrize(
    "cls, attribute",
    [(GeneralizedGTNIntegrator, "_porous"), (GroupedExplicitGeneralizedGTNIntegrator, "_constit")],
)
def test_lu_switch_arms_generalized_gtn_only(cls, attribute):
    classical = _bare(GTNIntegrator)
    generalized, core = _generalized(cls, attribute)
    armed = _enable_native_gtn_paths(_options(lu=True), None, _grouped(classical, generalized))
    assert armed == ["native_generalized_gtn_lu"]
    assert core.native_lu9 is True
    assert classical._native_tangent_store_opt_in is False


def test_switches_off_change_nothing():
    classical = _bare(GTNIntegrator)
    generalized, core = _generalized(GeneralizedGTNIntegrator, "_porous")
    assert _enable_native_gtn_paths(_options(), None, _grouped(classical, generalized)) == []
    assert classical._native_tangent_store_opt_in is False
    assert core.native_lu9 is False


def test_switch_without_its_model_warns(caplog):
    with caplog.at_level(logging.WARNING):
        armed = _enable_native_gtn_paths(
            _options(store=True, lu=True),
            None,
            SimpleNamespace(integrator=_bare(PlasticIntegrator)),
        )
    assert armed == []
    assert "native_gtn_tangent_store" in caplog.text
    assert "native_generalized_gtn_lu" in caplog.text

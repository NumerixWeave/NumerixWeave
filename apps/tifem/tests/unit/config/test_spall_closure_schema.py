"""``deviatoric_spall_closure: mean_stress_unilateral``: the deprecated alias and the elastic refusal.

The closure (formerly ``amor_tension``, which it is not) acts in the plastic and GTN return maps.
The old name is accepted with a ``DeprecationWarning`` and stored under the new one, so dumps
write ``mean_stress_unilateral``. On a configuration without a ``Plastic`` card or GTN damage
(the degraded-elastic phase-field route) it is refused instead of silently ignored.
"""

from __future__ import annotations

import copy
from contextlib import nullcontext

import pytest
from _helpers.explicit_pf_bar import config as plastic_config
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import PFModelParams, SimConfig


def test_amor_tension_is_a_deprecated_alias_dumped_under_the_new_name():
    with pytest.warns(DeprecationWarning, match="'mean_stress_unilateral'"):
        pf = PFModelParams(pf_type="spall", deviatoric_spall_closure="amor_tension")
    assert pf.deviatoric_spall_closure == "mean_stress_unilateral"
    assert pf.model_dump()["deviatoric_spall_closure"] == "mean_stress_unilateral"
    assert PFModelParams().deviatoric_spall_closure == "none"  # the default is unchanged


def test_plastic_route_accepts_the_closure_and_the_alias():
    cfg = SimConfig(**plastic_config("mean_stress_unilateral"))
    assert cfg.materials[0].PF_model.deviatoric_spall_closure == "mean_stress_unilateral"
    with pytest.warns(DeprecationWarning):
        cfg = SimConfig(**plastic_config("amor_tension"))
    assert cfg.materials[0].PF_model.deviatoric_spall_closure == "mean_stress_unilateral"


def _elastic(closure: str) -> dict:
    raw = copy.deepcopy(plastic_config(closure))
    raw["physics"]["mechanics"]["analysis_type"] = "quasi_static"
    raw["physics"]["mechanics"]["formulation"] = "small_strain"
    raw["physics"]["damage"]["solver_approach"] = "damage_solver"
    card = raw["materials"][0]
    card["type"] = "Elastic"
    card.pop("Plastic")
    # A quasi-static solve has no velocity, so the bar's end velocities become displacements.
    for dbc in raw["boundary_conditions"]["dirichlet"]:
        if dbc["field"] == "velocity":
            dbc["field"] = "displacement"
            dbc["value"] = 1.0e-3 if dbc["value"] > 0 else -1.0e-3
    raw["solver"] = {
        "time": {"total": 1.0, "dt": 0.1},
        "mechanical": {"type": "newton_krylov"},
        "damage": {"type": "staggered_iteration", "phi_solver": {"type": "fista"}},
    }
    return raw


@pytest.mark.parametrize("closure", ["mean_stress_unilateral", "amor_tension"])
def test_degraded_elastic_route_refuses_the_closure_and_names_the_splits(closure):
    expect = pytest.warns(DeprecationWarning) if closure == "amor_tension" else nullcontext()
    with expect, pytest.raises(ValidationError) as caught:
        SimConfig(**_elastic(closure))
    message = str(caught.value)
    assert "plastic and GTN return maps only" in message
    assert "'modal_amor'" in message and "'spectral'" in message


def test_degraded_elastic_route_keeps_none():
    assert SimConfig(**_elastic("none")).materials[0].PF_model.deviatoric_spall_closure == "none"

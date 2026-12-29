"""Routing of a ``type: Law`` card, checked without building a simulation.

The route selection, the integrator import, the grouping signature and the integrator's own
refusals are host-side decisions; none of them needs a Taichi runtime.
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import taichi as ti

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.material_factory import (
    _constitutive_signature,
    _material_config_to_dict,
    build_user_law,
)
from tifem.Sim_managers.factories.operator_factory import (
    MechanicalRoute,
    _import_integrator,
    _select_integrator_class,
    select_mechanical_route,
)

LAW = {
    "name": "Chaboche",
    "params": {
        "sigma0": 200.0e6,
        "Q": 100.0e6,
        "b": 10.0,
        "backstress": [{"C": 60.0e9, "gamma": 600.0}, {"C": 2.0e9, "gamma": 10.0}],
    },
}


def _config(tmp_path, law=None, card=None):
    mesh = tmp_path / "one.inp"
    mesh.write_text("")
    card = card or {
        "type": "Law",
        "Physical": {"rho": 7850.0},
        "Elastic": {"E": 200.0e9, "nu": 0.3},
        "Law": deepcopy(law or LAW),
    }
    raw = {
        "name": "law_route",
        "allow_experimental": True,
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "explicit_dynamic",
                "geometric_stiffness": False,
            }
        },
        "materials": [{"id": 1, "regions": [1], **card}],
        "boundary_conditions": {"dirichlet": [], "loads": []},
        "solver": {
            "time": {"total": 1.0e-6, "dt": 1.0e-8},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(tmp_path / "out"), "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    return SimConfig(**raw)


def _signature(config):
    raw = _material_config_to_dict(config.materials[0])
    return _constitutive_signature(raw, strain_formulation="small_strain", dtype=ti.f64)


def test_a_law_card_selects_its_own_route_before_any_other(tmp_path):
    config = _config(tmp_path)
    route = select_mechanical_route(config, None)
    assert route.kind is MechanicalRoute.USER_LAW
    assert route.formulation == "small_strain"


def test_the_displacement_integrator_import_refuses_a_law_card(tmp_path):
    config = _config(tmp_path)
    key = _select_integrator_class(config)
    assert key == "disp"
    with pytest.raises(NotImplementedError, match="Law card runs on its own route"):
        _import_integrator(key, config)


def test_the_signature_keys_on_law_name_and_structure_not_on_values(tmp_path):
    base = _signature(_config(tmp_path))
    assert base.criterion_class == "user_law"
    assert base.hardening_class == "Law:Chaboche"
    assert base.integration_algorithm == "user_law:('Chaboche', '1', 'f64', 'n_back', 2)"

    other_values = deepcopy(LAW)
    other_values["params"]["sigma0"] = 150.0e6
    other_values["params"]["backstress"][1]["C"] = 1.0e9
    assert _signature(_config(tmp_path, other_values)) == base

    one_backstress = deepcopy(LAW)
    one_backstress["params"]["backstress"] = one_backstress["params"]["backstress"][:1]
    assert _signature(_config(tmp_path, one_backstress)) != base


def test_a_law_card_never_shares_a_signature_with_a_j2_card(tmp_path):
    voce = {
        "type": "VoceHardening",
        "Physical": {"rho": 7850.0, "cp": 460.0},
        "Elastic": {"E": 200.0e9, "nu": 0.3},
        "Plastic": {
            "sigma0": 200.0e6,
            "Q_inf": 100.0e6,
            "b": 10.0,
            "edot0": 1.0,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        },
    }
    j2 = _signature(_config(tmp_path, card=voce))
    assert j2.criterion_class != "user_law"
    assert j2 != _signature(_config(tmp_path))


def test_the_law_build_refuses_f32(tmp_path):
    card = _config(tmp_path).materials[0]
    with pytest.raises(ValueError, match=r"materials\[id=1\]: a Law card runs in f64 only"):
        build_user_law(card, ti.f32)


def _sim(**overrides):
    law = SimpleNamespace(resolved=object(), update=lambda *a: None)
    sim = SimpleNamespace(
        Constit=law,
        default_fp=ti.f64,
        dim=3,
        nverts=8,
        element=SimpleNamespace(nGP=8),
    )
    for key, value in overrides.items():
        setattr(sim, key, value)
    return sim


@pytest.mark.parametrize(
    ("overrides", "error", "match"),
    [
        ({"Constit": SimpleNamespace()}, TypeError, "needs a law built by its spec"),
        ({"Constit": SimpleNamespace(resolved=None, update=None)}, TypeError, "built by its spec"),
        ({"default_fp": ti.f32}, ValueError, "f64 only"),
        (
            {"nverts": 20, "element": SimpleNamespace(nGP=27)},
            ValueError,
            "full-integration HEX8 or on a table element",
        ),
        (
            {"element": SimpleNamespace(nGP=1)},
            ValueError,
            "full-integration HEX8 or on a table element",
        ),
        (
            {"nverts": 4, "element": SimpleNamespace(nGP=1)},
            ValueError,
            "full-integration HEX8 or on a table element",
        ),
    ],
    ids=["no-law", "unbuilt-law", "f32", "hex20", "reduced-hex8", "tet4"],
)
def test_the_integrator_refuses_what_it_does_not_run(overrides, error, match):
    from tifem.FE_integrators.FE_integrator_Disp_UserLaw import UserLawIntegrator

    with pytest.raises(error, match=match):
        UserLawIntegrator(_sim(**overrides))

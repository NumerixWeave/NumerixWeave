"""Configurations the schema refuses because the run would refuse them at its start.

The document alone decides each of them. Every test checks the field the error points at and a
neighbouring configuration that stays valid. The restart with element erosion is in
``test_erosion_schema.py``; the checks of the run itself are in the integration tests.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from _helpers.explicit_pf_bar import config as explicit_bar
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig

_COHESIVE = {
    "sigma_n": 30.0e6,
    "sigma_s": 60.0e6,
    "G_Ic": 280.0,
    "G_IIc": 800.0,
    "K_n": 1.0e14,
    "K_s": 1.0e14,
}
_ROLLER = {
    "name": "support",
    "axis": [0, 1, 0],
    "radius": 1.5,
    "center": [0.0, 0.0, -1.5],
    "region": "bottom_face",
    "penalty": 1.0e6,
}


def _interface(*, path: bool, block: str | None = "cohesive_block") -> dict[str, Any]:
    """A quasi-static deck with an elastic and a cohesive card."""
    raw: dict[str, Any] = {
        "name": "interface",
        "allow_experimental": True,
        "mesh": {"file": "unused.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "quasi_static", "formulation": "total_lagrangian"}
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 70.0e9, "nu": 0.3, "rho": 1600.0},
            },
            {"id": 1, "regions": [1], "type": "Cohesive", "Cohesive": dict(_COHESIVE)},
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "bottom", "value": 0.0},
                {
                    "field": "displacement",
                    "region": "top",
                    "components": ["z"],
                    "value": {"type": "ramp", "start": 0.0, "end": 1.0e-3, "t_end": 1.0},
                },
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 0.01},
            "mechanical": {"linear_solver": "gmres", "preconditioner": "diagonal"},
        },
    }
    if block is not None:
        raw["mesh"][block] = "COH"
    if path:
        raw["solver"]["path"] = "arc_length"
        raw["solver"]["arc_length"] = {"dlam0": 0.02, "control": {"type": "spherical"}}
    return raw


def _refused_at(raw: dict[str, Any], *location: str | int) -> str:
    """The message of the one error, which points at ``location``."""
    with pytest.raises(ValidationError) as caught:
        SimConfig(**raw)
    (error,) = caught.value.errors()
    assert error["loc"] == location
    return error["msg"]


# ---------------------------------------------------------------- phase-field cards


def test_a_phase_field_card_needs_its_params():
    raw = explicit_bar()
    SimConfig(**raw)
    del raw["materials"][0]["PF_model"]["params"]
    assert "needs params" in _refused_at(raw, "materials", 0, "PF_model", "params")


def test_a_card_that_builds_no_phase_field_needs_no_params():
    raw = _interface(path=False)
    raw["materials"][1]["PF_model"] = {"pf_type": "spall"}
    SimConfig(**raw)


def test_the_document_diagnostic_points_at_the_params():
    from nw_capabilities.contracts import DocumentEnvelope, DocumentSource, SourceFormat
    from tifem.capabilities.documents import DOCUMENT_VERSION, SCHEMA_ID, evaluate_document

    raw = explicit_bar()
    del raw["materials"][0]["PF_model"]["params"]
    evaluation = evaluate_document(
        DocumentEnvelope(
            app_id="tifem",
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
            source=DocumentSource(format=SourceFormat.YAML),
            authored=raw,
        )
    )
    assert not evaluation.valid
    assert "/materials/0/PF_model/params" in [d.pointer for d in evaluation.diagnostics]


def test_the_mesh_selected_route_refuses_damage():
    raw = explicit_bar()
    raw["mesh"]["element_type"] = "mesh"
    assert "physics.damage" in _refused_at(raw, "mesh", "element_type")


# ---------------------------------------------------------------- crack_normal


def _quasi_static(raw: dict[str, Any]) -> None:
    raw["physics"]["mechanics"]["analysis_type"] = "quasi_static"
    raw["solver"]["mechanical"] = {"type": "newton_krylov", "linear_solver": "cg"}
    raw["solver"]["time"] = {"total": 1.0, "dt": 0.5, "n_steps": 2}
    for entry in raw["boundary_conditions"]["dirichlet"]:
        entry.update(field="displacement", value=1.0e-3)


def _thermal(raw: dict[str, Any]) -> None:
    raw["physics"]["thermal"] = {
        "enabled": True,
        "coupling": "staggered",
        "initial_temperature": 293.15,
    }
    raw["materials"][0]["Thermal"] = {"thermal_expansion": 0.0, "conductivity": 45.0}
    raw["solver"]["thermal"] = {
        "type": "implicit",
        "linear_solver": "cg",
        "preconditioner": "diagonal",
    }


def _hourglass(raw: dict[str, Any]) -> None:
    raw["mesh"].update(integration="reduced", hourglass_control="deviatoric_fluctuation")


def _eos(raw: dict[str, Any]) -> None:
    raw["materials"][0]["EOS"] = {
        "eos_type": "Gruneisen",
        "C0": 4570.0,
        "S1": 1.49,
        "gamma0": 1.93,
    }


@pytest.mark.parametrize(
    ("change", "location"),
    [
        (_quasi_static, ("materials", 0, "PF_model", "deviatoric_spall_closure")),
        (_thermal, ("physics", "thermal", "enabled")),
        (_hourglass, ("mesh", "hourglass_control")),
        (_eos, ("materials", 0, "EOS")),
    ],
)
def test_crack_normal_is_refused_off_its_route(change, location):
    SimConfig(**explicit_bar("crack_normal", opt_in=True))
    raw = explicit_bar("none", opt_in=True)
    change(raw)
    SimConfig(**raw)
    raw["materials"][0]["PF_model"]["deviatoric_spall_closure"] = "crack_normal"
    assert "crack_normal" in _refused_at(raw, *location)


# ---------------------------------------------------------------- cohesive interface


@pytest.mark.parametrize("block", ["cohesive_block", "precrack_block", None])
def test_dissipation_control_needs_a_cohesive_interface(block):
    raw = _interface(path=True, block=block)
    SimConfig(**raw)
    raw["solver"]["arc_length"]["control"] = {"type": "dissipation", "start": "spherical"}
    if block is not None:
        SimConfig(**raw)
        return
    message = _refused_at(raw, "solver", "arc_length", "control", "type")
    assert "mesh.cohesive_block or mesh.precrack_block" in message


@pytest.mark.parametrize("key", ["max_cohesive_damage_fraction", "max_cohesive_driven_damage"])
@pytest.mark.parametrize("block", ["cohesive_block", "precrack_block", None])
def test_the_cohesive_cutback_bounds_need_a_cohesive_interface(key, block):
    raw = _interface(path=False, block=block)
    raw["materials"][1]["Cohesive"]["eta_visc"] = 1.0e-3
    SimConfig(**raw)
    raw["solver"]["time"]["cutback"] = {key: 0.2}
    if block is not None:
        SimConfig(**raw)
        return
    message = _refused_at(raw, "solver", "time", "cutback", key)
    assert "mesh.cohesive_block or mesh.precrack_block" in message


# ---------------------------------------------------------------- arc length and rollers


@pytest.mark.parametrize(
    ("change", "key"),
    [
        ({"after_ramp": "release"}, "after_ramp"),
        ({"value": {"type": "cosine_ramp", "start": 0.0, "end": 1.0e-3, "t_end": 1.0}}, "value"),
        ({"value": {"type": "tabular", "table": [[0, 0], [0.5, 1e-3], [1, 0]]}}, "value"),
        ({"value": {"type": "cyclic", "frequency": 1.0, "amplitude": 1.0e-3}}, "value"),
    ],
)
def test_arc_length_drives_a_displacement_between_two_values(change, key):
    raw = _interface(path=False)
    raw["boundary_conditions"]["dirichlet"][1].update(copy.deepcopy(change))
    SimConfig(**raw)
    raw = _interface(path=True)
    raw["boundary_conditions"]["dirichlet"][1].update(copy.deepcopy(change))
    message = _refused_at(raw, "boundary_conditions", "dirichlet", 1, key)
    assert "solver.path 'arc_length'" in message


def test_arc_length_takes_a_ramp_and_a_two_row_table():
    raw = _interface(path=True)
    SimConfig(**raw)
    raw["boundary_conditions"]["dirichlet"][1]["value"] = {
        "type": "tabular",
        "table": [[0.0, 0.0], [1.0, 1.0e-3]],
    }
    SimConfig(**raw)


@pytest.mark.parametrize("alias", ["all", "all_nodes", "*"])
def test_a_roller_needs_a_named_node_set(alias):
    raw = _interface(path=False)
    raw["contact"] = {"rollers": [dict(_ROLLER)]}
    SimConfig(**raw)
    raw["contact"]["rollers"][0]["region"] = alias
    assert "named node set" in _refused_at(raw, "contact", "rollers", 0, "region")


@pytest.mark.parametrize("key", ["plus", "minus"])
def test_the_indirect_measure_needs_named_node_sets(key):
    raw = _interface(path=True)
    control = {
        "type": "indirect",
        "plus": "slip_plus",
        "minus": "slip_minus",
        "direction": [1, 0, 0],
        "lambda_weight": 0.05,
    }
    raw["solver"]["arc_length"]["control"] = control
    SimConfig(**raw)
    control[key] = "all"
    message = _refused_at(raw, "solver", "arc_length", "control", key)
    assert "named node set" in message


# ---------------------------------------------------------------- finite numbers


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_the_cohesive_viscosity_is_finite(value):
    raw = _interface(path=False)
    raw["materials"][1]["Cohesive"]["eta_visc"] = value
    _refused_at(raw, "materials", 1, "Cohesive", "eta_visc")


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_the_residual_floor_factor_is_finite(value):
    raw = _interface(path=False)
    raw["solver"]["mechanical"]["residual_floor_factor"] = value
    _refused_at(raw, "solver", "mechanical", "residual_floor_factor")


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_the_deviatoric_degradation_exponent_is_finite(value):
    from tifem.Sim_managers.config.schema import PFParams

    with pytest.raises(ValidationError) as caught:
        PFParams(model="at2_miehe", Gc=2.7e3, ell=1.0e-3, dev_degradation_beta=value)
    assert [error["loc"] for error in caught.value.errors()] == [("dev_degradation_beta",)]

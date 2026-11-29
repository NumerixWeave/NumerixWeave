"""Experimental spectral / modal-Amor splits: pairing, run-level opt-in and route envelope.

The split values of ``PF_model.pf_type`` / ``mechanical_degradation`` / ``damage.pf_type`` and
``params.dev_degradation_beta`` carry the schema's experimental markers, so they need the
top-level ``allow_experimental: true``; the splits run
on the quasi-static small-strain degraded-elastic route only, and everything else is refused at
validation with the reason named.
"""

from __future__ import annotations

import copy
import warnings

import pytest
from pydantic import ValidationError

from nw_capabilities.experimental import find_experimental_uses
from tifem.Sim_managers.config.material_traits import _PF_CHANNELS
from tifem.Sim_managers.config.schema import PFModelParams, SimConfig

PARAMS = {"model": "at2_miehe", "Gc": 2.7e3, "ell": 1.0e-3}
JC = {
    "A": 350.0e6,
    "B": 525.0e6,
    "n": 0.5,
    "C": 0.01,
    "m": 1.0,
    "edot0": 1.0,
    "T_ref": 293.0,
    "T_melt": 1800.0,
}


def _raw(split: str = "modal_amor", mech: str | None = None, **params) -> dict:
    pf = {
        "pf_type": split,
        "mechanical_degradation": split if mech is None else mech,
        "params": {**PARAMS, **params},
    }
    return {
        "name": "split",
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": split,
                "solver_approach": "damage_solver",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7850.0},
                "PF_model": pf,
            }
        ],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": 1.0, "dt": 0.1},
            "mechanical": {"type": "newton_krylov"},
            "damage": {"type": "staggered_iteration", "phi_solver": {"type": "fista"}},
        },
        "output": {"directory": "unused"},
        "allow_experimental": True,
    }


def _ok(raw: dict) -> SimConfig:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return SimConfig(**raw)


@pytest.mark.parametrize("split", ["spectral", "modal_amor"])
def test_split_validates_with_opt_in_and_is_reported(split):
    cfg = _ok(_raw(split))
    assert cfg.materials[0].PF_model.mechanical_degradation == split
    assert _PF_CHANNELS[split] == ("spall",)
    labels = {use.label for use in find_experimental_uses(cfg)}
    assert labels == {
        f"physics.damage.pf_type={split!r}",
        f"materials[0].PF_model.pf_type={split!r}",
        f"materials[0].PF_model.mechanical_degradation={split!r}",
    }


@pytest.mark.parametrize(
    "raw",
    [
        _raw("modal_amor"),
        _raw("spectral"),
        _raw("spectral", mech="isotropic"),
        {**_raw("spall", mech="spectral")},
    ],
    ids=["modal_amor", "spectral", "spectral_drive", "spectral_mechanics"],
)
def test_split_needs_allow_experimental(raw):
    raw = copy.deepcopy(raw)
    raw["allow_experimental"] = False
    if raw["materials"][0]["PF_model"]["pf_type"] == "spall":
        raw["physics"]["damage"]["pf_type"] = "spall"
    with pytest.raises(ValidationError, match="allow_experimental: true"):
        SimConfig(**raw)


def test_dev_degradation_beta_is_experimental_and_modal_only():
    raw = _raw("modal_amor", dev_degradation_beta=1.5)
    assert _ok(raw).materials[0].PF_model.params.dev_degradation_beta == 1.5
    raw["allow_experimental"] = False
    with pytest.raises(ValidationError, match="dev_degradation_beta"):
        SimConfig(**raw)
    with pytest.raises(ValidationError, match="requires pf_type and mechanical_degradation"):
        PFModelParams(pf_type="spall", params={**PARAMS, "dev_degradation_beta": 1.5})


@pytest.mark.parametrize(
    ("pf", "match"),
    [
        ({"pf_type": "modal_amor"}, "requires the matched pair"),
        ({"pf_type": "spall", "mechanical_degradation": "modal_amor"}, "requires the matched pair"),
        (
            {
                "pf_type": "coupled",
                "mechanical_degradation": "spectral",
                "params": {"asb": PARAMS, "spall": PARAMS},
            },
            "requires one phase-field damage variable",
        ),
        (
            {
                "pf_type": "spectral",
                "params": {**PARAMS, "drive": {"elastic": True}},
            },
            "takes no drive block",
        ),
        (
            {
                "pf_type": "modal_amor",
                "mechanical_degradation": "modal_amor",
                "allow_split_mismatch": True,
            },
            "extra",
        ),
    ],
)
def test_pairing_rules(pf, match):
    pf = {"params": PARAMS, **pf}
    with pytest.raises(ValidationError, match=match):
        PFModelParams(**pf)


def _mutate(path_value):
    raw = _raw("modal_amor")
    for path, value in path_value:
        node = raw
        *head, last = path
        for key in head:
            node = node[key]
        node[last] = value
    return raw


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ([(("physics", "mechanics", "formulation"), "total_lagrangian")], "small_strain only"),
        ([(("physics", "mechanics", "analysis_type"), "explicit_dynamic")], "quasi_static only"),
        ([(("physics", "mechanics", "analysis_type"), "implicit_dynamic")], "quasi_static only"),
        (
            [
                (("materials", 0, "type"), "JohnsonCook"),
                (("materials", 0, "Plastic"), JC),
                (("materials", 0, "Thermal"), {"specific_heat": 460.0, "QT_factor": 0.9}),
            ],
            "type: Elastic without Plastic only",
        ),
        ([(("optimization",), {"ti_type": "f32"})], "f64 only"),
        ([(("physics", "damage", "pf_type"), "spall")], "differs from"),
        (
            [
                (
                    ("materials", 0, "orientation"),
                    {
                        "palette": [{"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": 0.3}],
                        "assignments": [{"orient_id": 0, "regions": [0]}],
                    },
                )
            ],
            "oriented materials",
        ),
    ],
    ids=["tl", "explicit", "implicit_dynamic", "plastic", "f32", "damage_pf_type", "oriented"],
)
def test_route_envelope_refusals(changes, match):
    raw = _mutate(changes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValidationError, match=match):
            SimConfig(**raw)


def test_hex20_and_history_stay_in_the_envelope():
    raw = _mutate(
        [
            (("mesh", "element_type"), "hex20"),
            (("physics", "damage", "solver_approach"), "history"),
        ]
    )
    assert _ok(raw).mesh.element_type == "hex20"

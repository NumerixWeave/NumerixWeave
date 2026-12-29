"""GTNParams validators, the rate-tangent route refusal and the demo-04 GTN config."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import (
    GTNParams,
    GTNStressNucleationConfig,
    SimConfig,
)

_DEMO04 = (
    Path(__file__).resolve().parents[5]
    / "examples"
    / "fem"
    / "demos"
    / "04_gtn_round_bar"
    / "config.yaml"
)


def _gtn_sim_dict(
    update_flag: str = "implicit",
    mech_type: str = "explicit_central_diff",
    analysis_type: str = "explicit_dynamic",
):
    return {
        "name": "gtn_schema",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": analysis_type},
            "damage": {"enabled": True, "model": "gtn"},
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
                "GTN": {"fc": 0.1, "ff": 0.3, "update_flag": update_flag},
                "Physical": {"cp": 460.0},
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
        "solver": {
            "time": {"total": 1.0, "dt": 0.001},
            "mechanical": {"type": mech_type},
        },
    }


def test_update_flag_rate_tangent_accepted():
    assert GTNParams(update_flag="rate_tangent", fc=0.1, ff=0.3).update_flag == "rate_tangent"


def test_update_flag_is_case_sensitive():
    with pytest.raises(ValidationError):
        GTNParams(update_flag="Rate_Tangent", fc=0.1, ff=0.3)


def test_stress_nucleation_block_is_enabled_when_present():
    g = GTNParams(fc=0.1, ff=0.3, stress_nucleation={"sig_N": 1e9, "f_N": 0.04, "s_N": 1e8})
    assert isinstance(g.stress_nucleation, GTNStressNucleationConfig)
    assert g.stress_nucleation.sig_N == 1e9
    assert g.stress_nucleation.enabled is True


@pytest.mark.parametrize("missing", ["f_N", "s_N", "sig_N"])
def test_enabled_stress_nucleation_needs_explicit_values(missing):
    values = {"f_N": 0.04, "s_N": 1e8, "sig_N": 1e9}
    values.pop(missing)
    with pytest.raises(ValidationError, match=missing):
        GTNStressNucleationConfig(**values)


def test_disabled_stress_nucleation_block_is_inert_without_values():
    block = GTNStressNucleationConfig(enabled=False)
    assert block.f_N is None and block.s_N is None and block.sig_N is None


GROUP = {"q1": 1.5, "q2": 1.0, "fc": 0.1, "ff": 0.3}


@pytest.mark.parametrize("generalized", [False, True])
@pytest.mark.parametrize(
    "palette",
    [
        {"groups": [GROUP, GROUP], "assignments": [{"group_id": 1, "regions": [2]}]},
        {"groups": [GROUP]},
        {},
    ],
)
def test_a_palette_is_refused_by_name(palette, generalized):
    """No law reads it: the regions would all run with the flat values."""
    raw = _gtn_sim_dict()
    card = raw["materials"][0]
    card["GTN"]["palette"] = palette
    if generalized:
        card["Behaviour"] = {"model": "GeneralizedAnisotropicGTN"}
    with pytest.raises(ValidationError, match=r"GTN\.palette is not supported") as error:
        SimConfig(**raw)
    (found,) = [e for e in error.value.errors() if "palette" in e["loc"]]
    assert "one material card per group of regions" in found["msg"]


@pytest.mark.parametrize("generalized", [False, True])
@pytest.mark.parametrize(
    ("flag", "flat"),
    [("per_gp_f_N_strain", "GTN.f_N"), ("per_gp_f_N_stress", "GTN.stress_nucleation.f_N")],
)
def test_nucleation_per_point_is_refused_by_name(flag, flat, generalized):
    """No route reads it: every point would run with the flat value."""
    raw = _gtn_sim_dict()
    card = raw["materials"][0]
    card["GTN"][flag] = True
    if generalized:
        card["Behaviour"] = {"model": "GeneralizedAnisotropicGTN"}
    with pytest.raises(ValidationError, match=f"{flag} is not supported") as error:
        SimConfig(**raw)
    (found,) = [e for e in error.value.errors() if flag in e["loc"]]
    assert f"the one value of {flat}." in found["msg"]


def test_the_refused_keys_are_not_offered_and_their_defaults_are_accepted():
    offered = GTNParams.model_json_schema()["properties"]
    assert not {"palette", "per_gp_f_N_strain", "per_gp_f_N_stress"} & set(offered)
    assert GTNParams(fc=0.1, ff=0.3, per_gp_f_N_strain=False).per_gp_f_N_strain is False
    assert GTNParams(fc=0.1, ff=0.3, palette=None).palette is None
    assert "palette" not in GTNParams(fc=0.1, ff=0.3).model_dump(exclude_none=True)


def test_local_return_tolerances_default_to_the_law_defaults():
    g = GTNParams(fc=0.1, ff=0.3)
    assert g.local_tol_res is None and g.local_tol_inc is None
    # None is dropped by the exclude_none dump, so the builder sees no key at all.
    assert not {"local_tol_res", "local_tol_inc"} & set(g.model_dump(exclude_none=True))


def test_local_return_tolerances_accept_positive_values():
    g = GTNParams(fc=0.1, ff=0.3, local_tol_res=1e-13, local_tol_inc=1e-16)
    assert (g.local_tol_res, g.local_tol_inc) == (1e-13, 1e-16)


@pytest.mark.parametrize("name", ["local_tol_res", "local_tol_inc"])
@pytest.mark.parametrize("value", [0.0, -1e-8, float("inf"), float("nan")])
def test_local_return_tolerances_refuse_non_positive_or_non_finite(name, value):
    with pytest.raises(ValidationError, match=name):
        GTNParams(fc=0.1, ff=0.3, **{name: value})


def test_the_drop_strain_after_coalescence_has_a_default_and_no_upper_bound():
    assert GTNParams(fc=0.1, ff=0.3).coalescence_drop_strain == 0.05
    assert GTNParams(fc=0.1, ff=0.3, coalescence_drop_strain=20.0).coalescence_drop_strain == 20.0


@pytest.mark.parametrize("value", [0.0, -0.05, float("inf"), float("nan")])
def test_the_drop_strain_after_coalescence_is_positive_and_finite(value):
    with pytest.raises(ValidationError, match="coalescence_drop_strain"):
        GTNParams(fc=0.1, ff=0.3, coalescence_drop_strain=value)


def test_fc_not_below_ff_rejected():
    with pytest.raises(ValidationError, match="fc must be less than ff"):
        GTNParams(fc=0.3, ff=0.3)


def test_demo04_config_validates_with_implicit_update_and_no_pairing_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sc = SimConfig(**yaml.safe_load(_DEMO04.read_text(encoding="utf-8")))
    assert sc.physics.damage.enabled is True
    assert sc.physics.damage.model == "gtn"
    assert sc.physics.mechanics.analysis_type == "explicit_dynamic"
    gtn_mats = [m for m in sc.materials if getattr(m, "GTN", None) is not None]
    assert gtn_mats and gtn_mats[0].type == "VoceHardening"
    assert gtn_mats[0].GTN.update_flag == "implicit"
    assert not [x for x in w if "rate_tangent" in str(x.message)]


_IMPLICIT_ROUTES = [
    ("quasi_static", "newton_krylov"),
    ("quasi_static", "newton_raphson"),
    ("implicit_dynamic", "newton_krylov"),
    ("implicit_dynamic", "newton_raphson"),
]


@pytest.mark.parametrize(("analysis_type", "mech_type"), _IMPLICIT_ROUTES)
def test_rate_tangent_is_refused_on_every_implicit_route(analysis_type, mech_type):
    cfg = _gtn_sim_dict(
        update_flag="rate_tangent", mech_type=mech_type, analysis_type=analysis_type
    )
    with pytest.raises(ValidationError) as info:
        SimConfig(**cfg)
    message = str(info.value)
    # The refusal names the key, the route and the alternative, and cites no issue.
    assert "GTN.update_flag='rate_tangent'" in message
    assert f"analysis_type='{analysis_type}'" in message
    assert "update_flag: implicit" in message and "Aravas" in message
    assert "#" not in message


@pytest.mark.parametrize("formulation", ["total_lagrangian", "small_strain", "updated_lagrangian"])
def test_rate_tangent_is_refused_on_quasi_static_for_every_formulation(formulation):
    cfg = _gtn_sim_dict(
        update_flag="rate_tangent", mech_type="newton_krylov", analysis_type="quasi_static"
    )
    cfg["physics"]["mechanics"]["formulation"] = formulation
    with pytest.raises(ValidationError, match=r"GTN\.update_flag='rate_tangent' requires"):
        SimConfig(**cfg)


def test_rate_tangent_on_one_grouped_card_refuses_the_quasi_static_run():
    cfg = _gtn_sim_dict(
        update_flag="implicit", mech_type="newton_krylov", analysis_type="quasi_static"
    )
    second = {**cfg["materials"][0], "id": 1, "regions": [2]}
    second["GTN"] = {**second["GTN"], "update_flag": "rate_tangent", "fc": 0.05}
    cfg["materials"].append(second)
    with pytest.raises(ValidationError, match=r"on material\(s\) \[1\]"):
        SimConfig(**cfg)


def test_implicit_update_is_admitted_on_the_implicit_routes():
    for analysis_type, mech_type in _IMPLICIT_ROUTES:
        cfg = _gtn_sim_dict(
            update_flag="implicit", mech_type=mech_type, analysis_type=analysis_type
        )
        assert SimConfig(**cfg).materials[0].GTN.update_flag == "implicit"


@pytest.mark.parametrize("mech_type", ["explicit_central_diff", "newton_krylov"])
def test_rate_tangent_is_admitted_on_explicit_dynamics(mech_type):
    """Explicit dynamics steps by central difference whatever ``solver.mechanical.type`` says."""
    cfg = _gtn_sim_dict(update_flag="rate_tangent", mech_type=mech_type)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sc = SimConfig(**cfg)
    assert sc.materials[0].GTN.update_flag == "rate_tangent"
    assert not [x for x in w if "rate_tangent" in str(x.message)]


def _with_thermal(raw, analysis, stress_nucleation):
    raw["physics"]["mechanics"]["analysis_type"] = analysis
    raw["physics"]["thermal"] = {"enabled": True}
    raw["solver"]["thermal"] = {}
    if analysis != "explicit_dynamic":
        raw["solver"]["mechanical"]["type"] = "newton_raphson"
    if stress_nucleation is not None:
        raw["materials"][0]["GTN"]["stress_nucleation"] = stress_nucleation
    return raw


_ENABLED = {"enabled": True, "f_N": 0.02, "s_N": 50.0, "sig_N": 800.0}


@pytest.mark.parametrize(
    ("analysis", "block"),
    [
        ("explicit_dynamic", _ENABLED),
        ("explicit_dynamic", None),
        ("explicit_dynamic", {"enabled": False}),
        ("quasi_static", _ENABLED),
    ],
)
def test_thermal_gtn_admits_stress_nucleation(analysis, block):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        SimConfig(**_with_thermal(_gtn_sim_dict(), analysis, block))


def test_gtn_card_with_gtn_damage_validates():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cfg = SimConfig(**_gtn_sim_dict())
    assert cfg.physics.damage.model == "gtn"


@pytest.mark.parametrize(
    ("damage", "reported"),
    [
        (None, "physics.damage is absent"),
        ({"enabled": False, "model": "gtn"}, "physics.damage.enabled=False"),
        ({"enabled": True, "model": "none"}, "physics.damage.model='none'"),
        ({"enabled": True, "model": "phase_field"}, "physics.damage.model='phase_field'"),
    ],
)
def test_gtn_card_without_gtn_damage_is_refused(damage, reported):
    """Without ``damage.model: gtn`` the card would run on the plain plastic integrator."""
    cfg = _gtn_sim_dict()
    if damage is None:
        del cfg["physics"]["damage"]
    else:
        cfg["physics"]["damage"] = damage
    with pytest.raises(ValidationError) as excinfo:
        SimConfig(**cfg)
    message = str(excinfo.value)
    assert "material(s) [0] carry a GTN law" in message
    assert reported in message
    assert "physics.damage: {enabled: true, model: gtn}" in message


def test_generalized_gtn_card_without_gtn_damage_is_refused():
    """The demo-24 generalized-GTN card, run without the damage block."""
    demo24 = _DEMO04.parents[1] / "24_anisotropic_plasticity" / "config.yaml"
    material = yaml.safe_load(demo24.read_text(encoding="utf-8"))["probes"]["generalized_gtn"][
        "material"
    ]
    material = {key: value for key, value in material.items() if key != "PF_model"}
    material["regions"] = [1]
    assert material["Behaviour"]["model"] == "GeneralizedAnisotropicGTN"
    cfg = _gtn_sim_dict()
    del cfg["physics"]["damage"]
    cfg["physics"]["mechanics"]["formulation"] = "total_lagrangian"
    cfg["materials"] = [material]
    with pytest.raises(ValidationError, match=r"material\(s\) \[0\] carry a GTN law"):
        SimConfig(**cfg)
    cfg["physics"]["damage"] = {"enabled": True, "model": "gtn"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        SimConfig(**cfg)

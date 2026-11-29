"""GTNParams validators, the GTN/solver pairing warning and the demo-04 GTN config."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import (
    GTNGroupParams,
    GTNParamPaletteConfig,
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


def _gtn_sim_dict(update_flag: str = "implicit", mech_type: str = "explicit_central_diff"):
    return {
        "name": "gtn_schema",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic"},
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


def test_palette_reports_active_group_ids():
    g = GTNParams(
        fc=0.1,
        ff=0.3,
        palette={
            "groups": [
                {"q1": 1.5, "q2": 1.0, "fc": 0.1, "ff": 0.3},
                {"q1": 2.0, "q2": 1.0, "fc": 0.05, "ff": 0.2},
            ],
            "assignments": [{"group_id": 1, "regions": [7]}],
        },
    )
    assert isinstance(g.palette, GTNParamPaletteConfig)
    assert g.palette.active_group_ids() == {0, 1}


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


def test_fc_not_below_ff_rejected():
    with pytest.raises(ValidationError, match="fc must be less than ff"):
        GTNParams(fc=0.3, ff=0.3)
    with pytest.raises(ValidationError, match="fc must be less than ff"):
        GTNGroupParams(q1=1.5, q2=1.0, fc=0.4, ff=0.2)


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


def test_rate_tangent_with_implicit_global_solver_warns():
    cfg = _gtn_sim_dict(update_flag="rate_tangent", mech_type="newton_krylov")
    with pytest.warns(UserWarning, match="rate_tangent.*implicit"):
        SimConfig(**cfg)


def test_rate_tangent_with_explicit_solver_does_not_warn():
    cfg = _gtn_sim_dict(update_flag="rate_tangent", mech_type="explicit_central_diff")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        SimConfig(**cfg)
    assert not [x for x in w if "rate_tangent" in str(x.message)]


@pytest.mark.parametrize(
    ("flag", "palette_key"),
    [("per_gp_f_N_strain", "f_N"), ("per_gp_f_N_stress", "f_N_stress")],
)
def test_per_gp_nucleation_rejected_when_active_palette_sets_fN(flag, palette_key):
    group = {"q1": 1.5, "q2": 1.0, "fc": 0.1, "ff": 0.3, palette_key: 0.05}
    with pytest.raises(ValidationError, match=flag):
        GTNParams(fc=0.1, ff=0.3, palette={"groups": [group]}, **{flag: True})


def test_per_gp_nucleation_allowed_without_palette_fN():
    g = GTNParams(
        fc=0.1,
        ff=0.3,
        per_gp_f_N_strain=True,
        palette={"groups": [{"q1": 1.5, "q2": 1.0, "fc": 0.1, "ff": 0.3}]},
    )
    assert g.per_gp_f_N_strain is True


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

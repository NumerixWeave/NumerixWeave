"""A material card names a generated (MechDSL) plasticity law by ``type``.

The ``Plastic`` block of such a card holds the law's own parameters, checked against the
names the law declares in ``ticonstit.generated``'s manifest; unknown laws and bad
parameters fail with the law's own message. The typed blocks of the four hand-written laws
parse exactly as before. Every route that has no generated-law test refuses the card.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import (
    GeneratedPlasticParams,
    JohnsonCookParams,
    MaterialConfig,
    PowerLawRateParams,
    PowerLawSimpleParams,
    SimConfig,
    VoceHardeningParams,
)

ELASTIC = {"E": 200.0e9, "nu": 0.3, "rho": 7800.0}
PHYSICAL = {"cp": 460.0, "taylor_quinney": 0.0}
SWIFT_VOCE = {"sigma0": 300.0e6, "Q_inf": 150.0e6, "b": 12.0, "K": 400.0e6, "n": 0.4}
ZERILLI_ARMSTRONG = {
    "C0": 50.0e6,
    "C1": 900.0e6,
    "C2": 0.0,
    "C3": 3.0e-3,
    "C4": 0.0,
    "C5": 250.0e6,
    "n": 1.0,
}
JOHNSON_COOK_GENERATED = {
    "A": 90.0e6,
    "B": 292.0e6,
    "n_JC": 0.31,
    "C_JC": 0.025,
    "m_JC": 1.09,
    "T_ref": 298.0,
    "T_melt": 1356.0,
    "edot_ref": 1.0,
}


def _card(law: str, plastic: dict, **extra) -> dict:
    return {
        "id": 0,
        "regions": [0],
        "type": law,
        "Elastic": dict(ELASTIC),
        "Physical": dict(PHYSICAL),
        "Plastic": dict(plastic),
        **extra,
    }


def _reason(exc_info) -> str:
    return str(exc_info.value)


# --- accepted cards -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("law", "plastic"),
    [
        ("SwiftVoce", SWIFT_VOCE),
        ("ZerilliArmstrong", ZERILLI_ARMSTRONG),
        ("JohnsonCookGenerated", JOHNSON_COOK_GENERATED),
    ],
)
def test_generated_law_card_parses_with_its_parameters(law, plastic):
    card = MaterialConfig.model_validate(_card(law, plastic))
    assert isinstance(card.Plastic, GeneratedPlasticParams)
    assert card.Plastic.law == law
    assert card.Plastic.parameters() == {k: float(v) for k, v in plastic.items()}


def test_generated_card_round_trips_through_its_dump():
    card = MaterialConfig.model_validate(_card("SwiftVoce", SWIFT_VOCE))
    dumped = card.model_dump(exclude_none=True)
    assert dumped["Plastic"] == {"law": "SwiftVoce", **SWIFT_VOCE}
    assert MaterialConfig.model_validate(dumped) == card


def test_taylor_quinney_heating_is_admitted():
    card = MaterialConfig.model_validate(
        _card("SwiftVoce", SWIFT_VOCE, Physical={"cp": 460.0, "taylor_quinney": 0.9})
    )
    assert card.Physical.taylor_quinney == 0.9


def test_builder_receives_the_law_parameters_only():
    from tifem.Sim_managers.factories.material_factory import _material_config_to_dict

    card = MaterialConfig.model_validate(_card("SwiftVoce", SWIFT_VOCE))
    raw = _material_config_to_dict(card)
    assert raw["type"] == "SwiftVoce"
    assert raw["Plastic"] == SWIFT_VOCE


def test_generated_card_builds_the_registered_law(fresh_taichi_cpu_runtime):
    import taichi as ti

    from ticonstit.generated.plasticity import SwiftVoce
    from tifem.Sim_managers.factories.material_factory import MaterialFactory

    card = MaterialConfig.model_validate(_card("SwiftVoce", SWIFT_VOCE))
    built = MaterialFactory.create([card], ti_type=ti.f64)[0]
    law = built.StressModel.plastic
    assert type(law) is SwiftVoce
    assert (law.sigma0, law.Qsat, law.b, law.K, law.n) == (300.0e6, 150.0e6, 12.0, 400.0e6, 0.4)


# --- refused cards ------------------------------------------------------------------------


def test_unknown_law_lists_the_available_laws():
    with pytest.raises(ValidationError) as exc_info:
        MaterialConfig.model_validate(_card("SwiftVoc", SWIFT_VOCE))
    reason = _reason(exc_info)
    assert "unknown plasticity law type='SwiftVoc'" in reason
    assert "'SwiftVoce'" in reason and "'ZerilliArmstrong'" in reason
    assert "'VoceHardening'" in reason


@pytest.mark.parametrize(
    ("plastic", "message"),
    [
        ({"sigma0": 300.0e6, "b": 12.0}, r"Missing required parameter\(s\) \['Q_inf'\]"),
        ({**SWIFT_VOCE, "Q": 1.0}, r"Unknown parameter\(s\) \['Q'\]"),
        ({**SWIFT_VOCE, "b": "12"}, r"'b' of plasticity law 'SwiftVoce' must be a real scalar"),
        ({**SWIFT_VOCE, "b": True}, r"'b' of plasticity law 'SwiftVoce' must be a real scalar"),
        ({**SWIFT_VOCE, "b": math.nan}, r"'b' of plasticity law 'SwiftVoce' must be finite"),
    ],
    ids=["missing", "unknown", "string", "bool", "nan"],
)
def test_bad_parameter_is_refused_with_the_law_message(plastic, message):
    with pytest.raises(ValidationError, match=message):
        MaterialConfig.model_validate(_card("SwiftVoce", plastic))


@pytest.mark.parametrize("law", ["ArmstrongFrederick", "Chaboche"])
def test_kinematic_hardening_laws_are_refused(law):
    with pytest.raises(ValidationError, match=r"KinematicHardening_v1.*backstress"):
        MaterialConfig.model_validate(_card(law, {"C": 1.0e9, "gamma": 10.0, "sigma0": 2.0e8}))


def test_table_valued_law_is_refused():
    table = [[0.0, 200.0e6], [0.1, 300.0e6]]
    with pytest.raises(ValidationError, match=r"'table' .*scalar parameters only"):
        MaterialConfig.model_validate(_card("TabulatedIsotropic", {"table": table}))


def test_string_parameter_cannot_be_written_on_a_card():
    plastic = {**ZERILLI_ARMSTRONG, "variant": "FCC"}
    with pytest.raises(ValidationError, match=r"'variant' .*scalar parameters only"):
        MaterialConfig.model_validate(_card("ZerilliArmstrong", plastic))


def test_rate_coupled_zerilli_armstrong_is_refused():
    plastic = {**ZERILLI_ARMSTRONG, "C4": 1.0e-4}
    with pytest.raises(ValidationError, match=r"C4=0\.0001 couples the strain rate.*Set C4: 0"):
        MaterialConfig.model_validate(_card("ZerilliArmstrong", plastic))


def test_hand_written_law_without_a_card_schema_is_refused():
    plastic = {"sigma0": 1.0, "eps0": 1.0, "n": 1.0, "m": 1.0, "edot0": 1.0}
    with pytest.raises(ValidationError, match="'NixonRateHardening' is a hand-written"):
        MaterialConfig.model_validate(_card("NixonRateHardening", plastic))


def test_law_entry_must_match_the_type():
    with pytest.raises(ValidationError, match=r"Plastic.law='ZerilliArmstrong' must equal"):
        MaterialConfig.model_validate(_card("SwiftVoce", {**SWIFT_VOCE, "law": "ZerilliArmstrong"}))


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"Elastic": {"model": "anisotropic", "C_voigt": None}}, None),
        ({"GTN": {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.04}}, r"\['GTN'\]"),
        ({"EOS": {"C0": 4570.0, "S1": 1.49, "gamma0": 1.93, "a": 0.0}}, r"\['EOS'\]"),
        ({"Criterion": {"model": "hill48"}}, r"\['Criterion'\]"),
        ({"yield_scatter_std": 0.1}, "yield scatter"),
    ],
    ids=["anisotropic", "gtn", "eos", "criterion", "scatter"],
)
def test_card_blocks_without_a_generated_law_test_are_refused(extra, message):
    if "Elastic" in extra:
        stiffness = [[0.0] * 6 for _ in range(6)]
        for i in range(6):
            stiffness[i][i] = 200.0e9 if i < 3 else 80.0e9
        extra = {"Elastic": {"model": "anisotropic", "C_voigt": stiffness, "rho": 7800.0}}
        message = "needs an isotropic Elastic block"
    with pytest.raises(ValidationError, match=message):
        MaterialConfig.model_validate(_card("SwiftVoce", SWIFT_VOCE, **extra))


# --- the four typed laws are unchanged ---------------------------------------------------

TYPED = {
    "JohnsonCook": (
        JohnsonCookParams,
        {"A": 350.0e6, "B": 275.0e6, "n": 0.36, "C": 0.022, "T_ref": 293.0, "T_melt": 1793.0},
    ),
    "PowerLawModel": (
        PowerLawRateParams,
        {"sigma0": 350.0e6, "eps0": 1.0e-3, "n": 0.3, "m": 0.02, "k": 1.0, "T_melt": 1793.0},
    ),
    "PowerLawSimp": (PowerLawSimpleParams, {"sigma0": 250.0e6, "K": 500.0e6, "n": 0.25}),
    "VoceHardening": (
        VoceHardeningParams,
        {"sigma0": 400.0e6, "Q_inf": 200.0e6, "b": 10.0, "m": 0.0, "T_ref": 293.0},
    ),
}


@pytest.mark.parametrize("law", list(TYPED))
def test_typed_cards_parse_to_the_same_objects(law):
    cls, plastic = TYPED[law]
    card = MaterialConfig.model_validate(_card(law, plastic))
    assert type(card.Plastic) is cls
    assert card.Plastic == cls(**plastic)
    assert card.model_dump(exclude_none=True)["Plastic"] == cls(**plastic).model_dump(
        exclude_none=True
    )


def test_power_law_card_passes_its_strain_offset_to_the_law():
    """``R(p) = sigma0 + K ((p + p0)^n - p0^n)`` with the ``p0`` of the card."""
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from tifem.Sim_managers.factories.material_factory import _material_config_to_dict

    _cls, plastic = TYPED["PowerLawSimp"]

    def row(**extra):
        card = MaterialConfig.model_validate(_card("PowerLawSimp", {**plastic, **extra}))
        return PowerLawSimp.make_params(_material_config_to_dict(card)["Plastic"]).values

    # A card without p0 gives the row the law fills in itself.
    assert tuple(row()) == tuple(PowerLawSimp.make_params(plastic).values)
    assert tuple(row(p0=0.02)) == (250.0e6, 500.0e6, 0.25, 0.02)
    with pytest.raises(ValidationError, match="p0"):
        MaterialConfig.model_validate(_card("PowerLawSimp", {**plastic, "p0": 0.0}))


def test_typed_card_errors_still_come_from_the_typed_class():
    _cls, plastic = TYPED["JohnsonCook"]
    with pytest.raises(ValidationError, match="Johnson-Cook m must be > 0"):
        MaterialConfig.model_validate(_card("JohnsonCook", {**plastic, "m": 0.0}))


def test_elastic_card_keeps_ignoring_a_plastic_block():
    _cls, plastic = TYPED["PowerLawSimp"]
    card = MaterialConfig.model_validate(_card("Elastic", plastic))
    assert type(card.Plastic) is PowerLawSimpleParams


# --- config-level scope -------------------------------------------------------------------


def _config(tmp_path, card=None, **overrides) -> dict:
    raw = {
        "name": "generated_scope",
        "mesh": {"file": str(tmp_path / "mesh.inp"), "element_type": "hex8"},
        "physics": {"mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"}},
        "materials": [card or _card("SwiftVoce", SWIFT_VOCE)],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": 1.0, "dt": 0.1, "n_steps": 10},
            "mechanical": {"type": "newton_krylov", "preconditioner": "diagonal"},
        },
        "output": {"directory": str(tmp_path / "out"), "fields": []},
    }
    for path, value in overrides.items():
        node = raw
        keys = path.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return raw


@pytest.mark.parametrize(
    ("formulation", "analysis", "solver"),
    [
        ("small_strain", "quasi_static", None),
        ("total_lagrangian", "quasi_static", None),
        ("small_strain", "explicit_dynamic", {"type": "explicit_central_diff"}),
        ("total_lagrangian", "explicit_dynamic", {"type": "explicit_central_diff"}),
        ("small_strain", "implicit_dynamic", None),
        ("total_lagrangian", "implicit_dynamic", None),
    ],
)
def test_admitted_routes_validate(tmp_path, formulation, analysis, solver):
    overrides = {
        "physics.mechanics.formulation": formulation,
        "physics.mechanics.analysis_type": analysis,
    }
    if solver is not None:
        overrides["solver.mechanical"] = solver
    config = SimConfig.model_validate(_config(tmp_path, **overrides))
    assert isinstance(config.materials[0].Plastic, GeneratedPlasticParams)


@pytest.mark.parametrize("analysis", ["quasi_static", "explicit_dynamic"])
def test_thermal_pde_is_admitted_with_quasi_static_and_explicit_mechanics(tmp_path, analysis):
    overrides = {
        "physics.mechanics.analysis_type": analysis,
        "physics.thermal": {"enabled": True, "coupling": "staggered"},
        "solver.thermal": {"type": "implicit"},
    }
    if analysis == "explicit_dynamic":
        overrides["solver.mechanical"] = {"type": "explicit_central_diff"}
    raw = _config(tmp_path, **overrides)
    raw["materials"][0]["Thermal"] = {"conductivity": 45.0}
    assert SimConfig.model_validate(raw).physics.thermal.enabled


def _two_cards(tmp_path, second_type="ZerilliArmstrong", second_plastic=None, **overrides):
    raw = _config(tmp_path, **overrides)
    plastic = ZERILLI_ARMSTRONG if second_plastic in (None, False) else second_plastic
    second = _card(second_type, plastic)
    second.update(id=1, regions=[1])
    if second_plastic is False:
        second.pop("Plastic")
    raw["materials"].append(second)
    return raw


@pytest.mark.parametrize(
    "analysis", ["quasi_static", "explicit_dynamic"], ids=["quasi_static", "explicit"]
)
def test_several_plastic_cards_are_admitted(tmp_path, analysis):
    overrides = {"physics.mechanics.analysis_type": analysis}
    if analysis == "explicit_dynamic":
        overrides["solver.mechanical"] = {"type": "explicit_central_diff"}
    raw = _two_cards(tmp_path, **overrides)
    assert len(SimConfig.model_validate(raw).materials) == 2
    _cls, plastic = TYPED["JohnsonCook"]
    raw = _two_cards(tmp_path, "JohnsonCook", plastic, **overrides)
    assert len(SimConfig.model_validate(raw).materials) == 2


def test_second_card_without_plasticity_is_refused(tmp_path):
    raw = _two_cards(tmp_path, "Elastic", second_plastic=False)
    with pytest.raises(ValidationError, match=r"shares the mesh with material ids \[1\]"):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"physics.mechanics.analysis_type": "implicit_dynamic"}, "several cards on quasi-static"),
        (
            {
                "physics.thermal": {"enabled": True, "coupling": "staggered"},
                "solver.thermal": {"type": "implicit"},
            },
            "several cards without the thermal PDE",
        ),
    ],
    ids=["implicit_dynamic", "thermal_pde"],
)
def test_several_cards_off_the_grouped_rate_form_routes_are_refused(tmp_path, overrides, message):
    raw = _two_cards(tmp_path, **overrides)
    for card in raw["materials"]:
        card["Thermal"] = {"conductivity": 45.0, "QT_factor": 0.0}
    with pytest.raises(ValidationError, match=message):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"physics.mechanics.formulation": "updated_lagrangian"}, "'updated_lagrangian'"),
        ({"optimization.ti_type": "f32"}, "verified in f64 only"),
        (
            {
                "physics.damage": {
                    "enabled": True,
                    "model": "phase_field",
                    "pf_type": "asb",
                }
            },
            "does not support physics.damage",
        ),
        (
            {
                "physics.mechanics.analysis_type": "implicit_dynamic",
                "physics.thermal": {"enabled": True, "coupling": "staggered"},
                "solver.thermal": {"type": "implicit"},
            },
            "thermal PDE .* quasi-static or explicit-dynamic mechanics only",
        ),
        ({"physics.mechanics.eigenstrains": ["thermal"]}, "eigenstrains"),
    ],
    ids=["updated_lagrangian", "f32", "damage", "thermal_pde_implicit", "eigenstrain"],
)
def test_routes_without_a_generated_law_test_are_refused(tmp_path, overrides, message):
    with pytest.raises(ValidationError, match=message):
        SimConfig.model_validate(_config(tmp_path, **overrides))


def test_hourglass_control_refuses_a_generated_law(tmp_path):
    raw = _config(
        tmp_path,
        **{"mesh.integration": "reduced", "mesh.hourglass_control": "deviatoric_fluctuation"},
    )
    with pytest.raises(ValidationError, match="has type='SwiftVoce'"):
        SimConfig.model_validate(raw)


def test_mesh_selected_route_refuses_a_generated_law(tmp_path):
    from tifem.Sim_managers.mixed_element import validate_mesh_selected_route

    overrides = {"mesh.element_type": "mesh", "optimization.field_allocation": "global"}
    config = SimConfig.model_validate(_config(tmp_path, **overrides))
    mesh = SimpleNamespace(el_type_names=["hexahedron", "tetrahedron"])
    with pytest.raises(NotImplementedError, match="one or two isotropic Elastic material cards"):
        validate_mesh_selected_route(config, mesh)

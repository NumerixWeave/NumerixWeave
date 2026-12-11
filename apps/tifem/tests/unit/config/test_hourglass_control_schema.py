"""mesh.hourglass_control defaults to none and is accepted only inside its supported envelope:
one-point HEX8, one isotropic material, f64; elastic or small-strain quasi-static J2 mechanics,
or explicit TL Johnson-Cook with phase field (issue #976). HEX8 integration defaults to full
unless the control is set (issue #533)."""

import copy

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import MeshConfig, SimConfig

MODE = "deviatoric_fluctuation"


def _stabilised_dict() -> dict:
    """Valid stabilised config: reduced HEX8, small strain, quasi-static, one Elastic material."""
    return {
        "name": "hourglass_test",
        "mesh": {
            "file": "mesh.inp",
            "element_type": "hex8",
            "integration": "reduced",
            "hourglass_control": MODE,
        },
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


@pytest.fixture
def cfg() -> dict:
    return _stabilised_dict()


def test_default_is_none():
    """Omitting the knob leaves hourglass control off."""
    assert MeshConfig(file="m.inp", element_type="hex8").hourglass_control == "none"


@pytest.mark.parametrize(
    "mesh_kwargs, expected",
    [
        pytest.param({"element_type": "hex8"}, ("full", "none"), id="hex8-nothing-set"),
        pytest.param(
            {"element_type": "hex8", "hourglass_control": MODE},
            ("reduced", MODE),
            id="hex8-control",
        ),
        pytest.param(
            {"element_type": "hex8", "integration": "reduced"}, ("reduced", "none"), id="legacy"
        ),
        pytest.param({"element_type": "hex20"}, ("reduced", "none"), id="hex20"),
        pytest.param({"element_type": "tet4"}, ("reduced", "none"), id="tet4"),
    ],
)
def test_integration_default_resolution(mesh_kwargs, expected):
    """Issue #533: HEX8 with nothing set is full; the control alone implies the one-point rule."""
    mesh = MeshConfig(file="m.inp", **mesh_kwargs)
    assert (mesh.integration, mesh.hourglass_control) == expected


def test_resolved_integration_survives_a_dump_round_trip():
    """The resolved value is written back, so a dumped config reloads to the same element."""
    mesh = MeshConfig(file="m.inp", element_type="hex8")
    assert mesh.model_dump()["integration"] == "full"
    assert MeshConfig.model_validate(mesh.model_dump()).integration == "full"


def test_valid_stabilised_config_accepted(cfg):
    """The supported envelope validates and keeps the requested mode."""
    assert SimConfig.model_validate(cfg).mesh.hourglass_control == MODE


def test_integration_defaults_to_reduced(cfg):
    """Leaving integration out resolves to reduced, which the stabilisation accepts."""
    del cfg["mesh"]["integration"]
    sim = SimConfig.model_validate(cfg)
    assert sim.mesh.integration == "reduced"


def test_control_none_leaves_legacy_validation_unchanged(cfg):
    """With the knob off, total-Lagrangian reduced HEX8 is still accepted."""
    cfg["mesh"]["hourglass_control"] = "none"
    cfg["physics"]["mechanics"]["formulation"] = "total_lagrangian"
    assert SimConfig.model_validate(cfg).mesh.hourglass_control == "none"


# --- MeshConfig refusals -------------------------------------------------------------------


@pytest.mark.parametrize("element_type", ["hex20", "tet4", "tet10"])
def test_mesh_refuses_other_elements(element_type):
    """Only hex8 may carry the stabilisation."""
    with pytest.raises(ValidationError, match="requires element_type='hex8'"):
        MeshConfig(file="m.inp", element_type=element_type, hourglass_control=MODE)


def test_mesh_refuses_full_integration():
    """Full integration has no spurious modes, so stacking the stabilisation is refused."""
    with pytest.raises(ValidationError, match="integration='reduced'"):
        MeshConfig(file="m.inp", element_type="hex8", integration="full", hourglass_control=MODE)


def test_mesh_refuses_hex8_full_alias():
    """The hex8_full alias becomes integration=full and is then refused."""
    with pytest.raises(ValidationError, match="integration='full'"):
        MeshConfig(file="m.inp", element_type="hex8_full", hourglass_control=MODE)


def test_mesh_refuses_cohesive_block():
    """A cohesive block next to the stabilised bulk element is not supported."""
    with pytest.raises(ValidationError, match="cohesive_block"):
        MeshConfig(
            file="m.inp",
            element_type="hex8",
            hourglass_control=MODE,
            cohesive_block="cohesive_quad8",
        )


def test_mesh_refuses_unknown_mode():
    """Only the two declared literals are valid."""
    with pytest.raises(ValidationError, match="hourglass_control"):
        MeshConfig(file="m.inp", element_type="hex8", hourglass_control="viscous")


# --- SimConfig envelope refusals -----------------------------------------------------------


def _set_formulation(c):
    c["physics"]["mechanics"]["formulation"] = "updated_lagrangian"


def _set_explicit(c):
    c["physics"]["mechanics"].update(analysis_type="explicit_dynamic", geometric_stiffness=False)


def _set_implicit_dynamic(c):
    c["physics"]["mechanics"]["analysis_type"] = "implicit_dynamic"


def _set_f32(c):
    c["optimization"] = {"ti_type": "f32"}


def _add_second_material(c):
    second = copy.deepcopy(c["materials"][0])
    second.update(id=1, regions=[2])
    c["materials"].append(second)


def _set_field_elastic(c):
    c["materials"][0]["Elastic"] = {"model": "field", "C_voigt": _SPD_C, "rho": 7850.0}


def _set_orientation(c):
    c["materials"][0]["orientation"] = {
        "palette": [{"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": 0.1}]
    }


def _enable_thermal(c):
    c["physics"]["thermal"] = {"enabled": True}
    c["solver"]["thermal"] = {"type": "implicit"}


def _enable_damage(c):
    c["physics"]["damage"] = {"enabled": True, "model": "phase_field", "pf_type": "asb"}


_SPD_C = [[(100.0 if i == j else 10.0) for j in range(6)] for i in range(6)]

REFUSALS = [
    pytest.param(_set_formulation, "small_strain", id="updated_lagrangian"),
    pytest.param(_set_f32, "f64", id="f32"),
    pytest.param(_add_second_material, "exactly one material", id="two_materials"),
    pytest.param(_set_field_elastic, "isotropic", id="non_isotropic_elastic"),
    pytest.param(_set_orientation, r"also sets \['orientation'\]", id="orientation"),
    pytest.param(_enable_thermal, "thermal PDE", id="thermal"),
    pytest.param(_enable_damage, "explicit total-Lagrangian route only", id="damage"),
]


@pytest.mark.parametrize(("mutate", "fragment"), REFUSALS)
def test_envelope_refuses(cfg, mutate, fragment):
    """Each change to the valid stabilised config is refused with the envelope message."""
    mutate(cfg)
    with pytest.raises(ValidationError, match=fragment) as exc:
        SimConfig.model_validate(cfg)
    assert "mesh.hourglass_control" in str(exc.value)


def test_anisotropic_elastic_is_refused(cfg):
    """Anisotropic Elastic cannot get past small_strain; the earlier anisotropic guard fires."""
    cfg["materials"][0]["Elastic"] = {"model": "anisotropic", "C_voigt": _SPD_C, "rho": 7850.0}
    with pytest.raises(ValidationError, match="anisotropic"):
        SimConfig.model_validate(cfg)


def test_total_lagrangian_is_accepted(cfg):
    """The objective total-Lagrangian route is inside the envelope."""
    cfg["physics"]["mechanics"]["formulation"] = "total_lagrangian"
    assert SimConfig.model_validate(cfg).physics.mechanics.formulation == "total_lagrangian"


def test_total_lagrangian_without_geometric_stiffness_warns_approximate_tangent(cfg):
    """geometric_stiffness=False on the stabilised TL route is flagged as an approximate tangent."""
    cfg["physics"]["mechanics"].update(formulation="total_lagrangian", geometric_stiffness=False)
    with pytest.warns(UserWarning, match="APPROXIMATE tangent"):
        SimConfig.model_validate(cfg)


@pytest.mark.parametrize(
    "mutate", [_set_explicit, _set_implicit_dynamic], ids=["explicit", "implicit"]
)
def test_dynamic_analyses_are_accepted(cfg, mutate):
    """Explicit and implicit dynamics are inside the envelope for the elastic routes."""
    mutate(cfg)
    assert SimConfig.model_validate(cfg).mesh.hourglass_control == MODE


_PLASTIC = {
    "type": "PowerLawSimp",
    "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
    "Plastic": {"sigma0": 250.0, "K": 500.0, "n": 0.25},
    "Physical": {"cp": 460.0},
}


def _route(cfg, *, formulation="small_strain", analysis="quasi_static", material=None, **mesh):
    cfg["physics"]["mechanics"].update(formulation=formulation, analysis_type=analysis)
    if analysis == "explicit_dynamic":
        cfg["physics"]["mechanics"]["geometric_stiffness"] = False
    if material is not None:
        cfg["materials"][0] = {"id": 0, "regions": [1], **copy.deepcopy(material)}
    cfg["mesh"].update(mesh)
    return cfg


ROUTES = [
    ("elastic small strain quasi-static", {}, True),
    ("elastic small strain explicit", {"analysis": "explicit_dynamic"}, True),
    ("elastic small strain implicit", {"analysis": "implicit_dynamic"}, True),
    ("elastic TL quasi-static", {"formulation": "total_lagrangian"}, True),
    (
        "elastic TL implicit",
        {"formulation": "total_lagrangian", "analysis": "implicit_dynamic"},
        True,
    ),
    (
        "elastic TL explicit",
        {"formulation": "total_lagrangian", "analysis": "explicit_dynamic"},
        True,
    ),
    ("J2 PowerLawSimp small strain quasi-static", {"material": _PLASTIC}, True),
    (
        "J2 PowerLawModel small strain quasi-static",
        {
            "material": {
                **_PLASTIC,
                "type": "PowerLawModel",
                "Plastic": {"sigma0": 250.0, "eps0": 0.01, "n": 0.2, "k": 0.0},
            }
        },
        True,
    ),
    (
        "J2 plastic TL",
        {"material": _PLASTIC, "formulation": "total_lagrangian"},
        False,
    ),
    ("J2 plastic implicit dynamics", {"material": _PLASTIC, "analysis": "implicit_dynamic"}, False),
    ("J2 plastic explicit dynamics", {"material": _PLASTIC, "analysis": "explicit_dynamic"}, False),
    ("JohnsonCook", {"material": {**_PLASTIC, "type": "JohnsonCook"}}, False),
    ("full integration", {"integration": "full"}, False),
    ("HEX20", {"element_type": "hex20"}, False),
]


@pytest.mark.parametrize(("route", "edits", "accepted"), ROUTES, ids=[r[0] for r in ROUTES])
def test_route_acceptance_matrix(cfg, route, edits, accepted):
    """Which routes accept hourglass_control: elastic small strain / TL (any analysis), small-strain quasi-static J2 power law."""
    _route(cfg, **edits)
    if accepted:
        assert SimConfig.model_validate(cfg).mesh.hourglass_control == MODE
    else:
        with pytest.raises(ValidationError, match="hourglass_control"):
            SimConfig.model_validate(cfg)


# --- explicit TL Johnson-Cook + phase field (issue #976) ----------------------------------


@pytest.fixture
def jc_cfg(tmp_path) -> dict:
    from _helpers.hourglass_vpf import jc_pf_config

    return jc_pf_config(tmp_path, hourglass=True)


def test_explicit_tl_jc_phase_field_is_accepted(jc_cfg):
    """fem/12-like: JC + coupled PF, explicit TL, either closure."""
    assert SimConfig.model_validate(jc_cfg).mesh.hourglass_control == MODE
    jc_cfg["materials"][0]["PF_model"]["deviatoric_spall_closure"] = "mean_stress_unilateral"
    assert SimConfig.model_validate(jc_cfg).mesh.hourglass_control == MODE


def test_explicit_tl_jc_phase_field_with_eos_is_accepted(jc_cfg):
    """The explicit update composes the EOS return, so the stabilised route takes an EOS block."""
    _jc_add_eos(jc_cfg)
    cfg = SimConfig.model_validate(jc_cfg)
    assert cfg.mesh.hourglass_control == MODE
    assert cfg.materials[0].EOS is not None


def test_eos_without_phase_field_is_still_refused(jc_cfg):
    """Without phase field the route is the elastic / power-law one, which has no EOS return."""
    _jc_no_damage(jc_cfg)
    _jc_add_eos(jc_cfg)
    with pytest.raises(ValidationError, match="hourglass_control"):
        SimConfig.model_validate(jc_cfg)


def _jc_add_eos(c):
    c["materials"][0]["EOS"] = {"eos_type": "Gruneisen", "C0": 4570.0, "S1": 1.49, "gamma0": 2.0}


def _jc_small_strain(c):
    c["physics"]["mechanics"]["formulation"] = "small_strain"


def _jc_quasi_static(c):
    c["physics"]["mechanics"]["analysis_type"] = "quasi_static"
    c["physics"]["damage"]["solver_approach"] = "history"
    c["solver"]["mechanical"] = {"type": "newton_krylov"}


def _jc_gtn(c):
    c["physics"]["damage"] = {"enabled": True, "model": "gtn"}


def _jc_power_law(c):
    c["materials"][0].update(type="PowerLawSimp", Plastic={"sigma0": 250.0, "K": 500.0, "n": 0.25})


def _jc_thermal(c):
    # The stagger refuses forward-Euler phase field with the thermal PDE before the hourglass
    # envelope is checked, so use the history approach it does run to reach the envelope.
    _enable_thermal(c)
    c["physics"]["damage"]["solver_approach"] = "history"


def _jc_no_damage(c):
    del c["physics"]["damage"]
    del c["materials"][0]["PF_model"]


JC_REFUSALS = [
    pytest.param(_jc_small_strain, "explicit total-Lagrangian route only", id="small_strain"),
    pytest.param(_jc_quasi_static, "explicit total-Lagrangian route only", id="quasi_static"),
    pytest.param(_jc_gtn, "phase-field damage only", id="gtn"),
    pytest.param(_jc_power_law, "material types", id="power_law_with_pf"),
    pytest.param(_jc_thermal, "thermal PDE", id="thermal"),
    pytest.param(_set_f32, "f64", id="f32"),
    pytest.param(_add_second_material, "exactly one material", id="two_materials"),
    pytest.param(_set_orientation, r"also sets \['orientation'\]", id="orientation"),
    pytest.param(_jc_no_damage, "explicit TL phase-field damage", id="jc_without_pf"),
]


@pytest.mark.parametrize(("mutate", "fragment"), JC_REFUSALS)
def test_explicit_pf_envelope_refuses(jc_cfg, mutate, fragment):
    """Outside the explicit TL JC + PF route each change is refused with a named reason."""
    mutate(jc_cfg)
    with pytest.raises(ValidationError, match=fragment) as exc:
        SimConfig.model_validate(jc_cfg)
    assert "mesh.hourglass_control" in str(exc.value)


def _unstabilised(cards: int, integration: str = "reduced") -> dict:
    raw = _stabilised_dict()
    raw["mesh"]["hourglass_control"] = "none"
    raw["mesh"]["integration"] = integration
    raw["materials"] = [
        {**copy.deepcopy(raw["materials"][0]), "id": index, "regions": [index + 1]}
        for index in range(cards)
    ]
    return raw


def test_one_point_hex8_with_several_cards_warns_about_hourglass_modes():
    """Several cards cannot carry hourglass control, so the one-point element is unstabilised."""
    with pytest.warns(UserWarning, match="hourglass control is not available with several"):
        SimConfig.model_validate(_unstabilised(2))


@pytest.mark.parametrize(("cards", "integration"), [(1, "reduced"), (2, "full")])
def test_no_hourglass_warning_for_one_card_or_full_integration(recwarn, cards, integration):
    SimConfig.model_validate(_unstabilised(cards, integration))
    assert not [w for w in recwarn if "hourglass control is not available" in str(w.message)]


# --- mesh.hourglass_tangent ------------------------------------------------------------------


def _set_factored(c):
    c["mesh"]["hourglass_tangent"] = "factored"
    c["allow_experimental"] = True


def test_hourglass_tangent_defaults_to_assembled(cfg):
    """Omitting the key keeps the assembled stabilisation tangent."""
    assert SimConfig.model_validate(cfg).mesh.hourglass_tangent == "assembled"


@pytest.mark.parametrize("mutate", [lambda c: None, _set_implicit_dynamic], ids=["qs", "implicit"])
def test_factored_tangent_is_accepted_on_implicit_small_strain_elasticity(cfg, mutate):
    _set_factored(cfg)
    mutate(cfg)
    assert SimConfig.model_validate(cfg).mesh.hourglass_tangent == "factored"


def test_factored_tangent_needs_the_experimental_opt_in(cfg):
    """The factored form is experimental: without the run-level opt-in the config is refused."""
    _set_factored(cfg)
    del cfg["allow_experimental"]
    with pytest.raises(ValidationError, match="allow_experimental: true") as exc:
        SimConfig.model_validate(cfg)
    assert "hourglass_tangent" in str(exc.value)


def test_factored_tangent_needs_hourglass_control():
    """Without the stabilisation there is nothing to apply."""
    with pytest.raises(ValidationError, match="requires hourglass_control"):
        MeshConfig(file="m.inp", element_type="hex8", hourglass_tangent="factored")


def _set_total_lagrangian(c):
    c["physics"]["mechanics"]["formulation"] = "total_lagrangian"


def _set_power_law(c):
    c["materials"][0] = {"id": 0, "regions": [1], **copy.deepcopy(_PLASTIC)}


FACTORED_REFUSALS = [
    pytest.param(_set_total_lagrangian, "requires physics.mechanics.formulation", id="tl"),
    pytest.param(_set_explicit, "applies no tangent", id="explicit_dynamic"),
    pytest.param(_set_power_law, "type='Elastic' materials only", id="plastic"),
]


@pytest.mark.parametrize(("mutate", "fragment"), FACTORED_REFUSALS)
def test_factored_tangent_refuses_routes_that_assemble_it(cfg, mutate, fragment):
    """A route that cannot apply K_h from the factors is refused; the same config is valid assembled."""
    mutate(cfg)
    SimConfig.model_validate(copy.deepcopy(cfg))
    _set_factored(cfg)
    with pytest.raises(ValidationError, match=fragment) as exc:
        SimConfig.model_validate(cfg)
    assert "mesh.hourglass_tangent='factored'" in str(exc.value)

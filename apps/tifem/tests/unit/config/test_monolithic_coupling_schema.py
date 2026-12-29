"""Schema of ``physics.coupling_mode: monolithic`` (experimental) and ``solver.monolithic``."""

from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import (
    MonolithicSolverConfig,
    SimConfig,
    direct_linear_solver_problems,
    monolithic_problems,
)
from tisolvers.block_fallback import BlockFallback


def _deck(**physics) -> dict:
    raw = {
        "name": "monolithic_deck",
        "allow_experimental": True,
        "mesh": {"file": "plate.inp", "element_type": "hex8", "integration": "full"},
        "physics": {
            "coupling_mode": "monolithic",
            "mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "damage_solver",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7800.0},
                "PF_model": {
                    "pf_type": "spall",
                    "params": {"model": "at2_miehe", "Gc": 2.7e3, "ell": 1.0e-3},
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0}
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 0.1},
            "mechanical": {"linear_solver": "direct", "preconditioner": "none"},
        },
    }
    raw["physics"].update(physics)
    return raw


def _refused(raw: dict) -> str:
    with pytest.raises(ValidationError) as info:
        SimConfig.model_validate(raw)
    return str(info.value)


@pytest.mark.parametrize("element", ["hex8", "hex20"])
@pytest.mark.parametrize("split", ["isotropic", "spectral", "modal_amor"])
def test_the_supported_decks_validate(element, split):
    raw = _deck()
    if element == "hex20":
        raw["mesh"] = {"file": "plate.inp", "element_type": "hex20"}
    if split != "isotropic":
        raw["physics"]["damage"]["pf_type"] = split
        raw["materials"][0]["PF_model"].update(pf_type=split, mechanical_degradation=split)
    cfg = SimConfig.model_validate(raw)
    assert cfg.physics.coupling_mode == "monolithic"
    assert cfg.solver.monolithic is None and cfg.solver.damage is None
    assert monolithic_problems(cfg) == [] and direct_linear_solver_problems(cfg) == []


def test_the_settings_block_is_read_with_the_mode_only():
    raw = _deck()
    raw["solver"]["monolithic"] = {"max_iters": 12, "force_atol": 0.5}
    options = SimConfig.model_validate(raw).solver.monolithic
    assert (options.max_iters, options.force_atol) == (12, 0.5)
    assert options.damage_rtol == MonolithicSolverConfig().damage_rtol
    assert MonolithicSolverConfig().force_atol is None

    raw["physics"]["coupling_mode"] = "staggered"
    raw["solver"]["damage"] = {"phi_solver": {"type": "pdas_cg"}}
    assert "solver.monolithic is read only with" in _refused(raw)


@pytest.mark.parametrize(
    "settings", [{"max_iters": 0}, {"force_atol": 0.0}, {"max_backtracks": -1}, {"tol": 1}]
)
def test_settings_out_of_range_are_refused(settings):
    raw = _deck()
    raw["solver"]["monolithic"] = settings
    assert f"solver.monolithic.{next(iter(settings))}" in _refused(raw)


def test_the_fallback_is_off_by_default_and_read_by_tisolvers():
    assert MonolithicSolverConfig().fallback.settings() == BlockFallback()
    raw = _deck()
    raw["solver"]["monolithic"] = {"fallback": {"kind": "staggered", "order": ["d", "u"]}}
    cfg = SimConfig.model_validate(raw)
    expected = BlockFallback(kind="staggered", order=("d", "u"))
    assert cfg.solver.monolithic.fallback.settings() == expected
    again = SimConfig.model_validate(cfg.model_dump(mode="json"))
    assert again.solver.monolithic.fallback.settings() == expected


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"kind": "always"}, "solver.monolithic.fallback.kind"),
        ({"max_passes": 0}, "fallback max_passes must be"),
        ({"tol": 0.0}, "fallback tol must be"),
        ({"resume": 1.0}, "fallback resume must be"),
        ({"order": ["u", "u"]}, "must name each field once"),
        ({"order": ["u"]}, "each of the fields ('u', 'd') once"),
        ({"passes": 3}, "solver.monolithic.fallback.passes"),
    ],
)
def test_fallback_settings_out_of_range_are_refused(settings, message):
    raw = _deck()
    raw["solver"]["monolithic"] = {"fallback": settings}
    text = _refused(raw)
    assert "solver.monolithic.fallback" in text and message in text


def test_the_absolute_tolerance_of_the_other_modes_is_refused():
    raw = _deck()
    raw["solver"]["mechanical"]["atol"] = 1.0e-3
    text = _refused(raw)
    assert "does not read solver.mechanical.atol (0.001)" in text
    assert "set solver.monolithic.force_atol" in text

    raw["physics"]["coupling_mode"] = "staggered"
    raw["solver"]["damage"] = {"phi_solver": {"type": "pdas_cg"}}
    assert SimConfig.model_validate(raw).solver.mechanical.atol == 1.0e-3


@pytest.mark.parametrize("mode", ["python", "json"])
@pytest.mark.parametrize("options", [None, {"force_atol": 1.0e-3}])
def test_a_dumped_configuration_loads_again(mode, options):
    """The dump holds the default of solver.mechanical.atol, which the deck does not set."""
    raw = _deck()
    if options is not None:
        raw["solver"]["monolithic"] = options
    dumped = SimConfig.model_validate(raw).model_dump(mode=mode)
    assert "atol" in dumped["solver"]["mechanical"]
    again = SimConfig.model_validate(dumped)
    assert again.model_dump(mode=mode) == dumped
    if options is not None:
        assert again.solver.monolithic.force_atol == 1.0e-3


def test_the_mode_needs_the_opt_in():
    raw = _deck()
    raw["allow_experimental"] = False
    text = _refused(raw)
    assert "physics.coupling_mode='monolithic'" in text and "allow_experimental: true" in text


def test_a_refused_field_stops_the_validation():
    raw = _deck()
    raw["solver"]["damage"] = {"phi_solver": {"type": "pdas_cg"}}
    text = _refused(raw)
    assert "physics.coupling_mode 'monolithic' does not run solver.damage" in text


def test_a_restart_is_refused_at_its_field_and_checkpoints_are_not(tmp_path):
    raw = _deck()
    raw["restart"] = {"restart_from": str(tmp_path / "checkpoints")}
    with pytest.raises(ValidationError) as info:
        SimConfig.model_validate(raw)
    (error,) = info.value.errors()
    assert error["loc"] == ("restart", "restart_from")
    assert "does not restart from a checkpoint" in error["msg"]
    assert "has not been shown to equal" in error["msg"]

    raw["restart"] = {"checkpoint_frequency": 2}
    assert SimConfig.model_validate(raw).restart.restart_from is None


def _set(path: str, value):
    """A change of the validated config at the dotted ``path``."""

    def change(cfg):
        *head, last = path.split(".")
        node = cfg
        for key in head:
            node = node[int(key)] if key.isdigit() else getattr(node, key)
        setattr(node, last, copy.deepcopy(value))

    return change


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        ("mesh.element_type", "tet4", "mesh.element_type"),
        ("mesh.integration", "reduced", "mesh.integration"),
        ("mesh.hourglass_control", "stiffness", "mesh.hourglass_control"),
        ("mesh.volumetric", "fbar", "mesh.volumetric"),
        ("mesh.cohesive_block", "COH", "mesh.cohesive_block"),
        ("mesh.precrack_block", "CRACK", "mesh.precrack_block"),
        ("physics.mechanics.formulation", "total_lagrangian", "physics.mechanics.formulation"),
        ("physics.mechanics.eigenstrains", ["thermal"], "physics.mechanics.eigenstrains"),
        ("physics.damage.model", "gtn", "physics.damage.model"),
        ("physics.damage.solver_approach", "history", "physics.damage.solver_approach"),
        ("physics.damage.initial_damage", object(), "physics.damage.initial_damage"),
        ("physics.damage.erosion.enabled", True, "physics.damage.erosion"),
        ("solver.mechanical.linear_solver", "cg", "solver.mechanical.linear_solver"),
        ("solver.mechanical.atol", 1.0e-3, "solver.mechanical.atol"),
        ("solver.path", "arc_length", "solver.path"),
        ("materials.0.Elastic.model", "anisotropic", "materials[0].Elastic.model"),
        ("materials.0.PF_model.params.xi", 2.0, "materials[0].PF_model.params.xi"),
        (
            "materials.0.PF_model.params.dev_degradation_beta",
            0.5,
            "materials[0].PF_model.params.dev_degradation_beta",
        ),
        (
            "boundary_conditions.dirichlet.0.field",
            "phase_field",
            "boundary_conditions.dirichlet[0].field",
        ),
        ("boundary_conditions.loads", [object()], "boundary_conditions.loads"),
        ("contact", object(), "contact"),
    ],
)
def test_everything_else_is_refused_at_its_field(path, value, fragment):
    """Read from the predicate: another validator may refuse the same document first."""
    cfg = SimConfig.model_validate(_deck())
    _set(path, value)(cfg)
    problems = monolithic_problems(cfg)
    assert any(
        problem.startswith("physics.coupling_mode 'monolithic'") and fragment in problem
        for problem in problems
    ), problems


def test_the_thermal_equation_is_refused():
    cfg = SimConfig.model_validate(_deck())
    cfg.physics.thermal = type("Thermal", (), {"enabled": True})()
    assert any("physics.thermal" in problem for problem in monolithic_problems(cfg))

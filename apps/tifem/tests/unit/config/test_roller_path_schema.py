"""Schema of ``contact.rollers`` and ``solver.path: arc_length`` (both experimental)."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tifem.parallel.admission import centroid_slab_refusals
from tifem.Sim_managers.config.schema import (
    MaterialConfig,
    SimConfig,
    arc_length_krylov_restart,
    roller_and_path_problems,
)

_NOSE = {
    "name": "nose",
    "axis": [0, 1, 0],
    "radius": 3.0,
    "center": [0.0, 0.0, 5.0],
    "region": "top_face",
    "penalty": 1.0e6,
    "travel": [0, 0, -1.0],
    "seat": True,
}
_SUPPORT = {
    "name": "support_left",
    "axis": [0, 1, 0],
    "radius": 1.5,
    "center": [-8.0, 0.0, -1.5],
    "region": "bottom_face",
    "penalty": 1.0e6,
    "seat": True,
}
_ARC = {
    "dlam0": 0.02,
    "max_steps": 200,
    "lam_max": 1.0,
    "control": {
        "type": "indirect",
        "plus": "slip_plus",
        "minus": "slip_minus",
        "direction": [1, 0, 0],
        "lambda_weight": 0.05,
    },
    "predictor": "secant",
    "step_control": "iterations",
    "target_iters": 5,
    "max_cutbacks": 8,
    "ds_max_factor": 4.0,
    "krylov_rtol": 1.0e-8,
    "stop_load_drop": 0.5,
}
_PLASTIC_CARD = {
    "id": 0,
    "regions": [0],
    "type": "JohnsonCook",
    "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
    "Elastic": {"E": 210.0e9, "nu": 0.3},
    "Plastic": {
        "A": 792.0e6,
        "B": 510.0e6,
        "n": 0.26,
        "C": 0.014,
        "m": 1.03,
        "edot0": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
}


def _deck(*, path: bool = True, opt_in: bool = True) -> dict:
    """The path-following deck of the documentation: one elastic and one cohesive card."""
    raw = {
        "name": "roller_path",
        "mesh": {"file": "beam.inp", "element_type": "hex8", "cohesive_block": "COH"},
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
            {
                "id": 1,
                "regions": [1],
                "type": "Cohesive",
                "Cohesive": {
                    "sigma_n": 30.0e6,
                    "sigma_s": 60.0e6,
                    "G_Ic": 280.0,
                    "G_IIc": 800.0,
                    "K_n": 1.0e14,
                    "K_s": 1.0e14,
                },
            },
        ],
        "boundary_conditions": {"dirichlet": []},
        "contact": {"rollers": [copy.deepcopy(_NOSE), copy.deepcopy(_SUPPORT)]},
        "solver": {
            "time": {"total": 1.0, "dt": 0.01},
            "mechanical": {"linear_solver": "gmres", "preconditioner": "diagonal"},
        },
    }
    if path:
        raw["solver"]["path"] = "arc_length"
        raw["solver"]["arc_length"] = copy.deepcopy(_ARC)
    if opt_in:
        raw["allow_experimental"] = True
    return raw


def _with_mechanical(cfg: SimConfig, **changes) -> SimConfig:
    """``cfg`` with solver.mechanical fields replaced, without re-running validation."""
    mechanical = cfg.solver.mechanical.model_copy(update=changes)
    solver = cfg.solver.model_copy(update={"mechanical": mechanical})
    return cfg.model_copy(update={"solver": solver})


def test_path_example_validates():
    cfg = SimConfig.model_validate(_deck())
    assert cfg.solver.path == "arc_length"
    assert [roller.name for roller in cfg.contact.rollers] == ["nose", "support_left"]
    assert cfg.contact.rollers[0].axis == pytest.approx([0.0, 1.0, 0.0])
    assert roller_and_path_problems(cfg) == []


def test_time_stepping_roller_example_validates():
    raw = _deck(path=False)
    raw["contact"]["rollers"][0]["amplitude"] = {
        "type": "ramp",
        "start": 0.0,
        "end": 1.0,
        "t_start": 0.0,
        "t_end": 1.0,
    }
    SimConfig.model_validate(raw)


@pytest.mark.parametrize("path", [True, False])
def test_experimental_options_need_the_opt_in(path):
    with pytest.raises(ValidationError) as info:
        SimConfig.model_validate(_deck(path=path, opt_in=False))
    text = str(info.value)
    assert "contact.rollers" in text
    assert ("solver.path='arc_length'" in text) is path
    assert "allow_experimental: true" in text


def test_roller_history_cadence():
    """``contact.history_every`` defaults to 10 and must be at least 1."""
    assert SimConfig.model_validate(_deck()).contact.history_every == 10
    raw = _deck()
    raw["contact"]["history_every"] = 0
    with pytest.raises(ValidationError, match="history_every"):
        SimConfig.model_validate(raw)


def test_a_deck_without_rollers_or_path_is_unchanged():
    raw = _deck(path=False, opt_in=False)
    raw.pop("contact")
    raw["solver"]["mechanical"] = {}
    cfg = SimConfig.model_validate(raw)
    assert cfg.contact is None
    assert cfg.solver.path == "none"
    assert cfg.solver.arc_length is None
    assert roller_and_path_problems(cfg) == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("linear_solver", "cg"),
        ("linear_solver", "minres"),
        ("linear_solver", "gmres_fused"),
        ("preconditioner", "additive_schwarz"),
    ],
)
@pytest.mark.parametrize("path", [True, False])
def test_implicit_rollers_and_the_path_take_the_allow_listed_solvers(key, value, path):
    cfg = _with_mechanical(SimConfig.model_validate(_deck(path=path)), **{key: value})
    problems = roller_and_path_problems(cfg)
    assert len(problems) == 1
    assert f"solver.mechanical.{key}" in problems[0]
    assert repr(value) in problems[0]


@pytest.mark.parametrize(
    ("linear", "precond"),
    [
        (s, p)
        for s in ("gmres", "fgmres", "bicgstab")
        for p in ("none", "diagonal", "block_jacobi", "hp_multigrid")
    ],
)
def test_allow_listed_solvers_pass(linear, precond):
    cfg = _with_mechanical(
        SimConfig.model_validate(_deck()), linear_solver=linear, preconditioner=precond
    )
    assert roller_and_path_problems(cfg) == []


@pytest.mark.parametrize(
    ("linear", "precond"), [("gmres", "block_jacobi"), ("fgmres", "hp_multigrid")]
)
@pytest.mark.parametrize("path", [True, False])
def test_block_jacobi_and_multigrid_validate_beside_rollers(linear, precond, path):
    """The full schema admits them; hp_multigrid pairs with FGMRES, its flexible Krylov method."""
    raw = _deck(path=path)
    raw["solver"]["mechanical"].update(linear_solver=linear, preconditioner=precond)
    if precond == "hp_multigrid":
        raw["solver"]["mechanical"]["hp_multigrid"] = {}
    cfg = SimConfig.model_validate(raw)
    assert cfg.solver.mechanical.preconditioner == precond


def test_the_default_cg_is_refused_with_rollers():
    raw = _deck(path=False)
    raw["solver"]["mechanical"] = {}
    with pytest.raises(ValidationError, match="linear_solver"):
        SimConfig.model_validate(raw)


def test_explicit_rollers_ignore_the_linear_solver():
    raw = _deck(path=False)
    raw["mesh"].pop("cohesive_block")
    raw["materials"] = raw["materials"][:1]
    raw["physics"]["mechanics"]["analysis_type"] = "explicit_dynamic"
    raw["solver"]["mechanical"] = {"type": "explicit_central_diff"}
    raw["solver"]["time"] = {"total": 1.0e-4, "dt": 1.0e-7}
    cfg = SimConfig.model_validate(raw)
    assert roller_and_path_problems(cfg) == []


def test_roller_amplitude_is_refused_in_path_mode():
    raw = _deck()
    raw["contact"]["rollers"][0]["amplitude"] = {"type": "ramp", "start": 0.0, "end": 1.0}
    with pytest.raises(ValidationError, match="amplitude is refused"):
        SimConfig.model_validate(raw)


def test_a_plastic_bulk_card_is_refused_in_path_mode():
    cfg = SimConfig.model_validate(_deck())
    plastic = MaterialConfig.model_validate(_PLASTIC_CARD)
    cfg = cfg.model_copy(update={"materials": [plastic, cfg.materials[1]]})
    problems = roller_and_path_problems(cfg)
    assert len(problems) == 1
    assert "stateless elastic" in problems[0]
    assert "material 0" in problems[0]


def test_energy_travel_limit_needs_dissipation_and_positive_finite_bound():
    raw = _deck()
    control = raw["solver"]["arc_length"]["control"]
    control["max_energy_dlam"] = 0.002
    with pytest.raises(ValidationError, match="max_energy_dlam"):
        SimConfig.model_validate(raw)
    control["type"] = "dissipation"
    assert SimConfig.model_validate(raw).solver.arc_length.control.max_energy_dlam == 0.002
    for value in (0, -1, float("inf"), float("nan")):
        control["max_energy_dlam"] = value
        with pytest.raises(ValidationError, match="max_energy_dlam"):
            SimConfig.model_validate(raw)


def test_driven_damage_bound_needs_dissipation_and_a_bound_in_zero_one():
    raw = _deck()
    control = raw["solver"]["arc_length"]["control"]
    control["max_driven_damage"] = 0.2
    with pytest.raises(ValidationError, match="max_driven_damage"):
        SimConfig.model_validate(raw)
    control["type"] = "dissipation"
    assert SimConfig.model_validate(raw).solver.arc_length.control.max_driven_damage == 0.2
    for value in (0, -1, 1.5, float("nan")):
        control["max_driven_damage"] = value
        with pytest.raises(ValidationError, match="max_driven_damage"):
            SimConfig.model_validate(raw)


@pytest.mark.parametrize("route", ["explicit_dynamic", "implicit_dynamic", "thermal"])
def test_driven_damage_bound_lives_only_on_the_quasi_static_path(route):
    """The energy-control bound needs solver.path arc_length, which only the quasi-static
    route without the thermal PDE runs."""
    raw = _deck()
    raw["solver"]["arc_length"]["control"].update(type="dissipation", max_driven_damage=0.2)
    SimConfig.model_validate(raw)
    if route == "thermal":
        raw["physics"]["thermal"] = {"enabled": True}
    else:
        raw["physics"]["mechanics"]["analysis_type"] = route
    with pytest.raises(ValidationError, match="arc_length"):
        SimConfig.model_validate(raw)


def test_viscous_dissipation_requires_energy_scale():
    raw = _deck()
    raw["materials"][1]["Cohesive"]["eta_visc"] = 1e-3
    arc = raw["solver"]["arc_length"]
    assert SimConfig.model_validate(raw).solver.arc_length.time_per_energy is None
    arc["control"]["type"] = "dissipation"
    with pytest.raises(ValidationError, match="time_per_energy is required"):
        SimConfig.model_validate(raw)
    arc["eta_energy"] = 2e-6
    assert SimConfig.model_validate(raw).solver.arc_length.eta_energy == 2e-6
    arc["time_per_energy"] = 130000.0
    with pytest.raises(ValidationError, match="only one of eta_energy"):
        SimConfig.model_validate(raw)
    del arc["eta_energy"]
    assert SimConfig.model_validate(raw).solver.arc_length.time_per_energy == 130000.0


def test_viscous_path_requires_experimental_opt_in():
    raw = _deck()
    raw["materials"][1]["Cohesive"]["eta_visc"] = 1.0e-3
    raw["solver"]["arc_length"].update(time_per_length=2.0, time_per_energy=3.0)
    cfg = SimConfig.model_validate(raw)
    assert roller_and_path_problems(cfg) == []
    raw["allow_experimental"] = False
    with pytest.raises(ValidationError) as exc:
        SimConfig.model_validate(raw)
    for key in ("time_per_length", "time_per_energy", "eta_visc", "allow_experimental"):
        assert key in str(exc.value)


@pytest.mark.parametrize("key", ["time_per_length", "time_per_energy", "eta_energy"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_invalid_pseudo_time_scale(key, value):
    raw = _deck()
    raw["solver"]["arc_length"][key] = value
    with pytest.raises(ValidationError, match=key):
        SimConfig.model_validate(raw)


def test_an_explicit_tangent_load_predictor_is_refused_in_path_mode():
    raw = _deck()
    raw["solver"]["mechanical"]["load_predictor"] = "tangent"
    with pytest.raises(ValidationError, match="load_predictor 'tangent'"):
        SimConfig.model_validate(raw)


def test_an_omitted_load_predictor_is_none_in_path_mode():
    cfg = SimConfig.model_validate(_deck())
    assert cfg.solver.mechanical.load_predictor == "none"
    # Time stepping keeps the documented default.
    assert SimConfig.model_validate(_deck(path=False)).solver.mechanical.load_predictor == (
        "tangent"
    )


def test_the_path_example_round_trips():
    """A dumped path deck validates again, through ``model_dump`` and the canonical YAML."""
    import yaml

    from tifem.capabilities.support.yaml_render import dump_config

    cfg = SimConfig.model_validate(_deck())
    again = SimConfig.model_validate(cfg.model_dump())
    assert again.model_dump() == cfg.model_dump()
    from_yaml = SimConfig.model_validate(yaml.safe_load(dump_config(cfg)))
    assert from_yaml.model_dump() == cfg.model_dump()


def _with_physics(cfg: SimConfig, **changes) -> SimConfig:
    """``cfg`` with physics entries replaced, without re-running validation."""
    return cfg.model_copy(update={"physics": cfg.physics.model_copy(update=changes)})


def test_path_mode_needs_mechanics():
    cfg = SimConfig.model_validate(_deck())
    mechanics = cfg.physics.mechanics.model_copy(update={"enabled": False})
    problems = roller_and_path_problems(_with_physics(cfg, mechanics=mechanics))
    assert "solver.path 'arc_length' needs mechanics" in problems


def test_path_mode_refuses_the_thermal_pde():
    cfg = SimConfig.model_validate(_deck())
    problems = roller_and_path_problems(_with_physics(cfg, thermal=SimpleNamespace(enabled=True)))
    assert len(problems) == 1
    assert "does not run the thermal PDE" in problems[0]
    # A disabled thermal block passes.
    assert (
        roller_and_path_problems(_with_physics(cfg, thermal=SimpleNamespace(enabled=False))) == []
    )


@pytest.mark.parametrize("path", [True, False])
def test_rollers_are_refused_with_erosion(path):
    cfg = SimConfig.model_validate(_deck(path=path))
    damage = SimpleNamespace(enabled=False, erosion=SimpleNamespace(enabled=True))
    problems = roller_and_path_problems(_with_physics(cfg, damage=damage))
    assert len(problems) == 1
    assert "damage.erosion" in problems[0]
    damage.erosion.enabled = False
    assert roller_and_path_problems(_with_physics(cfg, damage=damage)) == []


def test_stop_load_drop_needs_a_driven_roller():
    raw = _deck()
    raw["contact"]["rollers"] = [copy.deepcopy(_SUPPORT)]
    with pytest.raises(ValidationError, match="stop_load_drop needs a driven roller"):
        SimConfig.model_validate(raw)


def test_arc_length_block_belongs_to_the_path_value():
    raw = _deck()
    raw["solver"].pop("arc_length")
    with pytest.raises(ValidationError, match=r"needs a solver.arc_length block"):
        SimConfig.model_validate(raw)
    raw = _deck(path=False)
    raw["solver"]["arc_length"] = copy.deepcopy(_ARC)
    with pytest.raises(ValidationError, match=r"read only with solver.path"):
        SimConfig.model_validate(raw)


def test_indirect_control_needs_its_measure():
    raw = _deck()
    raw["solver"]["arc_length"]["control"] = {"type": "indirect"}
    with pytest.raises(ValidationError, match="needs \\['plus', 'direction', 'lambda_weight'\\]"):
        SimConfig.model_validate(raw)


def test_spherical_control_takes_no_measure():
    raw = _deck()
    raw["solver"]["arc_length"]["control"] = {"type": "spherical"}
    SimConfig.model_validate(raw)
    raw["solver"]["arc_length"]["control"]["plus"] = "slip_plus"
    with pytest.raises(ValidationError, match="belong to type 'indirect' only"):
        SimConfig.model_validate(raw)


def test_load_factor_control_takes_no_measure():
    raw = _deck()
    raw["solver"]["arc_length"]["control"] = {"type": "load_factor"}
    config = SimConfig.model_validate(raw)
    assert config.solver.arc_length.control.type == "load_factor"


@pytest.mark.parametrize(
    "stray",
    [
        {"plus": "slip_plus"},
        {"minus": "slip_minus"},
        {"direction": [1, 0, 0]},
        {"lambda_weight": 0.05},
    ],
)
def test_load_factor_control_refuses_measure_keys(stray):
    raw = _deck()
    raw["solver"]["arc_length"]["control"] = {"type": "load_factor", **stray}
    key = next(iter(stray))
    with pytest.raises(
        ValidationError, match=rf"'load_factor' takes no measure; remove \['{key}'\]"
    ):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"radius": 0.0}, "greater than 0"),
        ({"penalty": -1.0}, "greater than 0"),
        ({"axis": [0, 0, 0]}, "nonzero"),
        ({"travel": [0, 0, 0]}, "fixed roller"),
    ],
)
def test_roller_geometry_is_checked(change, match):
    raw = _deck()
    raw["contact"]["rollers"][0].update(change)
    with pytest.raises(ValidationError, match=match):
        SimConfig.model_validate(raw)


def test_roller_names_are_unique():
    raw = _deck()
    raw["contact"]["rollers"][1]["name"] = "nose"
    with pytest.raises(ValidationError, match="unique"):
        SimConfig.model_validate(raw)


def test_rollers_need_hex8():
    cfg = SimConfig.model_validate(_deck())
    mesh = cfg.mesh.model_copy(update={"element_type": "hex20"})
    problems = roller_and_path_problems(cfg.model_copy(update={"mesh": mesh}))
    assert any("hex8" in problem for problem in problems)


def test_rollers_are_refused_by_the_slab_decomposition():
    cfg = SimConfig.model_validate(_deck(path=False))
    parallel = cfg.parallel.model_copy(update={"decomposition": "centroid_slab"})
    reasons = centroid_slab_refusals(cfg.model_copy(update={"parallel": parallel}))
    assert any(reason.startswith("contact.rollers") for reason in reasons)


def test_arc_length_krylov_restart_defaults_to_the_newton_cycle():
    cfg = SimConfig.model_validate(_deck())
    arc = cfg.solver.arc_length
    assert arc.krylov_restart is None and arc.krylov_restart_max is None
    assert arc_length_krylov_restart(cfg.solver) == cfg.solver.mechanical.nk_krylov_restart == 30


@pytest.mark.parametrize(("nk", "expected"), [(1, 2), (30, 30), (250, 100)])
def test_arc_length_krylov_restart_falls_back_to_the_clamped_newton_cycle(nk, expected):
    raw = _deck()
    raw["solver"]["mechanical"]["nk_krylov_restart"] = nk
    assert arc_length_krylov_restart(SimConfig.model_validate(raw).solver) == expected


@pytest.mark.parametrize("linear", ["gmres", "fgmres"])
def test_arc_length_krylov_restart_above_100_validates(linear):
    raw = _deck()
    raw["solver"]["mechanical"]["linear_solver"] = linear
    raw["solver"]["arc_length"].update(krylov_restart=300, krylov_restart_max=600)
    cfg = SimConfig.model_validate(raw)
    assert arc_length_krylov_restart(cfg.solver) == 300
    assert cfg.solver.arc_length.krylov_restart_max == 600
    assert roller_and_path_problems(cfg) == []


@pytest.mark.parametrize("key", ["krylov_restart", "krylov_restart_max"])
def test_arc_length_krylov_restart_is_refused_with_bicgstab(key):
    raw = _deck()
    raw["solver"]["mechanical"]["linear_solver"] = "bicgstab"
    raw["solver"]["arc_length"][key] = 300
    with pytest.raises(ValidationError, match=rf"{key} apply to linear_solver 'gmres' or 'fgmres'"):
        SimConfig.model_validate(raw)


def test_arc_length_krylov_restart_max_below_the_cycle_is_refused():
    raw = _deck()
    raw["solver"]["arc_length"].update(krylov_restart=300, krylov_restart_max=200)
    with pytest.raises(ValidationError, match=r"krylov_restart_max \(200\) must be >= "):
        SimConfig.model_validate(raw)
    raw = _deck()
    raw["solver"]["mechanical"]["nk_krylov_restart"] = 50
    raw["solver"]["arc_length"]["krylov_restart_max"] = 40
    with pytest.raises(ValidationError, match=r"nk_krylov_restart"):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize("value", [0, 1])
def test_arc_length_krylov_restart_lower_bound(value):
    raw = _deck()
    raw["solver"]["arc_length"]["krylov_restart"] = value
    with pytest.raises(ValidationError, match="krylov_restart"):
        SimConfig.model_validate(raw)


_GUARDS = ("max_step_growth", "max_measure_reversal", "max_residual_growth")


def test_arc_length_guards_default_to_the_path_solver_defaults():
    from tisolvers.nonlinear import arc_length as al

    arc = SimConfig.model_validate(_deck()).solver.arc_length
    assert arc.max_step_growth == al.DEFAULT_MAX_STEP_GROWTH
    assert arc.max_measure_reversal == al.DEFAULT_MAX_MEASURE_REVERSAL
    assert arc.max_residual_growth == al.DEFAULT_MAX_RESIDUAL_GROWTH


@pytest.mark.parametrize("key", _GUARDS)
def test_arc_length_guard_is_loosened_or_disabled(key):
    raw = _deck()
    raw["solver"]["arc_length"][key] = 1.0e6
    assert getattr(SimConfig.model_validate(raw).solver.arc_length, key) == 1.0e6
    raw["solver"]["arc_length"][key] = None
    assert getattr(SimConfig.model_validate(raw).solver.arc_length, key) is None


@pytest.mark.parametrize("key", _GUARDS)
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_arc_length_guard_must_be_positive(key, value):
    raw = _deck()
    raw["solver"]["arc_length"][key] = value
    with pytest.raises(ValidationError, match=key):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize("key", ["enter_ratio", "exit_ratio", "energy_floor_factor"])
@pytest.mark.parametrize("value", ["default", "other"])
def test_dissipation_keys_are_refused_by_presence_under_another_control(key, value):
    """A dissipation key given under the indirect control is misplaced whatever its value,
    including the dissipation default (enter_ratio 0.05 used to pass, 0.1 was refused)."""
    defaults = {"enter_ratio": 0.05, "exit_ratio": 0.01, "energy_floor_factor": 1.0e-8}
    raw = _deck()
    raw["solver"]["arc_length"]["control"][key] = (
        defaults[key] if value == "default" else 3.0 * defaults[key]
    )
    with pytest.raises(ValidationError, match="belong to type 'dissipation'"):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize("control", ["indirect", "dissipation"])
def test_dissipation_defaults_and_round_trip(control):
    """Dissipation control takes its defaults; indirect decks carry none. Both round-trip
    through model_dump and the canonical YAML."""
    import yaml

    from tifem.capabilities.support.yaml_render import dump_config

    raw = _deck()
    raw["solver"]["arc_length"]["control"]["type"] = control
    cfg = SimConfig.model_validate(raw)
    c = cfg.solver.arc_length.control
    got = (c.enter_ratio, c.exit_ratio, c.energy_floor_factor)
    assert got == ((0.05, 0.01, 1.0e-8) if control == "dissipation" else (None, None, None))
    again = SimConfig.model_validate(cfg.model_dump())
    assert again.model_dump() == cfg.model_dump()
    from_yaml = SimConfig.model_validate(yaml.safe_load(dump_config(cfg)))
    assert from_yaml.model_dump() == cfg.model_dump()


_MEASURE = ("plus", "minus", "direction", "lambda_weight")


@pytest.mark.parametrize("start", ["indirect", "load_factor", "spherical"])
def test_dissipation_starts_from_each_path_control(start):
    """Under type dissipation, ``start`` names the control the path starts with and returns
    to; the measure keys follow the start control as they follow ``type`` without the switch.
    ``start`` defaults to indirect, so decks written before it keep their meaning."""
    raw = _deck()
    control = raw["solver"]["arc_length"]["control"]
    control["type"] = "dissipation"
    if start != "indirect":
        for key in _MEASURE:
            control.pop(key, None)
    control["start"] = start
    c = SimConfig.model_validate(raw).solver.arc_length.control
    assert c.start == start and c.enter_ratio == 0.05
    del control["start"]
    if start == "indirect":
        assert SimConfig.model_validate(raw).solver.arc_length.control.start == "indirect"


def test_dissipation_start_keys_follow_the_start_control():
    raw = _deck()
    control = raw["solver"]["arc_length"]["control"]
    control.update(type="dissipation", start="load_factor")
    with pytest.raises(ValidationError, match="'load_factor' takes no measure"):
        SimConfig.model_validate(raw)
    for key in _MEASURE:
        control.pop(key)
    control["start"] = "indirect"
    with pytest.raises(ValidationError, match="needs"):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize("control", ["indirect", "load_factor", "spherical"])
def test_start_belongs_to_type_dissipation_only(control):
    raw = _deck()
    c = raw["solver"]["arc_length"]["control"]
    c["type"] = control
    if control != "indirect":
        for key in _MEASURE:
            c.pop(key, None)
    c["start"] = "indirect"
    with pytest.raises(ValidationError, match="start belongs to type 'dissipation' only"):
        SimConfig.model_validate(raw)


def test_arc_length_line_search_is_off_by_default_and_its_values_are_experimental():
    assert SimConfig.model_validate(_deck()).solver.arc_length.line_search == "off"
    for value in ("armijo", "armijo_on_cycle"):
        raw = _deck()
        raw["solver"]["arc_length"]["line_search"] = value
        assert SimConfig.model_validate(raw).solver.arc_length.line_search == value
        raw.pop("allow_experimental")
        with pytest.raises(
            ValidationError, match=r"solver\.arc_length\.line_search=.*allow_experimental"
        ):
            SimConfig.model_validate(raw)
    raw = _deck()
    raw["solver"]["arc_length"]["line_search"] = "wolfe"
    with pytest.raises(ValidationError, match="line_search"):
        SimConfig.model_validate(raw)

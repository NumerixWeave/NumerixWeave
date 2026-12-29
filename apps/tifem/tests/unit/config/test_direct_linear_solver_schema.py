"""Schema of ``solver.mechanical.linear_solver: direct`` (experimental sparse LU inner solve)."""

from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig, direct_linear_solver_problems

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
    "krylov_rtol": 1.0e-8,
}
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


def _deck(*, path: bool = True, opt_in: bool = True, linear_solver: str = "direct") -> dict:
    """An elastic + cohesive roller deck with the direct inner solve."""
    raw = {
        "name": "direct_deck",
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
        "contact": {"rollers": [copy.deepcopy(_NOSE)]},
        "solver": {
            "time": {"total": 1.0, "dt": 0.01},
            "mechanical": {"linear_solver": linear_solver, "preconditioner": "none"},
        },
        "allow_experimental": opt_in,
    }
    if not path:
        raw["contact"]["rollers"][0]["amplitude"] = {"type": "ramp", "start": 0.0, "end": 1.0}
    if path:
        raw["solver"]["path"] = "arc_length"
        raw["solver"]["arc_length"] = copy.deepcopy(_ARC)
    return raw


def _refused(raw: dict) -> str:
    with pytest.raises(ValidationError) as info:
        SimConfig.model_validate(raw)
    return str(info.value)


@pytest.mark.parametrize("path", [True, False])
def test_direct_deck_validates(path):
    cfg = SimConfig.model_validate(_deck(path=path))
    assert cfg.solver.mechanical.linear_solver == "direct"
    assert direct_linear_solver_problems(cfg) == []


def test_a_viscous_cohesive_card_validates_on_the_quasi_static_route():
    """The direct matrix takes the cohesive tangents of the last operator update, which carry
    the attempt's time increment, so a viscous card is admitted with the direct solve."""
    raw = _deck(path=False)
    raw["materials"][1]["Cohesive"]["eta_visc"] = 1.0e-3
    cfg = SimConfig.model_validate(raw)
    assert direct_linear_solver_problems(cfg) == []


def test_without_rollers_newton_raphson_validates():
    raw = _deck(path=False)
    raw.pop("contact")
    raw["solver"]["mechanical"]["type"] = "newton_raphson"
    SimConfig.model_validate(raw)


def test_direct_is_experimental():
    raw = _deck(path=False, opt_in=False)
    raw.pop("contact")
    text = _refused(raw)
    assert "solver.mechanical.linear_solver='direct'" in text
    assert "allow_experimental: true" in text


def test_the_default_linear_solver_is_unchanged():
    raw = _deck(path=False, opt_in=False)
    raw.pop("contact")
    raw["solver"]["mechanical"] = {}
    cfg = SimConfig.model_validate(raw)
    assert cfg.solver.mechanical.linear_solver == "cg"
    assert direct_linear_solver_problems(cfg) == []


@pytest.mark.parametrize("precond", ["diagonal", "block_jacobi"])
def test_a_preconditioner_is_refused_by_name(precond):
    raw = _deck()
    raw["solver"]["mechanical"]["preconditioner"] = precond
    text = _refused(raw)
    assert "linear_solver 'direct' takes solver.mechanical.preconditioner 'none'" in text
    assert repr(precond) in text


def _set(raw, path, value):
    *head, last = path
    node = raw
    for key in head:
        node = node[key]
    node[last] = value


_PLASTIC = {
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


@pytest.mark.parametrize(
    ("path", "value", "fragment"),
    [
        (("solver", "mechanical", "type"), "lbfgs", "inner solve of newton_krylov"),
        (("optimization",), {"ti_type": "f32"}, "f64 only"),
        (("parallel",), {"decomposition": "centroid_slab"}, "one process"),
        (("materials", 0), _PLASTIC, "stateless elastic bulk cards only"),
        (
            ("boundary_conditions", "dirichlet"),
            [
                {
                    "field": "displacement",
                    "region": "top_face",
                    "components": ["z"],
                    "value": {"type": "ramp", "start": 0.0, "end": 1.0e-3, "t_end": 0.5},
                    "after_ramp": "release",
                }
            ],
            "after_ramp='release'",
        ),
    ],
)
def test_routes_without_the_assembled_tangent_are_refused_by_name(path, value, fragment):
    raw = _deck(path=False)
    _set(raw, path, copy.deepcopy(value))
    text = _refused(raw)
    assert "solver.mechanical.linear_solver 'direct'" in text
    assert fragment in text


_SPALL = {"pf_type": "spall", "params": {"model": "at2_miehe", "Gc": 2.7e3, "ell": 1.0e-3}}


def _coupled_deck(*, thermal: str | None = None, pf: dict | None = None) -> dict:
    """One elastic card under direct, with the thermal PDE and / or phase-field damage."""
    raw = _deck(path=False)
    raw.pop("contact")
    raw["mesh"].pop("cohesive_block")
    raw["materials"] = raw["materials"][:1]
    raw["physics"]["mechanics"]["formulation"] = "small_strain"
    if thermal is not None:
        raw["physics"]["thermal"] = {"enabled": True, "coupling": thermal}
        raw["materials"][0]["Thermal"] = {"specific_heat": 900.0, "conductivity": 100.0}
        raw["solver"]["thermal"] = {"type": "implicit"}
    if pf is not None:
        raw["materials"][0]["PF_model"] = copy.deepcopy(pf)
        raw["physics"]["damage"] = {
            "enabled": True,
            "model": "phase_field",
            "pf_type": pf["pf_type"],
        }
    return raw


@pytest.mark.parametrize("pf", [None, _SPALL], ids=["no_damage", "spall"])
@pytest.mark.parametrize("thermal", [None, "sequential", "staggered"])
def test_the_thermal_pde_and_phase_field_damage_validate(thermal, pf):
    cfg = SimConfig.model_validate(_coupled_deck(thermal=thermal, pf=pf))
    assert direct_linear_solver_problems(cfg) == []


def test_the_box_constrained_damage_solver_validates():
    raw = _coupled_deck(pf=_SPALL)
    raw["physics"]["damage"]["solver_approach"] = "damage_solver"
    raw["solver"]["damage"] = {"phi_solver": {"type": "fista"}}
    assert direct_linear_solver_problems(SimConfig.model_validate(raw)) == []


@pytest.mark.parametrize("split", ["spectral", "modal_amor"])
def test_the_tension_compression_splits_validate(split):
    pf = {**_SPALL, "pf_type": split, "mechanical_degradation": split}
    cfg = SimConfig.model_validate(_coupled_deck(pf=pf))
    assert direct_linear_solver_problems(cfg) == []


def test_monolithic_thermal_coupling_stays_refused():
    with pytest.raises(NotImplementedError, match="Monolithic thermal coupling"):
        SimConfig.model_validate(_coupled_deck(thermal="monolithic"))


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        (lambda c: setattr(c.physics.damage, "model", "gtn"), "physics.damage.model 'gtn'"),
        (lambda c: setattr(c.physics.damage, "model", "auto"), "physics.damage.model 'auto'"),
        (
            lambda c: setattr(c.physics.damage, "solver_approach", "explicit"),
            "physics.damage.solver_approach 'explicit'",
        ),
        (
            lambda c: setattr(c.physics.damage, "pf_type", "coupled"),
            "physics.damage.pf_type 'coupled'",
        ),
        (
            lambda c: setattr(c.materials[0].PF_model, "pf_type", "coupled"),
            "materials[0].PF_model.pf_type 'coupled'",
        ),
        (lambda c: c.materials.append(c.materials[0]), "one bulk card in materials"),
        (lambda c: setattr(c.mesh, "element_type", "mesh"), "mesh.element_type 'mesh'"),
    ],
)
def test_damage_without_the_assembled_tangent_is_refused_at_its_field(change, fragment):
    """Read from the predicate: another validator may refuse the same document first."""
    cfg = SimConfig.model_validate(_coupled_deck(pf=_SPALL))
    change(cfg)
    problems = direct_linear_solver_problems(cfg)
    assert any(fragment in problem for problem in problems), problems


def test_a_plastic_card_stays_refused_with_the_thermal_pde_and_with_damage():
    for pf in (None, _SPALL):
        cfg = SimConfig.model_validate(_coupled_deck(thermal="staggered", pf=pf))
        cfg.materials[0].Plastic = object()
        problems = direct_linear_solver_problems(cfg)
        assert len(problems) == 1 and "(materials[0])" in problems[0], problems
        assert "['Plastic']" in problems[0]


def test_a_phase_field_card_without_damage_stays_refused():
    raw = _coupled_deck(pf=_SPALL)
    cfg = SimConfig.model_validate(raw)
    cfg.physics.damage.enabled = False
    assert "['PF_model']" in direct_linear_solver_problems(cfg)[0]


def test_explicit_dynamics_is_refused():
    raw = _deck(path=False)
    raw["physics"]["mechanics"]["analysis_type"] = "explicit_dynamic"
    raw["solver"]["mechanical"]["type"] = "newton_krylov"
    text = _refused(raw)
    assert "linear_solver 'direct' runs quasi_static mechanics only" in text


@pytest.mark.parametrize("key", ["krylov_restart", "krylov_restart_max"])
def test_arc_length_restart_keys_are_refused_with_direct(key):
    raw = _deck()
    raw["solver"]["arc_length"][key] = 300
    text = _refused(raw)
    assert f"solver.arc_length {key} apply to linear_solver 'gmres' or 'fgmres' only" in text
    assert "'direct'" in text


def test_hp_multigrid_is_refused_with_direct():
    raw = _deck()
    raw["solver"]["mechanical"]["preconditioner"] = "hp_multigrid"
    raw["solver"]["mechanical"]["hp_multigrid"] = {}
    text = _refused(raw)
    assert "hp_multigrid" in text and "'direct'" in text


def test_the_rollers_and_the_path_admit_direct():
    from tifem.Sim_managers.config.schema import roller_and_path_problems

    cfg = SimConfig.model_validate(_deck())
    assert roller_and_path_problems(cfg) == []

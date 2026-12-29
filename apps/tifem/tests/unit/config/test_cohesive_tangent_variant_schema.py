"""Schema of ``mesh.cohesive_tangent_variant``: the opt-in, the refusals by name, the dump."""

from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig, cohesive_exact_tangent_problems

LABEL = "mesh.cohesive_tangent_variant 'exact'"


def _deck(variant: str | None = "exact") -> dict:
    """An elastic and cohesive quasi-static deck on GMRES with point Jacobi."""
    mesh = {"file": "blocks.inp", "element_type": "hex8", "cohesive_block": "COH"}
    if variant is not None:
        mesh["cohesive_tangent_variant"] = variant
    return {
        "name": "exact_tangent",
        "mesh": mesh,
        "physics": {"mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"}},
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
        "solver": {
            "time": {"total": 1.0, "dt": 0.1},
            "mechanical": {"linear_solver": "gmres", "preconditioner": "diagonal"},
        },
        "allow_experimental": True,
    }


def _refused(raw: dict) -> str:
    with pytest.raises(ValidationError) as info:
        SimConfig.model_validate(raw)
    return str(info.value)


def test_the_default_is_symmetric_and_needs_no_opt_in():
    raw = _deck(None)
    raw["allow_experimental"] = False
    raw["solver"]["mechanical"]["linear_solver"] = "cg"
    config = SimConfig.model_validate(raw)
    assert config.mesh.cohesive_tangent_variant == "symmetric"
    assert cohesive_exact_tangent_problems(config) == []


def test_exact_needs_the_opt_in():
    raw = _deck()
    raw["allow_experimental"] = False
    text = _refused(raw)
    assert "mesh.cohesive_tangent_variant='exact'" in text
    assert "allow_experimental: true" in text


def test_the_default_is_left_out_of_the_dump_and_the_checkpoint_hash():
    """A configuration without the key dumps and hashes as before the key existed."""
    from tifem.Sim_managers.strategies.checkpoint import hashed_config_dict

    unset = SimConfig.model_validate(_deck(None))
    written = SimConfig.model_validate(_deck("symmetric"))
    for config in (unset, written):
        assert "cohesive_tangent_variant" not in config.model_dump(mode="json")["mesh"]
        assert "cohesive_tangent_variant" not in config.model_dump()["mesh"]
        assert "cohesive_tangent_variant" not in hashed_config_dict(config)["mesh"]
    exact = SimConfig.model_validate(_deck())
    dumped = exact.model_dump(mode="json")
    assert dumped["mesh"]["cohesive_tangent_variant"] == "exact"
    assert SimConfig.model_validate(dumped).mesh.cohesive_tangent_variant == "exact"


@pytest.mark.parametrize("storage", ["assembled", "matrix_free"])
@pytest.mark.parametrize("newton", ["newton_krylov", "newton_raphson"])
@pytest.mark.parametrize(
    ("linear_solver", "preconditioner"),
    [
        ("direct", "none"),
        ("gmres", "none"),
        ("gmres", "diagonal"),
        ("gmres", "block_jacobi"),
        ("gmres_fused", "diagonal"),
        ("fgmres", "diagonal"),
        ("bicgstab", "diagonal"),
    ],
)
def test_general_solvers_are_admitted(linear_solver, preconditioner, newton, storage):
    raw = _deck()
    raw["mesh"]["cohesive_tangent"] = storage
    raw["solver"]["mechanical"] = {
        "type": newton,
        "linear_solver": linear_solver,
        "preconditioner": preconditioner,
    }
    assert cohesive_exact_tangent_problems(SimConfig.model_validate(raw)) == []


@pytest.mark.parametrize("linear_solver", ["cg", "minres"])
def test_symmetric_krylov_solvers_are_refused(linear_solver):
    raw = _deck()
    raw["solver"]["mechanical"]["linear_solver"] = linear_solver
    text = _refused(raw)
    assert LABEL in text
    assert f"solver.mechanical.linear_solver '{linear_solver}' requires a symmetric" in text


def test_an_omitted_linear_solver_is_refused_as_cg():
    raw = _deck()
    del raw["solver"]["mechanical"]["linear_solver"]
    assert "solver.mechanical.linear_solver 'cg' requires a symmetric" in _refused(raw)


@pytest.mark.parametrize(
    ("preconditioner", "linear_solver", "options"),
    [
        ("hp_multigrid", "fgmres", {"hp_multigrid": {}}),
        ("additive_schwarz", "gmres", {"additive_schwarz": {}}),
    ],
)
def test_preconditioners_not_qualified_for_it_are_refused(preconditioner, linear_solver, options):
    raw = _deck()
    raw["solver"]["mechanical"] = {
        "linear_solver": linear_solver,
        "preconditioner": preconditioner,
        **options,
    }
    text = _refused(raw)
    assert LABEL in text and f"'{preconditioner}' is not qualified" in text
    raw["mesh"]["cohesive_tangent_variant"] = "symmetric"
    SimConfig.model_validate(raw)


@pytest.mark.parametrize("analysis", ["implicit_dynamic", "explicit_dynamic"])
def test_dynamics_is_refused(analysis):
    raw = _deck()
    raw["physics"]["mechanics"]["analysis_type"] = analysis
    text = _refused(raw)
    assert f"{LABEL} runs quasi_static mechanics only" in text and repr(analysis) in text


def test_a_deck_without_an_interface_is_refused():
    raw = _deck()
    del raw["mesh"]["cohesive_block"]
    assert f"{LABEL} needs a cohesive interface" in _refused(raw)
    raw["mesh"]["precrack_block"] = "COH_PRE"
    SimConfig.model_validate(raw)


def test_a_decomposed_run_is_refused():
    raw = _deck()
    raw["parallel"] = {"decomposition": "centroid_slab"}
    assert f"{LABEL} runs on one process" in _refused(raw)


def _with_thermal(raw):
    for card in raw["materials"]:
        card["Thermal"] = {"specific_heat": 1.0, "conductivity": 1.0}
    raw["materials"][1]["Physical"] = {"rho": 1.0}
    raw["physics"]["thermal"] = {"enabled": True, "coupling": "staggered"}
    raw["solver"]["thermal"] = {"type": "implicit"}


def _with_damage(raw):
    raw["materials"][0]["PF_model"] = {
        "pf_type": "spall",
        "params": {"model": "at2_miehe", "Gc": 100.0, "ell": 1.0},
    }
    raw["physics"]["damage"] = {
        "enabled": True,
        "model": "phase_field",
        "pf_type": "spall",
        "solver_approach": "history",
    }


def _with_viscosity_and_regions(raw):
    raw["materials"][1]["Cohesive"].update(law="bk", bk_eta=1.45, eta_visc=1.0e-3)
    raw["mesh"]["cohesive_regions"] = [
        {
            "name": "weak",
            "box": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]},
            "scale": {"strength": 0.9},
        }
    ]


@pytest.mark.parametrize("extend", [_with_thermal, _with_damage, _with_viscosity_and_regions])
def test_the_staggered_routes_and_the_regional_viscous_interface_are_admitted(extend):
    raw = _deck()
    extend(raw)
    SimConfig.model_validate(copy.deepcopy(raw))
    raw["solver"]["mechanical"]["linear_solver"] = "cg"
    assert LABEL in _refused(raw)

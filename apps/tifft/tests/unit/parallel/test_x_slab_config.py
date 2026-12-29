"""The ``parallel`` block of the config: an experimental decomposition and what it admits."""

from __future__ import annotations

from typing import Any

import pytest
import tifft_bounded_damage_programs as bounded
import tifft_slab_fiber_programs as fibers
import tifft_slab_run_programs as prog
from pydantic import ValidationError

from nw_capabilities.experimental import experimental_options_in_use
from tifft.parallel.admission import DEVICE_TRANSPORTS, solves_by_newton, x_slab_refusals
from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

DIMS = (7, 6, 5)


def _raw(tmp_path, **parallel: Any) -> dict[str, Any]:
    return prog.deck(tmp_path, "out", DIMS, parallel=parallel)


def _set(raw: dict[str, Any], path: str, value: Any) -> None:
    *parents, key = path.split(".")
    for name in parents:
        raw = raw[int(name)] if isinstance(raw, list) else raw.setdefault(name, {})
    raw[key] = value


def test_the_default_is_serial_and_not_experimental(tmp_path) -> None:
    config = SimConfig.model_validate(prog.deck(tmp_path, "out", DIMS, ranks=False))
    assert config.parallel.decomposition == "none"
    assert experimental_options_in_use(config) == ()
    assert x_slab_refusals(config) == ()


def test_x_slab_needs_the_opt_in_and_is_the_only_experimental_option(tmp_path) -> None:
    raw = _raw(tmp_path, transport="host", check_exchanges=True)
    assert experimental_options_in_use(SimConfig.model_validate(raw)) == ("parallel.decomposition",)
    del raw["allow_experimental"]
    with pytest.raises(ValidationError, match=r"parallel\.decomposition") as caught:
        SimConfig.model_validate(raw)
    assert "allow_experimental: true" in str(caught.value)


@pytest.mark.parametrize(
    "knob", [{"transport": "host"}, {"transport": "nccl"}, {"check_exchanges": True}]
)
def test_a_knob_needs_the_decomposition(tmp_path, knob) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, ranks=False)
    raw["parallel"] = knob
    with pytest.raises(ValidationError, match="apply only with"):
        SimConfig.model_validate(raw)


FAMILIES = {
    "elastic": {},
    "reference": {"mechanical": {"preconditioner": "reference_green"}},
    "damage": {"damage": "het"},
    "plastic": {"law": "j2"},
    "finite": {"law": "finite-j2"},
}


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("transport", ["auto", "host", *DEVICE_TRANSPORTS])
def test_every_family_is_admitted_on_every_transport(tmp_path, transport, family) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, parallel={"transport": transport}, **FAMILIES[family])
    config = SimConfig.model_validate(raw)
    assert config.parallel.transport == transport
    assert x_slab_refusals(config) == ()


@pytest.mark.parametrize("solver", ["cg", "minres", "bicgstab", "gmres", "fgmres"])
@pytest.mark.parametrize(
    "fft",
    [
        {"mechanical_scheme": "standard"},
        {"mechanical_scheme": "central", "nyquist": "plane"},
        {"mechanical_scheme": "rotated", "nyquist": "native"},
        {"mechanical_scheme": "fd"},
    ],
)
def test_the_qualified_solvers_and_schemes_are_admitted(tmp_path, solver, fft) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, mechanical={"linear_solver": solver}, fft=fft)
    assert SimConfig.model_validate(raw).solver.mechanical.linear_solver == solver


@pytest.mark.parametrize("solver", ["cg", "bicgstab", "gmres", "fgmres"])
def test_the_reference_green_preconditioner_is_admitted(tmp_path, solver) -> None:
    changes = {"linear_solver": solver, "preconditioner": "reference_green"}
    raw = prog.deck(tmp_path, "out", DIMS, mechanical=changes)
    assert SimConfig.model_validate(raw).solver.mechanical.preconditioner == "reference_green"


def test_minres_takes_no_preconditioner_on_slabs(tmp_path) -> None:
    changes = {"linear_solver": "minres", "preconditioner": "reference_green"}
    raw = prog.deck(tmp_path, "out", DIMS, mechanical=changes)
    with pytest.raises(ValidationError, match="MINRES runs without a preconditioner"):
        SimConfig.model_validate(raw)


ISOTROPIC_C = [[3.0 if i == j else 1.0 if i < 3 and j < 3 else 0.0 for j in range(6)] for i in range(6)]  # fmt: skip
PF_MODEL = {"pf_type": "spall", "params": {"Gc": 1.0, "ell": 0.5, "xi": 0.0, "a1": 2.0, "a2": 0.0}}

REFUSED = {
    "grid.periodic": False,
    "optimization.ti_type": "f32",
    "optimization.torch_device": "cpu",
    "physics.mechanics.enabled": False,
    "physics.damage.model": "phase_field",
    "solver.mechanical.nonlinear_mode": "anderson_fixed_point",
    "solver.mechanical.preconditioner": "diagonal",
    "solver.mechanical.formulation": "displacement_jfft",
    "solver.fft.backend": "pytorch",
    "solver.fft.mechanical_backend": "legacy",
    "output.format": "fastdump",
    "output.fields": ["stress", "History"],
    "debug.nan_inf_raise": False,
}


@pytest.mark.parametrize("path", sorted(REFUSED))
def test_everything_else_is_refused_by_name(tmp_path, path) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, debug={"check_nan_inf": True})
    _set(raw, path, REFUSED[path])
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    message = str(caught.value)
    assert "parallel.decomposition='x_slab' cannot run this configuration" in message
    assert path in message


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"PF_model": PF_MODEL}, "materials id 1: PF_model"),
        (
            {"Elastic": {"model": "anisotropic", "C_voigt": ISOTROPIC_C}},
            "materials id 1: Elastic: x_slab needs isotropic parameters",
        ),
        (
            {"type": "J2FiniteStrain", "Elastic": None,
             "Plastic": {"K": 10.0, "mu": 4.0, "H": 1.0, "tauy0": 1.0}},
            "materials id 1: type='J2FiniteStrain'",
        ),
    ],
)  # fmt: skip
def test_other_materials_are_refused_by_name(tmp_path, change, message) -> None:
    raw = _raw(tmp_path)
    raw["allow_pfczm_nonconvex_onset"] = True
    raw["materials"][1].update(change)
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    assert message in str(caught.value)


@pytest.mark.parametrize("fracture", sorted(prog.FRACTURE))
@pytest.mark.parametrize("preconditioner", ["none", "diagonal", "history_spectral"])
def test_staggered_at2_fracture_with_cg_is_admitted(tmp_path, fracture, preconditioner) -> None:
    solver = {"preconditioner": preconditioner}
    raw = prog.deck(tmp_path, "out", DIMS, damage=fracture, phi_solver=solver)
    if (fracture, preconditioner) == ("inclusion", "history_spectral"):
        with pytest.raises(ValidationError, match="only when every material has a PF_model"):
            SimConfig.model_validate(raw)
        return
    config = SimConfig.model_validate(raw)
    assert config.solver.damage.resolved_irreversibility == "history"
    assert x_slab_refusals(config) == ()


REFUSED_DAMAGE = {
    "physics.damage.initial_damage": [{"type": "voxel", "path": "seed.npz"}],
    "solver.damage.phi_solver.reduction_mode": "pairwise",
    "solver.damage.irreversibility": "hybrid_history",
    "solver.damage.on_stagger_failure": "accept_last",
    "solver.damage.relinearise_coefficients": True,
    "solver.damage.viscosity": {"tau": 1.0},
}


@pytest.mark.parametrize("path", sorted(REFUSED_DAMAGE))
def test_every_other_damage_option_is_refused_by_name(tmp_path, path) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, damage="het")
    _set(raw, path, REFUSED_DAMAGE[path])
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    message = str(caught.value)
    assert "parallel.decomposition='x_slab' cannot run this configuration" in message
    assert path in message


@pytest.mark.parametrize("case", sorted(bounded.CASES))
def test_the_bounded_phase_solvers_are_admitted(tmp_path, case) -> None:
    raw = bounded.deck(tmp_path, "out", DIMS, bounded.CASES[case], ranks=True)
    config = SimConfig.model_validate(raw)
    assert config.solver.damage.resolved_irreversibility == "bounds"
    assert x_slab_refusals(config) == ()
    # The solvers are stable options; what is experimental is the decomposition they run on.
    own = ("solver.damage.kkt_rms_tol",) if case == "fista-analytic" else ()
    assert set(experimental_options_in_use(config)) == {"parallel.decomposition", *own}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("phi_solver.reduction_mode", "pairwise"),
        ("viscosity", {"tau": 1.0}),
        ("anderson", {"enabled": True}),
    ],
)
def test_the_other_options_of_a_bounded_solve_are_refused(tmp_path, path, value) -> None:
    raw = bounded.deck(tmp_path, "out", DIMS, bounded.CASES["fista-diagonal"], ranks=True)
    _set(raw, f"solver.damage.{path}", value)
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    message = str(caught.value)
    assert "parallel.decomposition='x_slab' cannot run this configuration" in message
    assert f"solver.damage.{path}" in message


@pytest.mark.parametrize(
    "change", [{"pf_type": "asb"}, {"mechanical_degradation": "spectral", "pf_type": "spectral"}]
)
def test_other_fracture_drives_are_refused_by_name(tmp_path, change) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, damage="het")
    raw["materials"][1]["PF_model"].update(change)
    with pytest.raises(ValidationError, match="materials id 1: PF_model: pf_type="):
        SimConfig.model_validate(raw)


def test_the_anisotropic_length_is_refused_by_name(tmp_path) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, damage="het", phi_solver={"type": "pdas_cg"})
    for material in raw["materials"]:
        ell = material["PF_model"]["params"]["ell"]
        material["PF_model"]["params"].update(
            model="canonical", xi=1.0, a1=2.0, a2=-0.5, ell_axes=[ell, ell, 2.0 * ell]
        )
    with pytest.raises(ValidationError, match=r"materials id 0: PF_model\.params\.ell_axes"):
        SimConfig.model_validate(raw)


CERTIFIED = {"kkt_tol": 1e-4, "kkt_rms_tol": 5e-5}
YARN_OPTIONS = {
    "fista": {},
    "pdas_cg": {**CERTIFIED, "tangent_floor_over_a0": 1.0, "enable_energy_diagnostics": True},
    "pdas_vi": {"line_search": "armijo", "pff_lhs_mode": "newton"},
    "hybrid": {},
    "fista, diagonal": {**CERTIFIED, "line_search": "armijo"},
    "lbfgs_b": {"kkt_tol": 1e-4},
}


@pytest.mark.parametrize("solver", YARN_OPTIONS)
def test_yarns_with_crack_planes_are_admitted_with_the_bounded_solvers(tmp_path, solver) -> None:
    raw = fibers.yarn_deck(tmp_path, "out", solver=solver, **YARN_OPTIONS[solver])
    config = SimConfig.model_validate(raw)
    assert config.solver.damage.resolved_irreversibility == "bounds"
    assert x_slab_refusals(config) == ()
    assert set(fibers.FIBERS) <= set(config.output.fields)
    # The fiber plane stays an experimental option of its own, on slabs too.
    used = experimental_options_in_use(config)
    assert "parallel.decomposition" in used
    assert "materials[1].PF_model.params.yarn_cohesive.fiber_rupture" in used


REFUSED_WITH_YARNS = {
    "solver.damage.phi_solver.reduction_mode": "pairwise",
    "solver.damage.viscosity": {"tau": 1.0},
    "output.fields": ["damage_fiber_m0_full"],
}


@pytest.mark.parametrize("path", sorted(REFUSED_WITH_YARNS))
def test_the_other_options_of_a_yarn_deck_are_refused_by_name(tmp_path, path) -> None:
    raw = fibers.yarn_deck(tmp_path, "out", solver="fista")
    _set(raw, path, REFUSED_WITH_YARNS[path])
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    message = str(caught.value)
    assert "parallel.decomposition='x_slab' cannot run this configuration" in message
    assert path in message


def test_a_yarn_deck_has_no_checkpoint(tmp_path) -> None:
    raw = fibers.yarn_deck(tmp_path, "out")
    raw["restart"] = {"checkpoint_frequency": 1}
    with pytest.raises(ValidationError, match=r"solver\.damage\.phi_solver\.type='pdas_cg'"):
        SimConfig.model_validate(raw)


@pytest.mark.parametrize("solver", ["gmres", "fgmres"])
@pytest.mark.parametrize("law", sorted(prog.LAWS))
def test_plasticity_and_finite_strain_are_admitted_with_newton_steps(tmp_path, law, solver) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, law=law, mechanical={"linear_solver": solver})
    config = SimConfig.model_validate(raw)
    assert x_slab_refusals(config) == ()
    assert solves_by_newton(config)


def test_hill_plasticity_with_an_orientation_is_admitted(tmp_path) -> None:
    config = SimConfig.model_validate(prog.hill_deck(tmp_path, "out"))
    assert config.materials[1].orientation is not None
    assert solves_by_newton(config)


def test_an_elastic_run_takes_newton_steps_only_when_asked(tmp_path) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, mechanical={"linear_solver": "gmres"})
    assert not solves_by_newton(SimConfig.model_validate(raw))
    raw["solver"]["mechanical"]["nonlinear_mode"] = "newton"
    assert solves_by_newton(SimConfig.model_validate(raw))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"linear_solver": "cg", "krylov_restart": 20}, "linear_solver='cg'"),
        ({"linear_solver": "minres", "krylov_restart": 20}, "linear_solver='minres'"),
        ({"preconditioner": "reference_green"}, "preconditioner='reference_green'"),
        ({"nk_armijo_c1_adapt": True}, "nk_armijo_c1_adapt=True"),
        ({"type": "implicit_stag", "nonlinear_mode": "linear"}, "nonlinear_mode='linear'"),
    ],
)
def test_newton_steps_outside_the_qualified_solver_are_refused(tmp_path, change, message) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, law="j2", mechanical=change)
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    assert f"solver.mechanical.{message}" in str(caught.value)


QUARTER_TURN = {"palette": [{"input_form": "explicit_R", "R": [[0, -1, 0], [1, 0, 0], [0, 0, 1]]}]}


@pytest.mark.parametrize(
    ("law", "slot", "change", "message"),
    [
        ("j2", 0, {"type": "VoceHardeningModel"}, "type='VoceHardeningModel'"),
        ("j2", 0, {"Behaviour": {"model": "J2RadialReturn"}}, "Behaviour"),
        ("j2", 0, {"Criterion": {"model": "yld2004_18p"}}, "Criterion.model='yld2004_18p'"),
        ("j2", 0, {"orientation": QUARTER_TURN}, "orientation"),
        ("j2", 1, {"orientation": QUARTER_TURN}, "orientation"),
        ("finite-j2-inclusion", 0, {"type": "PowerLawSimp", "Plastic": {"sigma0": 1.0}},
         "type='PowerLawSimp'"),
        ("finite-j2", 1, {"orientation": QUARTER_TURN}, "orientation"),
    ],
)  # fmt: skip
def test_laws_without_a_distributed_run_are_refused(tmp_path, law, slot, change, message) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, law=law)
    raw["materials"][slot].update(change)
    with pytest.raises(ValidationError) as caught:
        SimConfig.model_validate(raw)
    assert f"materials id {slot}: {message}" in str(caught.value)


def test_both_ways_to_write_an_anisotropic_law_get_the_same_refusal(tmp_path) -> None:
    block = {"model": "anisotropic", "C_voigt": ISOTROPIC_C}
    messages = []
    for card in (
        {"type": "Elastic", "Elastic": block},
        {"type": "ElasticAnisotropic", "Anisotropic": block},
    ):
        raw = prog.deck(tmp_path, "out", DIMS, law="stvk")
        raw["materials"][1] = {"id": 1, **card, "orientation": QUARTER_TURN}
        with pytest.raises(ValidationError) as caught:
            SimConfig.model_validate(raw)
        messages.append(caught.value.errors()[0]["msg"])
    assert messages[0] == messages[1]
    assert "materials id 1: Elastic: x_slab needs isotropic parameters" in messages[0]
    assert "materials id 1: orientation" in messages[0]


def test_plasticity_with_damage_is_refused(tmp_path) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, damage="inclusion", mechanical=prog.NEWTON)
    raw["materials"][0] = {"id": 0, **prog.J2_SMALL}
    with pytest.raises(ValidationError, match=r"physics\.damage\.enabled=True"):
        SimConfig.model_validate(raw)


def test_a_finite_strain_run_writes_its_own_fields_only(tmp_path) -> None:
    raw = prog.deck(tmp_path, "out", DIMS, law="stvk", output={"fields": ["P", "stress"]})
    with pytest.raises(ValidationError, match=r"output\.fields \['stress'\]"):
        SimConfig.model_validate(raw)


def test_the_manager_needs_the_ranks_of_the_launcher(tmp_path) -> None:
    config = SimConfig.model_validate(_raw(tmp_path))
    with pytest.raises(ValueError, match=r"python -m tifft\.parallel"):
        UnifiedSimManager(config)
    assert not (tmp_path / "out").exists()

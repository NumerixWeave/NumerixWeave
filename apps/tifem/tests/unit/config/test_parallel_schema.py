"""The ``parallel`` block: experimental gating, knob rules and the centroid-slab admission.

Configs validate without reading their mesh file, so no Taichi kernel runs here.
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from nw_capabilities.experimental import experimental_options_in_use
from tifem.parallel.admission import (
    ELASTIC_FRACTURE_ROUTE,
    ELASTIC_ROUTE,
    GTN_ROUTE,
    HYPERELASTIC_ROUTE,
    PLASTIC_ROUTE,
    POWERLAW_SPALL_ROUTE,
    admitted_route,
    assert_parallel_default_fp,
    centroid_slab_refusals,
)
from tifem.Sim_managers.config.schema import SimConfig

DECOMPOSITION = "parallel.decomposition"


def _elastic(**parallel: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "name": "parallel_elastic",
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            }
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 1.2e8, "nu": 0.29, "rho": 2700.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "held", "value": 0.0},
            ],
            "loads": [{"type": "body_force", "region": "loaded", "value": [1.0, 0.0, 0.0]}],
        },
        "solver": {
            "time": {"total": 3.0e-5, "dt": 1.0e-5},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": "unused", "frequency": 100, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    if parallel:
        raw["parallel"] = parallel
        raw["allow_experimental"] = True
    return raw


def _powerlaw_spall(**parallel: Any) -> dict[str, Any]:
    raw = _elastic(**parallel)
    raw["physics"]["damage"] = {
        "enabled": True,
        "model": "phase_field",
        "coupling": "staggered",
        "pf_type": "spall",
        "solver_approach": "explicit",
        "pf_viscosity": 0.002,
    }
    raw["materials"][0].update(
        type="PowerLawModel",
        Thermal={
            "thermal_expansion": 0.0,
            "specific_heat": 460.0,
            "QT_factor": 0.0,
            "conductivity": 45.0,
        },
        PF_model={
            "pf_type": "spall",
            "params": {"ell": 0.2, "Gc": 0.1, "kappa": 1e-8, "xi": 1, "a1": 1.0, "a2": 0.0},
        },
        Plastic={
            "sigma0": 2.0e7,
            "eps0": 0.01,
            "n": 0.2,
            "edot0": 1.0,
            "m": 0.0,
            "k": 0.0,
            "T_ref": 293.0,
            "T_melt": 1500.0,
        },
    )
    # The canonical law (xi 1, a1 1, a2 0: the former defaults) is below its onset-convexity
    # floor; the admission tests need a valid card, not a particular law.
    raw["allow_pfczm_nonconvex_onset"] = True
    return raw


def _implicit(**parallel: Any) -> dict[str, Any]:
    raw = _elastic(**parallel)
    raw["physics"]["mechanics"]["analysis_type"] = "quasi_static"
    raw["solver"]["time"] = {"total": 1.0, "dt": 0.5}
    raw["solver"]["mechanical"] = {"type": "newton_krylov"}
    return raw


def _hyperelastic(**parallel: Any) -> dict[str, Any]:
    raw = _implicit(**parallel)
    raw["materials"][0] = {
        "id": 0,
        "regions": [0],
        "type": "HyperElastic",
        "HyperElastic": {"model": "neo_hookean", "mu": 4.0e7, "kappa": 9.0e7},
        "Physical": {"rho": 2700.0},
    }
    return raw


def _fracture(**parallel: Any) -> dict[str, Any]:
    raw = _implicit(**parallel)
    raw["physics"]["damage"] = {
        "enabled": True,
        "model": "phase_field",
        "pf_type": "asb",
        "solver_approach": "damage_solver",
    }
    raw["materials"][0]["PF_model"] = {
        "pf_type": "asb",
        "params": {"model": "at2_miehe", "Gc": 1.0, "ell": 0.1},
    }
    raw["solver"]["damage"] = {"phi_solver": {"type": "pdas_cg"}}
    return raw


def _plastic(**parallel: Any) -> dict[str, Any]:
    raw = _powerlaw_spall(**parallel)
    del raw["physics"]["damage"]
    del raw["materials"][0]["PF_model"]
    raw["physics"]["mechanics"]["analysis_type"] = "quasi_static"
    raw["solver"]["time"] = {"total": 1.0, "dt": 0.5}
    raw["solver"]["mechanical"] = {"type": "newton_krylov"}
    return raw


def _gtn(**parallel: Any) -> dict[str, Any]:
    raw = _plastic(**parallel)
    raw["materials"][0]["GTN"] = {"fc": 0.15, "ff": 0.25, "initial_void_fraction": 0.01}
    raw["physics"]["damage"] = {"enabled": True, "model": "gtn"}
    return raw


def _refusal(raw: dict[str, Any]) -> str:
    with pytest.raises(ValidationError) as caught:
        SimConfig(**raw)
    return str(caught.value)


def test_default_is_serial_and_not_experimental() -> None:
    cfg = SimConfig(**_elastic())
    assert cfg.parallel.decomposition == "none"
    assert experimental_options_in_use(cfg) == ()
    assert centroid_slab_refusals(cfg) == ()


def test_centroid_slab_needs_the_opt_in_and_names_the_path() -> None:
    raw = _elastic(decomposition="centroid_slab")
    del raw["allow_experimental"]
    message = _refusal(raw)
    assert "experimental options are set: parallel.decomposition" in message
    assert "allow_experimental: true" in message


def test_centroid_slab_with_the_opt_in_lists_the_path() -> None:
    cfg = SimConfig(**_elastic(decomposition="centroid_slab", axis="z", check_ghosts=5))
    assert experimental_options_in_use(cfg) == (DECOMPOSITION,)
    assert cfg.parallel.axis == "z"
    assert cfg.parallel.check_ghosts == 5


def test_nccl_transport_is_marked_on_its_own() -> None:
    cfg = SimConfig(**_elastic(decomposition="centroid_slab", transport="nccl"))
    assert set(experimental_options_in_use(cfg)) == {
        DECOMPOSITION,
        "parallel.transport='nccl'",
    }


@pytest.mark.parametrize(
    "knobs",
    [{"axis": "x"}, {"transport": "host"}, {"check_ghosts": 1}, {"debug": True}],
)
def test_knobs_need_a_decomposition(knobs: dict[str, Any]) -> None:
    raw = _elastic()
    raw["parallel"] = knobs
    message = _refusal(raw)
    assert f"parallel.{next(iter(knobs))}" in message
    assert "apply only with parallel.decomposition='centroid_slab'" in message


def test_recursive_bisection_has_the_opt_in_the_admission_and_no_axis() -> None:
    raw = _elastic(decomposition="recursive_bisection", check_ghosts=5)
    assert experimental_options_in_use(SimConfig(**raw)) == (DECOMPOSITION,)
    closed = deepcopy(raw)
    del closed["allow_experimental"]
    assert "experimental options are set: parallel.decomposition" in _refusal(closed)
    refused = _refusal(_with(raw, "optimization.ti_type", "f32"))
    assert "parallel.decomposition='recursive_bisection' cannot run" in refused
    assert "optimization.ti_type='f32'" in refused
    with_axis = _refusal(_elastic(decomposition="recursive_bisection", axis="x"))
    assert "parallel.axis='x' applies only with" in with_axis


def test_reserved_transport_and_negative_cadence_are_refused() -> None:
    assert "reserved" in _refusal(_elastic(decomposition="centroid_slab", transport="cuda_mpi"))
    _refusal(_elastic(decomposition="centroid_slab", check_ghosts=-1))


def test_the_two_admitted_routes_validate() -> None:
    elastic = SimConfig(**_elastic(decomposition="centroid_slab"))
    spall = SimConfig(**_powerlaw_spall(decomposition="centroid_slab"))
    assert admitted_route(elastic) == ELASTIC_ROUTE
    assert admitted_route(spall) == POWERLAW_SPALL_ROUTE


def _with(raw: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    raw = deepcopy(raw)
    *parents, leaf = path.split(".")
    node: Any = raw
    for key in parents:
        node = node[int(key)] if isinstance(node, list) else node.setdefault(key, {})
    node[leaf] = value
    return raw


REFUSED = [
    (_elastic, "optimization.ti_type", "f32", "optimization.ti_type='f32'"),
    (_elastic, "mesh.element_type", "mesh", "mesh.element_type='mesh'"),
    (_elastic, "physics.mechanics.formulation", "small_strain", "formulation='small_strain'"),
    (_implicit, "solver.mechanical.ls_nonmonotone_M", 3, "ls_nonmonotone_M=3"),
    (_implicit, "solver.mechanical.armijo_c1_adapt", True, "armijo_c1_adapt=True"),
    (_implicit, "solver.mechanical.reduction_mode", "pairwise", "reduction_mode='pairwise'"),
    (_implicit, "solver.mechanical.residual_floor_factor", 64.0, "residual_floor_factor"),
    (_implicit, "solver.mechanical.linear_solver", "minres", "MINRES runs without"),
    (_implicit, "parallel.refresh_every", 1, "parallel.refresh_every"),
    (_implicit, "mesh.integration", "reduced", "mesh.integration='reduced'"),
    (_plastic, "materials.0.yield_scatter_std", 0.1, "yield_scatter_std"),
    (
        _plastic,
        "materials.0.Criterion",
        {"model": "j2"},
        "Criterion block: only J2 plasticity",
    ),
    (_gtn, "physics.mechanics.formulation", "small_strain", "with a GTN card"),
    (_gtn, "physics.mechanics.analysis_type", "implicit_dynamic", "with a GTN card"),
    (_gtn, "physics.damage", None, "GTN block and physics.damage.model 'gtn'"),
    (_fracture, "mesh.integration", "reduced", "mesh.integration='reduced' with physics.damage"),
    (_fracture, "physics.mechanics.analysis_type", "implicit_dynamic", "'implicit_dynamic'"),
    (
        _fracture,
        "solver.damage.phi_solver.reduction_mode",
        "pairwise",
        "phi_solver.reduction_mode='pairwise'",
    ),
    (
        _fracture,
        "physics.damage.initial_damage",
        [
            {
                "type": "gaussian",
                "centers": [[0.5, 0.5, 0.5]],
                "decay_rates": [10.0, 10.0, 10.0],
                "cutoff_distances": [0.2, 0.2, 0.2],
            }
        ],
        "physics.damage.initial_damage",
    ),
    (
        _fracture,
        "materials.0.PF_model.params.drive",
        {"elastic": True, "plastic": False},
        "PF_model.params.drive",
    ),
    (_powerlaw_spall, "materials.0.yield_scatter_std", 0.1, "yield_scatter_std"),
    (_powerlaw_spall, "physics.damage.model", "auto", "physics.damage.model='auto'"),
    (_powerlaw_spall, "physics.damage.erosion", {"enabled": True, "phi_threshold": 0.9}, "erosion"),
    (
        _powerlaw_spall,
        "physics.damage.erosion",
        {"enabled": True, "phi_threshold": 0.9, "mode": "compression_only"},
        "physics.damage.erosion.enabled",
    ),
    (
        _powerlaw_spall,
        "solver.time.damage_subcycling",
        {"enabled": True},
        "damage_subcycling",
    ),
]


@pytest.mark.parametrize(("base", "path", "value", "named"), REFUSED)
def test_unadmitted_combinations_are_refused_by_name(base, path, value, named) -> None:
    message = _refusal(_with(base(decomposition="centroid_slab"), path, value))
    assert "parallel.decomposition='centroid_slab' cannot run this configuration" in message
    assert named in message


def test_implicit_runs_are_admitted_with_stateless_plastic_and_porous_cards() -> None:
    for base, route in (
        (_implicit, ELASTIC_ROUTE),
        (_hyperelastic, HYPERELASTIC_ROUTE),
        (_plastic, PLASTIC_ROUTE),
        (_gtn, GTN_ROUTE),
    ):
        analyses = ("quasi_static", "implicit_dynamic")
        for analysis in analyses[:1] if base is _gtn else analyses:
            raw = base(decomposition="centroid_slab")
            raw["physics"]["mechanics"]["analysis_type"] = analysis
            cfg = SimConfig(**raw)
            assert admitted_route(cfg) == route and centroid_slab_refusals(cfg) == ()
    raw = _implicit(decomposition="recursive_bisection")
    raw["mesh"].update(integration="reduced", hourglass_control="deviatoric_fluctuation")
    raw["physics"]["mechanics"]["formulation"] = "small_strain"
    SimConfig(**raw)


def test_quasi_static_fracture_is_admitted_with_every_damage_solver() -> None:
    for approach in ("damage_solver", "history"):
        for solver in ("cg", "fista", "pdas_cg", "pdas_vi", "hybrid"):
            raw = _fracture(decomposition="centroid_slab")
            raw["physics"]["damage"]["solver_approach"] = approach
            raw["solver"]["damage"]["phi_solver"]["type"] = solver
            cfg = SimConfig(**raw)
            assert admitted_route(cfg) == ELASTIC_FRACTURE_ROUTE
            assert centroid_slab_refusals(cfg) == ()
            hybrid = {"solver.damage.phi_solver.type='hybrid'"} if solver == "hybrid" else set()
            assert set(experimental_options_in_use(cfg)) == {DECOMPOSITION} | hybrid


def test_quasi_static_fracture_refuses_what_no_rank_test_covers() -> None:
    cfg = SimConfig(**_fracture(decomposition="centroid_slab"))

    def reasons(change) -> str:
        other = cfg.model_copy(deep=True)
        change(other)
        return "; ".join(centroid_slab_refusals(other))

    two_fields = reasons(lambda c: setattr(c.physics.damage, "pf_type", "coupled"))
    assert "pf_type='coupled'" in two_fields
    assert "coupling_mode='monolithic'" in reasons(
        lambda c: setattr(c.physics, "coupling_mode", "monolithic")
    )
    patches = reasons(
        lambda c: setattr(c.solver.damage.phi_solver, "preconditioner", "additive_schwarz")
    )
    assert "phi_solver.preconditioner='additive_schwarz'" in patches
    assert "needs a PF_model block" in reasons(lambda c: setattr(c.materials[0], "PF_model", None))
    raw = _powerlaw_spall(decomposition="centroid_slab")
    raw["physics"]["mechanics"]["analysis_type"] = "quasi_static"
    raw["physics"]["damage"].update(solver_approach="history", pf_viscosity=0.0)
    raw["solver"]["mechanical"] = {"type": "newton_krylov"}
    message = _refusal(raw)
    assert "material type='PowerLawModel' with physics.damage.model='phase_field'" in message
    assert "takes damage only as type 'Elastic'" in message


def test_implicit_runs_refuse_the_other_laws_and_preconditioners() -> None:
    raw = _implicit(decomposition="centroid_slab")
    raw["solver"]["mechanical"].update(preconditioner="hp_multigrid", hp_multigrid={})
    assert "preconditioner='hp_multigrid': none, diagonal, block_jacobi" in _refusal(raw)

    raw = _implicit(decomposition="centroid_slab")
    raw["solver"]["mechanical"].update(preconditioner="none", linear_solver="direct")
    assert "factorises the whole matrix on one process" in _refusal(raw)

    raw = _hyperelastic(decomposition="centroid_slab")
    raw["materials"][0]["HyperElastic"] = {
        "model": "log_strain_j2",
        "mu": 4.0e7,
        "K": 9.0e7,
        "H": 1.0e6,
        "tauy0": 1.0e6,
    }
    assert "HyperElastic.model='log_strain_j2'" in _refusal(raw)

    raw = _powerlaw_spall(decomposition="centroid_slab")
    raw["physics"]["mechanics"]["analysis_type"] = "quasi_static"
    raw["solver"]["mechanical"] = {"type": "newton_krylov"}
    raw["physics"]["damage"]["solver_approach"] = "history"
    raw["physics"]["damage"].pop("pf_viscosity")
    assert "or as model 'gtn' with a plastic card that has a GTN block" in _refusal(raw)


COARSE = {"type": "newton_krylov", "preconditioner": "block_jacobi_coarse"}


def test_the_coarse_correction_is_an_experimental_choice_of_implicit_decomposed_runs() -> None:
    assert SimConfig(**_implicit()).solver.mechanical.preconditioner == "diagonal"
    for base in (_implicit, _hyperelastic, _plastic, _gtn):
        raw = base(decomposition="recursive_bisection")
        raw["solver"]["mechanical"] = dict(COARSE)
        cfg = SimConfig(**raw)
        in_use = experimental_options_in_use(cfg)
        assert any("solver.mechanical.preconditioner" in option for option in in_use)
        raw["allow_experimental"] = False
        assert "solver.mechanical.preconditioner" in _refusal(raw)

    raw = _implicit()
    raw["allow_experimental"] = True
    raw["solver"]["mechanical"] = dict(COARSE)
    assert "uses the pieces of a decomposed run" in _refusal(raw)

    raw = _elastic(decomposition="centroid_slab")
    raw["solver"]["mechanical"]["preconditioner"] = COARSE["preconditioner"]
    assert "an explicit run solves no linear system" in _refusal(raw)

    raw = _plastic(decomposition="centroid_slab")
    raw["solver"]["mechanical"] = {**COARSE, "linear_solver": "gmres"}
    raw["physics"]["mechanics"]["tl_tangent"] = "consistent"
    assert "needs a symmetric tangent" in _refusal(raw)

    raw = _implicit(decomposition="centroid_slab")
    raw["solver"]["mechanical"] = {**COARSE, "linear_solver": "minres"}
    assert "needs a preconditioner with a metric" in _refusal(raw)


def test_the_coarse_correction_takes_every_symmetric_tangent() -> None:
    """``tl_tangent='exact'`` changes the tangent of a total-Lagrangian plastic card only."""

    def with_exact(base, **mechanics):
        raw = base(decomposition="centroid_slab")
        raw["solver"]["mechanical"] = {**COARSE, "linear_solver": "gmres"}
        raw["physics"]["mechanics"].update(tl_tangent="exact", **mechanics)
        return raw

    assert "needs a symmetric tangent" in _refusal(with_exact(_plastic))
    for raw in (
        with_exact(_plastic, formulation="small_strain"),
        with_exact(_plastic, geometric_stiffness=False),
        with_exact(_implicit),
        with_exact(_hyperelastic),
        with_exact(_gtn),
    ):
        assert centroid_slab_refusals(SimConfig(**raw)) == ()


def test_a_second_material_card_is_refused() -> None:
    raw = _elastic(decomposition="centroid_slab")
    second = deepcopy(raw["materials"][0])
    second.update(id=1, regions=[1])
    raw["materials"].append(second)
    assert "one material card only, got 2" in _refusal(raw)


def test_plastic_without_damage_is_not_an_admitted_route() -> None:
    raw = _powerlaw_spall(decomposition="centroid_slab")
    del raw["physics"]["damage"]
    del raw["materials"][0]["PF_model"]
    assert "type='PowerLawModel' without damage" in _refusal(raw)


def test_contact_walls_are_refused() -> None:
    raw = _elastic(decomposition="centroid_slab")
    raw["boundary_conditions"]["dirichlet"].append(
        {
            "field": "velocity",
            "region": "wall",
            "components": ["z"],
            "value": {"type": "ramp", "start": -1.0, "end": 0.0, "t_start": 0.0, "t_end": 1e-5},
            "after_ramp": "contact",
        }
    )
    assert "after_ramp='contact' on ['wall']" in _refusal(raw)


def test_admission_is_a_pure_function_of_the_config() -> None:
    raw = _elastic(decomposition="centroid_slab")
    raw["optimization"]["ti_type"] = "f32"
    raw["mesh"]["element_type"] = "mesh"
    first = _refusal(deepcopy(raw))
    second = _refusal(deepcopy(raw))
    assert first == second
    assert first.index("optimization.ti_type") < first.index("mesh.element_type")


def test_a_node_set_shared_by_a_nodal_load_and_another_condition_is_refused() -> None:
    raw = _elastic(decomposition="centroid_slab")
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "displacement", "region": "loaded", "components": ["y"], "value": 0.0}
    )
    assert "node set(s) ['loaded'] carry a traction or body_force load" in _refusal(raw)


@pytest.mark.parametrize(
    "seed",
    [
        {"type": "voxel", "path": "damage.npz", "origin": [0.0, 0.0, 0.0], "spacing": 0.1},
        {
            "type": "gaussian",
            "centers": [[0.5, 0.5, 0.5]],
            "decay_rates": [10.0, 10.0, 10.0],
            "cutoff_distances": [0.2, 0.2, 0.2],
        },
        {
            "type": "gaussian",
            "poisson": {"K": 3, "min_distance": 0.1, "ranges": [[0, 1], [0, 1], [0, 1]]},
            "decay_rates": [10.0, 10.0, 10.0],
            "cutoff_distances": [0.2, 0.2, 0.2],
        },
    ],
    ids=["voxel", "gaussian_centres", "gaussian_poisson"],
)
def test_initial_damage_is_refused(seed) -> None:
    """Seeding runs on the rank's piece: a pattern seed checks and measures the local mesh, and
    an unseeded Poisson draw differs per rank; no seed kind is admitted yet."""
    raw = _powerlaw_spall(decomposition="centroid_slab")
    SimConfig(**raw)
    raw["physics"]["damage"]["initial_damage"] = [seed]
    assert "physics.damage.initial_damage" in _refusal(raw)


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda c: setattr(c.physics.mechanics, "formulation", "small_strain"), "formulation"),
        (
            lambda c: setattr(c.output, "element_dump", SimpleNamespace(enabled=True)),
            "element_dump",
        ),
        (lambda c: setattr(c.debug, "check_nan_inf", True), "debug.check_nan_inf"),
        (lambda c: setattr(c.materials[0], "Elastic", SimpleNamespace(model="field")), "field"),
        (lambda c: setattr(c.materials[0], "Cohesive", SimpleNamespace()), "Cohesive block"),
        (lambda c: setattr(c.mesh, "cohesive_block", "interface"), "mesh.cohesive_block"),
        (lambda c: setattr(c.mesh, "precrack_block", "crack"), "mesh.precrack_block"),
    ],
)
def test_route_conditions_are_refused_as_a_function_of_the_config(change, named) -> None:
    cfg = SimConfig(**_elastic(decomposition="centroid_slab")).model_copy(deep=True)
    change(cfg)
    reasons = centroid_slab_refusals(cfg)
    assert any(named in reason for reason in reasons), reasons
    assert centroid_slab_refusals(cfg) == reasons


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_the_runtime_default_float_must_be_f64() -> None:
    import taichi as ti

    serial = SimConfig(**_elastic())
    slab = SimConfig(**_elastic(decomposition="centroid_slab"))
    assert_parallel_default_fp(slab)  # the fixture initialises f64
    ti.reset()
    assert_parallel_default_fp(slab)  # not initialised: nothing to compare yet
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    assert_parallel_default_fp(serial)
    with pytest.raises(ValueError, match="default_fp=f64"):
        assert_parallel_default_fp(slab)


class _ReachedMeshFactory(Exception):
    """Raised by the patched mesh factory: the manager got past its config checks."""


def _stop_at_the_mesh(monkeypatch: pytest.MonkeyPatch) -> None:
    from tifem.Sim_managers.factories import mesh_factory

    def stop(config: Any) -> None:
        raise _ReachedMeshFactory

    monkeypatch.setattr(mesh_factory.MeshFactory, "create", staticmethod(stop))


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_the_manager_checks_the_partition_before_allocation(monkeypatch, tmp_path) -> None:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    _stop_at_the_mesh(monkeypatch)
    cfg = SimConfig(**_elastic(decomposition="centroid_slab"))
    cfg.output.directory = tmp_path
    with pytest.raises(RuntimeError, match=r"unused\.inp|default_fp"):
        UnifiedSimManager(config=cfg)


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_the_manager_goes_on_without_a_parallel_block(monkeypatch) -> None:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    _stop_at_the_mesh(monkeypatch)
    with pytest.raises(_ReachedMeshFactory):
        UnifiedSimManager(config=SimConfig(**_elastic()))


@pytest.mark.parametrize("deck", [_elastic, _powerlaw_spall, _implicit])
@pytest.mark.parametrize("decomposition", ["centroid_slab", "recursive_bisection"])
def test_every_route_without_erosion_takes_checkpoints(deck, decomposition) -> None:
    raw = deck(decomposition=decomposition)
    raw["restart"] = {"checkpoint_frequency": 10, "restart_from": "checkpoints"}
    assert centroid_slab_refusals(SimConfig(**raw)) == ()

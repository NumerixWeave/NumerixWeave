"""The ``parallel`` block: experimental gating, knob rules and the centroid-slab admission.

Configs validate without reading their mesh file, so no Taichi kernel runs here.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from nw_capabilities.experimental import experimental_options_in_use
from tifem.parallel.admission import (
    ELASTIC_ROUTE,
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
    (_elastic, "mesh.element_type", "tet4", "mesh.element_type='tet4'"),
    (
        _elastic,
        "physics.mechanics.analysis_type",
        "quasi_static",
        "analysis_type='quasi_static'",
    ),
    (_powerlaw_spall, "materials.0.yield_scatter_std", 0.1, "yield_scatter_std"),
    (_elastic, "restart.checkpoint_frequency", 10, "restart.checkpoint_frequency"),
    (_powerlaw_spall, "physics.damage.model", "auto", "physics.damage.model='auto'"),
    (_powerlaw_spall, "physics.damage.erosion", {"enabled": True, "phi_threshold": 0.9}, "erosion"),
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
    raw["mesh"]["element_type"] = "hex20"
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
        (
            lambda c: setattr(c.restart, "restart_from", Path("checkpoints/step_1")),
            "restart.restart_from",
        ),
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
def test_the_manager_refuses_centroid_slab_before_any_allocation(monkeypatch) -> None:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    _stop_at_the_mesh(monkeypatch)
    cfg = SimConfig(**_elastic(decomposition="centroid_slab"))
    with pytest.raises(NotImplementedError) as caught:
        UnifiedSimManager(config=cfg)
    message = str(caught.value)
    assert "parallel.decomposition='centroid_slab' is not wired in tifem yet" in message
    assert "the run would be serial" in message
    assert "tipf" in message


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_the_manager_goes_on_without_a_parallel_block(monkeypatch) -> None:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    _stop_at_the_mesh(monkeypatch)
    with pytest.raises(_ReachedMeshFactory):
        UnifiedSimManager(config=SimConfig(**_elastic()))

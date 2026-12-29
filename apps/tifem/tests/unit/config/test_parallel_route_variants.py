"""Variants of the admitted centroid-slab routes that no distributed test covers.

Each serial deck below is valid; with ``parallel.decomposition: centroid_slab`` the schema
refuses it with one message naming the config path. The admitted decks themselves still
validate, so a refusal that caught them too would fail here.
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from tifem.parallel.admission import (
    COUPLED_ROUTE,
    ELASTIC_ROUTE,
    POWERLAW_SPALL_ROUTE,
    admitted_route,
    centroid_slab_refusals,
)
from tifem.Sim_managers.config.schema import SimConfig

HEADER = "parallel.decomposition='centroid_slab' cannot run this configuration"

ANISOTROPIC = {
    "model": "anisotropic",
    "C_voigt": [
        [1.9e8, 6.0e7, 5.4e7, 0.0, 0.0, 0.0],
        [6.0e7, 1.56e8, 4.8e7, 0.0, 0.0, 0.0],
        [5.4e7, 4.8e7, 1.32e8, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 5.4e7, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 4.8e7, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 4.2e7],
    ],
    "rho": 2700.0,
}
EOS = {"eos_type": "Gruneisen", "C0": 210.0, "S1": 1.4, "gamma0": 1.9, "a": 0.4}


def _elastic(parallel: bool) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "name": "route_variants",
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
            "dirichlet": [{"field": "displacement", "region": "held", "value": 0.0}],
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
        raw["parallel"] = {"decomposition": "centroid_slab"}
        raw["allow_experimental"] = True
    return raw


def _spall(parallel: bool) -> dict[str, Any]:
    raw = _elastic(parallel)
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
    raw["allow_pfczm_nonconvex_onset"] = True
    return raw


def _edit(raw: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    raw = deepcopy(raw)
    *parents, leaf = path.split(".")
    node: Any = raw
    for key in parents:
        node = node[int(key)] if key.isdigit() else node[key]
    node[leaf] = deepcopy(value)
    return raw


VARIANTS = [
    (_elastic, "mesh.integration", "reduced", "mesh.integration='reduced'"),
    (_elastic, "mesh.hourglass_control", "deviatoric_fluctuation", "mesh.integration='reduced'"),
    (_spall, "mesh.volumetric", "fbar", "mesh.volumetric='fbar'"),
    (_elastic, "materials.0.Elastic", ANISOTROPIC, "Elastic.model='anisotropic'"),
    (_spall, "materials.0.EOS", EOS, "an EOS block"),
    (
        _elastic,
        "solver.time.integrator",
        {"type": "newmark_average_accel"},
        "solver.time.integrator.type='newmark_average_accel'",
    ),
    (
        _elastic,
        "solver.mechanical.type",
        "newton_krylov",
        "solver.mechanical.type='newton_krylov'",
    ),
]


@pytest.mark.parametrize(("base", "path", "value", "named"), VARIANTS)
def test_untested_variants_are_refused_by_name(base, path, value, named) -> None:
    SimConfig(**_edit(base(False), path, value))
    with pytest.raises(ValidationError) as caught:
        SimConfig(**_edit(base(True), path, value))
    message = str(caught.value)
    assert HEADER in message
    assert named in message


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("dt", [0, 0.0, -1.0e-9, float("nan"), float("inf")])
def test_an_explicit_dt_that_is_not_finite_and_positive_is_refused(dt, parallel) -> None:
    """Serial and decomposed: such a dt would replace the CFL step instead of capping it."""
    with pytest.raises(ValidationError, match=r"solver\.time\.dt=.*needs a finite dt > 0"):
        SimConfig(**_edit(_elastic(parallel), "solver.time.dt", dt))
    assert SimConfig(**_edit(_elastic(parallel), "solver.time.dt", "auto")).solver.time.dt == "auto"


def test_the_admitted_decks_still_validate() -> None:
    assert admitted_route(SimConfig(**_elastic(True))) == ELASTIC_ROUTE
    assert admitted_route(SimConfig(**_spall(True))) == POWERLAW_SPALL_ROUTE


def test_pressure_needs_a_hex8_mesh() -> None:
    raw = _edit(_elastic(True), "mesh.element_type", "tet4")
    raw["boundary_conditions"]["loads"].append(
        {"type": "pressure", "region": "surface", "value": 1.0}
    )
    with pytest.raises(ValidationError) as caught:
        SimConfig(**raw)
    assert "pressure loads need a HEX8 mesh, not mesh.element_type='tet4'" in str(caught.value)
    raw["mesh"]["element_type"] = "hex8"
    assert admitted_route(SimConfig(**raw)) == ELASTIC_ROUTE


def test_hex20_with_integration_full_is_admitted() -> None:
    # A homogeneous HEX20 mesh builds its eight-point stiffness whatever mesh.integration
    # says (the 27-point rule is reached through element_type 'mesh' only), so 'full' runs
    # the operator the family test covers.
    raw = _edit(_elastic(True), "mesh.element_type", "hex20")
    raw["mesh"]["integration"] = "full"
    assert admitted_route(SimConfig(**raw)) == ELASTIC_ROUTE


def _crack_normal(parallel: bool) -> dict[str, Any]:
    raw = _edit(_spall(parallel), "materials.0.PF_model.deviatoric_spall_closure", "crack_normal")
    raw["allow_experimental"] = True
    return raw


def _thermal_eigenstrain(parallel: bool) -> dict[str, Any]:
    raw = _spall(parallel)
    raw["physics"]["mechanics"]["eigenstrains"] = ["thermal"]
    raw["materials"][0]["Thermal"].update(thermal_expansion=1.0e-5, stress_free_temperature=293.0)
    return raw


def _mean_stress_closure(parallel: bool) -> dict[str, Any]:
    return _edit(
        _spall(parallel), "materials.0.PF_model.deviatoric_spall_closure", "mean_stress_unilateral"
    )


def _drive(parallel: bool) -> dict[str, Any]:
    return _edit(_spall(parallel), "materials.0.PF_model.params.drive", {"elastic": True})


def _plastic_elastic_card(parallel: bool) -> dict[str, Any]:
    raw = _spall(parallel)
    del raw["physics"]["damage"], raw["materials"][0]["PF_model"]
    raw["materials"][0]["type"] = "Elastic"
    return raw


def _prescribed_damage(parallel: bool) -> dict[str, Any]:
    raw = _spall(parallel)
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "phase_field", "region": "notch", "value": 0.0}
    )
    return raw


def _prescribed_shear_damage(parallel: bool) -> dict[str, Any]:
    raw = _coupled(parallel)
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "phase_field_shear", "region": "notch", "value": 0.0}
    )
    return raw


def _released(parallel: bool) -> dict[str, Any]:
    raw = _elastic(parallel)
    raw["boundary_conditions"]["dirichlet"].append(
        {
            "field": "velocity",
            "region": "pusher",
            "components": ["x"],
            "value": {"type": "ramp", "start": 0.0, "end": 1.0, "t_start": 0.0, "t_end": 1e-5},
            "after_ramp": "release",
        }
    )
    return raw


def _card_drive(parallel: bool) -> dict[str, Any]:
    return _edit(_spall(parallel), "materials.0.PF_model.pf_type", "asb")


@pytest.mark.parametrize(
    ("build", "named"),
    [
        (_crack_normal, "PF_model.deviatoric_spall_closure='crack_normal'"),
        (_mean_stress_closure, "PF_model.deviatoric_spall_closure='mean_stress_unilateral'"),
        (_drive, "PF_model.params.drive"),
        (_plastic_elastic_card, "a Plastic or HyperElastic block on a type 'Elastic' card"),
        (_thermal_eigenstrain, "physics.mechanics.eigenstrains=['thermal']"),
        (_prescribed_damage, "boundary_conditions.dirichlet field phase_field on ['notch']"),
        (
            _prescribed_shear_damage,
            "boundary_conditions.dirichlet field phase_field_shear on ['notch']",
        ),
        (_released, "after_ramp='release' on ['pusher']"),
        (_card_drive, "PF_model.pf_type='asb' on the spall route"),
    ],
)
def test_untested_options_are_refused_by_name(build, named) -> None:
    SimConfig(**build(False))
    with pytest.raises(ValidationError) as caught:
        SimConfig(**build(True))
    message = str(caught.value)
    assert HEADER in message
    assert named in message


@pytest.mark.parametrize("family", ["hex20", "tet4", "tet10"])
@pytest.mark.parametrize("base", [_elastic, _spall])
def test_every_element_family_is_admitted_on_both_routes(base, family) -> None:
    route = ELASTIC_ROUTE if base is _elastic else POWERLAW_SPALL_ROUTE
    assert admitted_route(SimConfig(**_edit(base(True), "mesh.element_type", family))) == route


def _coupled(parallel: bool) -> dict[str, Any]:
    """The 3-D expanding-shell demo with erosion off."""
    from _helpers.parallel_coupled import demo_raw

    return demo_raw(parallel)


def test_the_expanding_shell_demo_is_admitted_with_and_without_erosion() -> None:
    raw = _coupled(True)
    assert admitted_route(SimConfig(**raw)) == COUPLED_ROUTE
    raw["physics"]["damage"]["erosion"]["enabled"] = True
    assert raw["physics"]["damage"]["erosion"]["mode"] == "delete"
    config = SimConfig(**raw)
    assert admitted_route(config) == COUPLED_ROUTE
    assert centroid_slab_refusals(config) == ()


def _kept_mass() -> dict[str, Any]:
    raw = _coupled(True)
    raw["physics"]["damage"]["erosion"].update(
        enabled=True, mode="compression_only", min_jacobian=0.2
    )
    return raw


def test_erosion_that_keeps_the_mass_is_admitted_on_the_coupled_route() -> None:
    config = SimConfig(**_kept_mass())
    assert config.physics.damage.erosion.mode == "compression_only"
    assert admitted_route(config) == COUPLED_ROUTE
    assert centroid_slab_refusals(config) == ()


@pytest.mark.parametrize(
    ("path", "value", "named"),
    [
        ("restart", {"checkpoint_frequency": 10}, "restart.checkpoint_frequency"),
        ("solver.time.damage_subcycling", {"enabled": True}, "damage_subcycling"),
    ],
)
def test_erosion_that_keeps_the_mass_admits_nothing_else(path, value, named) -> None:
    with pytest.raises(ValidationError) as caught:
        SimConfig(**_edit(_kept_mass(), path, value))
    message = str(caught.value)
    assert HEADER in message
    assert named in message


def test_an_empty_seed_list_is_a_run_without_seeds() -> None:
    """The field allocation and the damage operators then agree that there is no history."""
    from tifem.Sim_managers.allocation.field_registry import compute_required_fields

    raw = _edit(_coupled(True), "physics.damage.initial_damage", [])
    config = SimConfig(**raw)
    assert config.physics.damage.initial_damage is None
    assert admitted_route(config) == COUPLED_ROUTE
    assert not {"History", "History_shear"} & compute_required_fields(config.physics)


PARAMS = "materials.0.PF_model.params"
COUPLED_VARIANTS = [
    ("physics.damage.pf_coupling", "decoupled", "physics.damage.pf_coupling='decoupled'"),
    ("materials.0.EOS.energy", "full", "EOS.energy='full'"),
    ("materials.0.yield_scatter_seed", None, "yield scatter without yield_scatter_seed"),
    (f"{PARAMS}.asb.drive.plastic_work", "stored", "PF_model.params.asb.drive="),
    (f"{PARAMS}.asb.drive.elastic", False, "PF_model.params.asb.drive="),
    (f"{PARAMS}.spall.drive.eos_energy", "cold", "PF_model.params.spall.drive="),
    (f"{PARAMS}.spall.drive", None, "PF_model.params.spall.drive=None"),
    (
        f"{PARAMS}.spall.volumetric_tangent",
        "elastic_bulk",
        "PF_model.params.spall.volumetric_tangent='elastic_bulk'",
    ),
    (
        "materials.0.PF_model.deviatoric_spall_closure",
        "mean_stress_unilateral",
        "PF_model.deviatoric_spall_closure='mean_stress_unilateral'",
    ),
    ("solver.time.damage_subcycling", {"enabled": True}, "solver.time.damage_subcycling.enabled"),
    ("optimization.ti_type", "f32", "optimization.ti_type='f32'"),
    (
        "solver.time.integrator.type",
        "newmark_average_accel",
        "solver.time.integrator.type='newmark_average_accel'",
    ),
]


@pytest.mark.parametrize(("path", "value", "named"), COUPLED_VARIANTS)
def test_variants_of_the_coupled_route_are_refused_by_name(path, value, named) -> None:
    SimConfig(**_edit(_coupled(False), path, value))
    with pytest.raises(ValidationError) as caught:
        SimConfig(**_edit(_coupled(True), path, value))
    message = str(caught.value)
    assert HEADER in message
    assert named in message


def _card(config: SimConfig) -> Any:
    return config.materials[0]


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda c: setattr(c.mesh, "element_type", "hex20"), "with coupled spall and shear damage"),
        (lambda c: setattr(c.mesh, "integration", "reduced"), "mesh.integration='reduced'"),
        (lambda c: setattr(_card(c), "EOS", None), "needs an EOS block"),
        (lambda c: setattr(_card(c), "GTN", SimpleNamespace()), "GTN block"),
        (lambda c: setattr(_card(c), "HyperElastic", SimpleNamespace()), "HyperElastic block"),
        (lambda c: setattr(_card(c), "Behaviour", SimpleNamespace()), "Behaviour block"),
        (lambda c: setattr(_card(c), "Criterion", SimpleNamespace()), "Criterion block"),
        (lambda c: setattr(_card(c), "orientation", SimpleNamespace()), "orientation block"),
        (lambda c: setattr(_card(c).PF_model, "pf_type", "spall"), "PF_model.pf_type 'coupled'"),
        (
            lambda c: setattr(_card(c).PF_model.params.asb, "model", "at2_miehe"),
            "PF_model.params.asb.model='at2_miehe'",
        ),
        (
            lambda c: setattr(_card(c).PF_model.params.spall, "model", "canonical"),
            "PF_model.params.spall.model='canonical'",
        ),
        (lambda c: setattr(c.physics.damage, "initial_damage", [SimpleNamespace()]), "initial_dam"),
        (lambda c: c.materials.append(_card(c)), "one material card only, got 2"),
    ],
)
def test_the_coupled_route_refuses_as_a_function_of_the_config(change, named) -> None:
    config = SimConfig(**_coupled(True)).model_copy(deep=True)
    assert centroid_slab_refusals(config) == ()
    change(config)
    reasons = centroid_slab_refusals(config)
    assert any(named in reason for reason in reasons), reasons


def test_johnson_cook_outside_the_coupled_damage_has_no_route() -> None:
    config = SimConfig(**_coupled(True)).model_copy(deep=True)
    for pf_type in ("spall", "asb"):
        config.physics.damage.pf_type = pf_type
        assert admitted_route(config) is None
        assert any("type='JohnsonCook'" in reason for reason in centroid_slab_refusals(config))
    config.physics.damage.enabled = False
    assert admitted_route(config) is None

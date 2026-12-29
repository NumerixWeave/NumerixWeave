"""Every old-state pair a route allocates is archived by an owner on that route.

A pair the allocator allocates but no owner copies at step acceptance is silent: the archive
keeps its initial value, each step restarts from it, and every step still converges (the
finite-strain ``be_t0`` / ``ep_t0`` of the Hencky laws on both dynamic routes). The configs
below cover every ``SolveStrategyOrchestrator._STRATEGY_MAP`` entry, the forward-Euler
phase-field sub-axis and the thermal stagger over each mechanics route, with the material
cards that switch on each archive category. Configs only: no mesh, no Taichi kernel.
"""

from __future__ import annotations

from typing import Any

import pytest

from tifem.Sim_managers.allocation.field_allocator import allocated_field_names
from tifem.Sim_managers.allocation.field_registry import (
    ARCHIVE_OWNERS,
    FIELD_REGISTRY,
    FIELD_TYPES,
    current_field_name,
)
from tifem.Sim_managers.config.schema import SimConfig

_ELASTIC = {"E": 200.0e9, "nu": 0.29, "rho": 7850.0}
_THERMAL = {
    "thermal_expansion": 12.0e-6,
    "specific_heat": 460.0,
    "QT_factor": 0.9,
    "conductivity": 45.0,
}
_HENCKY = {
    "type": "HyperElastic",
    "HyperElastic": {
        "model": "log_strain_j2",
        "K": 175.0e9,
        "mu": 80.0e9,
        "H": 1.0e9,
        "tauy0": 2.5e8,
    },
    "Elastic": _ELASTIC,
}
_RATE_FORM = {
    "type": "PowerLawSimp",
    "Elastic": _ELASTIC,
    "Plastic": {"sigma0": 2.5e8, "K": 5.0e8, "n": 0.25},
    "Thermal": _THERMAL,
}
_ORTHOTROPIC_RATE_FORM = {
    **_RATE_FORM,
    "Thermal": {
        **{k: v for k, v in _THERMAL.items() if k != "thermal_expansion"},
        "thermal_expansion_principal": [10.0e-6, 14.0e-6, 18.0e-6],
        "stress_free_temperature": 293.15,
    },
}
_PF_SPALL = {
    **_RATE_FORM,
    "PF_model": {
        "pf_type": "spall",
        "params": {
            "model": "zhang_spall_pfczm",
            "Gf": 2.7e3,
            "ft": 1.0e9,
            "b": 5.0e-4,
            "volumetric_tangent": "elastic_bulk",
            "kappa": 1.0e-8,
            "eta_d": 1.0e-6,
        },
    },
}
_GTN = {
    "type": "PowerLawModel",
    "Elastic": _ELASTIC,
    "Plastic": {
        "sigma0": 3.0e8,
        "eps0": 0.2,
        "n": 1.0,
        "edot0": 1.0,
        "m": 0.0,
        "k": 0.0,
        "T_melt": 1793.0,
    },
    "Thermal": {"specific_heat": 460.0, "QT_factor": 0.9},
    "GTN": {
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.12,
        "ff": 0.25,
        "initial_void_fraction": 0.01,
        "f_N": 0.0,
        "update_flag": "implicit",
    },
}
# Shear driver with the plastic drive: the implicit routes archive W_p_dev (phase_field_drive).
_PF_ASB = {
    **_RATE_FORM,
    "PF_model": {
        "pf_type": "asb",
        "params": {
            "model": "canonical",
            "Gc": 1.0e9,
            "ell": 5.0e-4,
            "xi": 1.0,
            "a1": 1.0,
            "a2": 0.0,
            "drive": {"elastic": True, "plastic": True},
        },
    },
}
_PF_DAMAGE = {
    "enabled": True,
    "model": "phase_field",
    "coupling": "staggered",
    "pf_type": "spall",
    "solver_approach": "history",
    "pf_viscosity": 0.0,
}


def _config(
    analysis_type: str,
    card: dict[str, Any],
    *,
    damage: dict[str, Any] | None = None,
    thermal: bool = False,
    eigenstrains: list[str] | None = None,
) -> SimConfig:
    mechanics: dict[str, Any] = {
        "enabled": True,
        "formulation": "total_lagrangian",
        "analysis_type": analysis_type,
    }
    if eigenstrains is not None:
        mechanics["eigenstrains"] = eigenstrains
    physics: dict[str, Any] = {"mechanics": mechanics}
    if damage is not None:
        physics["damage"] = damage
    if thermal:
        physics["thermal"] = {"enabled": True}
    if analysis_type == "explicit_dynamic":
        solver: dict[str, Any] = {
            "time": {"total": 1.0e-6, "dt": 1.0e-8},
            "mechanical": {"type": "explicit_central_diff"},
        }
    else:
        solver = {"time": {"total": 1.0, "n_steps": 2, "dt": 0.5}}
    if thermal:
        solver["thermal"] = {
            "type": "explicit" if analysis_type == "explicit_dynamic" else "implicit"
        }
    return SimConfig(
        name="archive_coverage",
        allow_pfczm_nonconvex_onset=True,
        mesh={"file": "unused.inp", "element_type": "hex8", "dim": 3},
        physics=physics,
        materials=[{"id": 0, "regions": [0], **card}],
        boundary_conditions={},
        solver=solver,
    )


def _cases() -> list[tuple[str, SimConfig]]:
    cases: list[tuple[str, SimConfig]] = []
    for analysis in ("quasi_static", "implicit_dynamic", "explicit_dynamic"):
        cases.append((f"{analysis}-hencky", _config(analysis, _HENCKY)))
        cases.append((f"{analysis}-rate_form", _config(analysis, _RATE_FORM)))
        cases.append(
            (
                f"{analysis}-rate_form_eigenstrain",
                _config(analysis, _ORTHOTROPIC_RATE_FORM, eigenstrains=["thermal"]),
            )
        )
        cases.append((f"{analysis}-hencky-thermal", _config(analysis, _HENCKY, thermal=True)))
        cases.append((f"{analysis}-rate_form-thermal", _config(analysis, _RATE_FORM, thermal=True)))
    cases.append(
        ("quasi_static-phase_field", _config("quasi_static", _PF_SPALL, damage=_PF_DAMAGE))
    )
    asb = {**_PF_DAMAGE, "pf_type": "asb"}
    cases.append(
        ("quasi_static-phase_field_plastic_drive", _config("quasi_static", _PF_ASB, damage=asb))
    )
    cases.append(
        ("explicit_dynamic-phase_field", _config("explicit_dynamic", _PF_SPALL, damage=_PF_DAMAGE))
    )
    cases.append(
        (
            "explicit_dynamic-phase_field_forward_euler",
            _config(
                "explicit_dynamic",
                _PF_SPALL,
                damage={**_PF_DAMAGE, "solver_approach": "explicit", "pf_viscosity": 1.0e-6},
            ),
        )
    )
    gtn = {"enabled": True, "model": "gtn"}
    cases.append(("quasi_static-gtn", _config("quasi_static", _GTN, damage=gtn)))
    cases.append(("explicit_dynamic-gtn", _config("explicit_dynamic", _GTN, damage=gtn)))
    return cases


CASES = _cases()


def _stub(cls: type, config: SimConfig) -> Any:
    """A strategy instance carrying only its config: the archive methods read nothing else."""
    strategy = cls.__new__(cls)
    strategy._config = config
    return strategy


def _sub_solver_archive(config: SimConfig) -> list[tuple[str, str]]:
    """The pairs ``MechanicalSubSolver.swap_state`` hands to its copy, recorded at the call."""
    from unittest import mock

    from tifem.Sim_managers.strategies.sub_solvers import mechanical

    sub = mechanical.MechanicalSubSolver.__new__(mechanical.MechanicalSubSolver)
    sub._config = config
    sub._sim = object()
    sub._operator = None
    copied: list[tuple[str, str]] = []
    with mock.patch.object(
        mechanical, "copy_state_pairs", lambda _sim, pairs: copied.extend(pairs)
    ):
        sub.swap_state()
    return copied


def _archived_pairs(config: SimConfig) -> tuple[type, list[tuple[str, str]]]:
    """The strategy that runs ``config`` and the pairs its accepted step copies."""
    from tifem.Sim_managers.strategies import (
        ExplicitDynamicStrategy,
        ImplicitDynamicStrategy,
        QuasiStaticStrategy,
        SolveStrategyOrchestrator,
        StaggeredMultiPhysicsStrategy,
    )

    if config.physics.thermal is not None and config.physics.thermal.enabled:
        cls = StaggeredMultiPhysicsStrategy
        return cls, cls._archive_pairs(_stub(cls, config))
    cls = SolveStrategyOrchestrator.mechanics_strategy_class(config, None)
    if issubclass(cls, ImplicitDynamicStrategy):
        # The Newmark step archives through its mechanical sub-solver.
        return cls, _sub_solver_archive(config)
    if issubclass(cls, ExplicitDynamicStrategy):
        return cls, cls._resolve_old_state_pairs(_stub(cls, config))
    if issubclass(cls, QuasiStaticStrategy):
        return cls, cls._archive_pairs(_stub(cls, config))
    raise AssertionError(f"no archive owner is known for {cls.__name__}; add it here")


def _allocated_pairs(config: SimConfig) -> set[tuple[str, str]]:
    """Distinct (live, archive) allocations; an in-place alias needs no copy."""
    required, _aliases = allocated_field_names(config)
    return {
        (current_field_name(name), name)
        for name in required
        if FIELD_TYPES[name].is_old_state and current_field_name(name) in required
    }


@pytest.mark.parametrize(("label", "config"), CASES, ids=[label for label, _ in CASES])
def test_every_allocated_pair_is_archived_on_its_route(label, config):
    cls, archived = _archived_pairs(config)
    missing = _allocated_pairs(config) - set(archived)
    assert not missing, f"{label} ({cls.__name__}) allocates but never archives {sorted(missing)}"


@pytest.mark.parametrize(("label", "config"), CASES, ids=[label for label, _ in CASES])
def test_no_pair_is_archived_twice_or_without_an_allocation(label, config):
    """The only listed pairs a route does not allocate are those its route gate drops.

    Such a pair resolves to no field, or to the live field itself, and the copy skips it.
    """
    _cls, archived = _archived_pairs(config)
    targets = [old for _current, old in archived]
    assert len(targets) == len(set(targets)), f"{label} archives a field twice"
    required, _aliases = allocated_field_names(config)
    for pair in set(archived) - _allocated_pairs(config):
        dropped = [name for name in pair if name not in required]
        assert dropped, f"{label}: {pair} is allocated but not reported as a pair"
        assert all(FIELD_TYPES[name].route is not None for name in dropped), f"{label}: {pair}"


def test_cases_cover_every_strategy_and_archive_category():
    from tifem.Sim_managers.strategies import SolveStrategyOrchestrator

    routes = set()
    categories = set()
    for _label, config in CASES:
        _archived_pairs(config)  # raises for a strategy with no known archive owner
        damage = config.physics.damage
        routes.add(
            (
                config.physics.mechanics.analysis_type,
                damage.model if damage is not None and damage.enabled else None,
            )
        )
        required, _ = allocated_field_names(config)
        categories.update(
            category
            for category, descriptors in FIELD_REGISTRY.items()
            for fd in descriptors
            if fd.is_old_state and fd.name in required
        )
    assert routes == set(SolveStrategyOrchestrator._STRATEGY_MAP)
    with_archives = {
        category
        for category, descriptors in FIELD_REGISTRY.items()
        if any(fd.is_old_state for fd in descriptors)
    }
    # The coupled (shear) PF archives follow the spall ones through the same owner.
    assert with_archives - categories <= {"phase_field_coupled", "phase_field_history_coupled"}


def test_every_archive_category_has_an_owner():
    with_archives = {
        category
        for category, descriptors in FIELD_REGISTRY.items()
        if any(fd.is_old_state for fd in descriptors)
    }
    assert with_archives == set(ARCHIVE_OWNERS)
    assert set(ARCHIVE_OWNERS.values()) == {"mechanics", "phase_field", "thermal"}

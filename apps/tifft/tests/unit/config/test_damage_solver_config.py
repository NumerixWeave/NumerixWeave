"""``DamageSolverConfig``: irreversibility, viscosity, KKT/line-search and Anderson blocks.

Every opt-in block fails closed on a solver or deck that would never read it,
and refuses unknown keys so a misspelt knob cannot silently run the default path.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from tifft_reference_deck import reference_deck

from tifft.Sim_managers.config.schema import (
    AndersonAccelerationConfig,
    DamageSolverConfig,
    PhiSolverConfig,
    SimConfig,
    ViscosityConfig,
    anderson_acceleration_enabled,
)


def _fista(**over) -> DamageSolverConfig:
    return DamageSolverConfig(phi_solver=PhiSolverConfig(type="fista"), **over)


class TestIrreversibility:
    @pytest.mark.parametrize(("solver_type", "expected"), [("cg", "history"), ("fista", "bounds")])
    def test_auto_resolves_by_phase_solver_class(self, solver_type: str, expected: str) -> None:
        cfg = DamageSolverConfig(phi_solver=PhiSolverConfig(type=solver_type))
        assert cfg.irreversibility == "auto"
        assert cfg.resolved_irreversibility == expected

    def test_bounds_requires_a_box_constrained_solver(self) -> None:
        assert _fista(irreversibility="bounds").resolved_irreversibility == "bounds"
        with pytest.raises(ValidationError, match=r"bounds.*box-constrained"):
            DamageSolverConfig(irreversibility="bounds", phi_solver=PhiSolverConfig(type="cg"))

    @pytest.mark.parametrize("mode", ["history", "hybrid_history"])
    def test_history_modes_require_unconstrained_cg(self, mode: str) -> None:
        cfg = DamageSolverConfig(irreversibility=mode, phi_solver=PhiSolverConfig(type="cg"))
        assert cfg.resolved_irreversibility == mode
        with pytest.raises(ValidationError, match=r"unconstrained.*cg"):
            _fista(irreversibility=mode)

    @pytest.mark.parametrize("threshold", [-0.01, 1.01])
    def test_history_threshold_is_a_unit_interval(self, threshold: float) -> None:
        with pytest.raises(ValidationError):
            DamageSolverConfig(
                irreversibility="hybrid_history",
                history_threshold=threshold,
                phi_solver=PhiSolverConfig(type="cg"),
            )

    def test_snapback_fence_policy_is_a_closed_literal(self) -> None:
        assert DamageSolverConfig(snapback_fence="warn").snapback_fence == "warn"
        with pytest.raises(ValueError, match="snapback_fence"):
            DamageSolverConfig(snapback_fence="ignore")  # type: ignore[arg-type]

    def test_cohesive_phase_mass_policy_is_a_closed_literal(self) -> None:
        assert DamageSolverConfig(cohesive_phase_mass="frozen").cohesive_phase_mass == "frozen"
        with pytest.raises(ValueError, match="cohesive_phase_mass"):
            DamageSolverConfig(cohesive_phase_mass="secant")  # type: ignore[arg-type]


class TestViscosity:
    def test_block_from_a_mapping_round_trips_through_json(self) -> None:
        cfg = _fista(viscosity={"tau": 2.5, "relax_to_stationary": True, "max_relax_cycles": 3})
        assert isinstance(cfg.viscosity, ViscosityConfig)
        assert cfg.viscosity.tau == pytest.approx(2.5)
        assert cfg.viscosity.relax_to_stationary is True
        assert cfg.viscosity.max_relax_cycles == 3
        restored = DamageSolverConfig.model_validate_json(cfg.model_dump_json())
        assert restored.viscosity == cfg.viscosity
        assert restored.max_stagger == cfg.max_stagger

        auto = ViscosityConfig(tau="auto", tau_auto_margin=0.25, anchor="previous_iterate")
        assert auto.tau_is_auto is True
        assert ViscosityConfig(tau=3.0).tau_is_auto is False
        assert ViscosityConfig.model_validate_json(auto.model_dump_json()) == auto

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({}, "tau"),
            ({"tau": 0.0}, "tau"),
            ({"tau": "automatic"}, "tau"),
            ({"tau": "auto", "tau_auto_margin": -0.1}, "tau_auto_margin"),
            ({"tau": 1.0, "max_relax_cycles": 0}, "max_relax_cycles"),
            ({"tau": 1.0, "time_scale": "wall_clock"}, "time_scale"),
            ({"tau": 1.0, "anchor": "iterate"}, "anchor"),
            ({"tau": 1.0, "eta": 2.0}, "eta"),
            ({"tau": 3.0, "reference_increment": 0.0}, "reference_increment"),
            ({"tau": 3.0, "relax_kkt_tol": 0.0}, "relax_kkt_tol"),
        ],
    )
    def test_invalid_field_is_rejected(self, kwargs, match) -> None:
        with pytest.raises(ValidationError, match=match):
            ViscosityConfig(**kwargs)

    def test_relaxation_is_refused_with_the_iterate_anchor(self) -> None:
        with pytest.raises(ValidationError, match="anchor='step_start'"):
            ViscosityConfig(tau=1.0, anchor="previous_iterate", relax_to_stationary=True)
        ViscosityConfig(tau=1.0, anchor="step_start", relax_to_stationary=True)

    def test_reference_increment_needs_the_arclength_time_scale(self) -> None:
        cfg = ViscosityConfig(tau=3.0, reference_increment=3.75e-4, relax_kkt_tol=1e-5)
        assert ViscosityConfig.model_validate_json(cfg.model_dump_json()) == cfg
        with pytest.raises(ValidationError, match="path_arclength"):
            ViscosityConfig(tau=3.0, time_scale="unit_step", reference_increment=1e-3)


class TestKktAndLineSearchKnobs:
    def test_knobs_validate_on_a_bounded_solver(self):
        cfg = DamageSolverConfig(
            phi_solver={"type": "fista"},
            kkt_tol=1e-5,
            line_search="armijo",
            line_search_c1=1e-3,
            line_search_max_halvings=4,
        )
        assert cfg.kkt_tol == 1e-5 and cfg.line_search == "armijo"
        assert cfg.line_search_c1 == 1e-3 and cfg.line_search_max_halvings == 4

    @pytest.mark.parametrize("over", [{"kkt_tol": 1e-5}, {"line_search": "armijo"}])
    def test_knobs_are_refused_on_the_unconstrained_cg_path(self, over):
        with pytest.raises(ValidationError, match="bounded damage solver"):
            DamageSolverConfig(phi_solver={"type": "cg"}, **over)

    @pytest.mark.parametrize(
        "over", [{"kkt_tol": 0.0}, {"line_search": "wolfe"}, {"line_search_c1": 1.0}]
    )
    def test_bad_values_are_refused(self, over):
        with pytest.raises(ValidationError):
            DamageSolverConfig(phi_solver={"type": "fista"}, **over)

    def test_certificate_cannot_be_tighter_than_the_inner_stop_in_a0_units(self):
        with pytest.raises(ValidationError, match="cannot be tighter"):
            DamageSolverConfig(
                phi_solver={"type": "fista", "atol_state": 1e-5, "atol_state_units": "a0"},
                kkt_tol=1e-8,
            )
        # equal or looser is fine; absolute units are not comparable
        DamageSolverConfig(
            phi_solver={"type": "fista", "atol_state": 1e-5, "atol_state_units": "a0"},
            kkt_tol=1e-5,
        )
        DamageSolverConfig(phi_solver={"type": "fista", "atol_state": 1e-5}, kkt_tol=1e-8)

    def test_tangent_floor_must_be_positive(self):
        assert DamageSolverConfig(tangent_floor_over_a0=0.5).tangent_floor_over_a0 == 0.5
        with pytest.raises(ValidationError):
            DamageSolverConfig(tangent_floor_over_a0=0.0)


class TestAnderson:
    @staticmethod
    def _deck(**damage_over) -> dict:
        raw = reference_deck()
        raw["solver"]["damage"].update(kkt_tol=1e-5, anderson={"enabled": True}, **damage_over)
        return raw

    def test_enabled_false_is_identical_to_absent(self) -> None:
        cfg = _fista(anderson={"enabled": False})
        assert cfg.anderson is not None and cfg.anderson.enabled is False
        assert anderson_acceleration_enabled(cfg.anderson) is False
        assert anderson_acceleration_enabled(None) is False

    def test_enabled_on_a_small_strain_elastic_bounded_deck(self) -> None:
        cfg = SimConfig.model_validate(self._deck())
        assert anderson_acceleration_enabled(cfg.solver.damage.anderson) is True

    def test_enabled_without_kkt_tol_fails(self) -> None:
        with pytest.raises(ValidationError, match=r"kkt_tol"):
            _fista(anderson={"enabled": True})

    def test_enabled_with_cg_fails(self) -> None:
        with pytest.raises(ValidationError, match=r"bounded damage solver"):
            DamageSolverConfig(
                phi_solver=PhiSolverConfig(type="cg"), kkt_tol=1e-5, anderson={"enabled": True}
            )

    @pytest.mark.parametrize(
        ("path", "value", "match"),
        [
            (("physics", "mechanics", "formulation"), "finite_strain", r"small_strain"),
            (("solver", "mechanical", "formulation"), "displacement_jfft", r"displacement_jfft"),
            (("materials", 0, "type"), "J2Iso", r"type='Elastic'"),
        ],
        ids=["finite_strain", "displacement_jfft", "non_elastic"],
    )
    def test_enabled_fails_closed_on_unsupported_decks(self, path, value, match) -> None:
        raw = self._deck()
        node = raw
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(ValidationError, match=match):
            SimConfig.model_validate(raw)

    def test_composes_with_viscosity_and_depth_zero_is_picard(self) -> None:
        cfg = _fista(kkt_tol=1e-5, viscosity={"tau": 3.0}, anderson={"enabled": True, "depth": 0})
        assert cfg.viscosity is not None
        assert cfg.anderson.depth == 0
        assert anderson_acceleration_enabled(cfg.anderson) is True

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"beta": 0.0}, "beta"),
            ({"beta": 1.01}, "beta"),
            ({"depth": -1}, "depth"),
            ({"kappa": 1.1}, "kappa"),
        ],
    )
    def test_invalid_field_is_rejected(self, kwargs, match) -> None:
        with pytest.raises(ValidationError, match=match):
            AndersonAccelerationConfig(**kwargs)

    def test_block_round_trips_through_json(self) -> None:
        block = AndersonAccelerationConfig(
            enabled=True,
            depth=2,
            beta=0.5,
            warmup=0,
            rank_tol=1e-8,
            regularizer=1e-12,
            max_evaluations=40,
        )
        assert AndersonAccelerationConfig.model_validate_json(block.model_dump_json()) == block
        cfg = _fista(kkt_tol=1e-5, anderson=block)
        assert DamageSolverConfig.model_validate_json(cfg.model_dump_json()).anderson == block

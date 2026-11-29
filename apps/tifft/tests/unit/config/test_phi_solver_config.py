"""``PhiSolverConfig``: FISTA Lipschitz policy, stop units and inner-solve knobs.

Each knob is refused on a damage solver that would never read it, rather than dropped.
"""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import ValidationError

from tifft.Sim_managers.config.schema import PhiSolverConfig

_SOLVER_TYPES = get_args(PhiSolverConfig.model_fields["type"].annotation)
_POLICY_FIELDS = {"lipschitz_mode", "lipschitz_value", "lipschitz_safety"}


class TestLipschitzPolicy:
    def test_analytic_policy_keeps_its_safety_factor_and_no_fixed_value(self) -> None:
        dumped = PhiSolverConfig(
            type="fista", lipschitz_mode="analytic", lipschitz_safety=1.2
        ).model_dump()
        assert dumped["lipschitz_mode"] == "analytic"
        assert dumped["lipschitz_value"] is None
        assert dumped["lipschitz_safety"] == 1.2

    def test_fixed_policy_requires_and_retains_a_value(self) -> None:
        with pytest.raises(ValidationError, match="lipschitz_value"):
            PhiSolverConfig(type="fista", lipschitz_mode="fixed")
        cfg = PhiSolverConfig(type="fista", lipschitz_mode="fixed", lipschitz_value=7.5)
        assert cfg.lipschitz_value == pytest.approx(7.5)

    def test_non_fixed_policy_rejects_an_unused_value(self) -> None:
        with pytest.raises(ValidationError, match="lipschitz_value"):
            PhiSolverConfig(type="fista", lipschitz_mode="analytic", lipschitz_value=2.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"lipschitz_mode": "analytic"},
            {"lipschitz_safety": 1.1},
            {"lipschitz_mode": "power"},
            {"lipschitz_value": None},
        ],
        ids=[
            "nondefault_mode",
            "nondefault_safety",
            "explicit_default_mode",
            "explicit_none_value",
        ],
    )
    def test_non_fista_solver_rejects_any_explicit_lipschitz_field(self, kwargs) -> None:
        with pytest.raises(ValidationError, match="lipschitz"):
            PhiSolverConfig(type="pdas_cg", **kwargs)

    @pytest.mark.parametrize("kwargs", [{"lipschitz_value": 0.0}, {"lipschitz_safety": 0.99}])
    def test_field_bounds_are_validated(self, kwargs) -> None:
        with pytest.raises(ValidationError):
            PhiSolverConfig(type="fista", **kwargs)

    @pytest.mark.parametrize("mode", ["python", "json"])
    @pytest.mark.parametrize("solver_type", sorted(set(_SOLVER_TYPES) - {"fista"}))
    def test_non_fista_dump_omits_policy_fields_and_round_trips(self, solver_type, mode) -> None:
        dumped = PhiSolverConfig(type=solver_type).model_dump(mode=mode)
        assert not _POLICY_FIELDS.intersection(dumped)
        assert PhiSolverConfig.model_validate(dumped).type == solver_type

    @pytest.mark.parametrize("mode", ["python", "json"])
    def test_fista_dump_keeps_policy_fields_and_round_trips(self, mode) -> None:
        dumped = PhiSolverConfig(
            type="fista", lipschitz_mode="fixed", lipschitz_value=7.5
        ).model_dump(mode=mode)
        assert {k: dumped[k] for k in _POLICY_FIELDS} == {
            "lipschitz_mode": "fixed",
            "lipschitz_value": 7.5,
            "lipschitz_safety": 1.05,
        }
        assert PhiSolverConfig.model_validate(dumped).model_dump(mode=mode) == dumped


class TestStopKnobs:
    @pytest.mark.parametrize("kind", ["fista", "pdas_vi"])
    def test_gradient_units_accepted_on_solvers_that_certify_them(self, kind):
        assert PhiSolverConfig(type=kind, stop_units="gradient").stop_units == "gradient"

    def test_gradient_units_on_active_set_solvers_need_the_state_tolerance(self):
        with pytest.raises(ValidationError, match="atol_state"):
            PhiSolverConfig(type="pdas_cg", stop_units="gradient")
        cfg = PhiSolverConfig(type="pdas_cg", stop_units="gradient", atol_state=1e-5)
        assert cfg.atol_state == pytest.approx(1e-5)

    @pytest.mark.parametrize(
        "kwargs", [{"stop_units": "gradient"}, {"atol_state_units": "a0"}], ids=["gradient", "a0"]
    )
    def test_bounded_stop_units_refused_on_the_unconstrained_solver(self, kwargs):
        with pytest.raises(ValidationError, match="box-constrained"):
            PhiSolverConfig(type="cg", **kwargs)

    def test_a0_units_accepted_on_a_bounded_solver(self):
        cfg = PhiSolverConfig(type="fista", atol_state=1e-5, atol_state_units="a0")
        assert cfg.atol_state_units == "a0"

    def test_inner_knobs_belong_to_active_set_solvers(self):
        cfg = PhiSolverConfig(type="pdas_vi", inner_maxiter=40, inner_rtol=1e-9, inner_atol=1e-7)
        assert (cfg.inner_maxiter, cfg.inner_rtol, cfg.inner_atol) == (40, 1e-9, 1e-7)
        with pytest.raises(ValidationError, match="inner"):
            PhiSolverConfig(type="fista", inner_maxiter=5)

    def test_warmup_iters_is_hybrid_only(self):
        assert PhiSolverConfig(type="hybrid", warmup_iters=20).warmup_iters == 20
        with pytest.raises(ValidationError, match="warmup_iters"):
            PhiSolverConfig(type="fista", warmup_iters=20)

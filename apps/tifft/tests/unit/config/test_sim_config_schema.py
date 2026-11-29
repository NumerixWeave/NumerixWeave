"""FFT-specific SimConfig sections: grid, FFT solver, mechanical solver and the J-FFT gates.

Unsupported solver / formulation / degradation combinations fail closed at
validation time instead of silently running a different path.
"""

from __future__ import annotations

import typing

import pytest
from pydantic import ValidationError
from tifft_reference_deck import reference_deck

import tifft.Sim_managers.config.schema as tifft_schema
import tiprpo.pre.microstructure.schema as tiprpo_schema
from tifft.Sim_managers.config.schema import (
    FFTSolverConfig,
    GridConfig,
    MechanicalSolverConfig,
    SimConfig,
)


def _jfft_deck() -> dict:
    deck = reference_deck()
    deck["solver"]["mechanical"] = {
        "formulation": "displacement_jfft",
        "linear_solver": "cg",
        "preconditioner": "green_jacobi",
    }
    return deck


def test_sim_config_validates_reference_deck():
    cfg = SimConfig.model_validate(reference_deck())
    assert cfg.name == "sim01_elastic_pff_random_spheres"
    assert cfg.grid.dims == (32, 32, 16)
    assert cfg.grid.spacing == 0.0625
    assert len(cfg.materials) == 2
    assert cfg.solver.fft.backend == "pytorch"
    assert cfg.output.format == "vti"
    # microstructure.params.dims is injected from grid.dims
    assert isinstance(cfg.microstructure.params, tiprpo_schema.RandomSpheresParams)
    assert cfg.microstructure.params.dims == (32, 32, 16)


def test_microstructure_config_is_the_tiprpo_class():
    assert tifft_schema.MicrostructureConfig is tiprpo_schema.MicrostructureConfig


def test_grid_config_spacing_scalar_or_tuple():
    scalar_cfg = GridConfig(dims=(64, 64, 64), spacing=0.0625)
    tuple_cfg = GridConfig(dims=(64, 64, 64), spacing=(0.0625, 0.0625, 0.0625))
    assert isinstance(scalar_cfg.spacing, float) and scalar_cfg.spacing == 0.0625
    assert tuple_cfg.spacing == (0.0625, 0.0625, 0.0625)
    assert all(isinstance(x, float) for x in tuple_cfg.spacing)


class TestFFTSolverConfig:
    def test_frequency_fields_use_explicit_canonical_names(self):
        dumped = FFTSolverConfig(
            mechanical_scheme="rotated", phase_field_scheme="standard"
        ).model_dump()
        assert dumped["mechanical_scheme"] == "rotated"
        assert dumped["phase_field_scheme"] == "standard"
        assert "scheme" not in dumped
        assert "laplacian_scheme" not in dumped

    def test_legacy_frequency_aliases_parse_without_changing_meaning(self):
        cfg = FFTSolverConfig(scheme="rotated", laplacian_scheme="standard")
        assert cfg.mechanical_scheme == cfg.scheme == "rotated"
        assert cfg.phase_field_scheme == cfg.laplacian_scheme == "standard"

    def test_conflicting_frequency_aliases_are_rejected(self):
        with pytest.raises(ValueError, match="Conflicting FFT fields"):
            FFTSolverConfig(mechanical_scheme="rotated", scheme="standard")

    def test_phase_field_scheme_must_be_standard(self):
        with pytest.raises(ValueError, match="phase_field_scheme"):
            FFTSolverConfig(phase_field_scheme="rotated")


class TestMechanicalSolverConfig:
    def test_iteration_budgets_are_separate_and_legacy_maxiter_maps_to_both(self):
        explicit = MechanicalSolverConfig(krylov_maxiter=400, newton_maxiter=7)
        legacy = MechanicalSolverConfig(maxiter=19)
        assert (explicit.krylov_maxiter, explicit.newton_maxiter) == (400, 7)
        assert (legacy.krylov_maxiter, legacy.newton_maxiter) == (19, 19)
        with pytest.raises(ValidationError, match="legacy shared iteration cap"):
            MechanicalSolverConfig(maxiter=19, krylov_maxiter=400)

    def test_nonlinear_mode_is_a_closed_literal(self):
        assert MechanicalSolverConfig(nonlinear_mode="newton").nonlinear_mode == "newton"
        with pytest.raises(ValidationError):
            MechanicalSolverConfig(nonlinear_mode="picard")

    def test_composite_jacobian_policy(self):
        floor = MechanicalSolverConfig(
            composite_jacobian_policy="floor", composite_jacobian_floor=0.1
        )
        assert floor.composite_jacobian_floor == pytest.approx(0.1)
        assert (
            MechanicalSolverConfig(composite_jacobian_policy="undamaged").composite_jacobian_policy
            == "undamaged"
        )
        with pytest.raises(ValidationError, match="requires composite_jacobian_floor"):
            MechanicalSolverConfig(composite_jacobian_policy="floor")
        for policy in ("exact", "undamaged"):
            with pytest.raises(ValidationError, match="only valid with"):
                MechanicalSolverConfig(
                    composite_jacobian_policy=policy, composite_jacobian_floor=0.1
                )
        for bad_floor in (0.0, 1.1):
            with pytest.raises(ValidationError):
                MechanicalSolverConfig(
                    composite_jacobian_policy="floor", composite_jacobian_floor=bad_floor
                )
        with pytest.raises(ValidationError):
            MechanicalSolverConfig(composite_jacobian_policy="picard")
        with pytest.raises(ValidationError, match="forces Newton"):
            MechanicalSolverConfig(
                formulation="displacement_jfft",
                composite_jacobian_policy="floor",
                composite_jacobian_floor=0.1,
            )
        with pytest.raises(ValidationError, match="forces Newton"):
            MechanicalSolverConfig(
                formulation="displacement_jfft", composite_jacobian_policy="undamaged"
            )

    def test_nk_eta_choice_defaults_to_constant_not_the_tisolvers_default(self) -> None:
        # SimManager._ensure_nk relies on the constant forcing term.
        cfg = MechanicalSolverConfig()
        assert cfg.nk_eta_choice == "constant"
        assert cfg.nk_eta_constant == pytest.approx(1e-8)

    def test_nk_knobs_are_settable_together(self) -> None:
        cfg = MechanicalSolverConfig(
            linear_solver="fgmres",
            krylov_restart=37,
            nk_line_search=False,
            nk_armijo_c1=1e-3,
            nk_armijo_rho=0.25,
            nk_armijo_c1_adapt=True,
            nk_eta_choice="eisenstat_walker",
            nk_eta_constant=1e-2,
            nk_krylov_maxiter=25,
        )
        restored = MechanicalSolverConfig.model_validate(cfg.model_dump())
        assert restored.krylov_restart == 37
        assert restored.nk_line_search is False
        assert restored.nk_armijo_c1 == pytest.approx(1e-3)
        assert restored.nk_armijo_rho == pytest.approx(0.25)
        assert restored.nk_armijo_c1_adapt is True
        assert restored.nk_eta_choice == "eisenstat_walker"
        assert restored.nk_eta_constant == pytest.approx(1e-2)
        assert restored.nk_krylov_maxiter == 25

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"linear_solver": "fgmres", "krylov_restart": 1},
            {"linear_solver": "fgmres", "krylov_restart": 101},
            {"nk_eta_choice": "bogus"},
            {"nk_armijo_c1": 0.0},
            {"nk_armijo_c1": 1.0},
            {"nk_armijo_rho": 0.0},
            {"nk_armijo_rho": 1.0},
            {"nk_eta_constant": 0.0},
            {"nk_krylov_maxiter": 0},
            {"nk_bogus_knob": 1},
        ],
    )
    def test_nk_knob_out_of_range_or_unknown_is_rejected(self, kwargs) -> None:
        with pytest.raises(ValidationError):
            MechanicalSolverConfig(**kwargs)

    def test_reference_green_is_a_strain_galerkin_preconditioner(self):
        cfg = MechanicalSolverConfig(
            type="newton_krylov",
            formulation="strain_galerkin",
            linear_solver="gmres",
            preconditioner="reference_green",
        )
        assert cfg.preconditioner == "reference_green"
        for choice in ("green", "green_jacobi"):
            with pytest.raises(ValidationError, match="displacement_jfft preconditioners"):
                MechanicalSolverConfig(formulation="strain_galerkin", preconditioner=choice)


class TestDisplacementJFFTGates:
    def test_solver_matrix_fails_closed(self):
        cfg = MechanicalSolverConfig(formulation="displacement_jfft", preconditioner="green")
        assert cfg.linear_solver == "cg"
        for solver in ("gmres", "fgmres"):
            with pytest.raises(ValidationError, match=r"supports only.*CG/PCG"):
                MechanicalSolverConfig(formulation="displacement_jfft", linear_solver=solver)
        for strain_only in ("diagonal", "reference_green"):
            with pytest.raises(ValidationError, match=r"belong to.*strain_galerkin"):
                MechanicalSolverConfig(formulation="displacement_jfft", preconditioner=strain_only)

    def test_full_deck_requires_pytorch_backend_and_even_grid(self):
        cfg = SimConfig.model_validate(_jfft_deck())
        assert cfg.solver.mechanical.formulation == "displacement_jfft"

        bad_backend = _jfft_deck()
        bad_backend["solver"]["fft"]["backend"] = "taichi_f64"
        with pytest.raises(ValidationError, match="backend='pytorch'"):
            SimConfig.model_validate(bad_backend)

        bad_dims = _jfft_deck()
        bad_dims["grid"]["dims"] = [31, 32, 16]
        with pytest.raises(ValidationError, match="even grid dimensions"):
            SimConfig.model_validate(bad_dims)

    def test_rejects_spectral_degradation(self):
        spectral = _jfft_deck()
        spectral["materials"][1]["PF_model"]["mechanical_degradation"] = "spectral"
        with pytest.raises(
            ValidationError,
            match=r"displacement_jfft does not support mechanical_degradation='spectral'",
        ):
            SimConfig.model_validate(spectral)

    def test_rejects_modal_amor_degradation(self):
        modal = _jfft_deck()
        modal["materials"][1]["PF_model"]["pf_type"] = "modal_amor"
        modal["materials"][1]["PF_model"]["mechanical_degradation"] = "modal_amor"
        with pytest.raises(
            ValidationError,
            match=r"displacement_jfft does not support mechanical_degradation=.*'modal_amor'",
        ):
            SimConfig.model_validate(modal)

    def test_rejects_newton_nonlinear_mode(self):
        for mode in ("auto", "linear"):
            ok = _jfft_deck()
            ok["solver"]["mechanical"]["nonlinear_mode"] = mode
            SimConfig.model_validate(ok)
        newton = _jfft_deck()
        newton["solver"]["mechanical"]["nonlinear_mode"] = "newton"
        with pytest.raises(ValidationError, match="linear-only formulation"):
            SimConfig.model_validate(newton)


class TestFiberRuptureDumpRoundTrip:
    """A dump re-parses as the same block: ``beta`` is omitted on the penalty-free route."""

    _BASE: typing.ClassVar[dict] = {"fiber_axis": (1.0, 0.0, 0.0), "X_t": 300.0, "G_Ic": 0.3}

    @pytest.mark.parametrize("mode", ["python", "json"])
    @pytest.mark.parametrize("formulation", ["cohesive_plane", "wu_nguyen_axial"])
    def test_dump_round_trips(self, formulation, mode):
        params = tifft_schema.FiberRupturePlaneParams(**self._BASE, formulation=formulation)
        dumped = params.model_dump(mode=mode)
        assert ("beta" in dumped) == (formulation == "cohesive_plane")
        again = tifft_schema.FiberRupturePlaneParams.model_validate(dumped)
        assert again == params
        assert again.model_dump(mode=mode) == dumped

    def test_authored_beta_stays_rejected_on_the_axial_route(self):
        with pytest.raises(ValidationError, match="penalty-free"):
            tifft_schema.FiberRupturePlaneParams(
                **self._BASE, formulation="wu_nguyen_axial", beta=100.0
            )

"""``SolverFactory``: config -> tisolvers solver dispatch and the forwarded solve kwargs.

A stopping knob the selected damage solver would never apply is refused, not dropped.
"""

from __future__ import annotations

import gc

import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import (
    DamageSolverConfig,
    MechanicalSolverConfig,
    PhiSolverConfig,
)
from tifft.Sim_managers.factories import SolverBundle, SolverFactory
from tisolvers.damage import FISTASolver, HybridDamageSolver, PDASCGSolver, PDASVISolver
from tisolvers.linear import BiCGSTABSolver, CGPCGSolver, FGMRESSolver, GMRESSolver, MINRESSolver
from tisolvers.utils.layout import Layout


@pytest.fixture(scope="module", autouse=True)
def _ti_init() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, kernel_profiler=False)
    ti.set_logging_level("critical")


@pytest.fixture
def scalar_layout() -> Layout:
    return Layout(ndim=2, dims=(8, 8), kind="scalar")


@pytest.fixture(scope="module")
def layout_3d() -> Layout:
    return Layout(ndim=3, dims=(4, 4, 4), kind="scalar")


class TestMechanical:
    @pytest.mark.parametrize(
        ("linear_solver", "preconditioner", "cls", "kind"),
        [
            ("cg", "none", CGPCGSolver, "cg"),
            ("cg", "diagonal", CGPCGSolver, "pcg"),
            ("bicgstab", "none", BiCGSTABSolver, "bicgstab"),
        ],
    )
    def test_linear_solver_dispatch(self, scalar_layout, linear_solver, preconditioner, cls, kind):
        cfg = MechanicalSolverConfig(linear_solver=linear_solver, preconditioner=preconditioner)
        bundle = SolverFactory.build_mechanical(cfg, scalar_layout)
        assert isinstance(bundle, SolverBundle)
        assert isinstance(bundle.solver, cls)
        assert bundle.solver_kind == kind
        assert bundle.preconditioner_choice == preconditioner
        assert bundle.solve_kwargs["rtol"] == cfg.rtol
        assert bundle.solve_kwargs["maxiter"] == cfg.krylov_maxiter

    def test_displacement_jfft_green_allocates_the_pcg_workspace(self) -> None:
        cfg = MechanicalSolverConfig(
            formulation="displacement_jfft",
            linear_solver="cg",
            preconditioner="green",
            krylov_maxiter=321,
        )
        bundle = SolverFactory.build_mechanical(
            cfg, Layout(ndim=3, dims=(4, 4, 4), kind="vector", vec_dim=3)
        )
        assert isinstance(bundle.solver, CGPCGSolver)
        assert bundle.solver_kind == "pcg"
        assert bundle.solver.z is not None
        assert bundle.solve_kwargs["maxiter"] == 321

    def test_newton_on_ranks_gets_a_description_of_its_inner_solver(self) -> None:
        cfg = MechanicalSolverConfig(
            type="newton_krylov", linear_solver="fgmres", krylov_restart=37, rtol=1e-7, atol=1e-9
        )
        space = object()
        bundle = SolverFactory.describe_newton_inner(cfg, space)
        assert bundle.solver is None
        # The cycle and the ceiling that build_mechanical gives the serial solver.
        assert bundle.newton_inner == {
            "method": "fgmres",
            "krylov_restart": 37,
            "krylov_restart_max": 74,
            "space": space,
        }
        assert bundle.solve_kwargs == {"rtol": 1e-7, "atol": 1e-9, "maxiter": cfg.krylov_maxiter}
        with pytest.raises(ValueError, match="linear_solver='minres'"):
            SolverFactory.describe_newton_inner(
                MechanicalSolverConfig(linear_solver="minres"), space
            )

    @pytest.mark.parametrize(
        ("linear_solver", "restart", "cls", "expected_restart", "ceiling"),
        [
            ("gmres", None, GMRESSolver, 20, 40),
            ("fgmres", 37, FGMRESSolver, 37, 74),
            ("fgmres", 60, FGMRESSolver, 60, 100),
        ],
        ids=["gmres_default", "fgmres_opt_in", "fgmres_capped"],
    )
    def test_gmres_restart_has_escalation_headroom(
        self, scalar_layout, linear_solver, restart, cls, expected_restart, ceiling
    ) -> None:
        kwargs = {"krylov_restart": restart} if restart is not None else {}
        bundle = SolverFactory.build_mechanical(
            MechanicalSolverConfig(linear_solver=linear_solver, **kwargs), scalar_layout
        )
        assert isinstance(bundle.solver, cls)
        assert bundle.solver.restart == expected_restart
        assert bundle.solver._max_restart == ceiling
        assert bundle.solver.can_escalate_restart()

    def test_atol_is_forwarded_only_when_set(self, scalar_layout) -> None:
        with_atol = SolverFactory.build_mechanical(
            MechanicalSolverConfig(atol=1e-12), scalar_layout
        )
        assert with_atol.solve_kwargs.get("atol") == pytest.approx(1e-12)
        without = SolverFactory.build_mechanical(MechanicalSolverConfig(), scalar_layout)
        assert "atol" not in without.solve_kwargs

    def test_minres_is_reachable_as_an_inner_solver(self, scalar_layout) -> None:
        bundle = SolverFactory.build_inner("minres", scalar_layout)
        assert isinstance(bundle.solver, MINRESSolver)
        assert bundle.solver_kind == "minres"


class TestDamage:
    @pytest.mark.parametrize(
        ("kind", "cls"),
        [
            ("fista", FISTASolver),
            ("pdas_cg", PDASCGSolver),
            ("pdas_vi", PDASVISolver),
            ("hybrid", HybridDamageSolver),
        ],
    )
    def test_damage_solver_dispatch(self, scalar_layout, kind, cls) -> None:
        bundle = SolverFactory.build_damage(PhiSolverConfig(type=kind), scalar_layout)
        assert isinstance(bundle.solver, cls)
        assert bundle.solver_kind == kind

    def test_build_from_damage_config_uses_the_phi_solver(self, scalar_layout) -> None:
        cfg = DamageSolverConfig(phi_solver=PhiSolverConfig(type="fista"))
        assert isinstance(
            SolverFactory.build_from_damage_config(cfg, scalar_layout).solver, FISTASolver
        )

    @pytest.mark.parametrize("inner_method", ["cg", "minres", "gmres"])
    def test_pdas_vi_receives_the_inner_method(self, layout_3d, inner_method: str) -> None:
        cfg = PhiSolverConfig(type="pdas_vi", inner_method=inner_method)
        bundle = SolverFactory.build_damage(cfg, layout=layout_3d, dtype=ti.f32)
        assert bundle.solver.inner_method == inner_method

    @pytest.mark.parametrize("solver_type", ["cg", "fista", "pdas_cg", "hybrid"])
    def test_other_solvers_are_not_handed_the_inner_method(
        self, layout_3d, solver_type: str
    ) -> None:
        bundle = SolverFactory.build_damage(
            PhiSolverConfig(type=solver_type, inner_method="gmres"), layout=layout_3d, dtype=ti.f32
        )
        assert bundle.solver_kind == solver_type

    def test_fista_receives_atol_state_and_dtol(self, layout_3d) -> None:
        cfg = PhiSolverConfig(type="fista", rtol=1e-6, maxiter=400, atol_state=2e-5, dtol=1e-7)
        kwargs = SolverFactory.build_damage(cfg, layout_3d, dtype=ti.f64).solve_kwargs
        assert kwargs["atol_state"] == pytest.approx(2e-5)
        assert kwargs["dtol"] == pytest.approx(1e-7)
        assert kwargs["rtol"] == pytest.approx(1e-6)
        assert kwargs["maxiter"] == 400
        unset = SolverFactory.build_damage(
            PhiSolverConfig(type="fista"), layout_3d, dtype=ti.f64
        ).solve_kwargs
        assert "atol_state" not in unset and "dtol" not in unset

    @pytest.mark.parametrize("kind", ["pdas_vi", "pdas_cg", "hybrid"])
    def test_active_set_solvers_receive_atol_state_only(self, layout_3d, kind) -> None:
        kwargs = SolverFactory.build_damage(
            PhiSolverConfig(type=kind, atol_state=3e-5), layout_3d, dtype=ti.f64
        ).solve_kwargs
        assert kwargs["atol_state"] == pytest.approx(3e-5)
        assert "dtol" not in kwargs

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"type": "pdas_vi", "dtol": 1e-7}, "dtol"),
            ({"type": "cg", "atol_state": 1e-5}, "atol_state"),
        ],
    )
    def test_unsupported_stopping_knob_is_refused(self, layout_3d, kwargs, match) -> None:
        with pytest.raises(ValueError, match=match):
            SolverFactory.build_damage(PhiSolverConfig(**kwargs), layout_3d, dtype=ti.f64)

    @pytest.mark.parametrize("kwargs", [{"atol_state": 0.0}, {"dtol": -1.0}])
    def test_schema_rejects_non_positive_tolerances(self, kwargs) -> None:
        with pytest.raises(ValueError):
            PhiSolverConfig(type="fista", **kwargs)

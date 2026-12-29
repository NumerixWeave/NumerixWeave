"""SolverFactory picks the tisolvers linear, nonlinear and damage solvers named by the
config and forwards every schema knob to their constructors. Most tests patch the
tisolvers classes; ``TestNewtonInnerSolver`` builds real ones on the session Taichi runtime."""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    DamageSolverConfig,
    ElasticParams,
    MaterialConfig,
    MechanicalSolverConfig,
    MechanicsConfig,
    MeshConfig,
    PhiSolverConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.factories.solver_factory import (
    SolverFactory,
    SolverSet,
    _create_linear_solver,
    _create_nonlinear_solver,
    _create_preconditioner,
    _make_mechanical_layout,
    _make_nonlin_layout,
    _make_scalar_layout,
    _nk_inner_method,
)


def _base_material() -> MaterialConfig:
    return MaterialConfig(
        id=0,
        regions=[1],
        type="Elastic",
        Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
    )


def _sim(
    mech: MechanicalSolverConfig,
    *,
    damage: DamageConfig | None = None,
    damage_solver: DamageSolverConfig | None = None,
    analysis_type: str = "quasi_static",
    dt: float | str = 0.01,
    coupling_mode: str | None = None,
    allow_experimental: bool = False,
) -> SimConfig:
    physics_kwargs: dict = {
        "mechanics": MechanicsConfig(enabled=True, analysis_type=analysis_type),
    }
    if damage is not None:
        physics_kwargs["damage"] = damage
    if coupling_mode is not None:
        physics_kwargs["coupling_mode"] = coupling_mode
    solver_kwargs: dict = {"mechanical": mech}
    if damage_solver is not None:
        solver_kwargs["damage"] = damage_solver
    return SimConfig(
        name="test",
        mesh=MeshConfig(file="test.inp", element_type="hex8"),
        physics=PhysicsConfig(**physics_kwargs),
        materials=[_base_material()],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(time=TimeConfig(total=1.0, dt=dt), **solver_kwargs),
        allow_experimental=allow_experimental,
    )


def _mech(**kwargs) -> MechanicalSolverConfig:
    kwargs.setdefault("type", "newton_krylov")
    kwargs.setdefault("preconditioner", "none")
    return MechanicalSolverConfig(**kwargs)


def _pff(solver_approach: str) -> DamageConfig:
    return DamageConfig(enabled=True, model="phase_field", solver_approach=solver_approach)


def _full_mech_config() -> MechanicalSolverConfig:
    """Every knob set to a distinguishable value."""
    return MechanicalSolverConfig(
        type="newton_krylov",
        linear_solver="gmres",
        preconditioner="none",
        rtol=3.1e-9,
        atol=4.1e-11,
        maxiter=777,
        line_search="armijo",
        armijo_c1=2.3e-4,
        armijo_rho=0.37,
        max_ls_iterations=17,
        tol_grad=1.5e-7,
        lbfgs_history_size=13,
        nk_eta_choice="constant",
        nk_eta_constant=2.5e-3,
        nk_krylov_maxiter=42,
        nk_krylov_restart=25,
        reduction_mode="kahan",
    )


class TestLayouts:
    @patch("tifem.Sim_managers.factories.solver_factory.ti")
    def test_mechanical_and_scalar_layout_specs(self, _mock_ti):
        with patch("tisolvers.linear.LayoutSpec") as MockLayout:
            _make_mechanical_layout(100, dim=3)
            MockLayout.assert_called_once_with(ndim=1, dims=(100,), kind="vector", vec_dim=3)
        with patch("tisolvers.linear.LayoutSpec") as MockLayout:
            _make_scalar_layout(50)
            MockLayout.assert_called_once_with(ndim=1, dims=(50,), kind="scalar")

    @patch("tisolvers.linear.CGPCGSolver")
    @patch("tisolvers.nonlinear.NewtonKrylov")
    def test_layouts_populated(self, MockNK, MockCG):
        result = SolverFactory.create(_sim(_mech()), nnodes=100)
        assert "mechanical" in result.layouts
        assert "mechanical_nonlin" in result.layouts


class TestSolverSelection:
    @pytest.mark.parametrize(
        "linear_solver, target",
        [("cg", "CGPCGSolver"), ("gmres", "GMRESSolver"), ("bicgstab", "BiCGSTABSolver")],
    )
    def test_linear_solver(self, linear_solver, target):
        with patch(f"tisolvers.linear.{target}") as MockLinear:
            result = SolverFactory.create(_sim(_mech(linear_solver=linear_solver)), nnodes=100)
        assert isinstance(result, SolverSet)
        assert result.linear is not None
        MockLinear.assert_called_once()

    @patch("tisolvers.linear.GMRESSolver")
    def test_gmres_restart_defaults_to_schema_value(self, MockGMRES):
        SolverFactory.create(_sim(_mech(linear_solver="gmres")), nnodes=100)
        assert MockGMRES.call_args.kwargs["restart"] == 30

    @patch("tisolvers.nonlinear.NewtonKrylov")
    @patch("tisolvers.linear.CGPCGSolver")
    def test_newton_raphson_maps_to_newton_krylov(self, MockCG, MockNK):
        result = SolverFactory.create(
            _sim(_mech(type="newton_raphson", linear_solver="cg")), nnodes=100
        )
        assert result.nonlinear is not None
        MockNK.assert_called_once()

    @patch("tisolvers.linear.CGPCGSolver")
    def test_explicit_has_no_nonlinear_solver(self, MockCG):
        config = _sim(
            _mech(type="explicit_central_diff"),
            analysis_type="explicit_dynamic",
        )
        assert SolverFactory.create(config, nnodes=100).nonlinear is None

    @patch("tisolvers.linear.CGPCGSolver")
    @patch("tisolvers.nonlinear.NewtonKrylov")
    def test_diagonal_preconditioner_is_deferred(self, MockNK, MockCG):
        result = SolverFactory.create(_sim(_mech(preconditioner="diagonal")), nnodes=100)
        assert result.preconditioner == "diagonal_pending"

    @patch("tisolvers.nonlinear.NewtonKrylov")
    @patch("tisolvers.linear.CGPCGSolver")
    def test_armijo_c1_adapt_defaults_off_and_forwards(self, MockCG, MockNK):
        assert MechanicalSolverConfig().armijo_c1_adapt is False

        SolverFactory.create(_sim(_mech()), nnodes=100)
        assert MockNK.call_args.kwargs["armijo_c1_adapt"] is False

        config = _sim(_mech())
        config.solver.mechanical.armijo_c1_adapt = True
        SolverFactory.create(config, nnodes=100)
        assert MockNK.call_args.kwargs["armijo_c1_adapt"] is True


class TestDamageSolverSelection:
    @patch("tisolvers.linear.CGPCGSolver")
    @patch("tisolvers.nonlinear.NewtonKrylov")
    def test_no_damage_solver_without_damage(self, MockNK, MockCG):
        assert SolverFactory.create(_sim(_mech()), nnodes=100).damage is None

    @patch("tisolvers.linear.CGPCGSolver")
    @patch("tisolvers.nonlinear.NewtonKrylov")
    def test_history_approach_uses_cg_with_damage_layout(self, MockNK, MockCG):
        config = _sim(_mech(), damage=_pff("history"))
        result = SolverFactory.create(config, nnodes=100, ndof_damage=100)

        assert result.damage is not None
        assert MockCG.call_count >= 2
        assert "damage" in result.layouts

    @patch("tisolvers.damage.FISTASolver")
    @patch("tisolvers.linear.CGPCGSolver")
    @patch("tisolvers.nonlinear.NewtonKrylov")
    def test_damage_solver_approach_uses_fista(self, MockNK, MockCG, MockFISTA):
        config = _sim(_mech(), damage=_pff("damage_solver"), damage_solver=DamageSolverConfig())
        result = SolverFactory.create(config, nnodes=100, ndof_damage=100)

        assert result.damage is not None
        MockFISTA.assert_called_once()

    @patch("tisolvers.linear.CGPCGSolver")
    def test_gtn_has_no_damage_solver(self, MockCG):
        config = _sim(
            _mech(type="explicit_central_diff"),
            damage=DamageConfig(enabled=True, model="gtn"),
            analysis_type="explicit_dynamic",
            dt="auto",
            coupling_mode="single_physics",
        )
        assert SolverFactory.create(config, nnodes=100, ndof_damage=100).damage is None

    @pytest.mark.parametrize(
        "phi_solver, target, expected",
        [
            (
                PhiSolverConfig(type="hybrid", reduction_mode="kahan"),
                "HybridDamageSolver",
                {"reduction_mode": "kahan"},
            ),
            (
                PhiSolverConfig(type="pdas_vi", inner_method="minres", reduction_mode="kahan"),
                "PDASVISolver",
                {"inner_method": "minres", "reduction_mode": "kahan"},
            ),
        ],
    )
    @patch("tisolvers.linear.CGPCGSolver")
    @patch("tisolvers.nonlinear.NewtonKrylov")
    def test_phi_solver_branch_receives_its_knobs(
        self, MockNK, MockCG, phi_solver, target, expected
    ):
        config = _sim(
            _mech(),
            damage=_pff("damage_solver"),
            damage_solver=DamageSolverConfig(phi_solver=phi_solver),
            # phi_solver.type='hybrid' is experimental
            allow_experimental=phi_solver.type == "hybrid",
        )
        with patch(f"tisolvers.damage.{target}") as MockDamage:
            result = SolverFactory.create(config, nnodes=100, ndof_damage=50)

        assert result.damage is not None
        MockDamage.assert_called_once()
        for key, value in expected.items():
            assert MockDamage.call_args.kwargs[key] == value


class TestConfigParity:
    @patch("tisolvers.linear.GMRESSolver")
    @patch("tisolvers.nonlinear.NewtonKrylov")
    def test_newton_krylov_full_parity(self, MockNK, MockGMRES):
        mech = _full_mech_config()
        SolverFactory.create(_sim(mech), nnodes=100)

        gmres_kwargs = MockGMRES.call_args.kwargs
        assert gmres_kwargs["restart"] == mech.nk_krylov_restart
        assert gmres_kwargs["reduction_mode"] == mech.reduction_mode

        MockNK.assert_called_once()
        nk_kwargs = MockNK.call_args.kwargs
        assert nk_kwargs["method"] == "gmres"
        assert nk_kwargs["reduction_mode"] == mech.reduction_mode
        assert nk_kwargs["line_search"] is True
        assert nk_kwargs["armijo_c1"] == mech.armijo_c1
        assert nk_kwargs["max_ls_iters"] == mech.max_ls_iterations
        assert nk_kwargs["eta_choice"] == mech.nk_eta_choice
        assert nk_kwargs["eta_constant"] == mech.nk_eta_constant
        assert nk_kwargs["krylov_maxiter"] == mech.nk_krylov_maxiter
        assert nk_kwargs["krylov_maxiter"] != mech.maxiter
        assert nk_kwargs["krylov_restart"] == mech.nk_krylov_restart

    @patch("tisolvers.linear.FGMRESSolver")
    @patch("tisolvers.nonlinear.NewtonKrylov")
    def test_fgmres_reaches_linear_and_newton_krylov(self, MockNK, MockFGMRES):
        mech = _full_mech_config().model_copy(update={"linear_solver": "fgmres"})
        SolverFactory.create(_sim(mech), nnodes=100)

        assert MockFGMRES.call_args.kwargs["restart"] == mech.nk_krylov_restart
        assert MockNK.call_args.kwargs["method"] == "fgmres"

    def test_fgmres_is_accepted_with_hp_multigrid(self):
        cfg = MechanicalSolverConfig(
            linear_solver="fgmres", preconditioner="hp_multigrid", hp_multigrid={}
        )
        assert cfg.linear_solver == "fgmres"

    @pytest.mark.parametrize("solver_type", ["lbfgs", "fr_ncg"])
    def test_energy_minimisers_are_refused_by_config_and_factory(self, solver_type):
        from tifem.Sim_managers.factories.solver_factory import _create_nonlinear_solver

        mech = _full_mech_config().model_copy(update={"type": solver_type, "linear_solver": "cg"})
        with pytest.raises(ValidationError, match="not available in tifem"):
            _sim(mech)
        with pytest.raises(ValueError, match="not available in tifem"):
            _create_nonlinear_solver(mech, None)

    def test_monolithic_damage_strategy_warns_and_wired_knobs_do_not(self):
        with pytest.warns(DeprecationWarning, match="monolithic"):
            cfg = DamageSolverConfig(type="monolithic")
        assert cfg.type == "monolithic"

        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            assert DamageSolverConfig().type == "staggered_iteration"
            DamageSolverConfig(type="staggered_iteration")
            MechanicalSolverConfig(nk_krylov_restart=25, reduction_mode="kahan")
            PhiSolverConfig(type="hybrid", inner_method="gmres", reduction_mode="kahan")


def _gmres_cfg(restart: int) -> SimpleNamespace:
    return SimpleNamespace(
        type="newton_krylov",
        linear_solver="gmres",
        nk_krylov_restart=restart,
        nk_krylov_maxiter=100,
        reduction_mode="pairwise",
    )


class TestGmresRestartClamp:
    @pytest.mark.parametrize("value", [1, 200])
    def test_out_of_range_restart_warns(self, value):
        with pytest.warns(RuntimeWarning, match=r"nk_krylov_restart=\d+ clamped to \d+"):
            try:
                _create_linear_solver(_gmres_cfg(value), layout=None, ti_type=None)
            except Exception:
                pass  # the clamp warning fires before the (layout-less) construction fails

    def test_in_range_restart_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            try:
                _create_linear_solver(_gmres_cfg(50), layout=None, ti_type=None)
            except RuntimeWarning:
                raise
            except Exception:
                pass


class TestNewtonInnerSolver:
    """NewtonKrylov's inner solver is the class ``linear_solver`` names (real tisolvers objects)."""

    @staticmethod
    def _build(**kwargs):
        import taichi as ti

        mech = _mech(**kwargs)
        precond = _create_preconditioner(mech, _make_mechanical_layout(8), ti.f64)
        return _create_nonlinear_solver(
            mech, _make_nonlin_layout(8), ti.f64, preconditioner=precond
        )

    @pytest.mark.parametrize(
        ("linear_solver", "expected"),
        [
            ("cg", "CGPCGSolver"),
            ("minres", "MINRESSolver"),
            ("gmres", "GMRESSolver"),
            ("gmres_fused", "GMRESSolverFused"),
            ("fgmres", "FGMRESSolver"),
            ("bicgstab", "BiCGSTABSolver"),
        ],
    )
    def test_inner_solver_class(self, linear_solver, expected):
        nk = self._build(linear_solver=linear_solver)
        assert type(nk.linear_solver).__name__ == expected
        assert nk.method == linear_solver

    def test_restarting_inner_solvers_keep_newton_krylov_capacity(self):
        nk = self._build(linear_solver="gmres", nk_krylov_restart=25, nk_krylov_maxiter=42)
        assert nk.linear_solver.restart == 25
        assert nk.linear_solver._max_restart == nk.krylov_restart_max == 42

    @pytest.mark.parametrize("preconditioner", ["none", "diagonal"])
    def test_minres_accepts_metric_preconditioners(self, preconditioner):
        nk = self._build(linear_solver="minres", preconditioner=preconditioner)
        assert nk.preconditioner is None  # "diagonal" is resolved later by ComponentFactory

    def test_minres_refuses_block_jacobi_at_build_time(self):
        with pytest.raises(ValueError, match=r"minres.*metric"):
            _nk_inner_method(_mech(linear_solver="minres", preconditioner="block_jacobi"))

    def test_unknown_linear_solver_is_refused_not_remapped(self):
        mech = _mech().model_copy(update={"linear_solver": "qmr"})
        with pytest.raises(ValueError, match="linear_solver='qmr' cannot be a Newton inner"):
            _create_nonlinear_solver(mech, layout_nonlin=None)


class TestPathSolverGuards:
    """``solver.arc_length`` acceptance guards reach ``ArcLengthSolver``; null disables one."""

    @staticmethod
    def _build(**arc):
        import taichi as ti

        from tifem.Sim_managers.config.schema import ArcLengthConfig
        from tifem.Sim_managers.factories.solver_factory import _create_path_solver

        solver = SolverConfig(
            time=TimeConfig(total=1.0, dt=0.1),
            mechanical=_mech(linear_solver="gmres"),
            path="arc_length",
            arc_length=ArcLengthConfig(dlam0=0.1, control={"type": "spherical"}, **arc),
        )
        return _create_path_solver(SimpleNamespace(solver=solver), _make_nonlin_layout(8), ti.f64)

    def test_defaults(self):
        arc = self._build()
        assert (arc.max_step_growth, arc.max_measure_reversal, arc.max_residual_growth) == (
            1.0e2,
            math.inf,  # measure reversal is off by default
            1.0e3,
        )

    def test_values_and_null_pass_through(self):
        arc = self._build(max_step_growth=5.0, max_measure_reversal=None, max_residual_growth=7.0)
        assert arc.max_step_growth == 5.0
        assert arc.max_measure_reversal == math.inf
        assert arc.max_residual_growth == 7.0

    @pytest.mark.parametrize(
        ("value", "engage"), [("off", None), ("armijo", "always"), ("armijo_on_cycle", "on_cycle")]
    )
    def test_line_search_selector(self, value, engage):
        from tisolvers.nonlinear import CorrectorLineSearch

        arc = self._build(line_search=value)
        if engage is None:
            assert arc.line_search is None
        else:
            assert arc.line_search == CorrectorLineSearch(engage=engage)


class TestPathSolverRestart:
    """``solver.arc_length.krylov_restart`` / ``krylov_restart_max`` reach ``ArcLengthSolver``
    (real tisolvers objects); without them the cycle is the clamped ``nk_krylov_restart``."""

    @staticmethod
    def _build(mech=None, **arc):
        import taichi as ti

        from tifem.Sim_managers.config.schema import ArcLengthConfig
        from tifem.Sim_managers.factories.solver_factory import _create_path_solver

        solver = SolverConfig(
            time=TimeConfig(total=1.0, dt=0.1),
            mechanical=mech or _mech(linear_solver="gmres"),
            path="arc_length",
            arc_length=ArcLengthConfig(dlam0=0.1, control={"type": "spherical"}, **arc),
        )
        return _create_path_solver(SimpleNamespace(solver=solver), _make_nonlin_layout(8), ti.f64)

    def test_default_is_the_newton_cycle_without_escalation(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            arc = self._build()
        assert arc.krylov_restart == arc.krylov_restart_max == 30
        assert arc.linear_solver.restart == arc.linear_solver._max_restart == 30

    @pytest.mark.parametrize("linear_solver", ["gmres", "fgmres"])
    @pytest.mark.filterwarnings("ignore:.*restart=.*:UserWarning")
    def test_restart_and_capacity_pass_through_above_100(self, linear_solver):
        arc = self._build(
            _mech(linear_solver=linear_solver), krylov_restart=150, krylov_restart_max=300
        )
        assert type(arc.linear_solver).__name__ == f"{linear_solver.upper()}Solver"
        assert arc.linear_solver.restart == 150
        assert arc.linear_solver._max_restart == 300
        assert arc.linear_solver.can_escalate_restart()

    def test_capacity_alone_widens_the_newton_cycle(self):
        arc = self._build(_mech(linear_solver="gmres", nk_krylov_restart=25), krylov_restart_max=50)
        assert arc.linear_solver.restart == 25
        assert arc.linear_solver._max_restart == 50

    @pytest.mark.parametrize(("nk", "clamped"), [(1, 2), (200, 100)])
    def test_out_of_range_newton_cycle_warns_on_the_path_route(self, nk, clamped):
        with pytest.warns(RuntimeWarning, match=rf"nk_krylov_restart={nk} clamped to {clamped}"):
            arc = self._build(_mech(linear_solver="gmres", nk_krylov_restart=nk))
        assert arc.linear_solver.restart == clamped

    @pytest.mark.filterwarnings("ignore:.*restart=.*:UserWarning")
    def test_explicit_cycle_silences_the_clamp(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            arc = self._build(
                _mech(linear_solver="gmres", nk_krylov_restart=200), krylov_restart=200
            )
        assert arc.linear_solver.restart == 200

    def test_bicgstab_takes_no_restart(self):
        arc = self._build(_mech(linear_solver="bicgstab"))
        assert type(arc.linear_solver).__name__ == "BiCGSTABSolver"
        assert not arc._can_escalate_restart()


# Real solvers never bound to a run leave their field builder unfinalized, and the program then
# refuses every later kernel launch: these tests get a program of their own.
@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
class TestDirectInnerSolver:
    """``linear_solver: direct`` gives Newton and the path solver a SparseDirectSolver each
    (real tisolvers objects; the CSR provider is set later by ComponentFactory)."""

    @staticmethod
    def _mech(**kwargs):
        kwargs.setdefault("preconditioner", "none")
        return _mech(linear_solver="direct", **kwargs)

    def test_newton_gets_a_direct_inner_solver(self):
        import taichi as ti

        from tisolvers.linear import SparseDirectSolver

        mech = self._mech(nk_krylov_restart=50, nk_krylov_maxiter=40)
        nk = _create_nonlinear_solver(mech, _make_nonlin_layout(8), ti.f64, preconditioner=None)
        assert isinstance(nk.linear_solver, SparseDirectSolver)
        assert nk.method == "direct" and nk._direct
        assert nk.linear_solver.residual_check == "operator"
        assert nk.linear_solver.ndof == 24
        assert _nk_inner_method(mech) == "direct"

    def test_path_solver_gets_its_own_direct_inner_solver(self):
        import taichi as ti

        from tifem.Sim_managers.config.schema import ArcLengthConfig
        from tifem.Sim_managers.factories.solver_factory import _create_path_solver
        from tisolvers.linear import SparseDirectSolver

        solver = SolverConfig(
            time=TimeConfig(total=1.0, dt=0.1),
            mechanical=self._mech(nk_krylov_restart=200),
            path="arc_length",
            arc_length=ArcLengthConfig(dlam0=0.1, control={"type": "spherical"}),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # no restart clamp warning
            arc = _create_path_solver(
                SimpleNamespace(solver=solver), _make_nonlin_layout(8), ti.f64
            )
        assert isinstance(arc.linear_solver, SparseDirectSolver)
        assert arc.method == "direct" and arc._direct and arc.reject_inner_failures

    def test_solver_set_has_no_krylov_linear_solver(self):
        cfg = _sim(self._mech(), allow_experimental=True)
        solvers = SolverFactory.create(cfg, nnodes=8)
        assert solvers.direct and solvers.linear is None and solvers.preconditioner is None
        assert solvers.nonlinear.method == "direct"

    def test_the_thermal_stagger_shares_the_direct_solver_of_newton(self):
        cfg = _sim(self._mech(), allow_experimental=True)
        cfg.physics.thermal = SimpleNamespace(enabled=True)
        solvers = SolverFactory.create(cfg, nnodes=8)
        assert solvers.direct and solvers.linear is solvers.nonlinear.linear_solver

    def test_krylov_solver_sets_are_not_direct(self):
        solvers = SolverFactory.create(_sim(_mech(linear_solver="gmres")), nnodes=8)
        assert not solvers.direct and solvers.linear is not None

    @staticmethod
    def _fake_engine_gate(monkeypatch, provides: bool):
        """Arch CUDA, and an engine that does or does not provide sparse.direct_solver."""
        import taichi as ti

        import tisolvers.linear.sparse_direct as sd
        from tisolvers import _nw_engine

        monkeypatch.setattr(sd, "_current_arch", lambda: ti.cuda)
        monkeypatch.setattr(_nw_engine, "engine", lambda: object())
        monkeypatch.setattr(
            _nw_engine,
            "supports",
            lambda op, dtype=None, arch=None, **q: (
                provides and op == "sparse.direct_solver" and dtype == "f64"
            ),
        )
        monkeypatch.setattr(_nw_engine, "_override", None)

    def test_non_cpu_arch_without_the_engine_capability_is_refused(self, monkeypatch):
        from tifem.Sim_managers.factories.solver_factory import refuse_direct_off_cpu

        refuse_direct_off_cpu()  # the test runtime is a CPU
        self._fake_engine_gate(monkeypatch, provides=False)
        with pytest.raises(NotImplementedError, match=r"sparse\.direct_solver") as err:
            refuse_direct_off_cpu()
        assert "capability version 32" in str(err.value)
        with pytest.raises(NotImplementedError, match="linear_solver 'direct'"):
            SolverFactory.create(_sim(self._mech(), allow_experimental=True), nnodes=8)

    def test_cuda_with_the_engine_capability_builds_the_engine_backend(self, monkeypatch):
        import taichi as ti

        from tifem.Sim_managers.factories.solver_factory import refuse_direct_off_cpu
        from tisolvers.linear import EngineDirectBackend

        self._fake_engine_gate(monkeypatch, provides=True)
        refuse_direct_off_cpu()
        with pytest.raises(NotImplementedError, match="f32"):
            refuse_direct_off_cpu(ti.f32)  # the engine solve is f64 only
        from tifem.Sim_managers.config.schema import ArcLengthConfig
        from tifem.Sim_managers.factories.solver_factory import _create_path_solver

        solvers = SolverFactory.create(_sim(self._mech(), allow_experimental=True), nnodes=8)
        solver = SolverConfig(
            time=TimeConfig(total=1.0, dt=0.1),
            mechanical=self._mech(),
            path="arc_length",
            arc_length=ArcLengthConfig(dlam0=0.1, control={"type": "spherical"}),
        )
        arc = _create_path_solver(SimpleNamespace(solver=solver), _make_nonlin_layout(8), ti.f64)
        for owner in (solvers.nonlinear, arc):
            backend = owner.linear_solver.backend
            assert isinstance(backend, EngineDirectBackend)
            assert backend.matrix_type == "general"

"""MechanicsConfig formulation / geometric_stiffness guard warnings and their wiring onto mechanical integrators."""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import taichi as ti

from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as _ElasticIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as _PlasticIntegrator,
)
from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    DamageSolverConfig,
    ElasticParams,
    MaterialConfig,
    MechanicalSolverConfig,
    MechanicsConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.factories.operator_factory import FEOperatorFactory


def _base_material():
    return MaterialConfig(
        id=0,
        regions=[1],
        type="Elastic",
        Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
    )


def _make_config(
    formulation="small_strain",
    geometric_stiffness=True,
    analysis_type="quasi_static",
    damage_model=None,
) -> SimConfig:
    mechanics = MechanicsConfig(
        enabled=True,
        analysis_type=analysis_type,
        formulation=formulation,
        geometric_stiffness=geometric_stiffness,
    )
    physics = PhysicsConfig(mechanics=mechanics)
    solver_kwargs: dict = {}

    if damage_model is not None:
        physics.damage = DamageConfig(enabled=True, model=damage_model)
        solver_kwargs["damage"] = DamageSolverConfig()

    return SimConfig(
        name="test",
        mesh={"file": "test.inp", "element_type": "hex8"},
        physics=physics,
        materials=[_base_material()],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01), **solver_kwargs),
    )


def _make_sim() -> MagicMock:
    sim = MagicMock()
    sim.Nnodes = 100
    sim.default_fp = ti.f64
    # The HEX8 of the configurations here: the factory picks the tangent assembly from these.
    sim.element = SimpleNamespace(nverts=8, nGP=8, IS_ENG=0.5)
    # A mock has every attribute, so a data-oriented integrator would take ``self.Sim`` for a kernel.
    del sim._is_wrapped_kernel
    return sim


class TestGeometricStiffnessGuard:
    def test_small_strain_without_geometric_stiffness_warns(self):
        with pytest.warns(UserWarning, match="geometric_stiffness"):
            cfg = MechanicsConfig(formulation="small_strain", geometric_stiffness=False)
        assert cfg.geometric_stiffness is False

    def test_explicit_small_strain_without_geometric_stiffness_is_silent(self):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            MechanicsConfig(
                formulation="small_strain",
                analysis_type="explicit_dynamic",
                geometric_stiffness=False,
            )
        assert record == []

    def test_explicit_dynamic_with_geometric_stiffness_warns(self):
        with pytest.warns(UserWarning, match="explicit_dynamic"):
            cfg = MechanicsConfig(analysis_type="explicit_dynamic", geometric_stiffness=True)
        assert cfg.geometric_stiffness is True


class TestOperatorFactoryRouteFlags:
    """FEOperatorFactory sets _formulation / _geometric_stiffness on the integrator before JIT."""

    @pytest.mark.parametrize(
        "formulation, geometric_stiffness, damage_model, operators",
        [
            ("total_lagrangian", False, None, {"mechanical"}),
            ("small_strain", True, "phase_field", {"mechanical", "phase_field"}),
        ],
        ids=["disp", "disp_pf"],
    )
    def test_quasi_static_integrator_receives_route_flags(
        self, formulation, geometric_stiffness, damage_model, operators
    ):
        integrator = MagicMock()
        config = _make_config(
            formulation=formulation,
            geometric_stiffness=geometric_stiffness,
            damage_model=damage_model,
        )
        with patch(
            "tifem.Sim_managers.factories.operator_factory._import_integrator",
            return_value=MagicMock(return_value=integrator),
        ):
            result = FEOperatorFactory.create(config, _make_sim())

        assert set(result) >= operators
        assert ("phase_field" in result) == ("phase_field" in operators)
        assert integrator._formulation == formulation
        assert integrator._geometric_stiffness is geometric_stiffness

    def test_vpf_route_flags_land_on_the_mechanical_integrator(self):
        config = _make_config(
            formulation="total_lagrangian",
            geometric_stiffness=True,
            analysis_type="explicit_dynamic",
            damage_model="phase_field",
        )
        mech = MagicMock()
        sim = _make_sim()
        # The route rebuilds the integrator's damage brick from the bound law, which resolves
        # the law's spall-closure name; a MagicMock attribute is not a registered closure.
        sim.Constit = SimpleNamespace(
            PF_ASB=None,
            PF_Spall=None,
            has_asb=False,
            has_spall=False,
            deviatoric_spall_closure="none",
        )
        with (
            patch(
                "tifem.Sim_managers.factories.operator_factory._import_integrator",
                return_value=MagicMock(),
            ),
            patch(
                "tifem.FE_integrators.FE_integrator_Disp_VPF.MechanicalVPFIntegrator",
                MagicMock(return_value=mech),
            ),
        ):
            result = FEOperatorFactory.create(config, sim)

        assert {"mechanical", "phase_field"} <= set(result)
        assert mech._formulation == "total_lagrangian"
        assert mech._geometric_stiffness is True


# --------------------------------------------------------------------------- tl_tangent (#929)


def _tl_config(tl_tangent="exact", linear_solver="gmres", **mechanics) -> SimConfig:
    return SimConfig(
        name="test",
        mesh={"file": "test.inp", "element_type": "hex8"},
        physics=PhysicsConfig(
            mechanics=MechanicsConfig(
                formulation=mechanics.pop("formulation", "total_lagrangian"),
                tl_tangent=tl_tangent,
                **mechanics,
            )
        ),
        materials=[_base_material()],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.01),
            mechanical=MechanicalSolverConfig(linear_solver=linear_solver),
        ),
    )


class TestTlTangentKnob:
    """``physics.mechanics.tl_tangent``: schema rules for the exact (unsymmetric) TL tangent."""

    def test_default_is_symmetric(self):
        assert MechanicsConfig().tl_tangent == "symmetric"

    @pytest.mark.parametrize("linear_solver", ["gmres", "gmres_fused", "fgmres", "bicgstab"])
    def test_exact_accepts_nonsymmetric_krylov_solvers(self, linear_solver):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cfg = _tl_config(linear_solver=linear_solver)
        assert cfg.physics.mechanics.tl_tangent == "exact"

    @pytest.mark.parametrize("linear_solver", ["cg", "minres"])
    def test_exact_rejects_symmetric_krylov_solvers(self, linear_solver):
        with pytest.raises(ValueError, match=r"tl_tangent='exact'.*linear_solver"):
            _tl_config(linear_solver=linear_solver)

    @pytest.mark.parametrize(
        "mechanics, match",
        [
            ({"geometric_stiffness": False}, "geometric_stiffness=False"),
            ({"formulation": "small_strain"}, "formulation='small_strain'"),
            ({"analysis_type": "explicit_dynamic"}, "explicit_dynamic"),
        ],
        ids=["no_geometric_stiffness", "small_strain", "explicit"],
    )
    def test_exact_without_effect_warns_and_skips_the_solver_check(self, mechanics, match):
        with pytest.warns(UserWarning, match=rf"tl_tangent='exact' has no effect: .*{match}"):
            cfg = _tl_config(linear_solver="cg", **mechanics)
        assert cfg.physics.mechanics.tl_tangent_effective() is False


class _NoAllocPlasticIntegrator(_PlasticIntegrator):
    """The corotational plastic integrator without its Taichi scratch (no SNodes, no JIT)."""

    def __init__(self, sim):
        self.Sim = sim
        self.float_ti = sim.default_fp


class _OverridingStoreIntegrator(_NoAllocPlasticIntegrator):
    """Stands in for GTN: inherits the flag but runs its own TL store pass."""

    def _tl_store_cmat_kernel(self):
        pass


class TestOperatorFactoryTlTangent:
    """FEOperatorFactory sets the pre-JIT ``_tl_tangent_symmetric`` from ``tl_tangent``."""

    @pytest.mark.parametrize(
        "tl_tangent, linear_solver, symmetric",
        [("symmetric", "cg", True), ("exact", "gmres", False)],
    )
    def test_plastic_integrator_flag_follows_the_knob(self, tl_tangent, linear_solver, symmetric):
        config = _tl_config(tl_tangent=tl_tangent, linear_solver=linear_solver)
        with patch(
            "tifem.Sim_managers.factories.operator_factory._import_integrator",
            return_value=_NoAllocPlasticIntegrator,
        ):
            result = FEOperatorFactory.create(config, _make_sim())
        integrator = result["mechanical"].integrator
        assert isinstance(integrator, _NoAllocPlasticIntegrator)
        assert integrator._tl_tangent_symmetric is symmetric

    def test_exact_on_a_route_without_the_variant_warns(self):
        config = _tl_config(tl_tangent="exact", linear_solver="gmres")
        with (
            patch(
                "tifem.Sim_managers.factories.operator_factory._import_integrator",
                return_value=_OverridingStoreIntegrator,
            ),
            pytest.warns(UserWarning, match=r"tl_tangent='exact' has no effect on .*#333"),
        ):
            result = FEOperatorFactory.create(config, _make_sim())
        assert "_tl_tangent_symmetric" not in vars(result["mechanical"].integrator)


class _NoAllocElasticIntegrator(_ElasticIntegrator):
    """The elastic integrator without its Taichi scratch, carrying the route flags the factory probes."""

    # The real constructor's default; on the class, so that vars() shows only what the factory sets.
    _tl_tangent_symmetric = True

    def __init__(self, sim):
        self.Sim = sim
        self.float_ti = sim.default_fp
        self._formulation = "small_strain"
        self._geometric_stiffness = False
        self._oriented_eval_pk2 = False
        self._gp_indexed_eval_pk2 = False
        self._gp_indexed_small_strain = False
        self._oriented_eval_pk1_hist = False


class _HistoryLawStub:
    """A history law (LogStrainHill shape): ``requires_history``, four-argument eval_pk2 and eval_pk1."""

    requires_history = True

    def eval_pk2(self, F, F_t, be_t, ep_t):
        raise AssertionError("not evaluated by the factory")

    def eval_pk1(self, F, F_t, be_t, ep_t):
        raise AssertionError("not evaluated by the factory")


class _HistoryLawWithoutPK1Stub:
    """A history law with no ``eval_pk1``: the PK1 path cannot run."""

    requires_history = True

    def eval_pk2(self, F, F_t, be_t, ep_t):
        raise AssertionError("not evaluated by the factory")


class _StatelessLawStub:
    """A stateless finite-strain law (``eval_pk2(F)``): the oriented stateless route, no variant."""

    requires_history = False

    def eval_pk2(self, F):
        raise AssertionError("not evaluated by the factory")


def _create_elastic(config, constit):
    sim = _make_sim()
    sim.Constit = constit
    with patch(
        "tifem.Sim_managers.factories.operator_factory._import_integrator",
        return_value=_NoAllocElasticIntegrator,
    ):
        result = FEOperatorFactory.create(config, sim)
    integrator = result["mechanical"].integrator
    assert isinstance(integrator, _NoAllocElasticIntegrator)
    return integrator


class TestOrientedHistoryRouteTlTangent:
    """``tl_tangent`` selects the PK1 (exact) or PK2 (symmetric) tangent of the oriented history route."""

    @pytest.mark.parametrize(
        "tl_tangent, linear_solver, symmetric",
        [("symmetric", "cg", True), ("exact", "gmres", False)],
    )
    def test_history_route_flag_follows_the_knob(self, tl_tangent, linear_solver, symmetric):
        config = _tl_config(tl_tangent=tl_tangent, linear_solver=linear_solver)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            integrator = _create_elastic(config, _HistoryLawStub())
        assert integrator._oriented_eval_pk1_hist is True
        assert integrator._tl_tangent_symmetric is symmetric

    @pytest.mark.parametrize(
        "constit",
        [_HistoryLawWithoutPK1Stub(), _StatelessLawStub()],
        ids=["history_without_eval_pk1", "stateless"],
    )
    def test_exact_without_a_pk1_history_law_warns(self, constit):
        config = _tl_config(tl_tangent="exact", linear_solver="gmres")
        with pytest.warns(UserWarning, match=r"tl_tangent='exact' has no effect on .*#333"):
            integrator = _create_elastic(config, constit)
        assert "_tl_tangent_symmetric" not in vars(integrator)

    def test_exact_on_the_history_route_still_refuses_symmetric_krylov(self):
        with pytest.raises(ValueError, match=r"history route.*linear_solver='minres'"):
            _tl_config(tl_tangent="exact", linear_solver="minres")

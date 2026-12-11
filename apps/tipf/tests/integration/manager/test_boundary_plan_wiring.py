"""One compiled BoundaryPlan flows config -> model -> strategy for Binary and KKS.

Models require the injected plan and apply its Dirichlet data at construction;
explicit, implicit and IMEX strategies consume the model's bound runtime (never
a BC string); every strategy-allocated float field enters the precision inventory.
"""

from __future__ import annotations

import copy
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import taichi as ti
from snode_reclaim import reclaim_snode_trees

_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.migrate_tipf_case import migrate

from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import grid_2D
from tipf.Models.binary_ac import BinaryAllenCahn
from tipf.Models.kks import KKSModel
from tipf.Models.registry import BoundaryFieldSpec
from tipf.Sim_managers.config.schema import SimConfig
from tipf.Sim_managers.factories import StrategyFactory
from tipf.Sim_managers.strategies import ExplicitFDStrategy, ImexFDStrategy, ImplicitFDStrategy
from tipf.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = [pytest.mark.integration, pytest.mark.taichi]

_DIRICHLET_LO = 0.0
_DIRICHLET_HI = 1.0
_FACES_2D = ("x_min", "x_max", "y_min", "y_max")

_FACE_POLICIES: dict[str, dict[str, dict[str, Any]]] = {
    "dirichlet_x": {
        "x_min": {"kind": "dirichlet", "value": [_DIRICHLET_LO]},
        "x_max": {"kind": "dirichlet", "value": [_DIRICHLET_HI]},
        "y_min": {"kind": "neumann"},
        "y_max": {"kind": "neumann"},
    },
    "mixed_x_periodic": {
        "x_min": {"kind": "periodic"},
        "x_max": {"kind": "periodic"},
        "y_min": {"kind": "neumann"},
        "y_max": {"kind": "neumann"},
    },
    "mixed_y_periodic": {
        "x_min": {"kind": "neumann"},
        "x_max": {"kind": "neumann"},
        "y_min": {"kind": "periodic"},
        "y_max": {"kind": "periodic"},
    },
}


@pytest.fixture(scope="module", autouse=True)
def _reclaim_snode_trees():
    # see lesson L078
    with reclaim_snode_trees():
        yield


def _uniform_faces(kind: str) -> dict[str, dict[str, str]]:
    return {name: {"kind": kind} for name in _FACES_2D}


def _base_dict(**overrides: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "dimensions": 2,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (15.0, 7.0),
        "stencil": 3,
        "number_of_cells_in_the_interface": 8,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
    }
    d.update(overrides)
    return d


def _plan(grid: Any, kind: str, dtype: Any = ti.f64) -> BoundaryPlan:
    if kind in _FACE_POLICIES:
        policy = FieldBCConfig.model_validate(_FACE_POLICIES[kind])
    else:
        policy = FieldBCConfig.uniform(kind, len(grid.d_size))
    return BoundaryPlan.compile(
        BCConfig(fields={"phis": policy}), (BoundaryFieldSpec("phis", 1),), grid, dtype
    )


def _build(tmp_path: Path, name: str, *, kind: str) -> BinaryAllenCahn:
    cfg = _base_dict()
    grid = grid_2D(cfg)
    return BinaryAllenCahn(
        cfg, grid, str(tmp_path / name), dtype=ti.f64, boundary_plan=_plan(grid, kind)
    )


def _cfg_ns(kind: str) -> SimpleNamespace:
    """Config stand-in exposing only ``.solver`` (all the factory reads)."""
    return SimpleNamespace(solver=SimpleNamespace(kind=kind, implicit=None, imex=None))


def _binary_legacy(source: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(source)
    result.update(
        {
            "number_of_phases": 1,
            "number_of_species": 0,
            "interface_energy_01": 1.0,
            "mobility_01": 1.0e-12,
        }
    )
    return result


def _manager_config(
    source: dict[str, Any],
    *,
    tmp_path: Path,
    model: str,
    fields: dict[str, Any] | None = None,
    solver: dict[str, Any] | None = None,
    n_steps: int | None = None,
    dt: float | None = None,
) -> SimConfig:
    """Schema-v2 SimConfig migrated from the legacy ``minimal_config_dict``."""
    nested = migrate(copy.deepcopy(source), verbose=False)
    nested["name"] = model
    nested["physics"]["model"] = model
    if fields is not None:
        nested["bc"] = {"fields": fields}
    nested.setdefault("output", {})
    nested["output"]["directory"] = str(tmp_path)
    if solver is not None:
        nested["solver"] = solver
    if n_steps is not None:
        nested["time"]["n_steps"] = n_steps
    if dt is not None:
        nested["time"]["dt"] = float(dt)
    if model == "binary_allen_cahn":
        nested["materials"].update(
            {
                "n_phases": 1,
                "n_species": 0,
                "interactions": {"01": {"interface_energy": 1.0, "mobility": 1.0e-12}},
                "phase_species": {},
            }
        )
        nested["output"]["fields"] = ["phis"]
        nested["physics"].pop("initial_condition", None)
    return SimConfig.model_validate(nested)


def _kks_manager(source: dict[str, Any], tmp_path: Path, kind: str) -> UnifiedSimManager:
    solver: dict[str, Any] = {"kind": kind}
    if kind == "implicit_fd":
        solver["implicit"] = {"newton_max_iter": 20, "krylov": "gmres", "newton_tol": 1.0e-8}
    return UnifiedSimManager(
        _manager_config(source, tmp_path=tmp_path, model="multiphase_kks", solver=solver)
    )


def _binary_imex_manager(
    source: dict[str, Any], tmp_path: Path, phis_faces: dict[str, Any] | None = None
) -> UnifiedSimManager:
    return UnifiedSimManager(
        _manager_config(
            source,
            tmp_path=tmp_path,
            model="binary_allen_cahn",
            fields={"phis": phis_faces or _uniform_faces("periodic")},
            solver={"kind": "imex_fd", "imex": {"linear": "minres", "tol": 1.0e-8}},
        )
    )


def _boundary_aware_energy(phi: np.ndarray, model: Any, wraps: tuple[bool, ...]) -> float:
    """Reference energy, independent of ``tipf.compare``: in-domain edges always,
    the wrap edge only for periodic axis pairs, no exterior edge."""
    dx = float(model.dx)
    grad_sq = np.zeros_like(phi)
    for axis, wrap in enumerate(wraps):
        n = phi.shape[axis]
        for i in range(n - 1):
            lo = np.take(phi, i, axis=axis)
            hi = np.take(phi, i + 1, axis=axis)
            sl = [slice(None)] * phi.ndim
            sl[axis] = i
            grad_sq[tuple(sl)] += ((hi - lo) / dx) ** 2
        if wrap:
            lo = np.take(phi, n - 1, axis=axis)
            hi = np.take(phi, 0, axis=axis)
            sl = [slice(None)] * phi.ndim
            sl[axis] = n - 1
            grad_sq[tuple(sl)] += ((hi - lo) / dx) ** 2
    g = phi**2 * (1.0 - phi) ** 2
    p = phi**2 * (3.0 - 2.0 * phi)
    density = float(model.W) * g + 0.5 * float(model.kappa) * grad_sq + float(model.delta_f) * p
    return float(np.sum(density) * dx**phi.ndim)


class TestPlanInjection:
    """Models take the compiled plan at construction; the manager compiles it once."""

    def test_manager_constructs_binary_and_kks_with_field_specific_plans(
        self, minimal_config_dict, tmp_path, taichi_initialized
    ):
        from tipf.bcs.runtime import BoundBoundaryPlan

        configs = (
            _manager_config(
                minimal_config_dict,
                tmp_path=tmp_path,
                model="binary_allen_cahn",
                fields={"phis": _FACE_POLICIES["mixed_x_periodic"]},
            ),
            _manager_config(
                minimal_config_dict,
                tmp_path=tmp_path,
                model="multiphase_kks",
                fields={"phis": _uniform_faces("periodic"), "c": _uniform_faces("neumann")},
            ),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            managers = tuple(UnifiedSimManager(cfg) for cfg in configs)

        assert not [item for item in caught if issubclass(item.category, DeprecationWarning)]
        for manager in managers:
            model = manager._legacy_model
            assert model.compiled_boundary_plan is manager._boundary_plan
            assert isinstance(model.boundary, BoundBoundaryPlan)
            assert model.boundary.fields == model.boundary_state_fields()
            assert "Boundary_conditions" not in model.dictionary
            assert model.boundary.neighbor_map("phis") is manager._grid.primary_neighbor_map
        kks = managers[1]._legacy_model
        assert kks.boundary.neighbor_map("c") is not kks.boundary.neighbor_map("phis")

    def test_manager_threads_bound_plan_to_explicit_and_implicit_strategies(
        self, minimal_config_dict, tmp_path, taichi_initialized
    ):
        from tisolvers.nonlinear import NewtonKrylov

        explicit = _kks_manager(minimal_config_dict, tmp_path / "expl", "explicit_fd")
        model = explicit._legacy_model
        assert "Boundary_conditions" not in explicit._build_legacy_dict(explicit.cfg)
        assert explicit._bound_boundary_plan is model.boundary
        assert model.boundary.plan is explicit._boundary_plan
        applicator = explicit._strategy._dirichlet_applicator
        assert applicator._boundary_plan is model.boundary
        applicator.apply()

        implicit = _kks_manager(minimal_config_dict, tmp_path / "impl", "implicit_fd")
        strategy = implicit._strategy
        assert strategy._boundary_plan is implicit._legacy_model.boundary
        assert implicit._legacy_model.boundary.plan is implicit._boundary_plan
        strategy._boundary_plan.free_mask("phis")
        strategy._boundary_plan.final_writeback()
        assert isinstance(strategy._solver, NewtonKrylov)

    def test_direct_constructors_require_injected_plan(
        self, minimal_config_dict, tmp_path, taichi_initialized
    ):
        cases = (
            (BinaryAllenCahn, _binary_legacy(minimal_config_dict), "BinaryAllenCahn"),
            (KKSModel, copy.deepcopy(minimal_config_dict), "KKSModel"),
        )
        for model_cls, dictionary, name in cases:
            grid = grid_2D(dictionary)
            with pytest.raises(TypeError, match="boundary_plan"):
                model_cls(dictionary, grid, str(tmp_path / f"{name}_missing"), dtype=ti.f64)
            with pytest.raises(TypeError, match=rf"{name} requires boundary_plan=BoundaryPlan"):
                model_cls(
                    dictionary,
                    grid,
                    str(tmp_path / f"{name}_none"),
                    dtype=ti.f64,
                    boundary_plan=None,
                )

    def test_initial_dirichlet_values_are_exact_after_construction(
        self, minimal_config_dict, tmp_path, taichi_initialized
    ):
        binary_dict = _binary_legacy(minimal_config_dict)
        binary_dict["Boundary_conditions"] = "must-not-be-read"
        binary_grid = grid_2D(binary_dict)
        scalar_policy = FieldBCConfig.model_validate(
            {
                "x_min": {"kind": "dirichlet", "value": [0.2]},
                "x_max": {"kind": "neumann"},
                "y_min": {"kind": "neumann"},
                "y_max": {"kind": "neumann"},
            }
        )
        binary = BinaryAllenCahn(
            binary_dict,
            binary_grid,
            str(tmp_path / "binary_dirichlet"),
            dtype=ti.f64,
            boundary_plan=BoundaryPlan.compile(
                BCConfig(fields={"phis": scalar_policy}),
                (BoundaryFieldSpec("phis", 1),),
                binary_grid,
                ti.f64,
            ),
        )
        binary_values = binary.phis.to_numpy()[..., 0]
        assert np.all(binary_values[0, :] == 0.2)
        assert binary_values[1, 1] != 0.2

        kks_dict = copy.deepcopy(minimal_config_dict)
        kks_dict["Boundary_conditions"] = "must-not-be-read"
        kks_grid = grid_2D(kks_dict)
        vector_value = [0.2, 0.3, 0.5]
        vector_policy = FieldBCConfig.model_validate(
            {
                "x_min": {"kind": "dirichlet", "value": vector_value},
                "x_max": {"kind": "neumann"},
                "y_min": {"kind": "neumann"},
                "y_max": {"kind": "neumann"},
            }
        )
        kks = KKSModel(
            kks_dict,
            kks_grid,
            str(tmp_path / "kks_dirichlet"),
            dtype=ti.f64,
            boundary_plan=BoundaryPlan.compile(
                BCConfig(fields={"phis": vector_policy, "c": FieldBCConfig.uniform("periodic", 2)}),
                (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1)),
                kks_grid,
                ti.f64,
            ),
        )
        kks_values = kks.phis.to_numpy()
        assert np.all(kks_values[0, :] == vector_value)
        assert not np.array_equal(kks_values[1, 1], vector_value)

    def test_injected_plan_rejects_same_shaped_different_grid_before_allocation(
        self, minimal_config_dict, tmp_path, monkeypatch, taichi_initialized
    ):
        binary_dict = _binary_legacy(minimal_config_dict)
        binary_plan = BoundaryPlan.compile(
            BCConfig(fields={"phis": FieldBCConfig.uniform("periodic", 2)}),
            (BoundaryFieldSpec("phis", 1),),
            grid_2D(binary_dict),
            ti.f64,
        )
        kks_dict = copy.deepcopy(minimal_config_dict)
        periodic = FieldBCConfig.uniform("periodic", 2)
        kks_plan = BoundaryPlan.compile(
            BCConfig(fields={"phis": periodic, "c": periodic.model_copy(deep=True)}),
            (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1)),
            grid_2D(kks_dict),
            ti.f64,
        )

        cases = (
            (BinaryAllenCahn, binary_dict, grid_2D(binary_dict), binary_plan, "BinaryAllenCahn"),
            (KKSModel, kks_dict, grid_2D(kks_dict), kks_plan, "KKSModel"),
        )
        for index, (model_cls, dictionary, grid, plan, model_name) in enumerate(cases):
            assert plan.grid is not grid
            assert tuple(plan.grid.d_size) == tuple(grid.d_size)
            with monkeypatch.context() as context:
                context.setattr(
                    ti,
                    "field",
                    lambda *args, **kwargs: pytest.fail(
                        "physical state allocated before cross-grid plan rejection"
                    ),
                )
                with pytest.raises(
                    ValueError, match=rf"{model_name} boundary_plan.*different grid object"
                ):
                    model_cls(
                        dictionary,
                        grid,
                        str(tmp_path / f"cross_grid_{index}"),
                        dtype=ti.f64,
                        boundary_plan=plan,
                    )

    def test_precision_inventory_covers_strategy_allocated_fields(
        self, minimal_config_dict, tmp_path, taichi_initialized
    ):
        """Lazily allocated IMEX/implicit scratch is inventoried and all-f64."""
        from tisolvers.linear import GMRESSolver, MINRESSolver

        def _all_f64(registry):
            for name, field in registry.items():
                assert field.dtype == ti.f64, f"{name} dtype {field.dtype} != f64"

        imex_prefix = "tipf.integrators.imex.IMEXIntegrator"
        phi_key = "tipf.Models.binary_ac.BinaryAllenCahn._imex_phi"
        rate_key = "tipf.Models.binary_ac.BinaryAllenCahn._imex_rate"

        mgr = _binary_imex_manager(minimal_config_dict, tmp_path / "imex")
        registry = mgr._allocated_fields
        model = mgr._legacy_model
        integrator = mgr._strategy._integrator
        assert isinstance(integrator._solver, (MINRESSolver, GMRESSolver))
        for key, obj in (
            (phi_key, model._imex_phi),
            (rate_key, model._imex_rate),
            (f"{imex_prefix}._b", integrator._b),
            (f"{imex_prefix}._x", integrator._x),
            (f"{imex_prefix}._helmholtz._scratch", integrator._helmholtz._scratch),
        ):
            assert registry[key] is obj, key
        _all_f64(registry)

        # A KKS explicit run allocates no IMEX state: no phantom registration.
        mgr_k = _kks_manager(minimal_config_dict, tmp_path / "kks", "explicit_fd")
        assert phi_key not in mgr_k._allocated_fields
        assert rate_key not in mgr_k._allocated_fields
        _all_f64(mgr_k._allocated_fields)

        # A Dirichlet IMEX face adds the lifting scratch and lifted-operator work fields.
        mgr_d = _binary_imex_manager(
            minimal_config_dict,
            tmp_path / "imex_d",
            phis_faces={
                "x_min": {"kind": "dirichlet", "value": [0.7]},
                "x_max": {"kind": "neumann"},
                "y_min": {"kind": "periodic"},
                "y_max": {"kind": "periodic"},
            },
        )
        integ_d = mgr_d._strategy._integrator
        op_prefix = "tipf.integrators.operators.LiftedDirichletOperator"
        for key, obj in (
            (f"{imex_prefix}._shifted_rhs", integ_d._shifted_rhs),
            (f"{op_prefix}._x_free", integ_d._operator._x_free),
            (f"{op_prefix}._base_output", integ_d._operator._base_output),
        ):
            assert obj is not None, key
            assert mgr_d._allocated_fields[key] is obj, key
        _all_f64(mgr_d._allocated_fields)

        # The implicit strategy's NewtonKrylov unknown/residual and step-start snapshot.
        mgr_i = _kks_manager(minimal_config_dict, tmp_path / "impl", "implicit_fd")
        strat_i = mgr_i._strategy
        impl_prefix = "tipf.Sim_managers.strategies.implicit_fd.ImplicitFDStrategy"
        for key, obj in (
            (f"{impl_prefix}._x", strat_i._x),
            (f"{impl_prefix}._F", strat_i._F),
            (f"{impl_prefix}._phi_old", strat_i._phi_old),
        ):
            assert mgr_i._allocated_fields[key] is obj, key
        _all_f64(mgr_i._allocated_fields)


class TestBinaryStrategyWiring:
    """Explicit, implicit and IMEX strategies consume the model's bound runtime."""

    def test_explicit_strategy_final_writeback_pins_dirichlet_slabs(
        self, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        model = _build(tmp_path, "explicit_wired", kind="dirichlet_x")
        phi0_interior = _build(tmp_path, "phi0", kind="dirichlet_x").phis.to_numpy()[1:-1, :, 0]
        strategy = StrategyFactory.create(_cfg_ns("explicit_fd"), model)
        assert strategy._dirichlet_applicator._boundary_plan is model.boundary

        for step_index in range(3):
            strategy.step(step_index)
        wired = model.phis.to_numpy()[..., 0]
        assert np.isfinite(wired).all()
        np.testing.assert_array_equal(wired[0, :], _DIRICHLET_LO)
        np.testing.assert_array_equal(wired[-1, :], _DIRICHLET_HI)
        assert not np.array_equal(wired[1:-1, :], phi0_interior)

        # Without the factory-wired hook the prescribed slabs drift.
        bare_model = _build(tmp_path, "explicit_bare", kind="dirichlet_x")
        bare = ExplicitFDStrategy(bare_model, dirichlet_applicator=None)
        for step_index in range(3):
            bare.step(step_index)
        bare_vals = bare_model.phis.to_numpy()[..., 0]
        assert not (
            np.all(bare_vals[0, :] == _DIRICHLET_LO) and np.all(bare_vals[-1, :] == _DIRICHLET_HI)
        )

    def test_implicit_strategy_uses_lifted_runtime_and_keeps_slabs_exact(
        self, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        model = _build(tmp_path, "implicit_wired", kind="dirichlet_x")
        strategy = StrategyFactory.create(_cfg_ns("implicit_fd"), model)
        assert strategy._boundary_plan is model.boundary
        assert strategy._has_dirichlet
        assert strategy._phis_free_mask is model.boundary.free_mask("phis")

        assert strategy.step(0).linear_converged
        vals = model.phis.to_numpy()[..., 0]
        assert np.isfinite(vals).all()
        np.testing.assert_array_equal(vals[0, :], _DIRICHLET_LO)
        np.testing.assert_array_equal(vals[-1, :], _DIRICHLET_HI)

        assert ImplicitFDStrategy(model, boundary_plan=model.boundary)._boundary_plan is (
            model.boundary
        )

    def test_implicit_strategy_rejects_foreign_injected_boundary_plan(
        self, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        model = _build(tmp_path, "implicit_foreign_plan", kind="periodic")
        foreign = model.compiled_boundary_plan.bind(model.boundary_state_fields())
        assert foreign is not model.boundary
        with pytest.raises(ValueError, match=r"model\.boundary"):
            ImplicitFDStrategy(model, boundary_plan=foreign)
        assert ImplicitFDStrategy(model)._boundary_plan is model.boundary

    def test_imex_factory_wires_runtime_and_syncs_model_phis_every_step(
        self, tmp_path: Path, taichi_initialized: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The factory needs no ``imex_split()['bc']``; outputs see the synced phis."""
        model = _build(tmp_path, "imex_wired", kind="dirichlet_x")
        split_full = model.imex_split()
        split_no_bc = {key: value for key, value in split_full.items() if key != "bc"}
        monkeypatch.setattr(model, "imex_split", lambda: dict(split_no_bc))

        dumped: list[np.ndarray] = []

        class _RecordingViz:
            def should_dump(self, step: int, t: float) -> bool:
                return True

            def dump(self, *, step: int, t: float, fields: dict) -> None:
                dumped.append(np.array(fields["phis"], copy=True))

        strategy = StrategyFactory.create(
            _cfg_ns("imex_fd"), model, output_managers=(_RecordingViz(), None)
        )
        assert isinstance(strategy, ImexFDStrategy)
        assert strategy._integrator.boundary_plan is model.boundary
        assert strategy._integrator.field_name == "phis"
        assert strategy._state_sync == model.imex_sync_to_phis
        assert strategy._physical_state is model.phis

        for step_index in range(2):
            before = model.phis.to_numpy()[..., 0].copy()
            assert strategy.step(step_index).linear_converged
            after = model.phis.to_numpy()[..., 0]
            np.testing.assert_array_equal(after, model._imex_phi.to_numpy())
            assert not np.array_equal(after, before)
            # The dump happened inside step() and already saw the synced field.
            assert dumped[-1].shape == (*model.grid.d_size, 1)
            np.testing.assert_array_equal(dumped[-1][..., 0], after)

        split_no_sync = {
            key: value for key, value in split_full.items() if key not in ("bc", "state_sync")
        }
        monkeypatch.setattr(model, "imex_split", lambda: dict(split_no_sync))
        with pytest.raises(ValueError, match="state_sync"):
            StrategyFactory.create(_cfg_ns("imex_fd"), model)

        with pytest.raises(ValueError, match="physical_state"):
            ImexFDStrategy(
                state=split_full["state"],
                dims=split_full["dims"],
                dx=split_full["dx"],
                dt=float(model.dt[None]),
                stiff_coeff=split_full["stiff_coeff"],
                boundary_plan=model.boundary,
                physical_state=model.phis,
            )

    def test_imex_factory_requires_resolved_boundary_runtime(self, taichi_initialized: Any):
        field = ti.field(ti.f64, shape=(3, 3))
        model = SimpleNamespace(
            dt=SimpleNamespace(__getitem__=lambda self, key: 0.1),
            imex_split=lambda: {
                "state": field,
                "dims": (3, 3),
                "dx": 1.0,
                "stiff_coeff": 1.0,
                "bc": "neumann",
            },
        )
        opts = SimpleNamespace(linear="minres", tol=1.0e-8)
        with pytest.raises(ValueError, match=r"boundary runtime.*model\.boundary"):
            StrategyFactory._create_imex(model, opts, None, ti.f64)

    def test_imex_strategy_rejects_physical_state_not_bound_to_plan(
        self, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        model = _build(tmp_path, "imex_alias_guard", kind="periodic")
        split = model.imex_split()
        common = {
            "state": split["state"],
            "dims": split["dims"],
            "dx": split["dx"],
            "dt": float(model.dt[None]),
            "stiff_coeff": split["stiff_coeff"],
            "boundary_plan": model.boundary,
            "field_name": "phis",
            "state_sync": split["state_sync"],
        }
        with pytest.raises(ValueError, match=r"bound 'phis' field"):
            ImexFDStrategy(**common, physical_state=split["state"])
        assert ImexFDStrategy(**common, physical_state=model.phis)._physical_state is model.phis

    def test_imex_strategy_bc_is_uniform_code_string_or_resolved_policy(
        self, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        for kind in ("periodic", "neumann"):
            model = _build(tmp_path, f"bc_surface_{kind}", kind=kind)
            assert model.bc == kind
            assert model.imex_split()["bc"] == kind
            strategy = StrategyFactory.create(_cfg_ns("imex_fd"), model)
            assert strategy.bc == kind
            assert strategy._integrator.bc == kind
            assert strategy._integrator._helmholtz.bc == kind
            assert strategy._integrator._lap.bc == kind

        mixed = _build(tmp_path, "bc_surface_mixed", kind="mixed_x_periodic")
        resolved = StrategyFactory.create(_cfg_ns("imex_fd"), mixed).bc
        assert isinstance(resolved, FieldBCConfig)
        assert resolved.x_min.kind == "periodic"
        assert resolved.y_min.kind == "neumann"

    def test_kks_imex_raises_actionable_capability_error(
        self, minimal_config_dict, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        cfg = _manager_config(
            minimal_config_dict,
            tmp_path=tmp_path,
            model="multiphase_kks",
            fields={"phis": _uniform_faces("periodic"), "c": _uniform_faces("neumann")},
            solver={"kind": "imex_fd"},
        )
        with pytest.raises(NotImplementedError) as exc:
            UnifiedSimManager(cfg)
        message = str(exc.value)
        assert "imex_fd" in message and "scalar IMEX split" in message
        assert "multiphase-KKS" in message and "vector" in message
        assert "implicit_fd" in message

    def test_compare_adds_wrap_edges_only_for_periodic_pairs(
        self, minimal_config_dict, tmp_path: Path, taichi_initialized: Any
    ) -> None:
        from tipf.compare import _free_energy, compare

        # Direct per-axis discrimination on a random field.
        model_x = _build(tmp_path, "energy_xper", kind="mixed_x_periodic")
        model_y = _build(tmp_path, "energy_yper", kind="mixed_y_periodic")
        phi = np.random.default_rng(11).uniform(0.05, 0.95, size=tuple(model_x.grid.d_size))
        expected_x = _boundary_aware_energy(phi, model_x, (True, False))
        expected_y = _boundary_aware_energy(phi, model_y, (False, True))
        assert _free_energy(model_x, phi) == pytest.approx(expected_x, rel=1e-12)
        assert _free_energy(model_y, phi) == pytest.approx(expected_y, rel=1e-12)
        assert expected_x != pytest.approx(expected_y, rel=1e-6)

        # Full explicit / imex / implicit comparison on a mixed config. dt is large
        # but CFL-safe so per-step motion is resolvable in f64.
        cfg = _manager_config(
            minimal_config_dict,
            tmp_path=tmp_path,
            model="binary_allen_cahn",
            fields={"phis": _FACE_POLICIES["mixed_x_periodic"]},
            n_steps=2,
            dt=5.0e9,
        )
        rows, runs = compare(
            cfg,
            ["explicit_fd", "imex_fd", "implicit_fd"],
            reference="explicit_fd",
            out_dir=tmp_path / "compare_out",
        )
        assert [run.kind for run in runs] == ["explicit_fd", "imex_fd", "implicit_fd"]
        probe = UnifiedSimManager(cfg)._legacy_model
        phi0 = probe.phis.to_numpy()[..., 0]

        for run in runs:
            assert run.phi_final is not None and np.isfinite(run.phi_final).all()
            assert len(run.energy_trace) == run.n_steps + 1
            assert all(np.isfinite(e) for e in run.energy_trace)
            expected = _boundary_aware_energy(run.phi_final, probe, (True, False))
            assert run.energy_trace[-1] == pytest.approx(expected, rel=1e-12)
            # Dropping the x-wrap edge (which crosses the interface) is visible.
            assert run.energy_trace[-1] != pytest.approx(
                _boundary_aware_energy(run.phi_final, probe, (False, False)), rel=1e-9
            )
            assert not np.array_equal(run.phi_final, phi0)

        motion = float(np.max(np.abs(runs[0].phi_final - phi0)))
        imex_row = next(row for row in rows if row.strategy == "imex_fd")
        assert 0.0 < imex_row.dphi_inf_vs_ref < motion


class TestConcentrationUpdateClamp:
    """``concentration_update != explicit`` builds the KKS model with its ``dt`` clamps off."""

    def test_subcycled_lifts_the_model_dt_clamp(
        self, tmp_path: Path, minimal_config_dict: dict[str, Any], skip_if_no_taichi: Any
    ) -> None:
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        dt_large = 20.0 * float(minimal_config_dict["time_step"])
        cfg_sub = _manager_config(
            minimal_config_dict,
            tmp_path=tmp_path / "sub",
            model="multiphase_kks",
            solver={
                "kind": "implicit_fd",
                "implicit": {"concentration_update": "subcycled"},
            },
            dt=dt_large,
            n_steps=1,
        )
        mgr = UnifiedSimManager(cfg_sub)
        model = mgr._legacy_model
        assert model.clamp_dt == ()
        assert float(model.dt[None]) > model.dt_c
        assert mgr._strategy.concentration_update == "subcycled"

        cfg_exp = _manager_config(
            minimal_config_dict,
            tmp_path=tmp_path / "exp",
            model="multiphase_kks",
            solver={"kind": "implicit_fd"},
            dt=dt_large,
            n_steps=1,
        )
        model_exp = UnifiedSimManager(cfg_exp)._legacy_model
        assert model_exp.clamp_dt == ("phi", "c")
        assert float(model_exp.dt[None]) <= model_exp.dt_c


class TestNoFieldsPendingAcrossManagers:
    """A manager leaves no field in Taichi's pending lists, so later builds are unaffected.

    Taichi checks the fields declared since its last materialize only at the next one. A KKS
    model now writes its step limits from Python, so the first host access no longer happens
    after the implicit strategy declares its solver fields; those once stayed pending into the
    next test, whose first kernel then read them after their owner was gone ("Members of the
    following field have different shapes", or a segfault).
    """

    def test_kks_implicit_then_imex_binary_in_one_session(
        self, tmp_path: Path, minimal_config_dict: dict[str, Any], skip_if_no_taichi: Any
    ) -> None:
        import gc

        from taichi.lang import impl

        kks = _kks_manager(minimal_config_dict, tmp_path / "kks", "implicit_fd")
        runtime = impl.get_runtime()
        assert runtime.matrix_fields == [] and runtime.global_vars == []
        del kks
        gc.collect()

        imex = _binary_imex_manager(minimal_config_dict, tmp_path / "imex")
        assert runtime.matrix_fields == [] and runtime.global_vars == []
        imex._strategy.step(0)
        assert np.all(np.isfinite(imex._legacy_model.phis.to_numpy()))

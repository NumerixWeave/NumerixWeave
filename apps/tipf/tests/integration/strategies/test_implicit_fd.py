"""``ImplicitFDStrategy``: backward Euler through tisolvers NewtonKrylov.

The residual ``F = P[phi - phi^n - dt*rate] + (I-P)w`` and its FD Jacobian match
closed forms and leave model state untouched; phi-limited diffusion stays bounded at
50x CFL where explicit diverges; KKS matches explicit at sub-CFL dt, stays finite at
its explicit c limit dt_c and is refused above it (issue #977); ``solver.kind``
validates and resolves to strategies.
"""

from __future__ import annotations

import types
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import grid_2D
from tipf.Models.contracts import ExplicitConcentrationModel, ExplicitFDStepPlan
from tipf.Models.kks import KKSModel
from tipf.Models.registry import BoundaryFieldSpec
from tipf.Sim_managers.config.schema import (
    ImexOptions,
    ImplicitOptions,
    SolverConfig,
)
from tipf.Sim_managers.factories import StrategyFactory
from tipf.Sim_managers.strategies import (
    ExplicitFDStrategy,
    ImexFDStrategy,
    ImplicitFDStrategy,
)
from tipf.Sim_managers.strategies.base import StepResult


@ti.data_oriented
class _FakeDiffusionModel:
    """Linear periodic rate ``D*lap(phi)``: closed-form Jacobian ``I - dt*D*lap``."""

    def __init__(self, dims: tuple[int, int, int], diffusivity: float, dtype=ti.f64) -> None:
        self.dims = dims
        self.D = float(diffusivity)
        self.dx = 1.0
        self.dtype = dtype
        self.n_phases = 1
        self.n_species = 0
        self.phis = ti.Vector.field(1, dtype, shape=dims)
        self.phis_rates = ti.Vector.field(1, dtype, shape=dims)
        self.dt = ti.field(dtype, shape=())

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        return ExplicitFDStepPlan(
            pre_advance=(self.compute_primary_terms, self.compute_phi_rate),
            advance=self.advance_phi,
        )

    def compute_primary_terms(self) -> None:  # no-op (no partition to solve)
        pass

    @ti.kernel
    def compute_phi_rate(self):
        nx = ti.static(self.dims[0])
        ny = ti.static(self.dims[1])
        nz = ti.static(self.dims[2])
        inv_dx2 = 1.0 / (self.dx * self.dx)
        for i, j, k in self.phis:
            c = self.phis[i, j, k][0]
            lap = (
                self.phis[(i + 1) % nx, j, k][0]
                + self.phis[(i - 1 + nx) % nx, j, k][0]
                + self.phis[i, (j + 1) % ny, k][0]
                + self.phis[i, (j - 1 + ny) % ny, k][0]
                + self.phis[i, j, (k + 1) % nz][0]
                + self.phis[i, j, (k - 1 + nz) % nz][0]
                - 6.0 * c
            ) * inv_dx2
            self.phis_rates[i, j, k][0] = self.D * lap

    @ti.kernel
    def advance_phi(self):
        # Forward-Euler advance (the strategy's increment trick replays
        # phi_old + dt*(phi*-phi_old)/dt = phi* through this kernel).
        for I in ti.grouped(self.phis):
            self.phis[I][0] = self.phis[I][0] + self.dt[None] * self.phis_rates[I][0]

    def compute_c(self) -> None:  # no species transport
        pass

    def energy(self) -> float:
        """Dirichlet-energy surrogate ||phi||^2; a diffusion step must decrease it."""
        a = self.phis.to_numpy()[..., 0]
        return float(np.sum(a * a))


@ti.data_oriented
class _FakeCoolingModel:
    """Scalar model exposing ``c_i`` / ``T`` with selectable dtypes."""

    def __init__(
        self,
        dims: tuple[int, int, int],
        dtype=ti.f64,
        *,
        c_i_dtype=None,
        t_dtype=None,
    ) -> None:
        self.dims = dims
        self.dtype = dtype
        self.n_phases = 1
        self.n_species = 0
        self.dx = 1.0
        self.phis = ti.Vector.field(1, dtype, shape=dims)
        self.phis_rates = ti.Vector.field(1, dtype, shape=dims)
        self.c_i = ti.Matrix.field(1, 1, c_i_dtype or dtype, shape=dims)
        self.T = ti.field(t_dtype or dtype, shape=dims)
        self.dt = ti.field(dtype, shape=())

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan:
        return ExplicitFDStepPlan(
            pre_advance=(self.compute_primary_terms, self.compute_phi_rate),
            advance=self.advance_phi,
        )

    @ti.kernel
    def compute_primary_terms(self):
        for I in ti.grouped(self.phis):
            self.T[I] -= self.dt[None]  # cooling side-effect (cubic fork)
            self.c_i[I][0, 0] = 0.5 * self.phis[I][0]  # c_i depends on phi (mutated)

    @ti.kernel
    def compute_phi_rate(self):
        for I in ti.grouped(self.phis):
            self.phis_rates[I][0] = -0.1 * self.phis[I][0] - 0.01 * self.T[I]

    @ti.kernel
    def advance_phi(self):
        for I in ti.grouped(self.phis):
            self.phis[I][0] = self.phis[I][0] + self.dt[None] * self.phis_rates[I][0]

    def compute_c(self) -> None:
        pass


def _lap3d_periodic(a: np.ndarray, dx: float = 1.0) -> np.ndarray:
    """Dense periodic 7-point Laplacian reference."""
    lap = -6.0 * a
    for ax in range(3):
        lap += np.roll(a, 1, ax) + np.roll(a, -1, ax)
    return lap / dx**2


@ti.data_oriented
class _ProjectedModel:
    """Two-phase step surface with Dirichlet phis/c, mutable warm starts and T."""

    def __init__(self, dims: tuple[int, int], dtype: Any, *, rate_scale: float = 0.25) -> None:
        from tipf.Models.contracts import ExplicitFDStepPlan

        self._plan_type = ExplicitFDStepPlan
        self.dtype = dtype
        self.n_phases = 2
        self.n_species = 1
        self.rate_scale = float(rate_scale)
        self.phis = ti.Vector.field(2, dtype, shape=dims)
        self.phis_rates = ti.Vector.field(2, dtype, shape=dims)
        self.c = ti.field(dtype, shape=dims)
        self.c_i = ti.Matrix.field(2, 1, dtype, shape=dims)
        self.T = ti.field(dtype, shape=dims)
        self.dt = ti.field(dtype, shape=())
        self.dt[None] = 0.1
        self.fail_pre_advance = False
        self.events: list[str] = []
        self.boundary = None

    def boundary_state_fields(self) -> dict[str, Any]:
        return {"phis": self.phis, "c": self.c}

    def explicit_fd_step_plan(self):
        return self._plan_type(
            pre_advance=(self.pre_advance,),
            advance=self.advance_with_projection,
            post_advance=(self.explicit_c_post_stage,),
        )

    def pre_advance(self) -> None:
        self._compute_rate_and_mutate_warm_starts()
        self.events.append("pre")
        if self.fail_pre_advance:
            raise RuntimeError("injected pre-advance failure")

    @ti.kernel
    def _compute_rate_and_mutate_warm_starts(self):
        for I in ti.grouped(self.phis):
            for component in ti.static(range(2)):
                self.phis_rates[I][component] = self.rate_scale * self.phis[I][component] + 0.1 * (
                    component + 1
                )
                self.c_i[I][component, 0] = self.phis[I][component] + 2.0
            self.T[I] -= 3.0

    def advance_with_projection(self) -> None:
        self._advance_with_projection()
        self.events.append("advance")

    @ti.kernel
    def _advance_with_projection(self):
        for I in ti.grouped(self.phis):
            # Replay the implicit increment, then mimic a model-owned simplex
            # projection which can move a prescribed phase vector.
            candidate = self.phis[I] + self.dt[None] * self.phis_rates[I]
            candidate[0] = ti.max(0.0, ti.min(1.0, candidate[0]))
            candidate[1] = ti.max(0.0, ti.min(1.0, candidate[1]))
            total = candidate[0] + candidate[1]
            if total > 0.0:
                self.phis[I] = candidate / total
            else:
                self.phis[I] = ti.Vector([0.5, 0.5])

    def explicit_c_post_stage(self) -> None:
        self._overwrite_c()
        self.events.append("c_post")

    @ti.kernel
    def _overwrite_c(self):
        for I in ti.grouped(self.c):
            self.c[I] = 9.0


def _bound_projected_model(dtype: Any, *, rate_scale: float = 0.25):
    from tipf.bcs.runtime import BoundaryPlan
    from tipf.bcs.schema import BCConfig, FieldBCConfig
    from tipf.grid import grid_2D
    from tipf.Models.registry import BoundaryFieldSpec

    grid = grid_2D(
        {
            "space_step": 1.0,
            "length_factor": 1.0,
            "physical_domain": (5.0, 4.0),
            "stencil": 3,
        }
    )
    phis_policy = FieldBCConfig.model_validate(
        {
            "x_min": {"kind": "dirichlet", "value": [0.2, 0.8]},
            "x_max": {"kind": "neumann"},
            "y_min": {"kind": "neumann"},
            "y_max": {"kind": "neumann"},
        }
    )
    c_policy = FieldBCConfig.model_validate(
        {
            "x_min": {"kind": "neumann"},
            "x_max": {"kind": "neumann"},
            "y_min": {"kind": "neumann"},
            "y_max": {"kind": "dirichlet", "value": [0.75]},
        }
    )
    compiled = BoundaryPlan.compile(
        BCConfig(fields={"phis": phis_policy, "c": c_policy}),
        (BoundaryFieldSpec("phis", 2), BoundaryFieldSpec("c", 1)),
        grid,
        dtype,
    )
    model = _ProjectedModel(tuple(grid.d_size), dtype, rate_scale=rate_scale)
    model.boundary = compiled.bind(model.boundary_state_fields())
    return model


def _seed_step_state(model: _ProjectedModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(43)
    shape = tuple(model.phis.shape)
    phis = rng.uniform(0.1, 0.9, (*shape, 2))
    phis /= np.sum(phis, axis=-1, keepdims=True)
    model.phis.from_numpy(phis)
    model.c.from_numpy(rng.uniform(0.1, 0.9, shape))
    model.c_i.from_numpy(rng.standard_normal((*shape, 2, 1)))
    model.T.from_numpy(800.0 + rng.standard_normal(shape))
    model.boundary.final_writeback()
    return (
        model.phis.to_numpy().copy(),
        model.c_i.to_numpy().copy(),
        model.T.to_numpy().copy(),
    )


def _kks_dict(newton_tol: float = 1.0e-6) -> dict[str, Any]:
    """Legacy-shaped dict: 2-D 3-phase 1-species KKS on a tiny 12x6 grid.

    Same physics family as demo ``01a_three_phase_liquid_layer_gb_2d`` (CASE_2
    init, Neumann BC), shrunk for CI. ``newton_tol`` tightens the per-cell
    partition Newton so the outer FD Jacobian is smoother at large dt.
    """
    return {
        "time_step": 1.0e-9,
        "number_of_steps": 10,
        "showFrameFrequency": 5,
        "space_step": 1.0e-9,
        "physical_domain": (12.0e-9, 6.0e-9),
        "number_of_cells_in_the_interface": 4,
        "dimensions": 2,
        "time_factor": 1.0e-5,
        "length_factor": 1.0e-9,
        "energy_factor": 1.0e9,
        "interface_energy_12": 1.0,
        "interface_energy_13": 1.0,
        "interface_energy_23": 1.0,
        "mobility_12": 1.0e-14,
        "mobility_13": 1.0e-12,
        "mobility_23": 1.0e-12,
        "gas_constant": 8.31446,
        "molar_volume": 1.0e-5,
        "diffusion_phase_1_species_11": 1.0e-12,
        "diffusion_phase_2_species_11": 1.0e-12,
        "diffusion_phase_3_species_11": 1.0e-10,
        "solvent_melting_temp": 1000.0,
        "number_of_phases": 3,
        "number_of_species": 1,
        "slope_phase_1_specie_1": -10000.0,
        "slope_phase_2_specie_1": -10000.0,
        "slope_phase_3_specie_1": -105.0,
        "Newton_solve_iterations": 300,
        "Newton_norm_tolarence": newton_tol,
        "Newton_res_tolarence": newton_tol,
        "stencil": 3,
        "Initialization_case": "CASE_2",
        "Antitrapping_correction_phases_12": 0,
        "Antitrapping_correction_phases_13": 1,
        "Antitrapping_correction_phases_23": 1,
        "Mobility_correction_phases_12": 0,
        "Mobility_correction_phases_13": 1,
        "Mobility_correction_phases_23": 1,
        "Boundary_conditions": "neumann",
        "folder_path": "implicit_fd",
    }


def _build_kks(d: dict[str, Any], folder: str) -> KKSModel:
    grid = grid_2D(d)
    specs = (BoundaryFieldSpec("phis", 3), BoundaryFieldSpec("c", 1))
    plan = BoundaryPlan.compile(
        BCConfig(fields={s.name: FieldBCConfig.uniform("neumann", 2) for s in specs}),
        specs,
        grid,
        ti.f64,
    )
    return KKSModel(d, grid, folder + "/", dtype=ti.f64, boundary_plan=plan)


def _assert_kks_state_finite(model: KKSModel, label: str) -> None:
    """c, c_i and the anti-trapping current are finite (phi alone hides a c blow-up)."""
    for name in ("phis", "c", "c_i", "antitrapping_current"):
        arr = getattr(model, name).to_numpy()
        assert np.all(np.isfinite(arr)), f"{label}: non-finite {name}"


class TestImplicitFDStrategy:
    """Residual assembly, config validation, KKS parity/stability, failure paths."""

    def test_residual_vs_fd_jacobian_8cubed(self, taichi_initialized: Any) -> None:
        """Residual ``x - phi^n - dt*D*lap(x)`` and FD ``J*v = v - dt*D*lap(v)`` are exact."""
        dims = (8, 8, 8)
        D = 0.5
        dt = 0.01
        model = _FakeDiffusionModel(dims, D)
        model.dt[None] = dt
        strat = ImplicitFDStrategy(model, newton_max_iter=5, krylov="gmres", newton_tol=1e-12)

        rng = np.random.default_rng(0)
        phi_old = rng.standard_normal(dims).astype(np.float64)
        x_val = rng.standard_normal(dims).astype(np.float64)
        strat._phi_old.from_numpy(phi_old[..., None])
        strat._x.from_numpy(x_val[..., None])
        strat._dt_cur = dt

        # (a) residual assembly == closed form.
        strat._eval_residual()
        F = strat._F.to_numpy()[..., 0]
        F_ref = x_val - phi_old - dt * D * _lap3d_periodic(x_val)
        rel_F = np.max(np.abs(F - F_ref)) / np.max(np.abs(F_ref))
        assert rel_F <= 1e-10, f"residual assembly off closed form: rel={rel_F:.2e}"

        # (b) FD Jacobian-vector product == analytic (I - dt*D*lap) v.
        strat._solver.x = strat._x
        strat._solver.F = strat._F
        v = rng.standard_normal(dims).astype(np.float64)
        vf = ti.Vector.field(1, ti.f64, shape=dims)
        outf = ti.Vector.field(1, ti.f64, shape=dims)
        vf.from_numpy(v[..., None])
        strat._solver._jacobian_vector_product(outf, vf)
        Jv = outf.to_numpy()[..., 0]
        Jv_ref = v - dt * D * _lap3d_periodic(v)
        rel_J = np.max(np.abs(Jv - Jv_ref)) / np.max(np.abs(Jv_ref))
        assert rel_J <= 1e-6, f"FD Jacobian action off analytic: rel={rel_J:.2e}"

    def test_fgmres_krylov_dispatches_to_tisolvers_fgmres(self, taichi_initialized: Any) -> None:
        strategy = ImplicitFDStrategy(_FakeDiffusionModel((4, 4, 4), 0.5), krylov="fgmres")
        assert strategy.krylov_kind == "fgmres"
        assert type(strategy._solver.linear_solver).__name__ == "FGMRESSolver"

    @pytest.mark.parametrize("dtype_name", ["f32", "f64"])
    def test_projected_nonlinear_residual_matches_correction_space_formula(
        self, taichi_initialized, dtype_name: str
    ) -> None:
        """The implicit residual implements P[candidate-old-dt*rate] + (I-P)w."""
        dtype = getattr(ti, dtype_name)
        model = _bound_projected_model(dtype)
        old, _, _ = _seed_step_state(model)
        strategy = ImplicitFDStrategy(model, dtype=dtype)
        strategy._copy(strategy._phi_old, model.phis)
        strategy._copy(strategy._c_i_old, model.c_i)
        strategy._copy(strategy._T_old, model.T)
        strategy._dt_cur = float(model.dt[None])

        rng = np.random.default_rng(9)
        correction = rng.standard_normal(old.shape).astype(
            np.float32 if dtype == ti.f32 else np.float64
        )
        strategy._x.from_numpy(correction)
        strategy._eval_residual()

        mask = model.boundary.free_mask("phis").to_numpy()[..., None]
        prescribed = model.boundary.prescribed_field("phis").to_numpy()
        candidate = prescribed + mask * correction
        rate = 0.25 * candidate + np.array([0.1, 0.2])
        expected = mask * (candidate - old - strategy._dt_cur * rate) + (1 - mask) * correction
        tolerance = 3.0e-6 if dtype == ti.f32 else 2.0e-14
        np.testing.assert_allclose(strategy._F.to_numpy(), expected, rtol=tolerance, atol=tolerance)

    def test_the_residual_is_a_function_of_x_whatever_state_the_last_call_left(
        self, taichi_initialized
    ) -> None:
        """The stages change c_i and T: an evaluation gives the same F after another one, after
        a Jacobian product and after any other value of the model state."""
        model = _bound_projected_model(ti.f64)
        phis_old, _, _ = _seed_step_state(model)
        strategy = ImplicitFDStrategy(model)
        strategy._copy(strategy._phi_old, model.phis)
        strategy._copy(strategy._c_i_old, model.c_i)
        strategy._copy(strategy._T_old, model.T)
        strategy._dt_cur = float(model.dt[None])
        rng = np.random.default_rng(10)
        strategy._x.from_numpy(rng.standard_normal(phis_old.shape))

        strategy._eval_residual()
        first = strategy._F.to_numpy().copy()
        strategy._eval_residual()
        np.testing.assert_array_equal(strategy._F.to_numpy(), first)

        strategy._solver.x = strategy._x
        strategy._solver.F = strategy._F
        direction = ti.Vector.field(2, ti.f64, shape=model.phis.shape)
        output = ti.Vector.field(2, ti.f64, shape=model.phis.shape)
        direction.from_numpy(rng.standard_normal(phis_old.shape))
        strategy._solver._jacobian_vector_product(output, direction)
        assert np.all(np.isfinite(output.to_numpy()))
        np.testing.assert_array_equal(strategy._F.to_numpy(), first)

        for field in (model.phis, model.c_i, model.T):
            field.fill(-7.0)
        strategy._eval_residual()
        np.testing.assert_array_equal(strategy._F.to_numpy(), first)

    @pytest.mark.parametrize("failing_call", [1, 2, 4])
    def test_a_solve_that_raises_leaves_the_step_start_state(
        self, taichi_initialized, failing_call: int
    ) -> None:
        """A stage that raises after its kernel ran, in the base evaluation, in the first
        product or later, leaves phis, c_i and T at the step start."""
        model = _bound_projected_model(ti.f64)
        start = _seed_step_state(model)
        strategy = ImplicitFDStrategy(model)
        evaluate, calls = strategy._eval_residual, [0]

        def failing() -> None:
            calls[0] += 1
            model.fail_pre_advance = calls[0] == failing_call
            evaluate()

        strategy._solver.set_residual(failing)
        with pytest.raises(RuntimeError, match="injected pre-advance failure"):
            strategy.step(0)
        assert calls[0] == failing_call
        for field, expected in zip((model.phis, model.c_i, model.T), start, strict=True):
            np.testing.assert_array_equal(field.to_numpy(), expected)

    def test_an_unconverged_solve_leaves_the_step_start_state(self, taichi_initialized) -> None:
        model = _bound_projected_model(ti.f64)
        start = _seed_step_state(model)
        with pytest.raises(RuntimeError, match="did not converge"):
            ImplicitFDStrategy(model, newton_max_iter=1, newton_tol=1.0e-300).step(0)
        for field, expected in zip((model.phis, model.c_i, model.T), start, strict=True):
            np.testing.assert_array_equal(field.to_numpy(), expected)

    def test_newton_recovery_reapplies_each_fields_exact_boundaries(
        self, taichi_initialized
    ) -> None:
        """After the model's projection and c post-stage, phis and c keep their own Dirichlet data."""
        model = _bound_projected_model(ti.f64, rate_scale=0.0)
        _seed_step_state(model)
        result = ImplicitFDStrategy(model, newton_tol=1.0e-11).step(0)
        assert result.linear_converged
        assert model.events[-3:] == ["pre", "advance", "c_post"]

        phis_mask = model.boundary.free_mask("phis").to_numpy()
        phis_prescribed = model.boundary.prescribed_field("phis").to_numpy()
        np.testing.assert_array_equal(
            model.phis.to_numpy()[phis_mask == 0], phis_prescribed[phis_mask == 0]
        )
        c_mask = model.boundary.free_mask("c").to_numpy()
        c_prescribed = model.boundary.prescribed_field("c").to_numpy()
        c_actual = model.c.to_numpy()
        assert not np.array_equal(phis_mask, c_mask)
        np.testing.assert_array_equal(c_actual[c_mask == 0], c_prescribed[c_mask == 0])
        np.testing.assert_array_equal(c_actual[c_mask == 1], 9.0)

    def test_dtype_guard_rejects_mismatched_snapshot_fields(self, taichi_initialized: Any) -> None:
        """A dtype mismatch on any snapshotted field is rejected, naming the field."""
        dims = (6, 6, 6)

        # f32 T under an f64 strategy -> reject, message names T.
        with pytest.raises(ValueError, match=r"model\.T\.dtype"):
            ImplicitFDStrategy(_FakeCoolingModel(dims, dtype=ti.f64, t_dtype=ti.f32))

        # f32 c_i under an f64 strategy -> reject, message names c_i.
        with pytest.raises(ValueError, match=r"model\.c_i\.dtype"):
            ImplicitFDStrategy(_FakeCoolingModel(dims, dtype=ti.f64, c_i_dtype=ti.f32))

        # f32 phis (whole f32 model) under an f64 strategy -> reject, names phis.
        with pytest.raises(ValueError, match=r"model\.phis\.dtype"):
            ImplicitFDStrategy(_FakeDiffusionModel(dims, 0.5, dtype=ti.f32), dtype=ti.f64)

        # A scalar model without c_i / T constructs fine (no false positive).
        strat = ImplicitFDStrategy(_FakeDiffusionModel(dims, 0.5))
        assert strat._has_c_i is False and strat._has_T is False

    def test_solver_kind_validator_accept_reject_table(self) -> None:
        """Each option block is accepted only under its own kind; unknown values fail."""
        # --- ACCEPT: all three kinds, with and without their matching block ---
        assert SolverConfig().kind == "explicit_fd"  # default
        assert SolverConfig(kind="explicit_fd").kind == "explicit_fd"
        assert SolverConfig(kind="imex_fd").kind == "imex_fd"
        assert SolverConfig(kind="implicit_fd").kind == "implicit_fd"
        assert (
            SolverConfig(kind="imex_fd", imex={"linear": "gmres", "tol": 1e-6}).imex.linear
            == "gmres"
        )
        c_impl = SolverConfig(
            kind="implicit_fd", implicit={"newton_max_iter": 7, "krylov": "bicgstab"}
        )
        assert c_impl.implicit.newton_max_iter == 7
        assert c_impl.implicit.krylov == "bicgstab"
        assert SolverConfig(kind="imex_fd", imex={"linear": "fgmres"}).imex.linear == "fgmres"
        assert (
            SolverConfig(kind="implicit_fd", implicit={"krylov": "fgmres"}).implicit.krylov
            == "fgmres"
        )
        # Legacy per-cell partition-Newton knobs remain accepted under ANY kind
        # (a different concern from the outer implicit Newton).
        assert SolverConfig(kind="explicit_fd", newton_max_iter=50).newton_max_iter == 50

        # --- REJECT: option block under the wrong kind (actionable message) ---
        with pytest.raises(ValueError) as e1:
            SolverConfig(kind="explicit_fd", imex={"linear": "minres"})
        assert "imex" in str(e1.value) and "explicit_fd" in str(e1.value)

        with pytest.raises(ValueError) as e2:
            SolverConfig(kind="implicit_fd", imex={"linear": "minres"})
        assert "imex" in str(e2.value) and "implicit_fd" in str(e2.value)

        with pytest.raises(ValueError) as e3:
            SolverConfig(kind="explicit_fd", implicit={"newton_max_iter": 5})
        assert "implicit" in str(e3.value) and "explicit_fd" in str(e3.value)

        with pytest.raises(ValueError) as e4:
            SolverConfig(kind="imex_fd", implicit={"krylov": "gmres"})
        assert "implicit" in str(e4.value) and "imex_fd" in str(e4.value)

        # --- REJECT: unknown kind / unknown option enum / unknown option key ---
        with pytest.raises(ValueError):
            SolverConfig(kind="spectral_fd")  # not a registered kind
        with pytest.raises(ValueError):
            SolverConfig(kind="imex_fd", imex={"linear": "cg"})  # not a valid imex linear
        with pytest.raises(ValueError):
            SolverConfig(kind="implicit_fd", implicit={"krylov": "minres"})  # not a NK method
        with pytest.raises(ValueError):
            SolverConfig(kind="imex_fd", imex={"bogus": 1})  # extra=forbid

        # Sub-models validate their own field bounds.
        with pytest.raises(ValueError):
            ImexOptions(tol=0.0)  # gt=0
        with pytest.raises(ValueError):
            ImplicitOptions(newton_max_iter=0)  # gt=0

    def test_kks_parity_vs_explicit_sub_cfl(self, tmp_path: Any, taichi_initialized: Any) -> None:
        """KKS at 0.2x the model's own dt: implicit matches explicit, every field finite."""
        d_ref = _kks_dict()
        m_ref = _build_kks(d_ref, str(tmp_path / "ref"))
        dt_ref = float(m_ref.dt[None])
        assert 0.0 < dt_ref <= m_ref.dt_c
        dt_small = 0.2 * dt_ref
        n_par = 6

        m_exp = _build_kks(_kks_dict(), str(tmp_path / "exp"))
        m_exp.dt[None] = dt_small
        s_exp = ExplicitFDStrategy(model=m_exp)
        for i in range(n_par):
            s_exp.step(i)
            _assert_kks_state_finite(m_exp, f"explicit parity step {i}")
        phi_exp = m_exp.phis.to_numpy().copy()

        m_imp = _build_kks(_kks_dict(), str(tmp_path / "imp"))
        m_imp.dt[None] = dt_small
        s_imp = ImplicitFDStrategy(m_imp, newton_max_iter=20, krylov="gmres", newton_tol=1e-8)
        for i in range(n_par):
            sr = s_imp.step(i)
            assert isinstance(sr, StepResult)
            assert sr.linear_converged is True, f"implicit parity step {i} did not converge"
            _assert_kks_state_finite(m_imp, f"implicit parity step {i}")
        phi_imp = m_imp.phis.to_numpy().copy()

        dphi_inf = float(np.max(np.abs(phi_imp - phi_exp)))
        assert dphi_inf <= 1e-4, f"parity ||delta phi||_inf={dphi_inf:.3e} > 1e-4"

    def test_kks_both_strategies_finite_at_dt_c(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        """At dt = dt_c, the largest KKS step any strategy supports, both stay finite and bounded.

        dt_c is 2.5x the fixture's own dt. The c update is explicit under both strategies,
        so implicit_fd buys no larger step for KKS until issue #977 item 4 lands.
        """
        n_steps = 12
        for name in ("explicit", "implicit"):
            model = _build_kks(_kks_dict(newton_tol=1e-10), str(tmp_path / name))
            model.dt[None] = model.dt_c
            if name == "explicit":
                strategy = ExplicitFDStrategy(model=model)
            else:
                strategy = ImplicitFDStrategy(
                    model,
                    newton_max_iter=40,
                    krylov="gmres",
                    newton_tol=1e-6,
                    finite_diff_epsilon=1e-6,
                )
            for i in range(n_steps):
                sr = strategy.step(i)
                assert sr.dt == model.dt_c
                if name == "implicit":
                    assert sr.linear_converged is True, f"implicit step {i} at dt_c"
                _assert_kks_state_finite(model, f"{name} step {i} at dt_c")
            assert np.max(np.abs(model.phis.to_numpy())) < 1.1
            assert model.partition_nonconverged_count() == 0

    @pytest.mark.parametrize("multiple", [1.01, 20.0])
    def test_kks_above_dt_c_is_unsupported(
        self, tmp_path: Any, taichi_initialized: Any, multiple: float
    ) -> None:
        """Above the c-diffusion limit both strategies refuse to step and leave the state alone.

        20x dt_c is the old 50x-the-fixture-dt case whose "implicit stays bounded" claim
        rested on Newton rejecting NaN trials (issue #977).
        """
        for name in ("explicit", "implicit"):
            model = _build_kks(_kks_dict(), str(tmp_path / f"{name}_{multiple}"))
            model.dt[None] = multiple * model.dt_c
            if name == "explicit":
                strategy = ExplicitFDStrategy(model=model)
            else:
                strategy = ImplicitFDStrategy(model, raise_on_nonconvergence=False)
            phis0 = model.phis.to_numpy().copy()
            c0 = model.c.to_numpy().copy()
            with pytest.raises(ValueError, match=r"concentration update is explicit.*#977"):
                strategy.step(0)
            np.testing.assert_array_equal(model.phis.to_numpy(), phis0)
            np.testing.assert_array_equal(model.c.to_numpy(), c0)

    def test_gated_residual_stage_replaces_compute_phi_rate(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        """Defaults swap ``compute_phi_rate`` for the frozen-gate / lagged-prefactor stage; both
        flags off keep the model plan; a model without the hook is left untouched."""
        model = _build_kks(_kks_dict(), str(tmp_path / "gate"))
        s_default = ImplicitFDStrategy(model)
        assert s_default.frozen_gate and s_default.lagged_prefactor
        pre = s_default._step_plan.pre_advance
        assert pre[0].__name__ == "compute_primary_terms"
        assert pre[1].func.__name__ == "compute_phi_rate_implicit" and pre[1].args == (True, True)
        assert s_default._freeze_phi_gate is not None

        s_legacy = ImplicitFDStrategy(model, frozen_gate=False, lagged_prefactor=False)
        assert s_legacy._step_plan.pre_advance[1].__name__ == "compute_phi_rate"
        assert s_legacy._freeze_phi_gate is None

        fake = ImplicitFDStrategy(_FakeDiffusionModel((4, 4, 4), 0.5))
        assert fake._step_plan.pre_advance[1].__name__ == "compute_phi_rate"
        assert fake._freeze_phi_gate is None

    def test_factory_passes_the_phi_gate_options(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        model = _build_kks(_kks_dict(), str(tmp_path / "facgate"))
        cfg = types.SimpleNamespace(
            solver=SolverConfig(
                kind="implicit_fd", implicit={"phi_gate": "live", "lagged_prefactor": False}
            )
        )
        s = StrategyFactory.create(cfg, model)
        assert s.frozen_gate is False and s.lagged_prefactor is False
        cfg_default = types.SimpleNamespace(solver=SolverConfig(kind="implicit_fd"))
        s2 = StrategyFactory.create(cfg_default, model)
        assert s2.frozen_gate is True and s2.lagged_prefactor is True
        with pytest.raises(ValueError):
            ImplicitOptions(phi_gate="sometimes")

    def test_gated_residual_small_dt_parity(self, tmp_path: Any, taichi_initialized: Any) -> None:
        """At ``0.2 dt_cfl`` (no closed-gate cell arises) the frozen gate is bitwise the legacy
        residual and the lagged prefactor stays within 2e-6 of it; both stay within 1e-4 of explicit."""
        dt_small = 0.2 * float(_build_kks(_kks_dict(), str(tmp_path / "ref")).dt[None])
        n = 6

        def run(name: str, **flags) -> np.ndarray:
            m = _build_kks(_kks_dict(), str(tmp_path / name))
            m.dt[None] = dt_small
            if flags.get("explicit"):
                s = ExplicitFDStrategy(model=m)
            else:
                s = ImplicitFDStrategy(
                    m, newton_max_iter=20, krylov="gmres", newton_tol=1e-8, **flags
                )
            for i in range(n):
                sr = s.step(i)
                assert sr.linear_converged in (None, True)
            return m.phis.to_numpy().copy()

        phi_exp = run("exp", explicit=True)
        phi_legacy = run("legacy", frozen_gate=False, lagged_prefactor=False)
        phi_frozen = run("frozen", frozen_gate=True, lagged_prefactor=False)
        phi_default = run("default")
        np.testing.assert_array_equal(phi_frozen, phi_legacy)
        assert np.max(np.abs(phi_default - phi_legacy)) <= 2.0e-6
        assert np.max(np.abs(phi_default - phi_exp)) <= 1.0e-4
        assert np.max(np.abs(phi_legacy - phi_exp)) <= 1.0e-4

    def test_subcycled_option_replaces_compute_c_and_reports_substeps(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        """``concentration_update='subcycled'`` swaps ``compute_c`` for the stage, lifts the
        step limit to ``dt / n_sub <= dt_c`` and reports ``c_substeps``; ``explicit`` keeps
        the plan and the ``dt_c`` refusal; a model without a concentration is rejected."""
        from tipf.integrators import SubcycledConcentrationStage, SubcyclePolicy

        model = _build_kks(_kks_dict(), str(tmp_path / "sub"))
        dt_c = model.dt_c
        s_exp = ImplicitFDStrategy(model)
        assert s_exp.concentration_update == "explicit"
        assert s_exp._step_plan.post_advance[0].__name__ == "compute_c"
        assert s_exp.step(0).c_substeps is None
        model.dt[None] = 2.0 * dt_c
        with pytest.raises(ValueError, match="dt_c"):
            s_exp.step(1)

        model.dt[None] = 4.0 * dt_c
        s_sub = ImplicitFDStrategy(model, concentration_update="subcycled")
        assert isinstance(s_sub._step_plan.post_advance[0], SubcycledConcentrationStage)
        sr = s_sub.step(0)
        assert sr.c_substeps == 4
        assert np.isfinite(model.c.to_numpy()).all()

        # A fixed sub-step count that leaves dt / n_sub above dt_c is refused by the guard.
        s_fixed = ImplicitFDStrategy(
            model, concentration_update="subcycled", subcycle=SubcyclePolicy(substeps=2)
        )
        with pytest.raises(ValueError, match="dt_c"):
            s_fixed.step(0)

        with pytest.raises(ValueError, match="explicit concentration update"):
            ImplicitFDStrategy(
                _FakeDiffusionModel((4, 4, 4), 0.5), concentration_update="subcycled"
            )
        with pytest.raises(ValueError, match="concentration_update must be"):
            ImplicitFDStrategy(model, concentration_update="implicit")

    def test_linearly_implicit_option_solves_through_cg_without_a_dt_c_check(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        """``linearly_implicit`` swaps ``compute_c`` for the CG stage, steps at ``20 dt_c``
        without the #977 refusal, keeps every field finite, c in [0, 1] and the species mass to
        round-off, and reports the CG diagnostics; at ``0.2 dt_c`` its increment matches the
        explicit one to first order in ``dt``. At ``100 dt_c`` c leaves [0, 1] within a few
        steps (the lagged terms are not stable there) and the state check refuses the step."""
        from tipf.integrators import LinearlyImplicitConcentrationStage

        # The implicit increment solves (I + dt A) d = dt r while the explicit one is dt r, so
        # they differ by O(dt ||A||); first-order consistency: the gap ratio halves with dt.
        def increment_gap(frac: float) -> tuple[float, bool]:
            m_ref = _build_kks(_kks_dict(newton_tol=1e-12), str(tmp_path / f"ref{frac:g}"))
            m_lin = _build_kks(_kks_dict(newton_tol=1e-12), str(tmp_path / f"lin{frac:g}"))
            for m in (m_ref, m_lin):
                m.dt[None] = frac * m.dt_c
                m.compute_primary_terms()
                m.compute_phi_rate()
            c0 = m_ref.c.to_numpy().copy()
            m_ref.compute_c()
            stage = LinearlyImplicitConcentrationStage(m_lin, boundary_plan=m_lin.boundary)
            stage()
            d_exp = m_ref.c.to_numpy() - c0
            d_lin = m_lin.c.to_numpy() - c0
            assert np.abs(d_exp).max() > 0.0
            return float(np.abs(d_lin - d_exp).max() / np.abs(d_exp).max()), bool(
                stage.last.converged and stage.last.linear_iters >= 1
            )

        gap_02, ok_02 = increment_gap(0.2)
        gap_01, ok_01 = increment_gap(0.1)
        assert ok_02 and ok_01
        assert gap_02 <= 0.2, gap_02  # measured 7.5e-2 on the fixture
        assert 0.35 <= gap_01 / gap_02 <= 0.65, (gap_01, gap_02)  # first order in dt

        def linear_strategy(r: float) -> tuple[KKSModel, ImplicitFDStrategy]:
            m = _build_kks(_kks_dict(newton_tol=1e-10), str(tmp_path / f"r{r:g}"))
            m.dt[None] = r * m.dt_c
            s = ImplicitFDStrategy(
                m,
                newton_max_iter=40,
                newton_tol=1e-6,
                finite_diff_epsilon=1e-6,
                raise_on_nonconvergence=False,
                concentration_update="linearly_implicit",
            )
            return m, s

        m, s = linear_strategy(20.0)
        assert isinstance(s._step_plan.post_advance[0], LinearlyImplicitConcentrationStage)
        mass0 = float(m.c.to_numpy().sum())
        for i in range(5):
            sr = s.step(i)  # no dt_c refusal in this mode
            assert sr.c_substeps is None
            assert sr.c_linear_converged is True and sr.c_linear_iters >= 1
            assert sr.c_linear_residual is not None and sr.c_linear_residual >= 0.0
            for f in (m.c, m.c_i, m.phis, m.antitrapping_current):
                assert np.isfinite(f.to_numpy()).all()
            assert m.nonfinite_state_fields() == ()
        assert abs(float(m.c.to_numpy().sum()) - mass0) <= 1e-12 * abs(mass0)
        assert sr.c_linear_iters <= 60

        # Measured: c = -0.019 after step 4; before the range check the run went on, finite.
        m, s = linear_strategy(100.0)
        with pytest.raises(FloatingPointError, match=r"c outside \[0, 1\]"):
            for i in range(10):
                s.step(i)

    def test_linearly_implicit_stage_leaves_c_i_partitioned_at_the_new_c(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        """After the CG update ``c_i`` is the partition of ``(phis, c^{n+1})``, not of ``c^n``.

        The next step's phi residual seeds its per-cell partition Newton from ``c_i``; a seed
        left at ``c^n`` (a ``20 dt_c`` move) made the FD Jacobian of that residual noisy enough
        to fail the backward-Euler Newton line search (at step 458 of a long run).
        """
        from tipf.integrators import LinearlyImplicitConcentrationStage

        m = _build_kks(_kks_dict(newton_tol=1e-12), str(tmp_path / "rp"))
        m.dt[None] = 20.0 * m.dt_c
        m.compute_primary_terms()
        m.compute_phi_rate()
        c_i_n = m.c_i.to_numpy().copy()
        LinearlyImplicitConcentrationStage(m, boundary_plan=m.boundary)()
        c_i_stage = m.c_i.to_numpy().copy()
        m.repartition()
        c_i_root = m.c_i.to_numpy()
        moved = float(np.abs(c_i_root - c_i_n).max())
        assert moved > 1e-6, moved  # the update moves the partition (measured ~1e-3)
        np.testing.assert_allclose(c_i_stage, c_i_root, rtol=0.0, atol=1e-12)

    def test_concentration_update_schema_and_factory(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        from tipf.Sim_managers.config.schema import SubcycleOptions

        assert ImplicitOptions().concentration_update == "explicit"
        opts = ImplicitOptions(
            concentration_update="subcycled",
            subcycle={"substeps": 3, "safety": 0.5, "max_substeps": 64, "cut_factor": 4},
        )
        assert opts.subcycle.substeps == 3
        assert SubcycleOptions().substeps == "auto"
        with pytest.raises(ValueError):  # block under the wrong value
            ImplicitOptions(concentration_update="explicit", subcycle={"substeps": 2})
        with pytest.raises(ValueError):
            SubcycleOptions(substeps=0)
        with pytest.raises(ValueError):
            SubcycleOptions(cut_factor=1)
        with pytest.raises(ValueError):
            ImplicitOptions(concentration_update="implicit")
        lin = ImplicitOptions(
            concentration_update="linearly_implicit",
            concentration_linear={"tol": 1e-9, "maxiter": 50},
        )
        assert lin.concentration_linear.tol == 1e-9 and lin.concentration_linear.solver == "cg"
        with pytest.raises(ValueError):  # block under the wrong value
            ImplicitOptions(concentration_update="subcycled", concentration_linear={"maxiter": 5})
        with pytest.raises(ValueError):  # CG only
            ImplicitOptions(
                concentration_update="linearly_implicit", concentration_linear={"solver": "minres"}
            )

        model = _build_kks(_kks_dict(), str(tmp_path / "facsub"))
        cfg = types.SimpleNamespace(
            solver=SolverConfig(
                kind="implicit_fd",
                implicit={
                    "concentration_update": "subcycled",
                    "subcycle": {"substeps": "auto", "safety": 0.5, "max_substeps": 64},
                },
            )
        )
        s = StrategyFactory.create(cfg, model)
        assert s.concentration_update == "subcycled"
        assert s._c_stage.policy.safety == 0.5 and s._c_stage.policy.max_substeps == 64
        s_default = StrategyFactory.create(
            types.SimpleNamespace(solver=SolverConfig(kind="implicit_fd")), model
        )
        assert s_default.concentration_update == "explicit" and s_default._c_stage is None
        s_lin = StrategyFactory.create(
            types.SimpleNamespace(
                solver=SolverConfig(
                    kind="implicit_fd",
                    implicit={
                        "concentration_update": "linearly_implicit",
                        "concentration_linear": {"tol": 1e-9, "maxiter": 77},
                    },
                )
            ),
            model,
        )
        assert s_lin._c_linear is not None and s_lin._c_linear.options.maxiter == 77
        assert s_lin._c_linear.options.rtol == 1e-9

    def test_converged_super_cfl_step_is_valid(self, taichi_initialized: Any) -> None:
        """phi-limited diffusion at 50x CFL: implicit converges and stays bounded, explicit diverges.

        This is where the implicit-vs-explicit stability claim lives: phi is the only state,
        so the CFL limit is phi's own (KKS is bound by its explicit c update, issue #977).
        """
        dims = (8, 8, 8)
        D = 0.5
        cfl = 1.0 / (2 * 3 * D)  # dx^2 / (2*ndim*D), dx = 1
        dt_50 = 50.0 * cfl
        newton_tol = 1e-8

        model = _FakeDiffusionModel(dims, D)
        model.dt[None] = dt_50
        rng = np.random.default_rng(4)
        xs, ys, zs = np.indices(dims)
        # checkerboard (the most unstable-for-explicit grid mode) + noise
        phi0 = (((xs + ys + zs) % 2) * 2 - 1) * 0.5 + 0.2 * rng.standard_normal(dims)
        phi0 = phi0.astype(np.float64)
        model.phis.from_numpy(phi0[..., None])

        strat = ImplicitFDStrategy(model, newton_max_iter=20, krylov="gmres", newton_tol=newton_tol)
        e_prev = model.energy()
        amp_prev = float(np.max(np.abs(phi0)))
        for i in range(5):
            sr = strat.step(i)
            assert sr.linear_converged is True, f"super-CFL step {i} did not converge"
            assert strat.last_result.get("status") == "converged"
            assert sr.linear_residual is not None and sr.linear_residual < newton_tol
            e = model.energy()
            assert np.all(np.isfinite(model.phis.to_numpy()))
            assert e < e_prev, f"energy did not decrease at step {i}: {e} !< {e_prev}"
            e_prev = e
            # Backward Euler on diffusion obeys the discrete maximum principle.
            amp = float(np.max(np.abs(model.phis.to_numpy())))
            assert amp <= amp_prev * (1.0 + 1e-12), f"max|phi| grew at step {i}"
            amp_prev = amp

        # Explicit control through ExplicitFDStrategy on the same model and state: the
        # checkerboard amplification |1 - 12*D*dt| is ~99 per step at this dt.
        ctrl = _FakeDiffusionModel(dims, D)
        ctrl.dt[None] = dt_50
        ctrl.phis.from_numpy(phi0[..., None])
        s_ctrl = ExplicitFDStrategy(model=ctrl)
        blew_up = False
        for i in range(20):
            s_ctrl.step(i)
            arr = ctrl.phis.to_numpy()
            if not np.all(np.isfinite(arr)) or np.max(np.abs(arr)) > 1.0e6:
                blew_up = True
                break
        assert blew_up, "explicit forward-Euler should diverge at 50x the diffusion CFL"

    def test_raises_on_nonconvergence_when_configured(self, taichi_initialized: Any) -> None:
        dims = (6, 6, 6)
        model = _FakeDiffusionModel(dims, 0.5)
        model.dt[None] = 0.05
        model.phis.from_numpy(
            np.random.default_rng(3).standard_normal(dims).astype(np.float64)[..., None]
        )
        strat = ImplicitFDStrategy(
            model,
            newton_max_iter=1,
            krylov="gmres",
            newton_tol=1e-300,  # unreachable -> status != 'converged'
            raise_on_nonconvergence=True,
        )
        with pytest.raises(RuntimeError) as exc:
            strat.step(0)
        msg = str(exc.value)
        assert "INV-IMP-4" in msg and "did not converge" in msg
        # Diagnostics recorded even on the failing step.
        assert strat.last_result is not None and "status" in strat.last_result


class TestConcentrationGuard:
    """The explicit-c guards: dt above dt_c raises, a non-finite state raises at its step."""

    @staticmethod
    def _strategy(name: str, model: KKSModel) -> Any:
        if name == "explicit":
            return ExplicitFDStrategy(model=model)
        # A NaN residual fails the outer Newton; surface it through the state guard instead.
        return ImplicitFDStrategy(model, newton_max_iter=20, raise_on_nonconvergence=False)

    def test_dt_c_is_the_c_diffusion_limit_and_init_clamp_is_unchanged(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        """dt_c = dx^2 / (4 D_max) in 2-D; a too-large config time_step is clamped onto it."""
        model = _build_kks(_kks_dict(), str(tmp_path / "plain"))
        assert isinstance(model, ExplicitConcentrationModel)
        d_liq = 1.0e-10 * 1.0e-5 / (1.0e-9) ** 2  # D [m^2/s] * t_f / x_f^2
        assert model.dt_c == pytest.approx(1.0 / (4.0 * d_liq), rel=1e-12)
        assert float(model.dt[None]) <= model.dt_c

        d = _kks_dict()
        d["time_step"] = 1.0e-3  # 4000x dt_c in model units; phi limits stay larger here
        clamped = _build_kks(d, str(tmp_path / "clamped"))
        assert float(clamped.dt[None]) == clamped.dt_c
        ExplicitFDStrategy(model=clamped).step(0)  # dt == dt_c is allowed
        _assert_kks_state_finite(clamped, "clamped step 0")

    @pytest.mark.parametrize("name", ["explicit", "implicit"])
    def test_hand_set_dt_above_dt_c_raises(
        self, tmp_path: Any, taichi_initialized: Any, name: str
    ) -> None:
        model = _build_kks(_kks_dict(), str(tmp_path / name))
        strategy = self._strategy(name, model)
        strategy.step(0)  # the model's own dt passes
        model.dt[None] = 2.0 * model.dt_c
        with pytest.raises(ValueError) as exc:
            strategy.step(1)
        msg = str(exc.value)
        assert "the KKS concentration update is explicit; dt must be <= dt_c" in msg
        assert f"{model.dt_c:.6g}" in msg and "issue #977" in msg

    @pytest.mark.parametrize("name", ["explicit", "implicit"])
    def test_injected_nan_in_c_raises_at_that_step(
        self, tmp_path: Any, taichi_initialized: Any, name: str
    ) -> None:
        model = _build_kks(_kks_dict(), str(tmp_path / name))
        strategy = self._strategy(name, model)
        for i in range(2):
            strategy.step(i)
        assert model.nonfinite_state_fields() == ()

        c = model.c.to_numpy()
        c[5, 3, 0] = np.nan
        model.c.from_numpy(c)
        assert model.nonfinite_state_fields() == ("c",)
        with pytest.raises(FloatingPointError) as exc:
            strategy.step(2)
        msg = str(exc.value)
        assert " step 2: non-finite " in msg and "issue #977" in msg
        assert "c" in msg.split("in step order: ")[1]

    def test_scan_names_each_field_in_step_order(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        model = _build_kks(_kks_dict(), str(tmp_path / "scan"))
        assert model.nonfinite_state_fields() == ()
        at = model.antitrapping_current.to_numpy()
        at[0, 0, 0, 1] = np.inf
        model.antitrapping_current.from_numpy(at)
        c_i = model.c_i.to_numpy()
        c_i[
            (1, 1, 2) + (0,) * (c_i.ndim - 3)
        ] = -np.inf  # a (3, 1) matrix may come back as a vector
        model.c_i.from_numpy(c_i)
        assert model.nonfinite_state_fields() == ("c_i", "antitrapping_current")


class TestStrategyFactoryAndImexFD:
    """Strategy factory resolution and the thin ``imex_fd`` strategy."""

    @staticmethod
    def _cfg(solver: SolverConfig) -> Any:
        return types.SimpleNamespace(solver=solver)

    def test_factory_resolves_explicit_and_implicit_kinds(
        self, tmp_path: Any, taichi_initialized: Any
    ) -> None:
        model = _build_kks(_kks_dict(), str(tmp_path / "fac"))

        s_exp = StrategyFactory.create(self._cfg(SolverConfig(kind="explicit_fd")), model)
        assert isinstance(s_exp, ExplicitFDStrategy)

        s_imp = StrategyFactory.create(
            self._cfg(
                SolverConfig(kind="implicit_fd", implicit={"newton_max_iter": 5, "krylov": "gmres"})
            ),
            model,
        )
        assert isinstance(s_imp, ImplicitFDStrategy)

    def test_imex_fd_strategy_runnable_periodic_smoke(
        self, taichi_initialized: Any, bound_scalar_plan: Any
    ) -> None:
        """``imex_fd`` folds each IMEX solve into a StepResult with linear diagnostics."""
        dims = (16, 16)
        bound, phi = bound_scalar_plan(dims, "periodic")
        phi.from_numpy(np.random.default_rng(1).standard_normal(dims).astype(np.float64))

        strat = ImexFDStrategy(
            state=phi,
            dims=dims,
            dx=1.0,
            dt=5.0,  # 50x-scale step; the implicit stiff substep stays stable
            stiff_coeff=1.0,
            boundary_plan=bound,
            rate_callback=None,  # pure implicit diffusion smoke
            linear="minres",
            tol=1e-10,
        )
        for i in range(4):
            sr = strat.step(i)
            assert isinstance(sr, StepResult)
            assert sr.dt == 5.0
            assert sr.t == pytest.approx((i + 1) * 5.0)
            assert sr.linear_converged is True
            assert sr.linear_iters is not None and sr.linear_iters >= 1
            assert sr.linear_residual is not None and sr.linear_residual >= 0.0
        assert np.all(np.isfinite(phi.to_numpy()))

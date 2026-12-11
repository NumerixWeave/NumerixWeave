"""Dedicated linear-elastic displacement J-FFT mechanics sub-solver."""

from __future__ import annotations

from typing import Any

import numpy as np
import taichi as ti

from tifft.Operators.DisplacementElastic import DisplacementElasticJFFT
from tifft.PreCond.Eps_hom import HomogeneousElasticGreenPreconditioner
from tifft.PreCond.Eps_hom_damage import DamageAwareJFFTPreconditioner
from tisolvers.linear import CGPCGSolver
from tisolvers.utils.snode_trees import finalize_tree


class LinearElasticJFFTSubSolver:
    """Displacement J-FFT mechanics at frozen damage; owns only ``u`` and the total macro strain."""

    def __init__(
        self,
        *,
        bridge: Any,
        solver_bundle: Any,
        mechanical_config: Any,
        layout: Any,
        fft_backend: Any,
        damage_enabled: bool,
    ) -> None:
        solver = solver_bundle.solver
        if not isinstance(solver, CGPCGSolver):
            raise TypeError(
                "LinearElasticJFFTSubSolver requires tisolvers.CGPCGSolver; "
                f"got {type(solver).__name__}."
            )
        if layout.kind != "vector" or int(layout.vec_dim) != 3:
            raise ValueError(
                "LinearElasticJFFTSubSolver requires Layout(kind='vector', vec_dim=3)."
            )

        self.bridge = bridge
        self.sim_data = bridge.sim_data
        self.solver_bundle = solver_bundle
        self.solver = solver
        self.config = mechanical_config
        self.layout = layout
        self.damage_enabled = bool(damage_enabled)
        self.total_macro_strain = np.zeros((3, 3), dtype=np.float64)

        self.u = ti.Vector.field(3, dtype=self.sim_data.default_fp, name="jfft_u")
        self.rhs = ti.Vector.field(3, dtype=self.sim_data.default_fp, name="jfft_rhs")
        self.residual = ti.Vector.field(
            3, dtype=self.sim_data.default_fp, name="jfft_true_residual"
        )
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, tuple(int(v) for v in self.sim_data.dims)).place(
            self.u, self.rhs, self.residual
        )
        self._state_snode = finalize_tree(builder)
        self.u.fill(0.0)
        self.rhs.fill(0.0)
        self.residual.fill(0.0)

        self.operator = DisplacementElasticJFFT.from_sim_data(
            self.sim_data,
            fft_backend=fft_backend,
            dtype=self.sim_data.default_fp,
        )
        self.solver.set_operator(self.operator.apply)

        self.green: HomogeneousElasticGreenPreconditioner | None = None
        self.preconditioner: (
            HomogeneousElasticGreenPreconditioner | DamageAwareJFFTPreconditioner | None
        ) = None
        choice = mechanical_config.preconditioner
        if choice in {"green", "green_jacobi"}:
            self.green = HomogeneousElasticGreenPreconditioner.from_operator(
                layout=layout,
                operator=self.operator,
                reference_mode="intact_mean",
                relative_regularization=1.0e-12,
            )
            self.preconditioner = self.green
        if choice == "green_jacobi":
            assert self.green is not None
            self.preconditioner = DamageAwareJFFTPreconditioner(
                layout=layout,
                operator=self.operator,
                green=self.green,
                diag_floor_relative=1.0e-12,
                strict_positive=True,
            )
        elif choice not in {"none", "green"}:
            raise ValueError(
                f"unsupported displacement_jfft preconditioner {choice!r}; "
                "expected 'none', 'green', or 'green_jacobi'."
            )

        self._transaction_snapshot: tuple[np.ndarray, np.ndarray] | None = None
        self.last_diagnostics: dict[str, Any] = {}

    def enable_field_path(self):
        self.operator.enable_field_stencil()
        if self.green is not None:
            self.green.enable_field_fft()
        if isinstance(self.preconditioner, DamageAwareJFFTPreconditioner):
            self.preconditioner.enable_field_path()

    def close_field_path(self):
        try:
            if isinstance(self.preconditioner, DamageAwareJFFTPreconditioner):
                self.preconditioner.close_field_path()
        finally:
            try:
                if self.green is not None:
                    self.green.close_field_fft()
            finally:
                self.operator.close_field_stencil()

    def _snapshot_owned_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.total_macro_strain.copy(), np.asarray(self.u.to_numpy()).copy()

    def _restore_owned_state(self, snapshot: tuple[np.ndarray, np.ndarray]) -> None:
        macro, displacement = snapshot
        self.total_macro_strain[...] = macro
        self.u.from_numpy(displacement)
        ti.sync()

    def begin_load_step_transaction(self) -> None:
        """Open the bridge transaction and snapshot J-FFT-owned state."""
        if self._transaction_snapshot is not None:
            raise RuntimeError("a J-FFT load-step transaction is already active")
        self.bridge.begin_load_step_transaction()
        try:
            self._transaction_snapshot = self._snapshot_owned_state()
        except BaseException:
            self.bridge.rollback_load_step_transaction()
            raise

    def rollback_load_step_transaction(self) -> None:
        snapshot = self._transaction_snapshot
        if snapshot is None:
            raise RuntimeError("no active J-FFT load-step transaction")
        try:
            self.bridge.rollback_load_step_transaction()
        finally:
            self._restore_owned_state(snapshot)
            self._transaction_snapshot = None

    def commit_load_step_transaction(self) -> None:
        """Commit the bridge transaction and retain the accepted warm start."""
        snapshot = self._transaction_snapshot
        if snapshot is None:
            raise RuntimeError("no active J-FFT load-step transaction")
        try:
            self.bridge.commit_load_step_transaction()
        except BaseException:
            self._restore_owned_state(snapshot)
            self._transaction_snapshot = None
            raise
        self._transaction_snapshot = None

    def mech_step(self, step_idx: int, macro_increment: np.ndarray, dt: float) -> dict:
        """Advance the total macro strain, then equilibrate at frozen damage."""
        del dt
        local_snapshot = (
            self._snapshot_owned_state() if self._transaction_snapshot is None else None
        )
        try:
            increment = np.asarray(macro_increment, dtype=np.float64)
            if increment.shape != (3, 3) or not np.all(np.isfinite(increment)):
                raise ValueError(
                    "displacement_jfft macro increment must be a finite 3x3 tensor; "
                    f"got shape={increment.shape}."
                )
            self.total_macro_strain += 0.5 * (increment + increment.T)
            diagnostics = self._solve_frozen_damage(step_idx)
        except BaseException:
            if local_snapshot is not None:
                self._restore_owned_state(local_snapshot)
            raise
        if not diagnostics["converged"] and local_snapshot is not None:
            self._restore_owned_state(local_snapshot)
        return diagnostics

    def mech_reequilibrate(self, step_idx: int, dt: float) -> dict:
        """Equilibrate at the current fixed macro strain after damage changed."""
        del dt
        local_snapshot = (
            self._snapshot_owned_state() if self._transaction_snapshot is None else None
        )
        try:
            diagnostics = self._solve_frozen_damage(step_idx)
        except BaseException:
            if local_snapshot is not None:
                self._restore_owned_state(local_snapshot)
            raise
        if not diagnostics["converged"] and local_snapshot is not None:
            self._restore_owned_state(local_snapshot)
        return diagnostics

    def _solve_frozen_damage(self, step_idx: int) -> dict:
        self.operator.refresh_damage_from_sim_data(self.sim_data)
        if isinstance(self.preconditioner, DamageAwareJFFTPreconditioner):
            self.preconditioner.assemble()

        self.operator.rhs_from_macro_strain(self.rhs, self.total_macro_strain)
        self.solver.recompute_residual(self.residual, self.rhs, self.u)
        initial_residual = self.solver.norm2(self.residual, _label="jfft:initial_true_residual")
        rhs_norm = self.solver.norm2(self.rhs, _label="jfft:rhs_norm")

        rtol = float(self.config.rtol)
        if self.config.atol is None:
            precision = (
                np.finfo(np.float64).eps
                if self.sim_data.default_fp is ti.f64
                else np.finfo(np.float32).eps
            )
            atol = 100.0 * precision * max(rhs_norm, 1.0)
        else:
            atol = float(self.config.atol)

        info, iterations, recursive_residual = self.solver.solve(
            self.rhs,
            self.u,
            rtol=rtol,
            atol=atol,
            maxiter=int(self.config.krylov_maxiter),
            precond=self.preconditioner,
        )

        self.solver.recompute_residual(self.residual, self.rhs, self.u)
        true_residual = self.solver.norm2(self.residual, _label="jfft:final_true_residual")
        threshold = max(atol, rtol * max(initial_residual, rhs_norm, 1.0))
        converged = int(info) == 0 and true_residual <= threshold

        diagnostics: dict[str, Any] = {
            "converged": converged,
            "formulation": "displacement_jfft",
            "preconditioner": self.config.preconditioner,
            "newton_iterations": 0,
            "krylov_info": int(info),
            "krylov_iterations": int(iterations),
            "initial_true_residual": float(initial_residual),
            "recursive_residual": float(recursive_residual),
            "true_residual": float(true_residual),
            "residual_threshold": float(threshold),
            "rhs_norm": float(rhs_norm),
            "rtol": rtol,
            "atol": atol,
            "macro_strain_norm": float(np.linalg.norm(self.total_macro_strain)),
            "step": int(step_idx),
            "operator": self.operator.stats(),
        }
        if self.preconditioner is not None:
            diagnostics["preconditioner_stats"] = self.preconditioner.stats()
        self.last_diagnostics = diagnostics

        if int(info) == 2:
            raise RuntimeError(
                "displacement_jfft CG/PCG lost positive definiteness "
                f"(info=2, iterations={iterations}, true_residual={true_residual:.6e}); "
                "this is a correctness failure for the frozen-damage elastic operator."
            )
        if not converged:
            return diagnostics

        self.operator.commit_to_sim_data(self.sim_data, self.u, self.total_macro_strain)
        if self.damage_enabled:
            self.bridge.update_history_for_domain()
        return diagnostics


__all__ = ["LinearElasticJFFTSubSolver"]

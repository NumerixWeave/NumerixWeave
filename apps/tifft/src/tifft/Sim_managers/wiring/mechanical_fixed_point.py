"""Reference-medium fixed-point map ``F(x) = x - omega Gamma0 R_m(x)`` of the Galerkin-FFT residual.

``x`` is ``SimData.strain`` (unsymmetrised compatible gradient, mean = macro strain);
``R_m = G:sigma(x)`` with ``SimData.Mech_RHS`` storing ``b_mech = -R_m``; ``Gamma0`` is the
reference Green operator (exact inverse of ``G C G`` when ``C == C_ref``), with the
isotropic reference frozen per subproblem. Convergence uses the true residual
``||R_m|| / max(||sigma||, scale_floor)``, never the preconditioned increment.
"""

# No ``from __future__ import annotations``: Taichi kernels below.

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import taichi as ti

from tisolvers.nonlinear.safeguarded_anderson import FixedPointEvaluation

from .reference_green import ReferenceGreenPreconditioner

__all__ = ["MechanicalFixedPointMap"]


@ti.data_oriented
class MechanicalFixedPointMap:
    """``F(x) = x - omega Gamma0 R_m(x)`` on a small-strain, non-plastic :class:`SimDataBridge`.

    Args:
        tolerance: Converged iff ``||R_m|| <= tolerance * max(||sigma||, scale_floor)`` and
            the state is admissible.
        local_check: Optional ``() -> (ok, details)`` local-solve validity check run after
            every evaluation.
        reference_poisson: Forwarded to :class:`ReferenceGreenPreconditioner` (``None`` = derived).
    """

    def __init__(
        self,
        bridge,
        *,
        tolerance: float,
        scale_floor: float = 0.0,
        local_check: Callable[[], tuple[bool, dict]] | None = None,
        reference_poisson: float | None = None,
    ):
        sd = bridge.sim_data
        manager = bridge.sim_manager
        if getattr(bridge, "_formulation", "small_strain") != "small_strain":
            raise ValueError("MechanicalFixedPointMap supports the small-strain formulation only")
        if getattr(sd, "has_plastic_small_strain", False) or getattr(
            sd, "has_plastic_finite_strain", False
        ):
            raise ValueError(
                "MechanicalFixedPointMap refuses bulk plasticity: its return map commits "
                "history on a converged step, which this map never performs"
            )
        if not (math.isfinite(tolerance) and tolerance > 0.0):
            raise ValueError(f"tolerance must be finite and > 0; got {tolerance!r}")
        self.bridge = bridge
        self.sd = sd
        self.manager = manager
        self.tolerance = float(tolerance)
        self.scale_floor = float(scale_floor)
        self.local_check = local_check
        self.gamma0 = ReferenceGreenPreconditioner(sd, poisson=reference_poisson)
        self.x = sd.strain
        self._reference_ready = False
        self._last: FixedPointEvaluation | None = None
        self._active = False
        self._begun_with_increment = None
        self.work = self._new_work()

    @staticmethod
    def _new_work() -> dict:
        return {
            "subproblems": 0,
            "residual_evaluations": 0,
            "reference_actions": 0,
            "reference_setups": 0,
            "reference_setup_operator_applications": 0,
            "local_solves": 0,
            "local_nonconverged_voxels": 0,
            "residual_seconds": 0.0,
            "reference_seconds": 0.0,
            "setup_seconds": 0.0,
        }

    def begin(self, applied_strain: np.ndarray, dt: float) -> None:
        """Open one frozen-damage subproblem: apply the macro increment, snapshot, mark reference
        stale.
        """
        sd, manager = self.sd, self.manager
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be finite and > 0; got {dt!r}")
        applied = np.asarray(applied_strain, dtype=np.float64)
        sd.set_time_increment(float(dt))
        manager._copy_matrix_field(manager._strain_step_start, sd.strain)
        if sd.staggered:
            manager._copy_matrix_field(manager._strain_nr_step_start, sd.strain_nr)
        if float(np.linalg.norm(applied)) > 0.0:
            manager._apply_macro_strain(applied)
        ti.sync()
        self.open_in_place()
        self._begun_with_increment = applied.copy()
        # The Schur/monolithic sensitivity adapter keys on this generation tag.
        self.bridge._mech_generation = int(getattr(self.bridge, "_mech_generation", 0)) + 1

    def open_in_place(self) -> None:
        """Open a subproblem whose macro increment the caller has already applied.

        ``SimManager.step`` snapshots the strain and applies the increment itself, then calls
        :meth:`solve_in_step`; :meth:`begin` does both for callers that drive the map directly.
        """
        self._reference_ready = False
        self._last = None
        self._active = True
        self._begun_with_increment = None
        self.work["subproblems"] += 1

    def solve_in_step(self, solver) -> dict:
        """Solve the subproblem opened by ``SimManager.step`` and return its diagnostics.

        ``solver`` is a tisolvers ``SafeguardedAndersonFixedPoint``. The caller restores the
        pre-step strain on failure and refreshes derived state on success, so this method does
        neither. The full Anderson record is attached under ``"fixed_point"``.
        """
        self.open_in_place()
        try:
            result = solver.solve(self).as_dict()
        finally:
            self._active = False
        diag = self.diagnostics(result)
        diag["fixed_point"] = result
        return diag

    def diagnostics(self, result: dict) -> dict:
        """Mechanical diagnostics in the ``SimManager._record_mechanical_diagnostics`` layout."""
        last = self._last
        converged = bool(result.get("converged", False))
        scale = float("nan") if last is None else float(last.details["normalization_scale"])
        norm = float("nan") if last is None else float(last.residual_norm)
        return {
            "converged": converged,
            "status": str(result.get("status", "unknown")),
            "mechanical_mode": "anderson_reference_fixed_point",
            "operator_applications": 0,
            "krylov_iterations": 0,
            "newton_iterations": 0,
            "krylov_info": 0 if converged else 1,
            "initial_true_residual": float((result.get("residual_history") or [float("nan")])[0]),
            "final_true_residual": norm,
            "relative_true_residual": float("nan"),
            "residual_threshold": self.tolerance * scale,
            "residual_reference_scale": scale,
            "residual_reference_source": "max(stress_l2, scale_floor)",
        }

    def evaluate(self) -> FixedPointEvaluation:
        """Fresh ``R_m`` at the current ``x`` (and its admissibility)."""
        sd, manager = self.sd, self.manager
        t0 = time.perf_counter()
        before = self._local_counters()
        if hasattr(sd, "local_constitutive_failed"):
            sd.local_constitutive_failed[None] = 0
        if sd.staggered:
            manager._sync_staggered_state()
            ti.sync()
        sd.Mech_RHS(capture_stress_norm=True)
        ti.sync()
        norm = float(manager._field_norm(sd.b_mech))
        stress_l2 = float(getattr(sd, "_last_mechanical_stress_l2", float("nan")))
        after = self._local_counters()
        local_failed = (
            int(sd.local_constitutive_failed[None])
            if hasattr(sd, "local_constitutive_failed")
            else 0
        )
        nonconv = max(after["nonconverged_voxels"] - before["nonconverged_voxels"], 0)
        self.work["local_solves"] += max(after["local_solves"] - before["local_solves"], 0)
        self.work["local_nonconverged_voxels"] += nonconv
        extra_ok, extra = (True, {}) if self.local_check is None else self.local_check()
        scale = max(stress_l2, self.scale_floor) if math.isfinite(stress_l2) else float("nan")
        normalized = norm / scale if (math.isfinite(scale) and scale > 0.0) else float("inf")
        finite = bool(math.isfinite(norm) and math.isfinite(stress_l2))
        admissible = bool(finite and local_failed == 0 and nonconv == 0 and extra_ok)
        converged = bool(admissible and normalized <= self.tolerance)
        self.work["residual_evaluations"] += 1
        self.work["residual_seconds"] += time.perf_counter() - t0
        ev = FixedPointEvaluation(
            residual_norm=norm,
            converged=converged,
            admissible=admissible,
            details={
                "normalized_residual": normalized,
                "normalization_scale": scale,
                "stress_l2": stress_l2,
                "tolerance": self.tolerance,
                "local_constitutive_failed": local_failed,
                "local_nonconverged_voxels": int(nonconv),
                **extra,
            },
        )
        self._last = ev
        return ev

    def increment(self, out, omega: float) -> None:
        """``out = -omega Gamma0 R_m(x) = omega Gamma0 b_mech`` for the last evaluation."""
        if self._last is None:
            raise RuntimeError("increment() before evaluate(): no residual to precondition")
        if not self._reference_ready:
            self._assemble_reference()
        t0 = time.perf_counter()
        self.gamma0.apply(out, self.sd.b_mech)
        if float(omega) != 1.0:
            self._scale(out, float(omega))
        ti.sync()
        self.work["reference_actions"] += 1
        self.work["reference_seconds"] += time.perf_counter() - t0

    def finish(self, result: dict, *, refresh_history: bool = True) -> dict:
        """Close the subproblem: record and refresh on convergence, restore on failure."""
        if not self._active:
            raise RuntimeError("finish() without begin()")
        self._active = False
        diag = self.diagnostics(result)
        converged = diag["converged"]
        if not converged:
            self.manager._restore_step_iterate()
            self.manager._record_mechanical_diagnostics(diag)
            return diag
        self.manager._record_mechanical_diagnostics(diag)
        self.bridge.refresh_converged_small_strain_state(refresh_history=refresh_history)
        return diag

    def abort(self) -> None:
        """Restore the pre-step iterate without recording a solve."""
        if self._active:
            self.manager._restore_step_iterate()
            self._active = False

    def refresh_at_current_state(self, *, refresh_history: bool = True) -> FixedPointEvaluation:
        """Re-evaluate the constitutive response at the current ``x`` (no solve); residual is
        diagnostic.
        """
        ev = self.evaluate()
        self.bridge.refresh_converged_small_strain_state(refresh_history=refresh_history)
        return ev

    def inventory(self) -> dict:
        return {
            "map": "F(x) = x - omega * Gamma0 R_m(x) = x + omega * Gamma0 b_mech",
            "unknown": "SimData.strain (compatible displacement gradient; mean = macro strain)",
            "residual": "R_m = G:sigma(x) (SimData.Mech_RHS stores b_mech = -R_m)",
            "preconditioner": (
                "ReferenceGreenPreconditioner (Gamma0), isotropic reference derived from the "
                "volume-mean tangent at each subproblem's initial state, frozen within it"
            ),
            "reference_lame": None if self.gamma0.lame is None else list(self.gamma0.lame),
            "tolerance": self.tolerance,
            "scale_floor": self.scale_floor,
            "norm": "Frobenius L2 over the lattice (SimManager._field_norm)",
        }

    def _assemble_reference(self) -> None:
        t0 = time.perf_counter()
        spent = {"n": 0}

        def hook(n):
            spent["n"] += int(n)

        self.gamma0._assemble_hook = hook
        self.gamma0.assemble()
        self._reference_ready = True
        self.work["reference_setups"] += 1
        self.work["reference_setup_operator_applications"] += spent["n"]
        self.work["setup_seconds"] += time.perf_counter() - t0

    def _local_counters(self) -> dict[str, int]:
        diag_fn = getattr(self.sd, "local_czm_diagnostics", None)
        if diag_fn is None or getattr(self.sd, "domain_manager", None) is None:
            return {"local_solves": 0, "nonconverged_voxels": 0}
        try:
            diag = diag_fn
            diag = diag() if callable(diag) else diag
        except Exception:  # pragma: no cover - a bridge without local records
            return {"local_solves": 0, "nonconverged_voxels": 0}
        return {
            "local_solves": int(diag.get("local_solves", 0)),
            "nonconverged_voxels": int(diag.get("nonconverged_voxels", 0)),
        }

    @ti.kernel
    def _scale(self, out: ti.template(), a: float):
        for I in ti.grouped(out):
            out[I] = a * out[I]


def work_delta(after: dict, before: dict) -> dict[str, Any]:
    """Per-subproblem work from two snapshots of :attr:`MechanicalFixedPointMap.work`."""
    return {k: after[k] - before.get(k, 0) for k in after}

"""Hybrid constrained damage solver: FISTA warmup, then PDAS+CG refinement.

Entry point: :class:`HybridDamageSolver`; ``create_*_solver`` are thin factories.
"""

import time
from typing import Any

import taichi as ti

from ..utils.collective import resolve_reductions
from .base import DamageLayout
from .fista import FISTASolver
from .pdas_cg import PDASCGSolver


@ti.data_oriented
class HybridDamageSolver:
    """FISTA warmup followed by PDAS+CG refinement on a shared operator and RHS."""

    def __init__(
        self,
        layout: DamageLayout,
        dtype=ti.f32,
        reduction_mode: str = "kahan",
        name: str = "Hybrid(FISTA+PDAS)",
        *,
        reductions=None,
    ):
        # Not routed: a provider spanning more than one rank is refused here.
        self.reductions = resolve_reductions(reductions, solver=type(self).__name__, routed=False)
        self.layout = layout
        self.dtype = dtype
        self.reduction_mode = reduction_mode
        self.name = name

        self.fista = FISTASolver(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=f"{name}_FISTA",
        )

        self.pdas = PDASCGSolver(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=f"{name}_PDAS",
        )

        self.fista.finalize()
        self.pdas.finalize()

        self.diagnostics = {
            "converged": False,
            "fista_iterations": 0,
            "pdas_iterations": 0,
            "total_cg_iterations": 0,
            "residual_norm": 0.0,
            "constraint_violations": 0,
            "wall_time": 0.0,
            "fista_time": 0.0,
            "pdas_time": 0.0,
            "lipschitz_clamped": False,
        }

    def set_operator(self, apply_A):
        """Set the matrix-free operator on both stages."""
        self.fista.set_operator(apply_A)
        self.pdas.set_operator(apply_A)

    def set_rhs(self, rhs):
        """Set the RHS on both stages."""
        self.fista.set_rhs(rhs)
        self.pdas.set_rhs(rhs)

    def solve(
        self,
        d: ti.template(),
        d_old: ti.template(),
        fista_iters: int = 50,
        fista_lipschitz: float | None = None,
        pdas_max_iter: int = 20,
        pdas_tol: float = 1e-6,
        cg_max_iter: int = 100,
        cg_tol: float = 1e-8,
        ub_scalar: float = 1.0,
        verbose: int = 1,
        skip_fista: bool = False,
        skip_pdas: bool = False,
        atol_state: float | None = None,
        inner_atol: float | None = None,
        stop_units: str = "step",
    ) -> dict[str, Any]:
        """Solve in place: FISTA warmup, then PDAS+CG unless FISTA already met the tolerance.

        Args:
            d_old: lower bound (irreversibility).
            fista_lipschitz: Lipschitz constant; estimated when None.
            cg_tol: relative CG tolerance per PDAS step.
            verbose: 0 silent, 1 summary, 2 detailed.
            atol_state: gradient-unit state-aware tolerance for BOTH stages; the
                skip-PDAS decision then uses it instead of ``pdas_tol``.
            inner_atol: absolute floor of the PDAS masked CG.
            stop_units: FISTA stop units, ``"step"`` or ``"gradient"``.
        """
        t_start = time.time()
        # Per-solve counts start at zero: a stage this solve skips must not report the
        # iterations of an earlier solve.
        self.diagnostics.update(
            fista_iterations=0,
            pdas_iterations=0,
            total_cg_iterations=0,
            fista_time=0.0,
            pdas_time=0.0,
            lipschitz_clamped=False,
        )

        if not skip_fista:
            if verbose >= 1:
                print(f"\n{'=' * 60}")
                print(f"[{self.name}] Phase 1: FISTA Warmup ({fista_iters} iterations)")
                print(f"{'=' * 60}")

            t_fista_start = time.time()
            fista_result = self.fista.solve_warmup(
                d,
                d_old,
                max_iter=fista_iters,
                lipschitz=fista_lipschitz,
                ub_scalar=ub_scalar,
                verbose=verbose,
                atol_state=atol_state,
                stop_units=stop_units,
            )
            t_fista_end = time.time()

            if verbose >= 1:
                print(
                    f"[{self.name}] FISTA warmup: "
                    f"iters={fista_result['iterations']}, "
                    f"pg_norm={fista_result['residual_norm']:.3e}, "
                    f"time={t_fista_end - t_fista_start:.3f}s"
                )

            self.diagnostics["fista_iterations"] = fista_result["iterations"]
            self.diagnostics["fista_time"] = t_fista_end - t_fista_start
            self.diagnostics["lipschitz_clamped"] = self.diagnostics[
                "lipschitz_clamped"
            ] or fista_result.get("lipschitz_clamped", False)

            fista_metric = fista_result["residual_norm"]
            fista_thresh = pdas_tol
            if atol_state is not None:
                fista_metric = float(fista_result.get("state_residual", float("inf")))
                fista_thresh = atol_state
            if fista_metric < fista_thresh and not skip_pdas:
                if verbose >= 1:
                    print(f"[{self.name}] FISTA converged tightly, skipping PDAS refinement")
                skip_pdas = True

        if not skip_pdas:
            if verbose >= 1:
                print(f"\n{'=' * 60}")
                print(f"[{self.name}] Phase 2: PDAS+CG Refinement (tol={pdas_tol:.1e})")
                print(f"{'=' * 60}")

            t_pdas_start = time.time()
            pdas_result = self.pdas.solve(
                d,
                d_old,
                max_pdas_iter=pdas_max_iter,
                max_cg_iter=cg_max_iter,
                tol_pdas=pdas_tol,
                tol_cg=cg_tol,
                ub_scalar=ub_scalar,
                verbose=verbose,
                atol_state=atol_state,
                inner_atol=inner_atol,
            )
            t_pdas_end = time.time()

            if verbose >= 1:
                print(
                    f"[{self.name}] PDAS refinement: "
                    f"pdas_iters={pdas_result['iterations']}, "
                    f"cg_iters={pdas_result.get('total_cg_iterations', 0)}, "
                    f"res={pdas_result['residual_norm']:.3e}, "
                    f"time={t_pdas_end - t_pdas_start:.3f}s"
                )

            self.diagnostics["pdas_iterations"] = pdas_result["iterations"]
            self.diagnostics["total_cg_iterations"] = pdas_result.get("total_cg_iterations", 0)
            self.diagnostics["pdas_time"] = t_pdas_end - t_pdas_start
            self.diagnostics["converged"] = pdas_result["converged"]
            self.diagnostics["residual_norm"] = pdas_result["residual_norm"]
            self.diagnostics["constraint_violations"] = pdas_result["constraint_violations"]
        else:
            self.diagnostics["converged"] = fista_result.get("converged", False)
            self.diagnostics["residual_norm"] = fista_result.get("residual_norm", 0.0)
            self.diagnostics["constraint_violations"] = fista_result.get("constraint_violations", 0)

        t_end = time.time()
        self.diagnostics["wall_time"] = t_end - t_start

        if verbose >= 1:
            print(f"\n{'=' * 60}")
            print(f"[{self.name}] Hybrid solve complete:")
            print(f"  Total time: {self.diagnostics['wall_time']:.3f}s")
            print(
                f"  FISTA: {self.diagnostics['fista_iterations']} iters, "
                f"{self.diagnostics['fista_time']:.3f}s"
            )
            if not skip_pdas:
                print(
                    f"  PDAS: {self.diagnostics['pdas_iterations']} iters, "
                    f"{self.diagnostics['total_cg_iterations']} CG iters, "
                    f"{self.diagnostics['pdas_time']:.3f}s"
                )
            print(f"  Final residual: {self.diagnostics['residual_norm']:.3e}")
            print(f"  Converged: {self.diagnostics['converged']}")
            print(f"{'=' * 60}\n")

        return self.diagnostics.copy()

    def get_diagnostics(self) -> dict[str, Any]:
        """Copy of the diagnostics."""
        return self.diagnostics.copy()


def create_fista_solver(layout: DamageLayout, **kwargs) -> FISTASolver:
    """Construct a :class:`FISTASolver`."""
    return FISTASolver(layout, **kwargs)


def create_pdas_solver(layout: DamageLayout, **kwargs) -> PDASCGSolver:
    """Construct a :class:`PDASCGSolver`."""
    return PDASCGSolver(layout, **kwargs)


def create_hybrid_solver(layout: DamageLayout, **kwargs) -> HybridDamageSolver:
    """Construct a :class:`HybridDamageSolver`."""
    return HybridDamageSolver(layout, **kwargs)

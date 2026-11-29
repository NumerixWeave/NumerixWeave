"""Host-side diagnostics for the constrained damage solvers.

Entry points: :class:`ConvergenceMonitor`, :class:`KKTChecker`,
:class:`ActiveSetAnalyzer`, :func:`print_solver_diagnostics`, :func:`compare_solvers`.
Only scalar layouts are classified by the KKT / active-set kernels.
"""

import time
from typing import Any

import taichi as ti


class ConvergenceMonitor:
    """Record per-iteration residual, energy and active-set history."""

    def __init__(self, name: str = "Solver"):
        self.name = name
        self.history = {
            "iteration": [],
            "residual": [],
            "pg_norm": [],
            "energy": [],
            "active_changes": [],
            "time": [],
        }
        self.start_time = None

    def reset(self):
        """Clear the history."""
        for key in self.history:
            self.history[key].clear()
        self.start_time = None

    def start(self):
        """Clear the history and start the clock."""
        self.reset()
        self.start_time = time.time()

    def record(
        self,
        iteration: int,
        residual: float | None = None,
        pg_norm: float | None = None,
        energy: float | None = None,
        active_changes: int | None = None,
    ):
        """Append one iteration's metrics."""
        self.history["iteration"].append(iteration)
        self.history["residual"].append(residual)
        self.history["pg_norm"].append(pg_norm)
        self.history["energy"].append(energy)
        self.history["active_changes"].append(active_changes)
        self.history["time"].append(time.time() - self.start_time if self.start_time else 0.0)

    def get_history(self) -> dict[str, list]:
        """Shallow copy of the history."""
        return self.history.copy()

    def detect_stalling(self, window: int = 10, threshold: float = 1e-2) -> bool:
        """True if the residual's relative spread over the last ``window`` iterations is below ``threshold``."""
        res_hist = [r for r in self.history["residual"] if r is not None]
        if len(res_hist) < window + 1:
            return False

        recent = res_hist[-window:]
        if min(recent) < 1e-14:
            return False

        relative_change = (max(recent) - min(recent)) / min(recent)
        return relative_change < threshold

    def detect_divergence(self, window: int = 5) -> bool:
        """True if the residual is non-decreasing over the last ``window`` iterations."""
        res_hist = [r for r in self.history["residual"] if r is not None]
        if len(res_hist) < window:
            return False

        recent = res_hist[-window:]
        return all(recent[i] <= recent[i + 1] for i in range(len(recent) - 1))

    def print_summary(self):
        """Print a convergence summary."""
        res_hist = [r for r in self.history["residual"] if r is not None]
        if not res_hist:
            print(f"[{self.name}] No convergence data recorded")
            return

        print(f"\n{'=' * 60}")
        print(f"[{self.name}] Convergence Summary")
        print(f"{'=' * 60}")
        print(f"  Total iterations: {len(self.history['iteration'])}")
        print(f"  Initial residual: {res_hist[0]:.3e}")
        print(f"  Final residual: {res_hist[-1]:.3e}")
        print(f"  Reduction: {res_hist[0] / max(res_hist[-1], 1e-14):.2e}x")
        if self.history["time"]:
            print(f"  Total time: {self.history['time'][-1]:.3f}s")
            print(f"  Time/iter: {self.history['time'][-1] / len(self.history['iteration']):.4f}s")

        if self.detect_stalling():
            print("  ⚠ WARNING: Solver appears to be stalling")
        if self.detect_divergence():
            print("  ⚠ WARNING: Solver appears to be diverging")

        print(f"{'=' * 60}\n")


@ti.data_oriented
class KKTChecker:
    """Count KKT violations for ``min E(d)`` s.t. ``lb <= d <= ub``.

    At ``d = lb`` require ``g >= 0``, at ``d = ub`` require ``g <= 0``,
    in the interior require ``|g| <= eps``.
    """

    def __init__(self, layout):
        self.layout = layout
        self._kind = layout.kind
        self._vdim = layout.vec_dim

        self.lower_viol = ti.field(dtype=ti.i32, shape=())
        self.upper_viol = ti.field(dtype=ti.i32, shape=())
        self.free_viol = ti.field(dtype=ti.i32, shape=())
        self.bound_viol = ti.field(dtype=ti.i32, shape=())

    @ti.kernel
    def _check_kkt(
        self,
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.template(),
        eps_bound: ti.template(),
        eps_grad: ti.template(),
    ):
        """Count bound and KKT sign violations."""
        self.lower_viol[None] = 0
        self.upper_viol[None] = 0
        self.free_viol[None] = 0
        self.bound_viol[None] = 0

        for I in ti.grouped(d):
            if ti.static(self._kind == "scalar"):
                if d[I] < lb[I] - eps_bound[None] or d[I] > ub_scalar[None] + eps_bound[None]:
                    ti.atomic_add(self.bound_viol[None], 1)

                at_lower = d[I] <= lb[I] + eps_bound[None]
                at_upper = d[I] >= ub_scalar[None] - eps_bound[None]

                if at_lower:
                    if g[I] < -eps_grad[None]:
                        ti.atomic_add(self.lower_viol[None], 1)
                elif at_upper:
                    if g[I] > eps_grad[None]:
                        ti.atomic_add(self.upper_viol[None], 1)
                else:
                    if ti.abs(g[I]) > eps_grad[None]:
                        ti.atomic_add(self.free_viol[None], 1)

    def check(
        self,
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: float = 1.0,
        eps_bound: float = 1e-6,
        eps_grad: float = 1e-6,
    ) -> dict[str, int]:
        """Return violation counts (bound, lower, upper, free, total) for ``d`` with gradient ``g``."""
        eps_b = ti.field(dtype=ti.f32, shape=())
        eps_g = ti.field(dtype=ti.f32, shape=())
        ub_f = ti.field(dtype=ti.f32, shape=())

        eps_b[None] = eps_bound
        eps_g[None] = eps_grad
        ub_f[None] = ub_scalar

        self._check_kkt(d, g, lb, ub_f, eps_b, eps_g)

        return {
            "bound_violations": int(self.bound_viol[None]),
            "lower_violations": int(self.lower_viol[None]),
            "upper_violations": int(self.upper_viol[None]),
            "free_violations": int(self.free_viol[None]),
            "total_violations": int(
                self.bound_viol[None]
                + self.lower_viol[None]
                + self.upper_viol[None]
                + self.free_viol[None]
            ),
        }


@ti.data_oriented
class ActiveSetAnalyzer:
    """Count DOFs at the lower bound, at the upper bound, and free."""

    def __init__(self, layout):
        self.layout = layout
        self._kind = layout.kind
        self._vdim = layout.vec_dim

        self.n_lower = ti.field(dtype=ti.i32, shape=())
        self.n_upper = ti.field(dtype=ti.i32, shape=())
        self.n_free = ti.field(dtype=ti.i32, shape=())

    @ti.kernel
    def _count_active(
        self,
        d: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.template(),
        eps: ti.template(),
    ):
        """Count DOFs in each category."""
        self.n_lower[None] = 0
        self.n_upper[None] = 0
        self.n_free[None] = 0

        for I in ti.grouped(d):
            if ti.static(self._kind == "scalar"):
                if d[I] <= lb[I] + eps[None]:
                    ti.atomic_add(self.n_lower[None], 1)
                elif d[I] >= ub_scalar[None] - eps[None]:
                    ti.atomic_add(self.n_upper[None], 1)
                else:
                    ti.atomic_add(self.n_free[None], 1)

    def analyze(
        self,
        d: ti.template(),
        lb: ti.template(),
        ub_scalar: float = 1.0,
        eps: float = 1e-8,
    ) -> dict[str, Any]:
        """Return active-set counts and percentages; ``eps`` is the classification tolerance."""
        eps_f = ti.field(dtype=ti.f32, shape=())
        ub_f = ti.field(dtype=ti.f32, shape=())
        eps_f[None] = eps
        ub_f[None] = ub_scalar

        self._count_active(d, lb, ub_f, eps_f)

        total_dof = self.layout.total_dof()
        n_lower = int(self.n_lower[None])
        n_upper = int(self.n_upper[None])
        n_free = int(self.n_free[None])

        return {
            "n_lower_active": n_lower,
            "n_upper_active": n_upper,
            "n_free": n_free,
            "total_dof": total_dof,
            "pct_lower": 100.0 * n_lower / total_dof,
            "pct_upper": 100.0 * n_upper / total_dof,
            "pct_free": 100.0 * n_free / total_dof,
        }

    def print_summary(self, analysis: dict[str, Any]):
        """Print an active-set summary."""
        print(f"\n{'=' * 60}")
        print("Active Set Analysis")
        print(f"{'=' * 60}")
        print(
            f"  Lower bound active: {analysis['n_lower_active']:8d} ({analysis['pct_lower']:5.2f}%)"
        )
        print(
            f"  Upper bound active: {analysis['n_upper_active']:8d} ({analysis['pct_upper']:5.2f}%)"
        )
        print(f"  Free:               {analysis['n_free']:8d} ({analysis['pct_free']:5.2f}%)")
        print(f"  Total DOF:          {analysis['total_dof']:8d}")
        print(f"{'=' * 60}\n")


def print_solver_diagnostics(diagnostics: dict[str, Any], solver_name: str = "Solver"):
    """Print the diagnostics dict returned by ``solver.solve()``."""
    print(f"\n{'=' * 60}")
    print(f"{solver_name} Diagnostics")
    print(f"{'=' * 60}")
    print(f"  Converged: {diagnostics.get('converged', False)}")
    print(f"  Iterations: {diagnostics.get('iterations', 0)}")
    print(f"  Residual norm: {diagnostics.get('residual_norm', 0.0):.3e}")
    print(f"  Constraint violations: {diagnostics.get('constraint_violations', 0)}")
    print(f"  Wall time: {diagnostics.get('wall_time', 0.0):.4f}s")

    if "lipschitz" in diagnostics:
        print(f"  Lipschitz constant: {diagnostics['lipschitz']:.3e}")
    if "total_cg_iterations" in diagnostics:
        print(f"  Total CG iterations: {diagnostics['total_cg_iterations']}")
    if "fista_iterations" in diagnostics:
        print(f"  FISTA iterations: {diagnostics['fista_iterations']}")
        print(f"  FISTA time: {diagnostics.get('fista_time', 0.0):.4f}s")
    if "pdas_iterations" in diagnostics:
        print(f"  PDAS iterations: {diagnostics['pdas_iterations']}")
        print(f"  PDAS time: {diagnostics.get('pdas_time', 0.0):.4f}s")

    print(f"{'=' * 60}\n")


def compare_solvers(results: dict[str, dict[str, Any]]):
    """Print a comparison table of ``{solver_name: diagnostics}``."""
    if not results:
        return

    print(f"\n{'=' * 70}")
    print("Solver Comparison")
    print(f"{'=' * 70}")
    print(f"{'Solver':<20} {'Converged':<12} {'Iters':<8} {'Residual':<12} {'Time (s)':<10}")
    print(f"{'-' * 70}")

    for name, diag in results.items():
        conv = "✓" if diag.get("converged", False) else "✗"
        iters = diag.get("iterations", 0)
        res = diag.get("residual_norm", 0.0)
        t = diag.get("wall_time", 0.0)
        print(f"{name:<20} {conv:<12} {iters:<8} {res:<12.3e} {t:<10.4f}")

    print(f"{'=' * 70}\n")

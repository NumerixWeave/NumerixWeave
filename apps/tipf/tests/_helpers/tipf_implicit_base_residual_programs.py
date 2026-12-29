"""Rank program: ``implicit_fd`` against Jacobian products that evaluate ``F(x)`` again.

:func:`rank_against_reevaluated_base` runs inside :func:`tidist.testing.run_ranks` children
(CPU Taichi in f64, one thread, loopback transport) and must stay importable by module name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tipf_implicit_slab_programs as binary
import tipf_kks_implicit_programs as kks

BINARY, KKS = "implicit_2d_dirichlet_x", "neumann_2d"
#: (model, Krylov method) on slabs and serially; slabs admit no CG or BiCGSTAB.
SLAB_CASES = [("binary", "gmres"), ("kks", "gmres")]
SERIAL_CASES = [*SLAB_CASES, ("binary", "cg"), ("binary", "bicgstab")]


def _count(strategy: Any, *, reference: bool) -> dict[str, int]:
    """Count the residual evaluations of ``strategy``; as the ``reference`` also restore the
    step start after each one and evaluate ``F(x)`` again in every product."""
    import taichi as ti

    counts = {"evaluations": 0, "products": 0}
    model, solver, evaluate = strategy._model, strategy._solver, strategy._eval_residual

    def residual() -> None:
        counts["evaluations"] += 1
        evaluate()
        if reference:
            strategy._copy(model.phis, strategy._phi_old)
            if strategy._has_c_i:
                strategy._copy(model.c_i, strategy._c_i_old)
            if strategy._has_T:
                strategy._copy(model.T, strategy._T_old)

    solver.set_residual(residual)
    if not reference:
        return counts
    x, F = strategy._x, strategy._F
    perturbed = ti.Vector.field(F.n, ti.f64, shape=F.shape)

    def product(out: Any, v: Any) -> None:
        norm = solver.norm2(v)
        if norm == 0:
            solver.zero_fields(out)
            return
        counts["products"] += 1
        eps = solver.finite_diff_epsilon / norm
        solver.copy(solver.x_trial, x)
        solver._fd_axpy(x, eps, v)
        solver._eval_F()
        solver.copy(perturbed, F)
        solver.copy(x, solver.x_trial)
        solver._eval_F()
        solver._fd_axpby(out, 1.0 / eps, perturbed, -1.0 / eps, F)

    solver._jacobian_vector_product = product
    return counts


def _run(model: str, krylov: str, directory: Path, context: Any, reference: bool) -> dict[str, Any]:
    if model == "binary":
        options = {} if context is not None else {"decomposition": "none"}
        manager = binary._manager(
            BINARY, directory, context=context, krylov=krylov, newton_tol=1.0e-8, **options
        )
        counts = _count(manager._strategy, reference=reference)
        out = binary._trajectory(manager)
        states = [{"phis": phis} for phis in out["phis"]]
    else:
        manager = kks.build(KKS, directory, context=context, krylov=krylov)
        counts = _count(manager._strategy, reference=reference)
        out = kks.trajectory(manager)
        states = out["states"]
    return {"states": states, "solve": out["solve"], **counts}


def rank_against_reevaluated_base(ctx: Any, root: str) -> dict[str, tuple[dict, dict]]:
    """``(library, reference)`` runs of every case on this rank's slab and, on rank 0, serially."""
    runs = [("x_slab", ctx, SLAB_CASES)]
    if ctx.rank == 0:
        runs.append(("serial", None, SERIAL_CASES))
    return {
        f"{where}/{model}/{krylov}": tuple(
            _run(model, krylov, Path(root) / where / model / krylov / name, context, reference)
            for name, reference in (("library", False), ("reference", True))
        )
        for where, context, cases in runs
        for model, krylov in cases
    }


__all__ = ["SERIAL_CASES", "SLAB_CASES", "rank_against_reevaluated_base"]

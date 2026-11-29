"""hp_multigrid SA-AMG beats the diagonal preconditioner on the 00_elastic_smoke block.

With full (8-GP) integration the constrained HEX8 tangent is SPD (reduced
1-GP integration has hourglass null modes). On a 4/6/8 structured-block sweep
the production V-cycle (vector layout, BSR fine level, block-Jacobi Chebyshev
smoother), used as M^-1 in host scipy-CG and end to end through
``UnifiedSimManager`` -> NewtonKrylov + CG, reaches the diagonal solution in
fewer inner-CG iterations with a near-h-independent count.
"""

from __future__ import annotations

import gc
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from _helpers.hpmg_structured_mesh import (
    StructuredHex8Mesh,
    restore_session_taichi,
    smoke_raw_config,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

logger = logging.getLogger(__name__)


# Refined-block sweep: N x N x N HEX8. n=4 -> 375 DOF, n=6 -> 1029, n=8 -> 2187.
# n8/n4 = 5.83x DOF (>= the 4x DOF-growth floor). All three operator builds + host-CG
# solves run in well under a second each (linear elastic, one tangent).
_SWEEP_N = (4, 6, 8)

# Surface (do not silently truncate) any setup whose coarsest level stays
# above this band -- that is where the dense ``_CoarseDirectSolve``
# starts to dominate. The sweep is sized to stay below it; if a future edit
# pushes past it, the test flags it rather than letting it hide.
_COARSEST_DOF_BAND = 4000

# Newton tolerances for the end-to-end manager-driven sweep. Both
# preconditioners run the SAME tolerances so the inner-CG iteration comparison
# is apples-to-apples.
_E2E_RTOL = 1.0e-6
_E2E_ATOL = 1.0e-9


# ===========================================================================
# Operator build: construct the manager (NO run()), eval one tangent at u=0,
# and harvest the production-path SPD CSR + the wired AMG preconditioner.
# ===========================================================================
@dataclass
class OperatorBuild:
    """The assembled SPD operator + wired AMG precond for one mesh size.

    Built WITHOUT calling ``manager.run()`` -- the NewtonKrylov solve is never
    invoked. ``A`` is the live Dirichlet-constrained
    global tangent CSR the production ``csr_provider`` returns; ``precond`` is
    the wired ``SmoothedAggregationAMGPreconditioner`` (selection threaded).
    """

    n: int
    ndof: int
    A: sp.csr_matrix
    free_dofs: np.ndarray
    diag: np.ndarray
    precond: Any  # SmoothedAggregationAMGPreconditioner (lib)
    coarsest_dof: int


def _build_operator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    *,
    preconditioner: str = "hp_multigrid",
    integration: str = "full",
) -> tuple[sp.csr_matrix, np.ndarray | None, Any, int, int]:
    """Construct the manager for the N x N x N block and assemble one tangent.

    Returns ``(A_csr, mask_flat, precond_or_None, nnodes, dim)``. Never runs the
    solve: constructs ``UnifiedSimManager`` (no ``run()``), applies the
    prescribed Dirichlet state, and drives ONE ``mech_op.update_operator`` to
    populate ``Sim.Ktangent`` at u=0, then assembles the global CSR via the
    production ``csr_provider`` (hp_multigrid) or the global-tangent assembler directly
    (diagonal / reduced eigen-check).
    """
    import taichi as ti

    from tifem.fe_operators.tangent_csr import assemble_global_tangent_csr
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

    monkeypatch.setattr(
        MeshFactory,
        "create",
        staticmethod(lambda _config: StructuredHex8Mesh(n=n)),
    )

    config = SimConfig(**smoke_raw_config(tmp_path, preconditioner, integration))
    manager = UnifiedSimManager(config=config)  # construction only -- no run()
    strategy = manager.strategy
    mech_op = strategy.components.fe_operators["mechanical"]
    sim = mech_op.sim

    # Apply the prescribed Dirichlet state, then assemble ONE tangent at u=0.
    # For linear elasticity the small-strain tangent is constant, so a single
    # update_operator at u=0 IS the operator NewtonKrylov would linearise.
    constraints = strategy._get_constraints()
    mask_flat: np.ndarray | None = None
    if constraints is not None:
        constraints.apply_state(sim.Displacement, None)
        if getattr(constraints, "mask", None) is not None:
            mask_flat = np.ascontiguousarray(constraints.mask.to_numpy())
    sim.dt = 1.0
    mech_op.update_operator(state=None)

    precond = strategy.components.solvers.preconditioner
    if (
        preconditioner == "hp_multigrid"
        and precond is not None
        and hasattr(precond, "_csr_provider")
    ):
        # Production path: the exact CSR the wired csr_provider returns.
        A = precond._csr_provider().tocsr()
    else:
        # Diagonal / reduced eigen-check: assemble directly via the global-tangent assembler.
        A = assemble_global_tangent_csr(
            sim.Ktangent.to_numpy(),
            sim.domain_manager,
            int(sim.Nnodes),
            int(sim.dim),
            dirichlet_mask=mask_flat,
        ).tocsr()
        precond = None

    return A, mask_flat, precond, int(sim.Nnodes), int(sim.dim)


def _build_hp_multigrid_operator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n: int
) -> OperatorBuild:
    """Build the full-integration SPD operator + the wired AMG precond for ``n``.

    Builds the hierarchy (``precond.assemble()``), reads the coarsest-level DOF,
    log()s it, and surfaces (never silently drops) any size above the
    dense-coarsest band.
    """
    A, _mask_flat, precond, _nnodes, _dim = _build_operator(
        tmp_path, monkeypatch, n, preconditioner="hp_multigrid", integration="full"
    )
    assert precond is not None, "hp_multigrid wiring did not produce a precond"

    ndof = A.shape[0]
    # Free-DOF set from the wired selection S = 1 - mask (1 = free). The
    # selection-masked V-cycle operates on this free subspace; constrained DOFs
    # are identity rows in A (and zeroed by S), so the host-CG rhs is supported
    # on the free DOFs only.
    sel = precond.selection
    if sel is not None:
        sel_np = sel.to_numpy()
        free = np.flatnonzero(sel_np > 0.5)
    else:
        free = np.arange(ndof)

    # Build the AMG hierarchy from the live csr_provider (the per-Newton hook).
    precond.assemble()
    coarsest_dof = int(precond.levels[-1].ndof)

    # log() the coarsest DOF at each setup; surface a stall above the band.
    logger.info(
        "hp_multigrid setup: n=%d, fine_dof=%d, coarsest_dof=%d, n_levels=%d, free_dof=%d",
        n,
        int(precond.levels[0].ndof),
        coarsest_dof,
        len(precond.levels),
        int(free.size),
    )
    if coarsest_dof > _COARSEST_DOF_BAND:
        logger.warning(
            "hp_multigrid coarsest level for n=%d has %d DOF, above the "
            "%d-DOF band -- the dense _CoarseDirectSolve cost is now significant "
            "(SA coarsening may have stalled).",
            n,
            coarsest_dof,
            _COARSEST_DOF_BAND,
        )

    return OperatorBuild(
        n=n,
        ndof=ndof,
        A=A,
        free_dofs=free,
        diag=A.diagonal().copy(),
        precond=precond,
        coarsest_dof=coarsest_dof,
    )


# ===========================================================================
# Host scipy-CG harness: diagonal M^-1 vs the wired AMG apply() as M^-1.
# ===========================================================================
@dataclass
class HostCGResult:
    n: int
    ndof: int
    free_dof: int
    coarsest_dof: int
    diag_iters: int
    amg_iters: int
    sol_rel_diff: float


def _amg_linop(precond: Any, ndof: int) -> spla.LinearOperator:
    """Wrap the wired AMG ``apply(z, r)`` as a scipy ``LinearOperator`` M^-1.

    ``apply`` takes Taichi fields (output first, input second). Each matvec
    copies numpy -> a ti.field, runs one symmetric V-cycle, and copies back.
    The caller's vector is never mutated (apply writes only its output field).

    Layout-aware: the production wiring builds the precond on a
    VECTOR apply boundary (``kind="vector"``, ``vec_dim=dim`` over ``nnodes``
    nodes), so ``apply`` consumes a ``ti.Vector.field(dim)`` — not a flat scalar
    field. This wrapper keeps the scipy ``LinearOperator`` flat-DOF interface
    (the host-CG harness is unchanged) and reshapes flat <-> ``(nnodes, dim)``
    node-major x dim around the vector field. A scalar-layout precond (the
    historical / temperature path) keeps the straight flat-field route.
    """
    import taichi as ti

    layout = getattr(precond, "layout", None)
    is_vector = getattr(layout, "kind", "scalar") == "vector"

    if is_vector:
        vec_dim = int(layout.vec_dim)
        nnodes = ndof // vec_dim
        r = ti.Vector.field(vec_dim, ti.f64, shape=(nnodes,))
        z = ti.Vector.field(vec_dim, ti.f64, shape=(nnodes,))

        def mv(x: np.ndarray) -> np.ndarray:
            r.from_numpy(
                np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(nnodes, vec_dim))
            )
            z.fill(0.0)
            precond.apply(z, r)
            return z.to_numpy().reshape(-1)
    else:
        r = ti.field(ti.f64, shape=(ndof,))
        z = ti.field(ti.f64, shape=(ndof,))

        def mv(x: np.ndarray) -> np.ndarray:
            r.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
            z.fill(0.0)
            precond.apply(z, r)
            return z.to_numpy()

    return spla.LinearOperator((ndof, ndof), matvec=mv)


def _host_cg_win(build: OperatorBuild, maxiter: int = 2000) -> HostCGResult:
    """Run host scipy-CG with diagonal vs AMG M^-1 on the full-integration SPD op.

    The rhs is supported on the free DOFs only (constrained DOFs are identity
    rows zeroed by the selection mask). Both solves use the SAME assembled
    operator ``A``; only ``M^-1`` differs. Returns iteration counts + the
    relative difference of the two converged solutions.
    """
    A = build.A
    ndof = build.ndof
    b = np.zeros(ndof)
    b[build.free_dofs] = 1.0

    # Diagonal / Jacobi M^-1.
    diag = build.diag
    m_diag = spla.LinearOperator((ndof, ndof), matvec=lambda x: x / diag)
    it_d = {"n": 0}
    x_d, info_d = spla.cg(
        A,
        b,
        rtol=1e-8,
        atol=0.0,
        maxiter=maxiter,
        M=m_diag,
        callback=lambda _xk: it_d.__setitem__("n", it_d["n"] + 1),
    )

    # SA-AMG V-cycle M^-1 (the wired precond's apply()).
    m_amg = _amg_linop(build.precond, ndof)
    it_a = {"n": 0}
    x_a, info_a = spla.cg(
        A,
        b,
        rtol=1e-8,
        atol=0.0,
        maxiter=maxiter,
        M=m_amg,
        callback=lambda _xk: it_a.__setitem__("n", it_a["n"] + 1),
    )

    assert info_d == 0, f"diagonal host-CG did not converge (n={build.n}, info={info_d})"
    assert info_a == 0, f"AMG host-CG did not converge (n={build.n}, info={info_a})"

    sol_rel = float(np.linalg.norm(x_a - x_d) / max(np.linalg.norm(x_d), 1.0e-30))
    return HostCGResult(
        n=build.n,
        ndof=ndof,
        free_dof=int(build.free_dofs.size),
        coarsest_dof=build.coarsest_dof,
        diag_iters=it_d["n"],
        amg_iters=it_a["n"],
        sol_rel_diff=sol_rel,
    )


def _win_table(rows: list[HostCGResult]) -> str:
    lines = ["host-CG AMG vs diagonal win (00_elastic_smoke, full integration)"]
    for r in rows:
        lines.append(
            f"  n={r.n} ndof={r.ndof:>5d} free={r.free_dof:>5d} "
            f"coarsest={r.coarsest_dof:>4d}: diag_iters={r.diag_iters:>3d}, "
            f"amg_iters={r.amg_iters:>3d}, sol_rel_diff={r.sol_rel_diff:.1e}"
        )
    return "\n".join(lines)


# ===========================================================================
# Module fixture: build operators + run the host-CG win once, share across tests.
# ===========================================================================
@pytest.fixture(scope="module")
def host_cg_sweep(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[int, HostCGResult]:
    """Build the full-integration SPD operator at each n and run the host-CG win.

    NO ``manager.run()`` / NewtonKrylov anywhere. Returns ``{n: HostCGResult}``.
    """
    tmp_path = tmp_path_factory.mktemp("hpmg_host_cg")
    results: dict[int, HostCGResult] = {}
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            for n in _SWEEP_N:
                build = _build_hp_multigrid_operator(tmp_path, monkeypatch, n)
                results[n] = _host_cg_win(build)
    finally:
        restore_session_taichi()

    print("\n" + _win_table([results[n] for n in _SWEEP_N]))
    return results


# ===========================================================================
# Full-integration constrained tangent is SPD; reduced has a null space.
# ===========================================================================
def _near_null_count(A: sp.csr_matrix, mask_flat: np.ndarray) -> tuple[int, float, float]:
    """Near-null count + (wmin, cond) of the FREE-DOF block of a constrained CSR.

    Constrained DOFs are identity rows (eigenvalue 1) and would obscure the
    physical null structure, so the eigen-analysis is restricted to the free
    block ``A[free][:, free]``. Near-null threshold is ``1e-8 * lambda_max``.
    """
    flat = mask_flat.reshape(-1).astype(bool)
    free = np.flatnonzero(~flat)
    Af = A[free][:, free].toarray()
    Af = 0.5 * (Af + Af.T)
    w = np.linalg.eigvalsh(Af)
    lam_max = float(w[-1])
    thr = lam_max * 1.0e-8
    n_near_null = int(np.sum(w < thr))
    cond = float(lam_max / max(abs(w[0]), 1.0e-300))
    return n_near_null, float(w[0]), cond


# ===========================================================================
# Tests.
# ===========================================================================
class TestOperatorLevelWin:
    def test_amg_host_cg_matches_diagonal_in_fewer_iterations(self, host_cg_sweep):
        table = _win_table([host_cg_sweep[m] for m in _SWEEP_N])
        for n in _SWEEP_N:
            r = host_cg_sweep[n]
            assert r.sol_rel_diff < 1.0e-6, f"n={n}\n{table}"
            assert 0 < r.amg_iters < r.diag_iters, f"n={n}\n{table}"
            assert 1 <= r.coarsest_dof < r.ndof, f"coarsening did not shrink n={n}"
            assert r.coarsest_dof <= _COARSEST_DOF_BAND, f"SA coarsening stalled at n={n}"

    def test_n_independence_trend(self, host_cg_sweep):
        """Over >= 4x DOF growth the diagonal-vs-AMG gap widens and AMG stays near flat."""
        lo, hi = host_cg_sweep[_SWEEP_N[0]], host_cg_sweep[_SWEEP_N[-1]]
        msg = _win_table([host_cg_sweep[m] for m in _SWEEP_N])
        assert hi.ndof >= 4 * lo.ndof, msg
        assert hi.diag_iters - hi.amg_iters > lo.diag_iters - lo.amg_iters, msg
        assert hi.amg_iters <= 0.5 * hi.diag_iters, msg
        assert hi.amg_iters <= 20, msg


class TestFullIntegrationSpd:
    def test_full_integration_is_spd_reduced_has_nullspace(self, tmp_path):
        """Full integration: no near-null mode; reduced 1-GP integration: hourglass modes (issue #533)."""
        n = 4  # smallest block; dense eig is cheap
        try:
            with pytest.MonkeyPatch.context() as monkeypatch:
                A_full, mask_full, _p, _nn, _d = _build_operator(
                    tmp_path,
                    monkeypatch,
                    n,
                    preconditioner="diagonal",
                    integration="full",
                )
                nn_full, wmin_full, cond_full = _near_null_count(A_full, mask_full)

                A_red, mask_red, _p2, _nn2, _d2 = _build_operator(
                    tmp_path,
                    monkeypatch,
                    n,
                    preconditioner="diagonal",
                    integration="reduced",
                )
                nn_red, wmin_red, _cond_red = _near_null_count(A_red, mask_red)
        finally:
            restore_session_taichi()

        logger.info(
            "full n=%d near_null=%d wmin=%.3e cond=%.1f | reduced near_null=%d wmin=%.3e",
            n,
            nn_full,
            wmin_full,
            cond_full,
            nn_red,
            wmin_red,
        )

        # Full integration: SPD operator, zero near-null modes, positive spectrum.
        assert nn_full == 0, (
            f"full-integration free-DOF block has {nn_full} near-null modes "
            f"(expected 0 / SPD); wmin={wmin_full:.3e}, cond={cond_full:.1f}"
        )
        assert wmin_full > 0.0, (
            f"full-integration smallest eigenvalue {wmin_full:.3e} is not positive"
        )
        assert cond_full < 1.0e4, (
            f"full-integration condition number {cond_full:.1f} unexpectedly large "
            "(expected ~77-146 for this block)"
        )

        # Reduced integration: a genuine mesh-scaling null space (hourglass, #533).
        assert nn_red >= 1, (
            f"reduced-integration free-DOF block has {nn_red} near-null modes "
            "(expected >= 1 hourglass null mode -- the singular tangent #533 guards "
            "against). If this is 0, the reduced-integration fragility may have "
            "changed; re-confirm the AMG SPD prerequisite."
        )
        assert nn_red > nn_full, (
            f"reduced ({nn_red}) must have strictly more near-null modes than full ({nn_full})"
        )


# ===========================================================================
# End-to-end manager-driven harness: drive the REAL
# UnifiedSimManager -> NewtonKrylov + CG solve, capturing inner-CG iters,
# converged status, the converged displacement, and the per-Newton precond
# assemble() count.
# ===========================================================================
@dataclass
class ManagerSolveResult:
    """One end-to-end manager solve (one load step) at one mesh size + precond."""

    n: int
    ndof: int
    preconditioner: str
    converged: bool
    newton_iters: int
    total_krylov_iters: int
    final_residual: float
    assemble_calls: int
    u: np.ndarray  # converged displacement field, flat (ndof,)


def _run_manager_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    preconditioner: str,
) -> ManagerSolveResult:
    """Build the manager for the N x N x N block and run ONE end-to-end load step.

    Drives the FULL production path: ``UnifiedSimManager`` construction ->
    ``strategy.initialize()`` -> ``strategy._step()`` (which advances the ramp BC
    then runs NewtonKrylov + CG with the wired preconditioner), the path that
    once crashed or diverged (#534); it must converge.

    Wraps ``precond.assemble`` with a call counter (when the precond exists) to
    verify the per-Newton re-setup hook fires through the live solve.
    """
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

    monkeypatch.setattr(
        MeshFactory,
        "create",
        staticmethod(lambda _config: StructuredHex8Mesh(n=n)),
    )

    raw = smoke_raw_config(tmp_path, preconditioner, integration="full")
    # Single load step into the elastic regime so the comparison is one
    # Newton-linearised operator's worth of inner-CG work (not multi-step).
    raw["solver"]["time"]["n_steps"] = 1
    raw["solver"]["time"]["total"] = 1.0
    raw["solver"]["time"]["dt"] = 1.0
    raw["solver"]["mechanical"]["rtol"] = _E2E_RTOL
    raw["solver"]["mechanical"]["atol"] = _E2E_ATOL

    config = SimConfig(**raw)
    manager = UnifiedSimManager(config=config)
    strategy = manager.strategy
    strategy.initialize()

    # Count per-Newton precond.assemble() calls through the live solve.
    precond = strategy.components.solvers.preconditioner
    assemble_calls = {"n": 0}
    if precond is not None and hasattr(precond, "assemble"):
        orig_assemble = precond.assemble

        def _counting_assemble(*args: Any, **kwargs: Any):
            assemble_calls["n"] += 1
            return orig_assemble(*args, **kwargs)

        monkeypatch.setattr(precond, "assemble", _counting_assemble)

    result = strategy._step()  # advances BCs (ramp) then Newton-solves
    diags = strategy._last_newton_diagnostics
    sim = strategy._sim
    u = np.ascontiguousarray(sim.Displacement.to_numpy().reshape(-1), dtype=np.float64)

    return ManagerSolveResult(
        n=n,
        ndof=int(u.size),
        preconditioner=preconditioner,
        converged=bool(getattr(result, "converged", False)),
        newton_iters=int(getattr(result, "iterations", diags.get("iters", 0))),
        total_krylov_iters=int(diags.get("total_krylov_iters", 0)),
        final_residual=float(getattr(result, "residual_norm", float("nan"))),
        assemble_calls=int(assemble_calls["n"]),
        u=u,
    )


def _manager_table(rows: dict[int, dict[str, ManagerSolveResult]]) -> str:
    lines = ["end-to-end manager-driven win (00_elastic_smoke, NewtonKrylov + CG)"]
    for n in sorted(rows):
        rd = rows[n]["diagonal"]
        rh = rows[n]["hp_multigrid"]
        rel = float(np.linalg.norm(rh.u - rd.u) / max(np.linalg.norm(rd.u), 1.0e-30))
        lines.append(
            f"  n={n} ndof={rd.ndof:>5d}: "
            f"diag(conv={rd.converged}, newton={rd.newton_iters}, "
            f"kry={rd.total_krylov_iters:>3d}) "
            f"hpmg(conv={rh.converged}, newton={rh.newton_iters}, "
            f"kry={rh.total_krylov_iters:>3d}, assemble={rh.assemble_calls}) "
            f"sol_rel_diff={rel:.2e}"
        )
    return "\n".join(lines)


@pytest.fixture(scope="module")
def manager_e2e_sweep(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[int, dict[str, ManagerSolveResult]]:
    """Run the REAL end-to-end manager solve (diagonal vs hp_multigrid) at each n.

    Returns ``{n: {"diagonal": ManagerSolveResult, "hp_multigrid": ...}}``.
    Drives ``UnifiedSimManager`` -> ``NewtonKrylov`` + CG end-to-end, so a
    crash/divergence regression (#534) fails loudly here.
    """
    tmp_path = tmp_path_factory.mktemp("hpmg_manager_e2e")
    rows: dict[int, dict[str, ManagerSolveResult]] = {}
    try:
        for n in _SWEEP_N:
            with pytest.MonkeyPatch.context() as monkeypatch:
                rd = _run_manager_step(tmp_path, monkeypatch, n, "diagonal")
            with pytest.MonkeyPatch.context() as monkeypatch:
                rh = _run_manager_step(tmp_path, monkeypatch, n, "hp_multigrid")
            rows[n] = {"diagonal": rd, "hp_multigrid": rh}
            # No silent truncation: log() each end-to-end size as it lands.
            logger.info(
                "e2e: n=%d ndof=%d diag_kry=%d hpmg_kry=%d hpmg_assemble=%d "
                "diag_conv=%s hpmg_conv=%s",
                n,
                rd.ndof,
                rd.total_krylov_iters,
                rh.total_krylov_iters,
                rh.assemble_calls,
                rd.converged,
                rh.converged,
            )
    finally:
        restore_session_taichi()

    print("\n" + _manager_table(rows))
    return rows


class TestEndToEndThroughManager:
    def test_hp_multigrid_matches_diagonal_in_fewer_iterations(self, manager_e2e_sweep):
        """Both converge to the same field; hp_multigrid needs fewer inner-CG iterations and re-assembles per Newton solve."""
        table = _manager_table(manager_e2e_sweep)
        for n in _SWEEP_N:
            rd = manager_e2e_sweep[n]["diagonal"]
            rh = manager_e2e_sweep[n]["hp_multigrid"]
            assert rd.converged and rh.converged, f"n={n}\n{table}"
            rel = float(np.linalg.norm(rh.u - rd.u) / max(np.linalg.norm(rd.u), 1.0e-30))
            assert rel < 1.0e-5, f"n={n}: rel_diff={rel:.2e}\n{table}"
            assert 0 < rh.total_krylov_iters < rd.total_krylov_iters, f"n={n}\n{table}"
            assert rh.assemble_calls >= 1, f"n={n}: precond.assemble() never fired\n{table}"

    def test_n_independence_trend_through_manager(self, manager_e2e_sweep):
        lo, hi = _SWEEP_N[0], _SWEEP_N[-1]
        rd_lo, rd_hi = manager_e2e_sweep[lo]["diagonal"], manager_e2e_sweep[hi]["diagonal"]
        rh_lo, rh_hi = manager_e2e_sweep[lo]["hp_multigrid"], manager_e2e_sweep[hi]["hp_multigrid"]
        msg = _manager_table(manager_e2e_sweep)
        assert rd_hi.ndof >= 4 * rd_lo.ndof, msg
        assert (
            rd_hi.total_krylov_iters - rh_hi.total_krylov_iters
            > rd_lo.total_krylov_iters - rh_lo.total_krylov_iters
        ), msg
        assert rh_hi.total_krylov_iters <= 0.5 * rd_hi.total_krylov_iters, msg
        assert rh_hi.total_krylov_iters <= 20, msg

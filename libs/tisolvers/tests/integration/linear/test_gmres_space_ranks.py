"""GMRES on emulated ranks through a ``CollectiveSpace``: ``GMRESSolver``,
``GMRESSolverFused`` and ``GMRESSolverFusedV2``, with the host small solve (their defaults on
a space, ``"auto"`` included) and with the device small solve where this Taichi has it.

Two problem families, each run on ``_helpers.fake_ranks.LockstepWorld`` ranks whose storage
holds ghost entries and, on some ranks, padding (NaN in every non-owned row of every
operator output and right-hand side), with one rank that owns nothing:

* A dense nonnormal system ``A = I + eps N`` (``N`` seeded Gaussian, 24 unknowns, four
  ranks owning 10, 0, 3 and 11 rows) with restart 6, so that the solve runs several
  restart cycles. With ``eps = 0.1`` every Arnoldi column is nearly dependent on the basis
  and takes the second projection; with ``eps = 0.15`` some columns do and some do not.
  In both, some rank's own share of the two norms would decide the other way: the test
  reads each rank's local values from the provider and checks that such a column occurs
  and that every rank still took the global decision.
* The five-point slab operators of ``_helpers.slab_krylov`` (scalar and 3-vector, with
  convection so that ``A`` is nonsymmetric), with diagonal and block-Jacobi
  preconditioners and every orthogonalization variant.

Oracles: a dense NumPy restarted GMRES (block classical Gram-Schmidt with the DGKS second
pass at ``0.7``, least squares on the Hessenberg matrix, restart on the true residual) for
every Hessenberg column, every second-projection decision, the last cycle's basis and the
iterate; ``numpy.linalg.solve`` for the solution; the true residual of the gathered
iterate. Parity rule per quantity: ``|d - s| <= rtol |s| + rtol max|s|``, rtol 1e-10.
Every rank must return the same ``(info, iterations, residual)`` and see the same reduced
values bit for bit. The device small solve is checked against the same oracle: its Arnoldi
columns are read back from the reduced values the provider returned, and it must make the
same collectives per column as the host small solve.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import LockstepWorld
from _helpers.krylov_problems import new_fields
from _helpers.krylov_ranks import (
    DENSE_SPLIT,
    InputRecording,
    check_lockstep,
    dense_problem,
    dense_storage,
    excess,
    reduced_bits,
)
from _helpers.slab_krylov import (
    NX,
    NY,
    SPLITS,
    RecordingReductions,
    SlabPiece,
    apply_global,
    components,
    dense_matrix,
    diagonal,
    diagonal_blocks,
    make_operator,
)

from tisolvers.linear import (
    BlockJacobiPreconditioner,
    CGPCGSolver,
    DiagonalPreconditioner,
    GMRESSolver,
    GMRESSolverFused,
    GMRESSolverFusedV2,
    LayoutSpec,
)
from tisolvers.utils.backend import resolve_reduce_dtype
from tisolvers.utils.collective import (
    CollectiveSpace,
)


def _skip_without_device(kw):
    """Skip a case that asks for the device small solve where this Taichi lacks it."""
    if kw.get("small_solve_backend") != "device":
        return
    try:
        GMRESSolver(LayoutSpec(ndim=1, dims=(4,), kind="scalar"), small_solve_backend="device")
    except ValueError:
        pytest.skip("this Taichi has no device GMRES small solve")


# Solver variants on a space: (class, constructor options). The defaults of the fused
# classes (restart aside) are exercised as they are: always policy, host or "auto".
VARIANTS = {
    "gmres": (GMRESSolver, {}),
    "gmres-device": (GMRESSolver, {"small_solve_backend": "device"}),
    "fused": (GMRESSolverFused, {}),
    "fused-two-phase": (GMRESSolverFused, {"use_two_phase": True}),
    "fused-device": (GMRESSolverFused, {"small_solve_backend": "device"}),
    "v2-auto": (GMRESSolverFusedV2, {}),
    "v2-device": (GMRESSolverFusedV2, {"small_solve_backend": "device"}),
}


def column_method(solver) -> str:
    """The method that makes one Arnoldi column on a space, for the solver's small solve."""
    if solver.small_solve_backend == "device":
        return "_device_column_on_space"
    return "orthonormalize"


def _column_from_log(j, calls):
    """A device column, read back from the reduced values: the coefficient lanes of every
    projection added up, and the square root of the last summed squared norm."""
    h = np.zeros(j + 1)
    for call in calls:
        if call[0] == "lanes":
            h = h + call[4][: j + 1]
    sums = [call for call in calls if call[0] == "sum"]
    return h, float(sums[-1][1][0]) ** 0.5


def record_columns(solver, provider):
    """Wrap the solver's column method: each Arnoldi column's unrotated Hessenberg
    entries, its ``h_next`` and the provider calls it made.

    The host small solve hands its column to the caller; the device one keeps it on the
    device and rotates it there, so its column is read back from the provider log."""
    columns = []
    name = column_method(solver)
    inner = getattr(solver, name)

    def step(j, *args):
        start = len(provider.log)
        out = inner(j, *args)
        calls = provider.log[start:]
        if args:
            (H,) = args
            h, h_next = np.array([H[i][j] for i in range(j + 1)]), out
        else:
            h, h_next = _column_from_log(j, calls)
        columns.append({"j": j, "h": h, "h_next": h_next, "calls": calls})
        return out

    setattr(solver, name, step)
    return columns


# ---------------------------------------------------------------------------
# Dense nonnormal restarted system.
# ---------------------------------------------------------------------------

RESTART = 6


def arnoldi_column(a, V, *, reorth, always=False):
    """One block-CGS Arnoldi column on the basis list ``V`` (extended in place)."""
    norm = np.linalg.norm
    w = a @ V[-1]
    vm = np.array(V).T
    h = vm.T @ w
    w_before = norm(w)
    w = w - vm @ h
    h_next = norm(w)
    ratio = h_next / w_before
    second = bool(always or (reorth and w_before > 0 and h_next < 0.7 * w_before))
    if second:
        c = vm.T @ w
        h = h + c
        w = w - vm @ c
        h_next = norm(w)
    V.append(w * (1.0 / h_next))
    return {"h": h, "h_next": h_next, "second": second, "ratio": ratio}


def dense_cycles(a, starts, lengths, *, reorth, always=False):
    """Dense Arnoldi of each restart cycle from the solver's own starting vector.

    Seeding every cycle with the vector the solver started it from keeps the oracle
    independent of the rounding that the restarted residual ``b - A x`` amplifies from
    one cycle to the next.
    """
    columns, basis = [], None
    for v0, length in zip(starts, lengths, strict=True):
        V = [v0]
        columns += [arnoldi_column(a, V, reorth=reorth, always=always) for _ in range(length)]
        basis = np.array(V).T
    return columns, basis


def reference_gmres(a, b, *, restart, rtol, maxiter, reorth):
    """Restarted GMRES as the host small solve runs it, in dense NumPy arithmetic.

    Returns the iterate, one record per Arnoldi column (coefficients after both
    projections, ``h_next``, whether the second projection ran and the ratio it tested),
    the last cycle's basis, ``info``, the iteration count and the true residual.
    """
    norm = np.linalg.norm
    x = np.zeros_like(b)
    r = b - a @ x
    threshold = rtol * max(norm(r), norm(b))
    beta = norm(r)
    v0 = r * (1.0 / beta)
    columns, total = [], 0
    while True:
        m = min(restart, maxiter - total)
        V = [v0]
        hess = np.zeros((m + 1, m))
        for j in range(m):
            column = arnoldi_column(a, V, reorth=reorth)
            columns.append(column)
            hess[: j + 1, j] = column["h"]
            hess[j + 1, j] = column["h_next"]
            total += 1
            k = j + 1
            rhs = np.zeros(k + 1)
            rhs[0] = beta
            y, *_ = np.linalg.lstsq(hess[: k + 1, :k], rhs, rcond=None)
            if norm(rhs - hess[: k + 1, :k] @ y) <= rtol * beta or j == m - 1:
                x = x + np.array(V[:k]).T @ y
                basis = np.array(V).T
                r = b - a @ x
                final = norm(r)
                if final <= threshold:
                    return x, columns, basis, 0, total, final
                if total >= maxiter:
                    return x, columns, basis, 1, total, final
                beta = norm(r)
                v0 = r * (1.0 / beta)
                break


def _dense_program(
    world,
    rank,
    a,
    b_global,
    *,
    reorth,
    policy="dgks",
    maxiter=200,
    rtol=1e-12,
    nan_at=None,
    second_solve=None,
    variant="gmres",
):
    """One rank's dense solve. ``nan_at=(rank, k)``: that rank's ``k``-th operator call
    writes NaN into its first owned row. ``second_solve``: ``"repeat"`` solves again from
    ``x = 0``; ``"escalate"`` first grows the restart on this rank. ``reorth`` and
    ``policy`` set to ``None`` keep the defaults of the ``variant``'s class."""
    lo, hi, box, size = dense_storage(rank)
    layout = LayoutSpec(ndim=1, dims=(size,), kind="scalar")
    provider = InputRecording(world.reductions(rank))
    space = CollectiveSpace(layout, (box,), provider)
    cls, options = VARIANTS[variant]
    if reorth is not None:
        options = {**options, "reorth": reorth}
    if policy is not None:
        options = {**options, "reorth_policy": policy}
    solver = cls(layout, restart=RESTART, max_restart=2 * RESTART, space=space, **options)
    b, x = new_fields(solver, ["b", "x"])
    calls = [0]

    def apply(y, v):
        vs = v.to_numpy()
        full = np.concatenate(world.allgather(rank, vs[box[0] : box[1]]))
        ys = np.full(vs.shape, np.nan)
        ys[box[0] : box[1]] = a[lo:hi] @ full
        calls[0] += 1
        if nan_at == (rank, calls[0]):
            ys[box[0]] = np.nan
        y.from_numpy(ys)

    solver.set_operator(apply)
    bs = np.full(size, np.nan)
    bs[box[0] : box[1]] = b_global[lo:hi]
    b.from_numpy(bs)
    x.from_numpy(np.zeros(size))
    columns = record_columns(solver, provider)
    starts, boundaries = [], []
    name = column_method(solver)
    recorded = getattr(solver, name)

    def step(j, *args):
        if j == 0:
            # The cycle's start vector and the iterate it was computed from.
            starts.append(solver.V.to_numpy()[box[0] : box[1], 0].copy())
            boundaries.append(x.to_numpy()[box[0] : box[1]].copy())
        return recorded(j, *args)

    setattr(solver, name, step)

    def run():
        out = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=maxiter)
        result = {
            "out": out,
            "x": x.to_numpy()[box[0] : box[1]],
            "basis": solver.V.to_numpy()[box[0] : box[1]],
            "columns": list(columns),
            "starts": list(starts),
            "boundaries": list(boundaries),
            "log": list(provider.log),
            "backend": solver.small_solve_backend,
            "policy": solver.reorth_policy if solver.reorth else None,
        }
        if second_solve is not None:
            if second_solve == "escalate":
                solver.escalate_restart()
            x.from_numpy(np.zeros(size))
            try:
                result["second"] = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=maxiter)
            except Exception as exc:  # the test compares what each rank raised
                result["second"] = (type(exc).__name__, str(exc))
            result["second_x"] = x.to_numpy()[box[0] : box[1]]
            later = columns[len(result["columns"]) :]
            result["second_cycle"] = 1 + max((c["j"] for c in later), default=-1)
        return result

    return run


def _run_dense(a, b, **kw):
    world = LockstepWorld(len(DENSE_SPLIT))
    return world.run([_dense_program(world, r, a, b, **kw) for r in range(world.size)])


def _check_cycles(results, a, b, *, reorth, always=False):
    """Compare every restart, column and the last basis with dense Arnoldi, cycle by cycle."""
    columns = results[0]["columns"]
    lengths, starts = [], []
    for c in columns:
        if c["j"] == 0:
            lengths.append(0)
        lengths[-1] += 1
    for cycle in range(len(lengths)):
        start = np.concatenate([r["starts"][cycle] for r in results])
        # Each cycle starts from (b - A x) / beta of the iterate it begins with. The
        # residual cancels as x converges, so its rounding grows with ||b|| / ||r||.
        boundary = np.concatenate([r["boundaries"][cycle] for r in results])
        residual = b - a @ boundary
        tol = max(1e-12, 1e-13 * np.linalg.norm(b) / np.linalg.norm(residual))
        assert abs(np.linalg.norm(start) - 1.0) <= 1e-14
        assert np.abs(start - residual / np.linalg.norm(residual)).max() <= tol, cycle
        starts.append(start)
    want, basis_ref = dense_cycles(a, starts, lengths, reorth=reorth, always=always)
    assert len(want) == len(columns)
    for got, ref in zip(columns, want, strict=True):
        j = got["j"]
        calls = [c[:2] if c[0] == "lanes" else c[:1] for c in got["calls"]]
        if always:
            # Both projections, then the norm: three collectives per column.
            assert calls == [("lanes", j + 1), ("lanes", j + 1), ("sum",)]
        else:
            shape = [("lanes", j + 2), ("sum",)]
            if ref["second"]:
                shape += [("lanes", j + 1), ("sum",)]
            assert calls == shape
        hess = np.append(got["h"], got["h_next"])
        assert excess(hess, np.append(ref["h"], ref["h_next"])) <= 1.0
    for r in results[1:]:
        for c0, c in zip(columns, r["columns"], strict=True):
            assert c0["h"].tobytes() == c["h"].tobytes() and c0["h_next"] == c["h_next"]
    # The last cycle's basis: orthonormal, and the dense one. A solve that did not
    # converge has already overwritten column 0 with the next cycle's start.
    used = basis_ref.shape[1]
    first = 0 if results[0]["out"][0] == 0 else 1
    basis = np.concatenate([r["basis"] for r in results])[:, first:used]
    basis_ref = basis_ref[:, first:]
    used -= first
    assert np.abs(basis.T @ basis - np.eye(used)).max() <= 1e-12
    assert excess(basis, basis_ref) <= 1.0
    return want, len(lengths)


def _local_decision(column, rank_result_column):
    """The DGKS decision this rank would take from its own share of the two norms."""
    j = column["j"]
    first, norm_after = rank_result_column["calls"][0], rank_result_column["calls"][1]
    assert first[0] == "lanes" and first[1] == j + 2 and norm_after[0] == "sum"
    w_before_sq, h_next_sq = first[3][j + 1], norm_after[2][0]
    if w_before_sq <= 0.0:
        return None  # a rank that owns nothing has no opinion
    return bool(h_next_sq**0.5 < 0.7 * w_before_sq**0.5)


def _expected_backend(variant):
    return VARIANTS[variant][1].get("small_solve_backend", "host")


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize(
    ("seed", "eps"),
    [(0, 0.1), (3, 0.15)],
    ids=["every-column-nearly-dependent", "mixed-decisions"],
)
def test_dense_nonnormal_restarted_solve_matches_dense_arnoldi_column_by_column(seed, eps, variant):
    _skip_without_device(VARIANTS[variant][1])
    a, b = dense_problem(seed, eps)
    x_ref, cols_ref, _, info_ref, it_ref, res_ref = reference_gmres(
        a, b, restart=RESTART, rtol=1e-12, maxiter=200, reorth=True
    )
    # The fixture keeps every DGKS ratio away from 0.7, so rounding cannot flip a decision.
    assert min(abs(c["ratio"] - 0.7) for c in cols_ref) > 1e-3
    results = _run_dense(a, b, reorth=True, variant=variant)
    check_lockstep(results)
    assert {r["backend"] for r in results} == {_expected_backend(variant)}

    info, iterations, residual = results[0]["out"]
    assert (info, iterations) == (info_ref, it_ref) == (0, it_ref)
    assert iterations >= 2 * RESTART  # at least two restart cycles
    x = np.concatenate([r["x"] for r in results])
    assert excess(x, x_ref) <= 1.0
    assert excess(x, np.linalg.solve(a, b)) <= 1.0
    true_residual = np.linalg.norm(b - a @ x)
    assert residual == pytest.approx(true_residual, rel=1e-6, abs=1e-14)
    assert residual == pytest.approx(res_ref, rel=1e-3, abs=1e-14)
    assert residual <= 1e-12 * np.linalg.norm(b)

    columns = results[0]["columns"]
    assert len(columns) == len(cols_ref) == iterations
    seconds = [len(c["calls"]) == 4 for c in columns]
    assert seconds == [c["second"] for c in cols_ref]
    assert any(seconds)
    if eps > 0.1:
        assert not all(seconds)
    want, cycles = _check_cycles(results, a, b, reorth=True)
    assert cycles >= 2
    assert min(abs(c["ratio"] - 0.7) for c in want) > 1e-3

    # Some rank's own share would have decided differently in at least one column.
    disagreements = 0
    for k, c in enumerate(columns):
        for r in results:
            local = _local_decision(c, r["columns"][k])
            disagreements += local is not None and local != seconds[k]
    assert disagreements > 0


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_dense_always_policy_and_maxiter_on_every_rank(variant):
    """Forced reorthogonalization: GMRESSolver asks for it, the fused classes have it by
    default."""
    _skip_without_device(VARIANTS[variant][1])
    a, b = dense_problem(3, 0.15)
    maxiter = 2 * RESTART + 2
    forced = (True, "always") if VARIANTS[variant][0] is GMRESSolver else (None, None)
    results = _run_dense(a, b, reorth=forced[0], policy=forced[1], maxiter=maxiter, variant=variant)
    check_lockstep(results)
    assert {(r["backend"], r["policy"]) for r in results} == {
        (_expected_backend(variant), "always")
    }
    assert results[0]["out"][:2] == (1, maxiter)
    # The always policy is the dense CGS2 Arnoldi.
    x_ref, *_ = reference_gmres(a, b, restart=RESTART, rtol=1e-12, maxiter=maxiter, reorth=True)
    x = np.concatenate([r["x"] for r in results])
    assert excess(x, x_ref, 1e-8) <= 1.0
    _, cycles = _check_cycles(results, a, b, reorth=True, always=True)
    assert cycles == 3


# ---------------------------------------------------------------------------
# Slab operators with ghosts, padding and preconditioners.
# ---------------------------------------------------------------------------

# name: (kind, preconditioner, reorth, policy, reduction mode, block MGS)
SLAB_CASES = {
    "scalar-plain": ("scalar", None, False, "dgks", "kahan", True),
    "scalar-dgks": ("scalar", None, True, "dgks", "kahan", True),
    "scalar-dgks-pairwise": ("scalar", None, True, "dgks", "pairwise", True),
    "scalar-mgs": ("scalar", None, True, "dgks", "kahan", False),
    "vector-always": ("vector", None, True, "always", "kahan", True),
    "vector-diag-dgks": ("vector", "diag", True, "dgks", "kahan", True),
    "vector-block-dgks": ("vector", "block", True, "dgks", "kahan", True),
}
SHIFT, CONV, SLAB_RESTART = 0.5, 0.8, 8


def _layout(kind, dims):
    if kind == "scalar":
        return LayoutSpec(ndim=2, dims=dims, kind="scalar")
    return LayoutSpec(ndim=2, dims=dims, kind="vector", vec_dim=3)


def _slab_rhs(kind):
    b = np.random.default_rng(7).standard_normal((NX, NY, *components(kind)))
    b[: SPLITS["three_with_empty"][-1][0]] *= 1e-3
    return b


def _slab_precond(name, layout, solver, piece, kind, shift=SHIFT):
    if name is None:
        return None
    if name == "diag":
        (d,) = new_fields(solver, ["d"])
        d.from_numpy(piece.scatter(diagonal(kind, shift)).astype(d.to_numpy().dtype))
        return DiagonalPreconditioner(layout, d)
    blocks = piece.scatter(diagonal_blocks(shift))
    precond = BlockJacobiPreconditioner(layout)
    precond.set_assembler(lambda M: M.from_numpy(blocks))
    precond.assemble()
    return precond


def _slab_solver(layout, case, space=None, dtype=ti.f64, variant="gmres"):
    _, _, reorth, policy, mode, block = case
    cls, options = VARIANTS[variant]
    options = {"small_solve_backend": "host", **options}
    solver = cls(
        layout,
        dtype=dtype,
        restart=SLAB_RESTART,
        reorth=reorth,
        reorth_policy=policy,
        reduction_mode=mode,
        space=space,
        **options,
    )
    solver._block_mgs = block
    return solver


def _slab_program(
    world, split, rank, case, *, dtype=ti.f64, shift=SHIFT, rtol=1e-12, variant="gmres"
):
    kind, pre = case[0], case[1]
    piece = SlabPiece(split, rank)
    layout = _layout(kind, piece.dims)
    provider = RecordingReductions(world.reductions(rank))
    space = CollectiveSpace(layout, (piece.box, (0, NY)), provider, dtype=dtype)
    solver = _slab_solver(layout, case, space, dtype=dtype, variant=variant)
    b, x = new_fields(solver, ["b", "x"])
    np_dtype = b.to_numpy().dtype
    solver.set_operator(make_operator(world, rank, piece, kind, shift, CONV))
    b.from_numpy(piece.scatter(_slab_rhs(kind)).astype(np_dtype))
    x.from_numpy(np.zeros(b.shape + tuple(components(kind)), dtype=np_dtype))
    precond = _slab_precond(pre, layout, solver, piece, kind, shift)

    def run():
        out = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=400, precond=precond)
        return {
            "out": out,
            "x": x.to_numpy()[piece.owned_sel()].astype(np.float64),
            "log": provider.log,
            "backend": solver.small_solve_backend,
        }

    return run


def _slab_serial(case, variant="gmres"):
    kind, pre = case[0], case[1]
    layout = _layout(kind, (NX, NY))
    solver = _slab_solver(layout, case, variant=variant)
    solver.set_operator(lambda y, v: y.from_numpy(apply_global(v.to_numpy(), kind, SHIFT, CONV)))
    b, x = new_fields(solver, ["b", "x"])
    b.from_numpy(_slab_rhs(kind))
    whole = SlabPiece.__new__(SlabPiece)
    whole.lo, whole.hi, whole.box, whole.dims = 0, NX, (0, NX), (NX, NY)
    precond = _slab_precond(pre, layout, solver, whole, kind)
    return solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=400, precond=precond)


# The fused classes and the device small solve on the block Gram-Schmidt cases (the MGS
# seam always runs the host small solve).
SLAB_VARIANT_CASES = [
    pytest.param(name, split, variant, id=f"{name}-{split}-{variant}")
    for variant in ("fused", "v2-auto", "gmres-device", "fused-device", "v2-device")
    for name in ("scalar-plain", "scalar-dgks-pairwise", "vector-always", "vector-block-dgks")
    for split in ("three_with_empty", "one")
]


@pytest.mark.parametrize(
    ("name", "split", "variant"),
    [
        pytest.param(name, split, "gmres", id=f"{name}-{split}")
        for name in sorted(SLAB_CASES)
        for split in ("two_unequal", "three_with_empty", "one")
    ]
    + SLAB_VARIANT_CASES,
)
def test_slab_solve_matches_the_dense_solution_on_every_rank(name, split, variant):
    _skip_without_device(VARIANTS[variant][1])
    case = SLAB_CASES[name]
    kind = case[0]
    world = LockstepWorld(len(SPLITS[split]))
    results = world.run(
        [_slab_program(world, split, r, case, variant=variant) for r in range(world.size)]
    )
    outs = [r["out"] for r in results]
    assert len({(i, it, np.float64(res).tobytes()) for i, it, res in outs}) == 1, outs
    logs = [reduced_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs)
    assert (len(results[0]["log"]) > 3) == (world.size > 1)
    assert {r["backend"] for r in results} == {_expected_backend(variant)}

    info, iterations, residual = outs[0]
    assert info == 0, outs[0]
    assert iterations > SLAB_RESTART
    x = np.concatenate([r["x"] for r in results], axis=0)
    b = _slab_rhs(kind)
    expected = np.linalg.solve(dense_matrix(kind, SHIFT, CONV), b.ravel()).reshape(b.shape)
    assert excess(x, expected) <= 1.0
    true_residual = np.linalg.norm(b - apply_global(x, kind, SHIFT, CONV))
    assert residual == pytest.approx(true_residual, rel=1e-6, abs=1e-15)
    assert residual <= 1e-12 * np.linalg.norm(b) * (1 + 1e-6)
    _, it_serial, _ = _slab_serial(case, variant)
    assert abs(iterations - it_serial) <= max(2, it_serial // 10), (iterations, it_serial)


# f32 fields (well conditioned, shift 4, so that a 1e-6 residual pins the solution to 1e-5).
F32_CASES = {
    "scalar-dgks": ("scalar", None, True, "dgks", "kahan", True),
    "vector-always-diag": ("vector", "diag", True, "always", "kahan", True),
}


@pytest.mark.parametrize("variant", ["gmres", "fused", "v2-auto", "v2-device"])
@pytest.mark.parametrize("name", sorted(F32_CASES))
def test_f32_slab_solve_matches_the_dense_solution_on_every_rank(taichi_suite_init, name, variant):
    taichi_suite_init(default_fp=ti.f32)
    _skip_without_device(VARIANTS[variant][1])
    case, shift = F32_CASES[name], 4.0
    kind = case[0]
    world = LockstepWorld(3)
    results = world.run(
        [
            _slab_program(
                world,
                "three_with_empty",
                r,
                case,
                dtype=ti.f32,
                shift=shift,
                rtol=1e-6,
                variant=variant,
            )
            for r in range(3)
        ]
    )
    check_lockstep(results)
    assert {r["backend"] for r in results} == {_expected_backend(variant)}
    info, _, residual = results[0]["out"]
    assert info == 0, results[0]["out"]
    x = np.concatenate([r["x"] for r in results], axis=0)
    b = _slab_rhs(kind)
    expected = np.linalg.solve(dense_matrix(kind, shift, CONV), b.ravel()).reshape(b.shape)
    assert excess(x, expected, 1e-5) <= 1.0
    assert residual <= 1e-6 * np.linalg.norm(b) * (1 + 1e-5)


@pytest.mark.parametrize("variant", ["gmres", "gmres-device", "fused", "v2-auto", "v2-device"])
def test_f32_products_are_formed_in_the_reduction_dtype(taichi_suite_init, variant):
    """``A = 1e20 [[0, 1], [1, 0]]``, ``b = e_1``: the first projected vector is ``1e20 e_2``,
    whose square overflows f32 although its norm does not. Two ranks own one row each.

    The first column is orthogonal to the start vector, so its incoming squared norm
    (about 1e40) must reach the DGKS test finite, and the column takes no second
    projection."""
    taichi_suite_init(default_fp=ti.f32)
    if resolve_reduce_dtype(ti.f32) != ti.f64:
        pytest.skip("1e40 needs an f64 reduction dtype; this backend reduces f32 in f32")
    cls, options = VARIANTS[variant]
    _skip_without_device(options)
    a = 1e20 * np.array([[0.0, 1.0], [1.0, 0.0]])
    world = LockstepWorld(2)
    programs = []
    for rank in range(2):
        layout = LayoutSpec(ndim=1, dims=(3,), kind="scalar")  # ghost, owned row, ghost
        provider = InputRecording(world.reductions(rank))
        space = CollectiveSpace(layout, ((1, 2),), provider, dtype=ti.f32)
        solver = cls(
            layout, dtype=ti.f32, reorth=True, reorth_policy="dgks", space=space, **options
        )
        b, x = new_fields(solver, ["b", "x"])
        columns = record_columns(solver, provider)

        def apply(y, v, rank=rank):
            full = np.concatenate(world.allgather(rank, v.to_numpy()[1:2].astype(np.float64)))
            y.from_numpy(np.array([np.nan, a[rank] @ full, np.nan], dtype=np.float32))

        solver.set_operator(apply)
        b.from_numpy(np.array([np.nan, 1.0 - rank, np.nan], dtype=np.float32))

        def run(solver=solver, b=b, x=x, provider=provider, columns=columns):
            out = solver.solve(b, x, rtol=1e-6, atol=0.0, maxiter=4)
            return {
                "out": out,
                "x": float(x.to_numpy()[1]),
                "log": provider.log,
                "columns": columns,
            }

        programs.append(run)
    results = world.run(programs)
    check_lockstep(results)
    assert results[0]["out"][:2] == (0, 2), results[0]["out"]
    x = np.array([r["x"] for r in results])
    np.testing.assert_allclose(x, [0.0, 1e-20], rtol=1e-6, atol=1e-30)
    for r in results:
        first = r["columns"][0]
        calls = first["calls"]
        assert [c[:2] if c[0] == "lanes" else c[:1] for c in calls] == [("lanes", 2), ("sum",)]
        w_before_sq = calls[0][4][1]  # reduced lane 1 of column 0
        assert np.isfinite(w_before_sq)
        assert w_before_sq == pytest.approx(1e40, rel=1e-6)
        assert first["h_next"] == pytest.approx(1e20, rel=1e-6)


# ---------------------------------------------------------------------------
# Happy breakdown and the solve-entry agreement.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["gmres", "gmres-device", "fused", "v2-auto"])
@pytest.mark.parametrize("reorth", [False, True])
def test_happy_breakdown_is_taken_on_every_rank(reorth, variant):
    """``A = 2.5 I`` and ``b = 4 e_k`` on one rank: ``w`` projects to exactly zero."""
    _skip_without_device(VARIANTS[variant][1])
    cls, options = VARIANTS[variant]
    world = LockstepWorld(3)
    k = (9, 2)  # a point owned by the last rank of the three-rank split
    programs = []
    for r in range(3):
        piece = SlabPiece("three_with_empty", r)
        layout = _layout("scalar", piece.dims)
        provider = InputRecording(world.reductions(r))
        space = CollectiveSpace(layout, (piece.box, (0, NY)), provider)
        solver = cls(layout, reorth=reorth, space=space, **options)

        def apply(y, v, piece=piece):
            vs = v.to_numpy()
            ys = np.full(vs.shape, np.nan)
            ys[piece.owned_sel()] = 2.5 * vs[piece.owned_sel()]
            y.from_numpy(ys)

        solver.set_operator(apply)
        b, x = new_fields(solver, ["b", "x"])
        rhs = np.zeros((NX, NY))
        rhs[k] = 4.0
        b.from_numpy(piece.scatter(rhs))
        columns = record_columns(solver, provider)

        def run(solver=solver, b=b, x=x, piece=piece, provider=provider, columns=columns):
            out = solver.solve(b, x, rtol=1e-12, atol=0.0)
            return {
                "out": out,
                "log": provider.log,
                "x": x.to_numpy()[piece.owned_sel()],
                "columns": columns,
            }

        programs.append(run)
    results = world.run(programs)
    check_lockstep(results)
    assert results[0]["out"][:2] == (0, 1)
    assert all(r["columns"][0]["h_next"] == 0.0 for r in results)
    x = np.concatenate([r["x"] for r in results], axis=0)
    expected = np.zeros((NX, NY))
    expected[k] = 1.6
    assert excess(x, expected) <= 1.0


def _agreement_program(world, rank, cls=GMRESSolver, block_mgs=True, **overrides):
    piece = SlabPiece("two_unequal", rank)
    layout = _layout("scalar", piece.dims)
    space = CollectiveSpace(layout, (piece.box, (0, NY)), world.reductions(rank))
    solver = cls(layout, space=space, **overrides)
    if isinstance(solver, GMRESSolver):
        solver._block_mgs = block_mgs
    b, x = new_fields(solver, ["b", "x"])
    b.fill(1.0)
    solver.set_operator(make_operator(world, rank, piece, "scalar", SHIFT, CONV))

    def run():
        try:
            return ("ok", solver.solve(b, x, rtol=1e-10, atol=0.0))
        except Exception as exc:  # the test compares what each rank raised
            return (type(exc).__name__, str(exc))

    return run


AGREEMENT_CASES = {
    "restart": ({"restart": 7}, "CollectiveFailure", "restart"),
    "reorth": ({"reorth": True}, "CollectiveFailure", "reorth"),
    "gmres_vs_cg": ({"cls": CGPCGSolver}, "CollectiveFailure", "solver class"),
    "block_mgs": ({"block_mgs": False}, "CollectiveFailure", "block MGS"),
}


@pytest.mark.parametrize("name", sorted(AGREEMENT_CASES))
def test_one_rank_s_gmres_setting_is_the_same_error_on_every_rank(monkeypatch, name):
    import _helpers.fake_ranks as fake_ranks

    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    overrides, expected, fragment = AGREEMENT_CASES[name]
    world = LockstepWorld(2)
    results = world.run([_agreement_program(world, 0), _agreement_program(world, 1, **overrides)])
    assert [r[0] for r in results] == [expected, expected], results
    assert any(fragment in r[1] for r in results), results


def test_reorth_policy_mismatch_is_named_when_the_policy_is_read(monkeypatch):
    import _helpers.fake_ranks as fake_ranks

    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    world = LockstepWorld(2)
    results = world.run(
        [
            _agreement_program(world, 0, reorth=True),
            _agreement_program(world, 1, reorth=True, reorth_policy="always"),
        ]
    )
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert any("reorth_policy" in r[1] for r in results), results


# The fused classes differ from GMRESSolver only in their defaults; given the same settings
# they make the same collectives, and still the class must match.
SAME_SETTINGS = {"restart": 30, "reorth": True, "reorth_policy": "always"}
MISMATCHES = {
    "fused_vs_v2": (
        {"cls": GMRESSolverFused},
        {"cls": GMRESSolverFusedV2},
        "solver class",
    ),
    "fused_vs_gmres": (
        {"cls": GMRESSolverFused},
        {"cls": GMRESSolver, **SAME_SETTINGS},
        "solver class",
    ),
    "v2_vs_gmres": (
        {"cls": GMRESSolverFusedV2},
        {"cls": GMRESSolver, **SAME_SETTINGS},
        "solver class",
    ),
    "host_vs_device": (
        {"cls": GMRESSolverFused},
        {"cls": GMRESSolverFused, "small_solve_backend": "device"},
        "small_solve_backend",
    ),
    "fused_restart": (
        {"cls": GMRESSolverFused},
        {"cls": GMRESSolverFused, "restart": 20},
        "restart",
    ),
}


@pytest.mark.parametrize("name", sorted(MISMATCHES))
def test_a_fused_class_or_backend_mismatch_fails_on_every_rank(monkeypatch, name):
    import _helpers.fake_ranks as fake_ranks

    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    rank0, rank1, fragment = MISMATCHES[name]
    _skip_without_device(rank1)
    world = LockstepWorld(2)
    results = world.run(
        [_agreement_program(world, 0, **rank0), _agreement_program(world, 1, **rank1)]
    )
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert all(fragment in r[1] for r in results), results


def test_an_unsupported_device_small_solve_on_one_rank_fails_on_every_rank(monkeypatch):
    """Rank 1's Taichi lacks the device small solve: its construction error waits for the
    agreement, and both ranks raise it there."""
    import _helpers.fake_ranks as fake_ranks

    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    world = LockstepWorld(2)
    rank0 = _agreement_program(world, 0, cls=GMRESSolverFusedV2)
    monkeypatch.setattr(ti, "nw", None, raising=False)
    rank1 = _agreement_program(world, 1, cls=GMRESSolverFusedV2, small_solve_backend="device")
    monkeypatch.undo()
    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    results = world.run([rank0, rank1])
    assert [r[0] for r in results] == ["CollectiveFailure"] * 2, results
    assert any("device GMRES requires" in r[1] for r in results), results


# Rank 1's differences from rank 0 that change no collective, and so pass the agreement.
IGNORED_DIFFERENCES = {
    "matching": ({}, {}),
    "policy_without_reorth": ({}, {"reorth_policy": "always"}),
    "policy_on_the_mgs_seam": (
        {"reorth": True, "block_mgs": False},
        {"reorth": True, "block_mgs": False, "reorth_policy": "always"},
    ),
    "reduction_mode": ({}, {"reduction_mode": "pairwise"}),
    "fused_two_phase": (
        {"cls": GMRESSolverFused},
        {"cls": GMRESSolverFused, "use_two_phase": True},
    ),
    "small_solve_on_the_mgs_seam": (
        {"block_mgs": False},
        {"block_mgs": False, "small_solve_backend": "device"},
    ),
}


@pytest.mark.parametrize("name", sorted(IGNORED_DIFFERENCES))
def test_options_that_change_no_collective_pass_the_agreement(name):
    rank0, rank1 = IGNORED_DIFFERENCES[name]
    _skip_without_device(rank1)
    world = LockstepWorld(2)
    results = world.run(
        [_agreement_program(world, 0, **rank0), _agreement_program(world, 1, **rank1)]
    )
    assert [r[0] for r in results] == ["ok", "ok"], results
    assert results[0][1][0] == 0


# ---------------------------------------------------------------------------
# Failure on one rank, and a solver used for more than one solve.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("policy", ["dgks", None])
def test_an_owned_nan_on_one_rank_is_the_same_breakdown_on_every_rank(variant, policy):
    """``policy=None``: the class default (always for the fused classes)."""
    _skip_without_device(VARIANTS[variant][1])
    a, b = dense_problem(0, 0.1)
    world = LockstepWorld(len(DENSE_SPLIT))
    # Rank 2's fifth operator call (an Arnoldi column of the first cycle) is poisoned.
    results = world.run(
        [
            _dense_program(
                world, r, a, b, reorth=True, policy=policy, nan_at=(2, 5), variant=variant
            )
            for r in range(world.size)
        ]
    )
    check_lockstep(results)
    assert {r["backend"] for r in results} == {_expected_backend(variant)}
    info, iterations, _ = results[0]["out"]
    assert (info, iterations) == (2, 4)


@pytest.mark.parametrize("variant", ["gmres", "gmres-device", "fused", "v2-auto", "v2-device"])
@pytest.mark.parametrize("second", ["repeat", "escalate"])
def test_a_second_solve_on_the_same_solvers_agrees_on_every_rank(second, variant):
    _skip_without_device(VARIANTS[variant][1])
    a, b = dense_problem(0, 0.1)
    world = LockstepWorld(len(DENSE_SPLIT))
    results = world.run(
        [
            _dense_program(world, r, a, b, reorth=True, second_solve=second, variant=variant)
            for r in range(world.size)
        ]
    )
    seconds = [r["second"] for r in results]
    assert len({(i, it, np.float64(res).tobytes()) for i, it, res in seconds}) == 1, seconds
    x = np.concatenate([r["second_x"] for r in results])
    assert excess(x, np.linalg.solve(a, b)) <= 1.0
    if second == "repeat":
        # The same solve again: the same answer, bit for bit.
        assert seconds[0] == results[0]["out"]
        assert {r["second_cycle"] for r in results} == {RESTART}
        assert x.tobytes() == np.concatenate([r["x"] for r in results]).tobytes()
    else:
        # The second solve runs cycles of 12 columns instead of 6.
        assert seconds[0][0] == 0
        assert {r["second_cycle"] for r in results} == {2 * RESTART}


def test_escalating_the_restart_on_one_rank_only_fails_on_every_rank(monkeypatch):
    import _helpers.fake_ranks as fake_ranks

    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    a, b = dense_problem(0, 0.1)
    world = LockstepWorld(len(DENSE_SPLIT))
    results = world.run(
        [
            _dense_program(
                world, r, a, b, reorth=True, second_solve="escalate" if r == 2 else "repeat"
            )
            for r in range(world.size)
        ]
    )
    assert {r["second"][0] for r in results} == {"CollectiveFailure"}
    assert any("restart" in r["second"][1] for r in results)


# ---------------------------------------------------------------------------
# The solution update applies every correction at the basis dtype.
# ---------------------------------------------------------------------------

# name: (default_fp, A = scale I, expected x[0] for b = e_1)
EXTREME_CORRECTIONS = {
    # A one-column happy breakdown with y_0 = 2^-104, below the old 1e-30 cutoff.
    "tiny": (ti.f64, 2.0**104, 2.0**-104),
    # f64 fields under an f32 default: y_0 = 2^140 does not fit an f32 coefficient.
    "huge": (ti.f32, 2.0**-140, 2.0**140),
}


@pytest.mark.parametrize("world_size", [1, 2], ids=["serial", "two-ranks"])
@pytest.mark.parametrize("backend", ["host", "device"])
@pytest.mark.parametrize("name", sorted(EXTREME_CORRECTIONS))
def test_an_extreme_correction_reaches_the_iterate(taichi_suite_init, name, backend, world_size):
    """``A = c I``, ``b = e_1``, ``x = 0``: one column, happy breakdown, ``x = e_1 / c``.

    Serially the solver holds both rows; on two ranks each owns one row between ghosts."""
    default_fp, scale, expected = EXTREME_CORRECTIONS[name]
    taichi_suite_init(default_fp=default_fp)
    _skip_without_device({"small_solve_backend": backend})

    def program(world, rank):
        if world is None:
            layout = LayoutSpec(ndim=1, dims=(2,), kind="scalar")
            space, owned, rhs = None, slice(0, 2), np.array([1.0, 0.0])
        else:
            layout = LayoutSpec(ndim=1, dims=(3,), kind="scalar")  # ghost, owned row, ghost
            space = CollectiveSpace(layout, ((1, 2),), world.reductions(rank))
            owned, rhs = slice(1, 2), np.array([np.nan, 1.0 - rank, np.nan])
        solver = GMRESSolver(layout, dtype=ti.f64, small_solve_backend=backend, space=space)
        b, x = new_fields(solver, ["b", "x"])

        def apply(y, v):
            ys = np.full(v.shape, np.nan)
            ys[owned] = scale * v.to_numpy()[owned]
            y.from_numpy(ys)

        solver.set_operator(apply)
        b.from_numpy(rhs)

        def run():
            out = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=20)
            return {"out": out, "x": x.to_numpy()[owned], "backend": solver.small_solve_backend}

        return run

    if world_size == 1:
        results = [program(None, 0)()]
    else:
        world = LockstepWorld(2)
        results = world.run([program(world, r) for r in range(2)])
    assert {r["backend"] for r in results} == {backend}
    assert {r["out"][:2] for r in results} == {(0, 1)}, [r["out"] for r in results]
    x = np.concatenate([r["x"] for r in results])
    np.testing.assert_allclose(x, [expected, 0.0], rtol=1e-12, atol=0.0)

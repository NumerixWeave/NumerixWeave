"""CG, PCG, BiCGSTAB and MINRES on emulated ranks through a ``CollectiveSpace``.

Each emulated rank (``_helpers.fake_ranks.LockstepWorld``) holds its slab of a 2-D grid with
ghost planes and, on some ranks, a padding plane; one split has a rank that owns nothing
(``_helpers.slab_krylov``). Non-owned rows of every operator output, right-hand side and
preconditioner datum hold NaN, so a reduction or a preconditioner apply that read them would
poison the solve. The preconditioners get the completed diagonal or ``3 x 3`` diagonal
blocks on owned points.

Oracles: ``numpy.linalg.solve`` on the assembled global matrix (SPD, nonsymmetric and
indefinite), the true residual of the gathered solution, and, for the iteration count, the
serial solver on the whole grid without a space. Parity rule per quantity:
``|d - s| <= rtol |s| + rtol max|s|``, rtol 1e-10 (f64) or 1e-5 (f32). Every rank must
return the same ``(info, iterations, residual)`` bit for bit and must have seen the same
sequence of reduced values bit for bit (each per-iteration global residual, curvature and
inner product is one of them). The deliberately broken case, an operator that skips its
ghost refresh, misses the dense solution by more than 10^3 times the tolerance.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import LockstepWorld
from _helpers.krylov_problems import new_fields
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
    log_bits,
    make_operator,
)

from tisolvers.linear import (
    BiCGSTABSolver,
    BlockJacobiCholesky,
    BlockJacobiPreconditioner,
    CGPCGSolver,
    DiagonalPreconditioner,
    FGMRESSolver,
    GMRESSolver,
    LayoutSpec,
    MINRESSolver,
    PreconditionerBase,
)
from tisolvers.utils.collective import CollectiveSpace

SOLVERS = {"cg": CGPCGSolver, "bicgstab": BiCGSTABSolver, "minres": MINRESSolver}
MAXITER = 800

# name: (solver, kind, preconditioner, shift, convection, solver rtol, reduction mode)
CASES = {
    "cg-scalar": ("cg", "scalar", None, 0.5, 0.0, 1e-13, "kahan"),
    "cg-vector": ("cg", "vector", None, 0.5, 0.0, 1e-13, "kahan"),
    "pcg-diag-scalar": ("cg", "scalar", "diag", 0.5, 0.0, 1e-13, "kahan"),
    "pcg-diag-scalar-pairwise": ("cg", "scalar", "diag", 0.5, 0.0, 1e-13, "pairwise"),
    "pcg-diag-vector": ("cg", "vector", "diag", 0.5, 0.0, 1e-13, "kahan"),
    "pcg-block3-vector": ("cg", "vector", "block", 0.5, 0.0, 1e-13, "kahan"),
    "pcg-cholesky3-vector": ("cg", "vector", "cholesky", 0.5, 0.0, 1e-13, "kahan"),
    "bicgstab-scalar": ("bicgstab", "scalar", None, 0.5, 0.8, 1e-12, "kahan"),
    "bicgstab-diag-vector": ("bicgstab", "vector", "diag", 0.5, 0.8, 1e-12, "kahan"),
    "bicgstab-block3-vector": ("bicgstab", "vector", "block", 0.5, 0.8, 1e-12, "kahan"),
    # MINRES updates x by a recurrence whose rounding grows with the condition number, so on these
    # operators the true residual can stall above 1e-12. At 5e-12 the 1e-10 on x still holds.
    "minres-scalar-indefinite": ("minres", "scalar", None, -1.5, 0.0, 5e-12, "kahan"),
    "minres-vector-indefinite": ("minres", "vector", None, -1.5, 0.0, 5e-12, "kahan"),
}
# f32: well conditioned (shift 4) so that a 1e-6 residual pins the solution to 1e-5.
F32_CASES = {
    "cg-scalar": ("cg", "scalar", None, 4.0, 0.0, 1e-6, "kahan"),
    "pcg-diag-vector": ("cg", "vector", "diag", 4.0, 0.0, 1e-6, "kahan"),
    "bicgstab-scalar": ("bicgstab", "scalar", None, 4.0, 0.8, 1e-6, "kahan"),
    "minres-vector": ("minres", "vector", None, 4.0, 0.0, 1e-6, "kahan"),
}


def _layout(kind, dims):
    if kind == "scalar":
        return LayoutSpec(ndim=2, dims=dims, kind="scalar")
    return LayoutSpec(ndim=2, dims=dims, kind="vector", vec_dim=3)


def _rhs(kind, forcing):
    rng = np.random.default_rng(7)
    b = rng.standard_normal((NX, NY, *components(kind)))
    if forcing == "one_owner":
        # Nonzero only on the planes of the last rank of the three-rank split.
        b[: SPLITS["three_with_empty"][-1][0]] = 0.0
    return b


def _preconditioner(name, layout, solver, piece, kind, shift, sign=1.0):
    if name is None:
        return None
    if name == "diag":
        (d,) = new_fields(solver, ["d"])
        d.from_numpy(piece.scatter(sign * diagonal(kind, shift)).astype(d.to_numpy().dtype))
        return DiagonalPreconditioner(layout, d)
    blocks = piece.scatter(diagonal_blocks(shift))
    cls = BlockJacobiPreconditioner if name == "block" else BlockJacobiCholesky
    precond = cls(layout)
    precond.set_assembler(lambda M: M.from_numpy(blocks))
    precond.assemble()
    return precond


def _rank_program(
    world, split, rank, case, forcing, dtype, *, stale=False, period=None, maxiter=MAXITER
):
    solver_name, kind, pre, shift, conv, rtol, mode = case
    piece = SlabPiece(split, rank)
    layout = _layout(kind, piece.dims)
    provider = RecordingReductions(world.reductions(rank))
    space = CollectiveSpace(layout, (piece.box, (0, NY)), provider, dtype=dtype)
    kwargs = {} if period is None else {"residual_replace_period": period}
    if solver_name == "cg" and pre is not None:
        # Place z now: the ranks run in threads, and Taichi allocates on the main thread.
        kwargs["use_precond"] = True
    solver = SOLVERS[solver_name](layout, dtype=dtype, reduction_mode=mode, space=space, **kwargs)
    b, x = new_fields(solver, ["b", "x"])
    operator = make_operator(world, rank, piece, kind, shift, conv, stale=stale)
    counts = {"residual_matvecs": 0}

    def apply(y, v):
        # A matvec of the iterate itself is a true-residual evaluation.
        counts["residual_matvecs"] += v is x
        operator(y, v)

    solver.set_operator(apply)
    np_dtype = b.to_numpy().dtype
    b.from_numpy(piece.scatter(_rhs(kind, forcing)).astype(np_dtype))
    x.from_numpy(np.zeros(b.shape + tuple(components(kind)), dtype=np_dtype))
    precond = _preconditioner(pre, layout, solver, piece, kind, shift)

    def run():
        out = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=maxiter, precond=precond)
        return {
            "out": out,
            "x": x.to_numpy()[piece.owned_sel()].astype(np.float64),
            "log": provider.log,
            "backend": getattr(solver, "recurrence_backend", None),
            "residual_matvecs": counts["residual_matvecs"],
        }

    return run


def _serial(case, forcing, dtype):
    solver_name, kind, pre, shift, conv, rtol, mode = case
    layout = _layout(kind, (NX, NY))
    solver = SOLVERS[solver_name](layout, dtype=dtype, reduction_mode=mode)
    np_dtype = np.float32 if dtype == ti.f32 else np.float64
    solver.set_operator(
        lambda y, x: y.from_numpy(
            apply_global(x.to_numpy().astype(np.float64), kind, shift, conv).astype(np_dtype)
        )
    )
    b, x = new_fields(solver, ["b", "x"])
    b.from_numpy(_rhs(kind, forcing).astype(np_dtype))
    whole = SlabPiece.__new__(SlabPiece)
    whole.lo, whole.hi, whole.box, whole.dims = 0, NX, (0, NX), (NX, NY)
    precond = _preconditioner(pre, layout, solver, whole, kind, shift)
    return solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=MAXITER, precond=precond)


def _run(split, case, forcing, dtype=ti.f64, **kw):
    world = LockstepWorld(len(SPLITS[split]))
    programs = [
        _rank_program(world, split, r, case, forcing, dtype, **kw) for r in range(world.size)
    ]
    return world.run(programs)


def _excess(value, expected, rtol):
    bound = rtol * np.abs(expected) + rtol * np.abs(expected).max()
    return float(np.max(np.abs(value - expected) / bound))


def _check_lockstep(results):
    outs = [r["out"] for r in results]
    assert len({(i, it, np.float64(res).tobytes()) for i, it, res in outs}) == 1, outs
    logs = [log_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs), "ranks saw different reduced values"
    # One rank never calls its provider; several reduce every scalar through it.
    assert (len(results[0]["log"]) > 3) == (len(results) > 1)


def _check_solution(results, case, forcing, cmp_rtol):
    _, kind, _, shift, conv, rtol, _ = case
    info, it, res = results[0]["out"]
    assert info == 0, results[0]["out"]
    x = np.concatenate([r["x"] for r in results], axis=0)
    b = _rhs(kind, forcing)
    expected = np.linalg.solve(dense_matrix(kind, shift, conv), b.ravel()).reshape(b.shape)
    assert _excess(x, expected, cmp_rtol) <= 1.0
    bnorm = np.linalg.norm(b)
    true_res = np.linalg.norm(b - apply_global(x, kind, shift, conv))
    assert res <= rtol * bnorm * (1.0 + 1e-6)
    if cmp_rtol > 1e-6:
        assert true_res <= 10.0 * rtol * bnorm
    else:
        # BiCGSTAB reports its recursive residual; it tracks the true one to rounding.
        assert abs(res - true_res) <= 1e-3 * res + 1e-13 * bnorm
    return it


@pytest.mark.parametrize(
    ("split", "forcing"),
    [("two_unequal", "full"), ("three_with_empty", "one_owner"), ("one", "full")],
)
@pytest.mark.parametrize("name", sorted(CASES))
def test_distributed_solve_matches_the_dense_solution_on_every_rank(name, split, forcing):
    case = CASES[name]
    results = _run(split, case, forcing)
    _check_lockstep(results)
    it = _check_solution(results, case, forcing, 1e-10)
    if case[0] != "minres":
        assert {r["backend"] for r in results} == {"host"}
    _, it_serial, _ = _serial(case, forcing, ti.f64)
    # The same algorithm in another summation order; recorded, loosely bounded.
    assert abs(it - it_serial) <= max(3, it_serial // 10), (it, it_serial)


@pytest.mark.parametrize("name", sorted(F32_CASES))
def test_distributed_f32_solve_matches_dense_and_serial(taichi_suite_init, name):
    taichi_suite_init(default_fp=ti.f32)
    case = F32_CASES[name]
    results = _run("three_with_empty", case, "one_owner", dtype=ti.f32)
    _check_lockstep(results)
    _check_solution(results, case, "one_owner", 1e-5)


@pytest.mark.parametrize("name", ["cg-scalar", "pcg-diag-vector", "bicgstab-scalar"])
def test_residual_replacement_keeps_the_ranks_in_lockstep(name):
    case = CASES[name]
    results = _run("three_with_empty", case, "one_owner", period=3)
    _check_lockstep(results)
    it = _check_solution(results, case, "one_owner", 1e-10)
    replacements = (it - 1) // 3
    assert replacements >= 1
    # CG/PCG also recompute the residual at the start and at convergence, BiCGSTAB only
    # at the start; every other true-residual matvec is a replacement.
    base = 1 if case[0] == "bicgstab" else 2
    for r in results:
        assert r["residual_matvecs"] == base + replacements


def test_a_skipped_ghost_refresh_misses_the_dense_solution_by_far():
    case = CASES["cg-scalar"]
    results = _run("two_unequal", case, "full", stale=True)
    _check_lockstep(results)
    x = np.concatenate([r["x"] for r in results], axis=0)
    b = _rhs("scalar", "full")
    expected = np.linalg.solve(dense_matrix("scalar", 0.5, 0.0), b.ravel()).reshape(b.shape)
    assert _excess(x, expected, 1e-10) > 1e3


@pytest.mark.parametrize("solver_name", sorted(SOLVERS))
def test_zero_rhs_returns_at_once_on_every_rank(solver_name):
    case = (solver_name, "scalar", None, 0.5, 0.0, 1e-10, "kahan")
    world = LockstepWorld(3)
    results = world.run([_zeroed(world, "three_with_empty", r, case) for r in range(3)])
    _check_lockstep_short(results)
    assert results[0]["out"] == (0, 0, 0.0)


def _zeroed(world, split, rank, case):
    solver_name, kind, _, shift, conv, _, _ = case
    piece = SlabPiece(split, rank)
    layout = _layout(kind, piece.dims)
    provider = RecordingReductions(world.reductions(rank))
    space = CollectiveSpace(layout, (piece.box, (0, NY)), provider)
    solver = SOLVERS[solver_name](layout, space=space)
    solver.set_operator(make_operator(world, rank, piece, kind, shift, conv))
    b, x = new_fields(solver, ["b", "x"])
    b.from_numpy(piece.scatter(np.zeros((NX, NY)), fill=np.nan))

    def run():
        return {"out": solver.solve(b, x, rtol=1e-10, atol=0.0), "log": provider.log}

    return run


def _check_lockstep_short(results):
    outs = [r["out"] for r in results]
    assert len({(i, it, np.float64(res).tobytes()) for i, it, res in outs}) == 1, outs
    logs = [log_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs)


def test_maxiter_is_reported_on_every_rank():
    case = CASES["minres-scalar-indefinite"]
    world = LockstepWorld(3)
    programs = [
        _rank_program(world, "three_with_empty", r, case, "one_owner", ti.f64, maxiter=7)
        for r in range(3)
    ]
    results = world.run(programs)
    _check_lockstep(results)
    assert results[0]["out"][:2] == (1, 7)


def test_cg_curvature_breakdown_is_taken_on_every_rank_at_the_same_iteration():
    # A strongly indefinite operator (mean diagonal -1): p.Ap is not positive.
    case = ("cg", "scalar", None, -6.0, 0.0, 1e-13, "kahan")
    results = _run("three_with_empty", case, "one_owner")
    _check_lockstep(results)
    info, it, _ = results[0]["out"]
    info_s, it_s, _ = _serial(case, "one_owner", ti.f64)
    assert (info, it) == (info_s, it_s) == (2, it_s)


def test_pcg_negative_preconditioner_breaks_down_on_every_rank():
    world = LockstepWorld(3)
    programs = []
    for r in range(3):
        piece = SlabPiece("three_with_empty", r)
        layout = _layout("scalar", piece.dims)
        provider = RecordingReductions(world.reductions(r))
        space = CollectiveSpace(layout, (piece.box, (0, NY)), provider)
        solver = CGPCGSolver(layout, space=space, use_precond=True)
        solver.set_operator(make_operator(world, r, piece, "scalar", 0.5, 0.0))
        b, x = new_fields(solver, ["b", "x"])
        b.from_numpy(piece.scatter(_rhs("scalar", "one_owner")))
        precond = _preconditioner("diag", layout, solver, piece, "scalar", 0.5, sign=-1.0)
        # eps below zero keeps the negative diagonal (max(d, eps) with d < 0 < |eps|).
        precond.eps = -1e300

        def run(solver=solver, b=b, x=x, precond=precond, provider=provider):
            return {"out": solver.solve(b, x, precond=precond), "log": provider.log}

        programs.append(run)
    results = world.run(programs)
    _check_lockstep_short(results)
    assert results[0]["out"][:2] == (2, 0)


def test_bicgstab_exits_on_a_small_s_on_every_rank():
    """A = 2.5 I: the first half step makes s = 0, and every rank stops there."""
    world = LockstepWorld(3)
    programs = []
    for r in range(3):
        piece = SlabPiece("three_with_empty", r)
        layout = _layout("scalar", piece.dims)
        provider = RecordingReductions(world.reductions(r))
        space = CollectiveSpace(layout, (piece.box, (0, NY)), provider)
        solver = BiCGSTABSolver(layout, space=space)

        def apply(y, x, piece=piece):
            xs = x.to_numpy()
            ys = np.full(xs.shape, np.nan)
            ys[piece.owned_sel()] = 2.5 * xs[piece.owned_sel()]
            y.from_numpy(ys)

        solver.set_operator(apply)
        b, x = new_fields(solver, ["b", "x"])
        b.from_numpy(piece.scatter(_rhs("scalar", "one_owner")))

        def run(solver=solver, b=b, x=x, piece=piece, provider=provider):
            out = solver.solve(b, x, rtol=1e-12, atol=0.0)
            return {"out": out, "log": provider.log, "x": x.to_numpy()[piece.owned_sel()]}

        programs.append(run)
    results = world.run(programs)
    _check_lockstep_short(results)
    assert results[0]["out"][:2] == (0, 1)
    x = np.concatenate([r["x"] for r in results], axis=0)
    expected = _rhs("scalar", "one_owner") / 2.5
    assert _excess(x, expected, 1e-10) <= 1.0


# ---------------------------------------------------------------------------
# Solve-entry agreement: one rank's configuration or failure, the same error everywhere.
# ---------------------------------------------------------------------------


class _Unqualified(PreconditionerBase):
    def apply(self, z, r):
        z.copy_from(r)


def _agreement_program(
    world,
    rank,
    *,
    solver_name="cg",
    precond=None,
    rtol=1e-10,
    device=False,
    operator=True,
    solver_dims=None,
):
    piece = SlabPiece("two_unequal", rank)
    layout = _layout("scalar", piece.dims)
    space = CollectiveSpace(layout, (piece.box, (0, NY)), world.reductions(rank))
    kwargs = {"recurrence_backend": "device"} if device else {}
    if solver_name == "cg":
        kwargs["use_precond"] = True
    solver_layout = layout if solver_dims is None else _layout("scalar", solver_dims)
    solver = SOLVERS[solver_name](solver_layout, space=space, **kwargs)
    b, x = new_fields(solver, ["b", "x"])
    b.fill(1.0)
    if operator:
        solver.set_operator(lambda y, v: y.from_numpy(3.0 * v.to_numpy()))
    if precond == "diag":
        (d,) = new_fields(solver, ["d"])
        d.fill(2.0)
        precond = DiagonalPreconditioner(solver_layout, d)
    elif precond == "unqualified":
        precond = _Unqualified()

    def run():
        try:
            return ("ok", solver.solve(b, x, rtol=rtol, atol=0.0, precond=precond))
        except Exception as exc:  # the test compares what each rank raised
            return (type(exc).__name__, str(exc))

    return run


AGREEMENT_CASES = {
    # name: (rank-1 overrides, expected error on every rank, message fragment)
    "no_preconditioner_vs_diagonal": ({"precond": "diag"}, "CollectiveFailure", "preconditioner"),
    "unqualified_on_one_rank": (
        {"precond": "unqualified"},
        "DistributedReductionsUnsupported",
        "refused",
    ),
    "different_rtol": ({"rtol": 1e-6}, "CollectiveFailure", "rtol"),
    "operator_missing": ({"operator": False}, "CollectiveFailure", "operator set"),
    "device_requested": ({"device": True}, "DistributedReductionsUnsupported", "refused"),
    "solver_layout_mismatch": ({"solver_dims": (11, NY)}, "CollectiveFailure", "failed"),
    "minres_diagonal": (
        {"solver_name": "minres", "precond": "diag"},
        "DistributedReductionsUnsupported",
        "",
    ),
}


@pytest.mark.parametrize("name", sorted(AGREEMENT_CASES))
def test_one_rank_s_configuration_or_failure_is_the_same_error_on_every_rank(monkeypatch, name):
    import _helpers.fake_ranks as fake_ranks

    # Bounded: a rank left waiting fails the run within seconds instead of hanging.
    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    overrides, expected, fragment = AGREEMENT_CASES[name]
    world = LockstepWorld(2)
    base = {"solver_name": overrides.get("solver_name", "cg")}
    programs = [
        _agreement_program(world, 0, **base),
        _agreement_program(world, 1, **overrides),
    ]
    results = world.run(programs)
    assert [r[0] for r in results] == [expected, expected], results
    assert any(fragment in r[1] for r in results), results


KRYLOV_CLASSES = [CGPCGSolver, BiCGSTABSolver, MINRESSolver, GMRESSolver, FGMRESSolver]


def _small_solves(monkeypatch, cls, *, operands=None, attributes=None, controls=None):
    """Two ranks solve ``3 x = 1``. The keywords change rank 1 only: its fields, attributes of
    its solver, and arguments of its call. Returns what each rank returned or raised, and the
    number of operator calls."""
    import _helpers.fake_ranks as fake_ranks

    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    world, applied = LockstepWorld(2), []
    layout = LayoutSpec(ndim=1, dims=(4,), kind="scalar")
    programs = []
    for rank in range(2):
        space = CollectiveSpace(layout, None, world.reductions(rank), dtype=ti.f64)
        solver = cls(layout, dtype=ti.f64, space=space)
        fields = dict(zip("bx", new_fields(solver, ["b", "x"]), strict=True))
        options = {"maxiter": 10}
        if rank == 1:
            fields.update(operands or {})
            options.update(controls or {})
            for name, value in (attributes or {}).items():
                assert hasattr(solver, name)
                setattr(solver, name, value)
        fields["b"].fill(1.0)
        fields["x"].fill(0.0)

        def apply(y, v):
            applied.append(1)
            y.from_numpy(3.0 * v.to_numpy())

        solver.set_operator(apply)

        def run(solver=solver, fields=fields, options=options):
            try:
                return ("ok", solver.solve(fields["b"], fields["x"], **options))
            except Exception as exc:  # the test compares what each rank raised
                return (type(exc).__name__, str(exc))

        programs.append(run)
    return world.run(programs), len(applied)


@pytest.mark.parametrize("cls", KRYLOV_CLASSES)
@pytest.mark.parametrize("argument", ["b", "x"])
@pytest.mark.parametrize("form", ["dtype", "size"])
def test_a_wrong_operand_on_one_rank_fails_every_rank(monkeypatch, cls, argument, form):
    wrong = ti.field(ti.f32, shape=4) if form == "dtype" else ti.field(ti.f64, shape=5)
    (peer, own), applied = _small_solves(monkeypatch, cls, operands={argument: wrong})
    assert peer[0] == own[0] == "CollectiveFailure", (peer, own)
    assert "failed on a peer rank" in peer[1]
    what = "have the solver's dtype" if form == "dtype" else "be a Taichi field"
    assert f"{argument} must {what}" in own[1]
    assert applied == 0


WRONG_CONTROLS = [
    *(
        (cls, {"controls": {name: value}}, f"{name} must be {kind}")
        for cls in KRYLOV_CLASSES
        for name, value, kind in (
            ("maxiter", None, "an integer"),
            # Equal in value to the limit of the peer, but no integer.
            ("maxiter", 10.0, "an integer"),
            ("rtol", None, "a real number"),
            # ``float`` takes it and gives the value of the peer.
            ("rtol", "1e-8", "a real number"),
            ("atol", None, "a real number"),
        )
    ),
    (GMRESSolver, {"attributes": {"restart": 20.0}}, "restart must be an integer"),
    (
        CGPCGSolver,
        {"attributes": {"residual_replace_period": None}},
        "residual_replace_period must be a real number",
    ),
]


@pytest.mark.parametrize(("cls", "wrong", "message"), WRONG_CONTROLS)
def test_a_wrong_control_on_one_rank_fails_every_rank(monkeypatch, cls, wrong, message):
    (peer, own), applied = _small_solves(monkeypatch, cls, **wrong)
    assert peer[0] == own[0] == "CollectiveFailure", (peer, own)
    assert "failed on a peer rank" in peer[1]
    assert message in own[1]
    assert applied == 0


def test_matching_ranks_pass_the_agreement_and_solve():
    world = LockstepWorld(2)
    results = world.run([_agreement_program(world, r, precond="diag") for r in range(2)])
    assert [r[0] for r in results] == ["ok", "ok"], results
    assert results[0][1][0] == 0


# ---------------------------------------------------------------------------
# Block preconditioners on owned points against a dense block solve.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["block", "cholesky"])
def test_block_preconditioners_apply_the_dense_block_inverse_on_owned_points(name):
    shift = 0.5
    blocks = diagonal_blocks(shift)
    r_global = np.random.default_rng(3).standard_normal((NX, NY, 3))
    if name == "block":
        tr = np.einsum("xyii->xy", blocks)
        eps = np.maximum(1e-10 * np.abs(tr) / 3.0, 1e-30)
        blocks = blocks + eps[..., None, None] * np.eye(3)
    expected = np.linalg.solve(blocks, r_global[..., None])[..., 0]
    for rank in range(len(SPLITS["three_with_empty"])):
        piece = SlabPiece("three_with_empty", rank)
        layout = _layout("vector", piece.dims)
        solver = CGPCGSolver(layout)
        precond = _preconditioner(name, layout, solver, piece, "vector", shift)
        r, z = new_fields(solver, ["r", "z"])
        r.from_numpy(piece.scatter(r_global))
        precond.apply(z, r)
        got = z.to_numpy()[piece.owned_sel()]
        want = expected[piece.lo : piece.hi]
        if want.size:
            assert _excess(got, want, 1e-10) <= 1.0, (name, rank)

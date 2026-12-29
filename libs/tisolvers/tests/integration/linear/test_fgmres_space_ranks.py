"""``FGMRESSolver`` on emulated ranks through a ``CollectiveSpace``.

The ranks are ``_helpers.fake_ranks.LockstepWorld`` threads. Their storage holds ghost
entries and, on some ranks, padding, with NaN in every non-owned entry of the right-hand
side, of every operator output and of every preconditioned vector; one rank owns nothing.

* A dense nonnormal system ``A = I + eps N`` (24 unknowns, four ranks owning 10, 0, 3 and
  11 rows, restart 6) with no preconditioner and with a flexible diagonal one that
  changes at every application. Oracle: dense flexible Arnoldi (two classical
  Gram-Schmidt passes) from the solver's own start vector of each restart block, for
  every Hessenberg column, every slot's activity and every block's candidate; a dense
  NumPy flexible GMRES for the solve; ``numpy.linalg.solve`` for the solution. Parity
  rule per quantity: ``|d - s| <= rtol |s| + rtol max|s|``, rtol 1e-10 (1e-5 for f32).
* A happy breakdown, a non-finite Arnoldi vector on one rank and a non-finite candidate
  on one rank: every rank takes the same branch.
* Products whose square overflows f32, and a correction of ``2**-104`` or ``2**140``.
* The five-point slab operators of ``_helpers.slab_krylov`` with pointwise
  preconditioners, and the solve-entry agreement.

Every rank must return the same ``(info, iterations, residual)``, see the same reduced
values bit for bit and make the same collectives in the same order: per Arnoldi column
the two coefficient lanes (``j + 2`` then ``j + 1``) and one summed squared norm, per
candidate one OR of the failure flag and two lanes of the true residual.
"""

import zlib

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import LockstepWorld
from _helpers.krylov_problems import new_fields
from _helpers.krylov_ranks import (
    DENSE_SPLIT,
    N_DENSE,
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
    FGMRESSolver,
    GMRESSolver,
    LayoutSpec,
    PreconditionerBase,
)
from tisolvers.utils.backend import resolve_reduce_dtype
from tisolvers.utils.collective import CollectiveSpace

RESTART = 6
EPS64 = 2.220446049250313e-16


def flexible_diagonal(k):
    """Diagonal of the ``k``-th active preconditioner application, over global rows."""
    rows = np.arange(N_DENSE)
    return 1.0 + 0.5 * (((rows + 1) * (k + 1)) % 5)


class FlexibleDiagonal(PreconditionerBase):
    """``z_i = r_i / d_k(i)`` on owned rows, ``k`` the count of active applications.

    Pointwise, and its change from one application to the next follows only the count of
    active slots, which every rank sees alike. Non-owned entries of ``z`` are NaN.
    """

    POINTWISE_APPLY = True

    def __init__(self, rows):
        self.rows = rows  # global row of each storage entry, -1 where not owned
        self.calls = 0

    def apply(self, z, r):
        raise AssertionError("FGMRES calls apply_masked")

    def apply_masked(self, z, r, active):
        rs = r.to_numpy().astype(np.float64)
        zs = np.zeros_like(rs)
        if int(active[None]):
            held = self.rows >= 0
            zs[~held] = np.nan
            zs[held] = rs[held] / flexible_diagonal(self.calls)[self.rows[held]]
            self.calls += 1
        z.from_numpy(zs.astype(r.to_numpy().dtype))


# ---------------------------------------------------------------------------
# Dense oracle.
# ---------------------------------------------------------------------------


def _precondition(k, v, flexible):
    return v / flexible_diagonal(k) if flexible else v.copy()


def flexible_block(a, v0, length, k0, *, flexible, stop=0.0, eps=EPS64):
    """Dense flexible Arnoldi of one restart block from ``v0``; ``k0`` preconditioner calls
    precede it. Returns one record per slot, ``Z`` and ``H``. A record is ``None`` after a breakdown
    and after the least-squares residual, relative to that of the start, is at most ``stop``."""
    norm = np.linalg.norm
    V, Z, slots = [v0], [], []
    H = np.zeros((length + 1, length))
    frozen = False
    for j in range(length):
        if frozen:
            slots.append(None)
            continue
        z = _precondition(k0 + len(Z), V[-1], flexible)
        Z.append(z)
        w = a @ z
        vm = np.array(V).T
        h1 = vm.T @ w
        w1 = w - vm @ h1
        h2 = vm.T @ w1
        w2 = w1 - vm @ h2
        h, h_next, norm_az = h1 + h2, norm(w2), norm(w)
        H[: j + 1, j], H[j + 1, j] = h, h_next
        slots.append({"h": h, "h_next": h_next, "norm_az": norm_az})
        rhs = np.eye(j + 2)[0]
        hess = H[: j + 2, : j + 1]
        left = norm(rhs - hess @ np.linalg.lstsq(hess, rhs, rcond=None)[0])
        frozen = bool(h_next <= 64.0 * eps * norm_az or left <= stop)
        if not frozen:
            V.append(w2 / h_next)
    return slots, np.array(Z).T, H


def block_candidate(x, beta, Z, H):
    """``x + Z y`` with ``y`` the least-squares solution of ``H y ~ beta e_1``."""
    m = Z.shape[1]
    rhs = np.zeros(m + 1)
    rhs[0] = beta
    y, *_ = np.linalg.lstsq(H[: m + 1, :m], rhs, rcond=None)
    return x + Z @ y


def reference_fgmres(a, b, *, restart, rtol, maxiter, flexible):
    """Restarted flexible GMRES as the solver runs it, in dense NumPy arithmetic.

    Returns ``(x, info, iterations, residual, blocks)``.
    """
    norm = np.linalg.norm
    x = np.zeros_like(b)
    r = b - a @ x
    beta = norm(r)
    threshold = rtol * max(beta, norm(b))
    calls = total = blocks = 0
    for start in range(0, maxiter, restart):
        length = min(restart, maxiter - start)
        blocks += 1
        slots, Z, H = flexible_block(
            a, r / beta, length, calls, flexible=flexible, stop=threshold / beta
        )
        active = sum(s is not None for s in slots)
        calls += active
        total += active
        x = block_candidate(x, beta, Z, H)
        r = b - a @ x
        beta = norm(r)
        if beta <= threshold:
            return x, 0, total, beta, blocks
        if slots[active - 1]["h_next"] <= 64.0 * EPS64 * slots[active - 1]["norm_az"]:
            return x, 2, total, beta, blocks
    return x, 1, total, beta, blocks


# ---------------------------------------------------------------------------
# Recording one rank's solve.
# ---------------------------------------------------------------------------


def record_fgmres(solver, provider, owned):
    """Wrap the solver's per-slot and per-block steps; returns the record they fill.

    ``slots``: per Arnoldi slot the Hessenberg column, the activity, the status flags and
    the provider calls made from ``_prepare_slot`` to ``_finish_column``. ``blocks``: per
    restart block the start vector and iterate (owned entries), the calls from
    ``_mark_boundary`` to ``_reset_restart_state`` and the iterate and state after them.
    """
    record = {"slots": [], "blocks": []}
    marks = {}

    def wrap(name, before=None, after=None):
        inner = getattr(solver, name)

        def step(*args):
            if before is not None:
                before(*args)
            out = inner(*args)
            if after is not None:
                after(*args)
            return out

        setattr(solver, name, step)

    def slot_start(j):
        if j == 0:
            record["blocks"].append(
                {
                    "start": solver.V.to_numpy()[0][owned].astype(np.float64),
                    "x0": record["x_field"].to_numpy()[owned].astype(np.float64),
                }
            )
        marks["slot"] = len(provider.log)

    def slot_active(j):
        marks["active"] = int(solver.active[None])

    def slot_end(j):
        state = solver.state.to_numpy()
        record["slots"].append(
            {
                "j": j,
                "active": marks["active"],
                "h": solver.H.to_numpy()[: j + 1, j].astype(np.float64),
                "h_next": float(solver.H.to_numpy()[j + 1, j]),
                "failed": int(state[4]),
                "frozen": int(state[6]),
                "calls": provider.log[marks["slot"] :],
            }
        )

    def block_start(_flag):
        marks["block"] = len(provider.log)

    def block_end():
        state = solver.state.to_numpy()
        record["blocks"][-1].update(
            {
                "calls": provider.log[marks["block"] :],
                "x": record["x_field"].to_numpy()[owned].astype(np.float64),
                "state": tuple(int(v) for v in state[:6]),
            }
        )

    wrap("_prepare_slot", before=slot_start, after=slot_active)
    wrap("_finish_column", after=slot_end)
    wrap("_mark_boundary", before=block_start)
    wrap("_reset_restart_state", after=block_end)
    return record


def call_shape(calls):
    """Kinds and lane counts of a list of provider calls."""
    out = []
    for c in calls:
        if c[0] == "lanes":
            out.append(("lanes", c[1], c[2]))
        elif c[0] == "or":
            out.append(("or", c[1]))  # the reduced flag
        else:
            out.append((c[0],))
    return out


def column_shape(j):
    return [("lanes", j + 2, "sum"), ("lanes", j + 1, "sum"), ("sum",)]


def _dense_program(
    world,
    rank,
    a,
    b_global,
    *,
    flexible=True,
    restart=RESTART,
    maxiter=200,
    rtol=1e-12,
    atol=0.0,
    host_stop_check=True,
    dtype=ti.f64,
    nan_at=None,
    poison_candidate=None,
):
    """One rank's dense solve. ``nan_at=(rank, k)``: that rank's ``k``-th operator call
    writes NaN into its first owned row. ``poison_candidate=(rank, block)``: before that
    block's candidate accumulation, that rank's first owned entry of ``Z[0]`` becomes
    infinite, so only its accumulation sees a non-finite candidate."""
    lo, hi, box, size = dense_storage(rank)
    layout = LayoutSpec(ndim=1, dims=(size,), kind="scalar")
    provider = InputRecording(world.reductions(rank))
    space = CollectiveSpace(layout, (box,), provider, dtype=dtype)
    solver = FGMRESSolver(
        layout,
        dtype=dtype,
        restart=restart,
        max_restart=2 * restart,
        host_stop_check=host_stop_check,
        space=space,
    )
    b, x = new_fields(solver, ["b", "x"])
    np_dtype = b.to_numpy().dtype
    calls = [0]

    def apply(y, v):
        vs = v.to_numpy().astype(np.float64)
        full = np.concatenate(world.allgather(rank, vs[box[0] : box[1]]))
        ys = np.full(vs.shape, np.nan)
        ys[box[0] : box[1]] = a[lo:hi] @ full
        calls[0] += 1
        if nan_at == (rank, calls[0]):
            ys[box[0]] = np.nan
        y.from_numpy(ys.astype(np_dtype))

    solver.set_operator(apply)
    rows = np.full(size, -1)
    rows[box[0] : box[1]] = np.arange(lo, hi)
    precond = FlexibleDiagonal(rows) if flexible else None
    bs = np.full(size, np.nan)
    bs[box[0] : box[1]] = b_global[lo:hi]
    b.from_numpy(bs.astype(np_dtype))
    x.from_numpy(np.zeros(size, dtype=np_dtype))
    owned = slice(*box)
    record = record_fgmres(solver, provider, owned)
    record["x_field"] = x
    if poison_candidate is not None and poison_candidate[0] == rank:
        accumulate = solver._accumulate_candidate
        blocks = [0]

        def poisoned(field):
            if blocks[0] == poison_candidate[1]:
                Z = solver.Z.to_numpy()
                Z[0, box[0]] = np.inf
                solver.Z.from_numpy(Z)
            blocks[0] += 1
            return accumulate(field)

        solver._accumulate_candidate = poisoned

    def run():
        out = solver.solve(b, x, rtol=rtol, atol=atol, maxiter=maxiter, precond=precond)
        return {
            "out": out,
            "x": x.to_numpy()[owned].astype(np.float64),
            "slots": record["slots"],
            "blocks": record["blocks"],
            "log": list(provider.log),
            "diagnostics": dict(solver.last_solve_diagnostics),
            "precond_calls": None if precond is None else precond.calls,
        }

    return run


def _run_dense(a, b, **kw):
    world = LockstepWorld(len(DENSE_SPLIT))
    return world.run([_dense_program(world, r, a, b, **kw) for r in range(world.size)])


def check_blocks(results, a, b, *, flexible, restart=RESTART, rtol=1e-10, solve_rtol=1e-12):
    """Compare every block, slot and candidate with dense flexible Arnoldi from the
    solver's own start of each block; returns the number of active slots. ``solve_rtol`` is the
    tolerance of the solve, which started from zero."""
    blocks = results[0]["blocks"]
    slots = results[0]["slots"]
    calls = 0
    for index, block in enumerate(blocks):
        start = np.concatenate([r["blocks"][index]["start"] for r in results])
        x0 = np.concatenate([r["blocks"][index]["x0"] for r in results])
        residual = b - a @ x0
        beta = np.linalg.norm(residual)
        state = block["state"]
        block_slots = slots[index * restart : (index + 1) * restart]
        if not block_slots[0]["active"]:
            # A block scheduled after convergence: nothing in it is active.
            assert not any(s["active"] for s in block_slots)
            assert call_shape(block["calls"]) == [("or", 0), ("lanes", 2, "sum")], index
            continue
        tol = max(1e-12, 1e-13 * np.linalg.norm(b) / beta)
        assert np.abs(start - residual / beta).max() <= tol, index
        length = min(restart, len(slots) - index * restart)
        stop = solve_rtol * np.linalg.norm(b) / beta
        want, Z, H = flexible_block(a, start, length, calls, flexible=flexible, stop=stop)
        for k, ref in enumerate(want):
            got = slots[index * restart + k]
            assert got["j"] == k
            assert call_shape(got["calls"]) == column_shape(k)
            assert got["active"] == int(ref is not None), (index, k)
            if ref is None:
                continue
            calls += 1
            hess = np.append(got["h"], got["h_next"])
            assert excess(hess, np.append(ref["h"], ref["h_next"]), rtol) <= 1.0, (index, k)
        # The candidate of the block: one OR of the failure flag, then the residual lanes.
        assert call_shape(block["calls"]) == [("or", state[4]), ("lanes", 2, "sum")], index
        x = np.concatenate([r["blocks"][index]["x"] for r in results])
        if state[1] != 2:
            assert excess(x, block_candidate(x0, beta, Z, H), rtol) <= 1.0, index
    # Every rank recorded the same columns, bit for bit, and the same block states.
    for r in results[1:]:
        assert len(r["slots"]) == len(slots)
        for s0, s in zip(slots, r["slots"], strict=True):
            assert s0["h"].tobytes() == s["h"].tobytes() and s0["h_next"] == s["h_next"]
            assert (s0["active"], s0["failed"], s0["frozen"]) == (
                s["active"],
                s["failed"],
                s["frozen"],
            )
        assert [bl["state"] for bl in r["blocks"]] == [bl["state"] for bl in blocks]
    return calls


def full_call_order(results, restart=RESTART):
    """Every rank's provider calls after the solve-entry agreement: the initial lanes,
    then per slot the column's collectives and per block the candidate's."""
    shapes = []
    for r in results:
        log = r["log"]
        first = next(i for i, c in enumerate(log) if c[0] == "lanes")
        shapes.append(call_shape(log[first:]))
    assert all(s == shapes[0] for s in shapes)
    expected = [("lanes", 3, "sum")]
    slots = len(results[0]["slots"])
    flags = [bl["state"][4] for bl in results[0]["blocks"]]
    for block, start in enumerate(range(0, slots, restart)):
        for j in range(min(restart, slots - start)):
            expected += column_shape(j)
        expected += [("or", flags[block]), ("lanes", 2, "sum")]
    assert shapes[0] == expected
    return shapes[0]


def _local_breakdown(slot):
    """The breakdown test this rank would take from its own share of the two norms."""
    j = slot["j"]
    first, norm = slot["calls"][0], slot["calls"][2]
    norm_az_sq, h_next_sq = first[3][j + 1], norm[2][0]
    return bool(h_next_sq**0.5 <= 64.0 * EPS64 * norm_az_sq**0.5)


# ---------------------------------------------------------------------------
# Dense flexible solves.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("flexible", "host_stop_check"),
    [(True, True), (False, True), (True, False)],
    ids=["flexible", "unpreconditioned", "flexible-fixed-schedule"],
)
def test_dense_flexible_solve_matches_dense_flexible_arnoldi_slot_by_slot(
    flexible, host_stop_check
):
    a, b = dense_problem(0, 0.1)
    maxiter = 60
    x_ref, info_ref, it_ref, res_ref, blocks_ref = reference_fgmres(
        a, b, restart=RESTART, rtol=1e-12, maxiter=maxiter, flexible=flexible
    )
    assert (info_ref, blocks_ref >= 2) == (0, True)
    results = _run_dense(a, b, flexible=flexible, host_stop_check=host_stop_check, maxiter=maxiter)
    check_lockstep(results)

    info, iterations, residual = results[0]["out"]
    assert (info, iterations) == (info_ref, it_ref)
    x = np.concatenate([r["x"] for r in results])
    assert excess(x, x_ref) <= 1.0
    assert excess(x, np.linalg.solve(a, b)) <= 1.0
    assert residual == pytest.approx(np.linalg.norm(b - a @ x), rel=1e-6, abs=1e-14)
    assert residual == pytest.approx(res_ref, rel=1e-3, abs=1e-14)
    diagnostics = results[0]["diagnostics"]
    assert diagnostics["restart_blocks"] == (blocks_ref if host_stop_check else maxiter // RESTART)

    active = check_blocks(results, a, b, flexible=flexible)
    assert active == iterations
    if flexible:
        # The preconditioner changed at every active slot, on every rank alike.
        assert {r["precond_calls"] for r in results} == {iterations}
    full_call_order(results)

    # The rank that owns nothing would declare a breakdown at every column from its own
    # share (0 <= 64 eps * 0); every rank took the global decision instead.
    empty = results[1]["slots"]
    assert all(_local_breakdown(s) for s in empty if s["active"])
    assert not any(s["frozen"] == 1 for s in empty)


@pytest.mark.parametrize("flexible", [True, False], ids=["flexible", "unpreconditioned"])
def test_f32_dense_flexible_solve_matches_the_dense_oracle(taichi_suite_init, flexible):
    taichi_suite_init(default_fp=ti.f32)
    a, b = dense_problem(0, 0.1)
    results = _run_dense(a, b, flexible=flexible, dtype=ti.f32, rtol=1e-6, maxiter=60)
    check_lockstep(results)
    info, iterations, residual = results[0]["out"]
    assert info == 0, results[0]["out"]
    assert iterations > RESTART
    x = np.concatenate([r["x"] for r in results])
    assert excess(x, np.linalg.solve(a, b), 1e-5) <= 1.0
    assert residual <= 1e-6 * np.linalg.norm(b) * (1 + 1e-5)
    # First block only: later blocks start from an f32 iterate and drift from f64 Arnoldi.
    slots = results[0]["slots"][:RESTART]
    start = np.concatenate([r["blocks"][0]["start"] for r in results])
    want, _, _ = flexible_block(a, start, RESTART, 0, flexible=flexible)
    for got, ref in zip(slots, want, strict=True):
        hess = np.append(got["h"], got["h_next"])
        assert excess(hess, np.append(ref["h"], ref["h_next"]), 1e-5) <= 1.0
    full_call_order(results)


@pytest.mark.parametrize("host_stop_check", [True, False])
@pytest.mark.parametrize(
    "tolerances", [{"rtol": 0.0, "atol": np.nan}, {"rtol": np.inf}], ids=["nan_atol", "inf_rtol"]
)
def test_a_nonfinite_tolerance_fails_on_every_rank_together(tolerances, host_stop_check):
    a, b = dense_problem(3, 0.15)
    results = _run_dense(a, b, host_stop_check=host_stop_check, **tolerances)
    for r in results:
        assert r["out"][:2] == (2, 0), r["out"]
        assert r["out"][2] == pytest.approx(np.linalg.norm(b), rel=1e-12)
        np.testing.assert_array_equal(r["x"], 0.0)
        assert r["slots"] == []
    # After the solve-entry agreement the initial lanes are the only collective.
    assert full_call_order(results) == [("lanes", 3, "sum")]


@pytest.mark.parametrize("tolerances", [{"rtol": -1e-8}, {"atol": -1e-8}], ids=["rtol", "atol"])
def test_a_negative_tolerance_is_refused_on_every_rank(tolerances):
    a, b = dense_problem(3, 0.15)
    with pytest.raises(ValueError, match="nonnegative"):
        _run_dense(a, b, **tolerances)


def test_maxiter_ends_every_rank_after_the_same_partial_block():
    a, b = dense_problem(3, 0.15)
    maxiter = 2 * RESTART + 2
    x_ref, info_ref, it_ref, _, blocks_ref = reference_fgmres(
        a, b, restart=RESTART, rtol=1e-14, maxiter=maxiter, flexible=True
    )
    results = _run_dense(a, b, rtol=1e-14, maxiter=maxiter)
    check_lockstep(results)
    assert results[0]["out"][:2] == (info_ref, it_ref) == (1, maxiter)
    assert results[0]["diagnostics"]["restart_blocks"] == blocks_ref == 3
    x = np.concatenate([r["x"] for r in results])
    assert excess(x, x_ref, 1e-8) <= 1.0
    check_blocks(results, a, b, flexible=True, solve_rtol=1e-14)
    full_call_order(results)


# ---------------------------------------------------------------------------
# Breakdown and failure on one rank.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host_stop_check", [True, False])
def test_happy_breakdown_freezes_every_rank_together(host_stop_check):
    """``A = 2.5 I`` and ``b = 4 e_k`` on the last rank: the first column projects to zero.

    The remaining slots of the block stay inactive on every rank, and the candidate is
    certified at the block boundary."""
    a = 2.5 * np.eye(N_DENSE)
    b = np.zeros(N_DENSE)
    b[20] = 4.0
    results = _run_dense(a, b, flexible=False, host_stop_check=host_stop_check, maxiter=12)
    check_lockstep(results)
    assert results[0]["out"][:2] == (0, 1)
    for r in results:
        assert [s["active"] for s in r["slots"][:RESTART]] == [1] + [0] * (RESTART - 1)
        assert r["slots"][0]["h_next"] == 0.0 and r["slots"][0]["frozen"] == 1
        assert [call_shape(s["calls"]) for s in r["slots"]] == [
            column_shape(s["j"]) for s in r["slots"]
        ]
    x = np.concatenate([r["x"] for r in results])
    expected = np.zeros(N_DENSE)
    expected[20] = 1.6
    assert excess(x, expected) <= 1.0
    full_call_order(results)


def test_a_nonfinite_arnoldi_vector_on_one_rank_fails_every_rank():
    a, b = dense_problem(0, 0.1)
    # Rank 2's fifth operator call (an Arnoldi column of the first block) is poisoned.
    results = _run_dense(a, b, nan_at=(2, 5))
    check_lockstep(results)
    info, iterations, _ = results[0]["out"]
    assert (info, iterations) == (2, 4)
    for r in results:
        assert [s["failed"] for s in r["slots"][:RESTART]] == [0, 0, 0, 1, 1, 1]
        assert [s["active"] for s in r["slots"][:RESTART]] == [1, 1, 1, 1, 0, 0]
        # The last verified iterate (x = 0) is kept.
        assert not r["x"].any()
    full_call_order(results)


def _overflow_program(world, rank, *, restart, masked=False, host_stop_check=True):
    """Two ranks, f32 fields, ``A = diag(1, 1, 1, 1, 1.5, 0.5)``, rank 1 owning the last
    three rows.

    The last row's solution ``2 * b`` overflows f32 although ``b`` does not, so only rank
    1's candidate accumulation sees a non-finite value. ``masked=True`` installs a masked
    callback as well, which records the active flag and the owned input of every call."""
    split = ((0, 3), (3, 6))
    lo, hi = split[rank]
    layout = LayoutSpec(ndim=1, dims=(hi - lo + 2,), kind="scalar")
    provider = InputRecording(world.reductions(rank))
    space = CollectiveSpace(layout, ((1, 1 + hi - lo),), provider, dtype=ti.f32)
    solver = FGMRESSolver(
        layout, dtype=ti.f32, restart=restart, host_stop_check=host_stop_check, space=space
    )
    b, x = new_fields(solver, ["b", "x"])
    diag = np.array([1.0, 1.0, 1.0, 1.0, 1.5, 0.5])
    rhs = np.array([1.0, -2.0, 0.5, 3.0, 1.0, 2.5e38])
    owned = slice(1, 1 + hi - lo)

    def apply(y, v):
        ys = np.full(v.shape, np.nan)
        ys[owned] = diag[lo:hi] * v.to_numpy()[owned].astype(np.float64)
        y.from_numpy(ys.astype(np.float32))

    calls = []

    def apply_masked(y, v, active):
        calls.append((int(active[None]), v.to_numpy()[owned].astype(np.float64)))
        apply(y, v)

    solver.set_operator(apply, masked_apply=apply_masked if masked else None)
    bs = np.full(layout.dims, np.nan)
    bs[owned] = rhs[lo:hi]
    b.from_numpy(bs.astype(np.float32))
    x.from_numpy(np.zeros(layout.dims, dtype=np.float32))
    record = record_fgmres(solver, provider, owned)
    record["x_field"] = x

    def run():
        out = solver.solve(b, x, rtol=1e-6, atol=0.0, maxiter=4 * restart)
        return {
            "out": out,
            "x": x.to_numpy()[owned],
            "slots": record["slots"],
            "blocks": record["blocks"],
            "log": list(provider.log),
            "operator_calls": calls,
        }

    return run


def _check_discarded_together(results, failing, culprit):
    """Block ``failing`` was discarded on every rank, from ``culprit``'s flag alone."""
    for rank, r in enumerate(results):
        calls = [call_shape(bl["calls"]) for bl in r["blocks"]]
        assert len(calls) == failing + 1
        assert all(c == [("or", 0), ("lanes", 2, "sum")] for c in calls[:failing])
        assert calls[failing] == [("or", 1), ("lanes", 2, "sum")]
        # Only the culprit contributed the flag.
        assert r["blocks"][failing]["calls"][0][2] == int(rank == culprit)
        # No rank applied the candidate: the residual lanes summed nothing.
        assert not r["blocks"][failing]["calls"][1][4].any()
        assert r["blocks"][failing]["state"][4] == 1
        # The last verified iterate is kept.
        expected = r["blocks"][failing - 1]["x"] if failing else np.zeros_like(r["x"])
        assert r["x"].tobytes() == expected.astype(r["x"].dtype).tobytes()


def test_a_nonfinite_candidate_on_one_rank_is_discarded_on_every_rank():
    """f32 fields: ``b`` is dominated by its last row, so the first column already breaks
    down to working precision and the block's candidate is the solution, whose last row
    (``2.5e38 / 0.5``) overflows f32 on rank 1 only."""
    world = LockstepWorld(2)
    results = world.run([_overflow_program(world, r, restart=3) for r in range(2)])
    check_lockstep(results)
    info, iterations, residual = results[0]["out"]
    assert (info, iterations) == (2, 1)
    assert all(r["slots"][0]["frozen"] == 1 for r in results)
    assert np.isfinite(residual)
    _check_discarded_together(results, failing=0, culprit=1)
    full_call_order(results, restart=3)


def test_a_masked_operator_sees_the_discarded_candidate_alike_on_every_rank():
    """The case above with a masked callback and the fixed schedule: after the failure the
    remaining blocks run with every slot inactive, and every rank's callback sees the same
    active flags, with a zero input wherever the slot is inactive."""
    restart, blocks = 3, 4
    world = LockstepWorld(2)
    results = world.run(
        [
            _overflow_program(world, r, restart=restart, masked=True, host_stop_check=False)
            for r in range(2)
        ]
    )
    check_lockstep(results)
    assert results[0]["out"][:2] == (2, 1)
    # The initial residual and the first column are active; the frozen slots, the
    # discarded candidate and every later block are not.
    per_block = [0] * restart + [0]
    expected = [1, 1] + [0] * (restart - 1) + [0] + per_block * (blocks - 1)
    for r in results:
        active = [a for a, _ in r["operator_calls"]]
        assert active == expected
        assert all(not v.any() for a, v in r["operator_calls"] if not a)
        assert len(r["blocks"]) == blocks
        flags = [bl["calls"][0][1] for bl in r["blocks"]]
        assert flags == [1] * blocks  # the failure flag stays set
        assert r["blocks"][0]["calls"][0][2] == int(r is results[1])
        assert not r["x"].any()
    full_call_order(results, restart=restart)


def test_a_nonfinite_candidate_in_the_second_block_is_discarded_on_every_rank():
    """Four ranks with the flexible preconditioner: the first block's candidate is
    committed everywhere; in the second, rank 2's accumulation alone is non-finite."""
    a, b = dense_problem(0, 0.1)
    results = _run_dense(a, b, poison_candidate=(2, 1))
    check_lockstep(results)
    info, iterations, residual = results[0]["out"]
    assert (info, iterations) == (2, 2 * RESTART)
    _check_discarded_together(results, failing=1, culprit=2)
    # The first block matches the dense oracle, and its committed iterate is the
    # residual reported.
    x = np.concatenate([r["x"] for r in results])
    assert residual == pytest.approx(np.linalg.norm(b - a @ x), rel=1e-10)
    assert check_blocks(results, a, b, flexible=True) == iterations
    full_call_order(results)


# ---------------------------------------------------------------------------
# Magnitudes at the edge of the reduction and coefficient dtypes.
# ---------------------------------------------------------------------------


def test_f32_products_are_formed_in_the_reduction_dtype(taichi_suite_init):
    """``A = 1e20 [[0, 1], [1, 0]]``, ``b = e_1``, f32 fields: the first Arnoldi vector is
    ``1e20 e_2``, whose squared norm (1e40) must reach the breakdown test finite."""
    taichi_suite_init(default_fp=ti.f32)
    if resolve_reduce_dtype(ti.f32) != ti.f64:
        pytest.skip("1e40 needs an f64 reduction dtype; this backend reduces f32 in f32")
    a = 1e20 * np.array([[0.0, 1.0], [1.0, 0.0]])
    world = LockstepWorld(2)
    programs = []
    for rank in range(2):
        layout = LayoutSpec(ndim=1, dims=(3,), kind="scalar")  # ghost, owned row, ghost
        provider = InputRecording(world.reductions(rank))
        space = CollectiveSpace(layout, ((1, 2),), provider, dtype=ti.f32)
        solver = FGMRESSolver(layout, dtype=ti.f32, restart=2, space=space)
        b, x = new_fields(solver, ["b", "x"])
        record = record_fgmres(solver, provider, slice(1, 2))
        record["x_field"] = x

        def apply(y, v, rank=rank):
            full = np.concatenate(world.allgather(rank, v.to_numpy()[1:2].astype(np.float64)))
            y.from_numpy(np.array([np.nan, a[rank] @ full, np.nan], dtype=np.float32))

        solver.set_operator(apply)
        b.from_numpy(np.array([np.nan, 1.0 - rank, np.nan], dtype=np.float32))

        def run(solver=solver, b=b, x=x, provider=provider, record=record):
            out = solver.solve(b, x, rtol=1e-6, atol=0.0, maxiter=4)
            return {"out": out, "x": float(x.to_numpy()[1]), "log": provider.log, **record}

        programs.append(run)
    results = world.run(programs)
    check_lockstep(results)
    assert results[0]["out"][:2] == (0, 2), results[0]["out"]
    np.testing.assert_allclose([r["x"] for r in results], [0.0, 1e-20], rtol=1e-6, atol=1e-30)
    for r in results:
        first = r["slots"][0]
        assert call_shape(first["calls"]) == column_shape(0)
        norm_az_sq = first["calls"][0][4][1]  # reduced lane 1 of column 0
        assert norm_az_sq == pytest.approx(1e40, rel=1e-6)
        assert first["h_next"] == pytest.approx(1e20, rel=1e-6)
        assert first["frozen"] == 0


# name: (default_fp, A = scale I, expected x[0] for b = e_1)
EXTREME_CORRECTIONS = {
    "tiny": (ti.f64, 2.0**104, 2.0**-104),
    # f64 fields under an f32 default: the Givens and pivot scalars must stay f64.
    "huge": (ti.f32, 2.0**-140, 2.0**140),
}


@pytest.mark.parametrize("world_size", [1, 2], ids=["serial", "two-ranks"])
@pytest.mark.parametrize("name", sorted(EXTREME_CORRECTIONS))
def test_an_extreme_correction_reaches_the_iterate(taichi_suite_init, name, world_size):
    """``A = c I``, ``b = e_1``, ``x = 0``: one column, happy breakdown, ``x = e_1 / c``."""
    default_fp, scale, expected = EXTREME_CORRECTIONS[name]
    taichi_suite_init(default_fp=default_fp)

    def program(world, rank):
        if world is None:
            layout = LayoutSpec(ndim=1, dims=(2,), kind="scalar")
            space, owned, rhs = None, slice(0, 2), np.array([1.0, 0.0])
        else:
            layout = LayoutSpec(ndim=1, dims=(3,), kind="scalar")
            space = CollectiveSpace(layout, ((1, 2),), world.reductions(rank))
            owned, rhs = slice(1, 2), np.array([np.nan, 1.0 - rank, np.nan])
        solver = FGMRESSolver(layout, dtype=ti.f64, restart=2, space=space)
        b, x = new_fields(solver, ["b", "x"])

        def apply(y, v):
            ys = np.full(v.shape, np.nan)
            ys[owned] = scale * v.to_numpy()[owned]
            y.from_numpy(ys)

        solver.set_operator(apply)
        b.from_numpy(rhs)

        def run():
            out = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=20)
            return {"out": out, "x": x.to_numpy()[owned]}

        return run

    if world_size == 1:
        results = [program(None, 0)()]
    else:
        world = LockstepWorld(2)
        results = world.run([program(world, r) for r in range(2)])
    assert {r["out"][:2] for r in results} == {(0, 1)}, [r["out"] for r in results]
    x = np.concatenate([r["x"] for r in results])
    np.testing.assert_allclose(x, [expected, 0.0], rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------------------
# Slab operators with ghosts, padding and pointwise preconditioners.
# ---------------------------------------------------------------------------

SHIFT, CONV, SLAB_RESTART = 0.5, 0.8, 8
SLAB_CASES = {"scalar-plain": ("scalar", None), "vector-diag": ("vector", "diag")}
SLAB_CASES["vector-block"] = ("vector", "block")


def _layout(kind, dims):
    if kind == "scalar":
        return LayoutSpec(ndim=2, dims=dims, kind="scalar")
    return LayoutSpec(ndim=2, dims=dims, kind="vector", vec_dim=3)


def _slab_rhs(kind):
    b = np.random.default_rng(7).standard_normal((NX, NY, *components(kind)))
    b[: SPLITS["three_with_empty"][-1][0]] *= 1e-3
    return b


def _slab_precond(name, layout, solver, piece, kind):
    if name is None:
        return None
    if name == "diag":
        (d,) = new_fields(solver, ["d"])
        d.from_numpy(piece.scatter(diagonal(kind, SHIFT)))
        return DiagonalPreconditioner(layout, d)
    blocks = piece.scatter(diagonal_blocks(SHIFT))
    precond = BlockJacobiPreconditioner(layout)
    precond.set_assembler(lambda M: M.from_numpy(blocks))
    precond.assemble()
    return precond


def _slab_program(world, split, rank, case):
    kind, pre = case
    piece = SlabPiece(split, rank)
    layout = _layout(kind, piece.dims)
    provider = RecordingReductions(world.reductions(rank))
    space = CollectiveSpace(layout, (piece.box, (0, NY)), provider)
    solver = FGMRESSolver(layout, restart=SLAB_RESTART, space=space)
    b, x = new_fields(solver, ["b", "x"])
    solver.set_operator(make_operator(world, rank, piece, kind, SHIFT, CONV))
    b.from_numpy(piece.scatter(_slab_rhs(kind)))
    precond = _slab_precond(pre, layout, solver, piece, kind)

    def run():
        out = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=400, precond=precond)
        return {"out": out, "x": x.to_numpy()[piece.owned_sel()], "log": provider.log}

    return run


def _slab_serial(case):
    kind, pre = case
    layout = _layout(kind, (NX, NY))
    solver = FGMRESSolver(layout, restart=SLAB_RESTART)
    solver.set_operator(lambda y, v: y.from_numpy(apply_global(v.to_numpy(), kind, SHIFT, CONV)))
    b, x = new_fields(solver, ["b", "x"])
    b.from_numpy(_slab_rhs(kind))
    whole = SlabPiece.__new__(SlabPiece)
    whole.lo, whole.hi, whole.box, whole.dims = 0, NX, (0, NX), (NX, NY)
    precond = _slab_precond(pre, layout, solver, whole, kind)
    return solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=400, precond=precond)


@pytest.mark.parametrize("split", ["two_unequal", "three_with_empty", "one"])
@pytest.mark.parametrize("name", sorted(SLAB_CASES))
def test_slab_solve_matches_the_dense_solution_on_every_rank(name, split):
    case = SLAB_CASES[name]
    kind = case[0]
    world = LockstepWorld(len(SPLITS[split]))
    results = world.run([_slab_program(world, split, r, case) for r in range(world.size)])
    outs = [r["out"] for r in results]
    assert len({(i, it, np.float64(res).tobytes()) for i, it, res in outs}) == 1, outs
    logs = [reduced_bits(r["log"]) for r in results]
    assert all(log == logs[0] for log in logs)
    assert (len(results[0]["log"]) > 3) == (world.size > 1)
    info, iterations, residual = outs[0]
    assert info == 0, outs[0]
    assert iterations > SLAB_RESTART
    x = np.concatenate([r["x"] for r in results], axis=0)
    b = _slab_rhs(kind)
    expected = np.linalg.solve(dense_matrix(kind, SHIFT, CONV), b.ravel()).reshape(b.shape)
    assert excess(x, expected) <= 1.0
    assert residual == pytest.approx(
        np.linalg.norm(b - apply_global(x, kind, SHIFT, CONV)), rel=1e-6, abs=1e-15
    )
    _, it_serial, _ = _slab_serial(case)
    assert abs(iterations - it_serial) <= max(2, it_serial // 10), (iterations, it_serial)


# ---------------------------------------------------------------------------
# The solve-entry agreement.
# ---------------------------------------------------------------------------


class _Unflagged(PreconditionerBase):
    """A preconditioner that does not declare a pointwise apply."""

    def apply(self, z, r):
        self._copy(z, r)


def _agreement_program(
    world, rank, cls=FGMRESSolver, precond=None, masked=False, default_fp_as=None, **overrides
):
    """``default_fp_as``: this rank's agreement reports that Taichi default float instead
    of the runtime's. Emulated ranks share one Taichi runtime, so a rank with another
    ``default_fp`` can only be stood in for at the signature entry."""
    piece = SlabPiece("two_unequal", rank)
    layout = _layout("scalar", piece.dims)
    space = CollectiveSpace(layout, (piece.box, (0, NY)), world.reductions(rank))
    solver = cls(layout, space=space, **overrides)
    if default_fp_as is not None:
        agree = space.agree
        index = solver.SOLVE_SIGNATURE.index("default_fp")

        def agree_as(signature, **kw):
            signature = list(signature)
            signature[index] = zlib.crc32(default_fp_as.encode())
            return agree(tuple(signature), **kw)

        space.agree = agree_as
    b, x = new_fields(solver, ["b", "x"])
    b.fill(1.0)
    apply = make_operator(world, rank, piece, "scalar", SHIFT, CONV)
    if masked:
        solver.set_operator(apply, masked_apply=lambda y, v, active: apply(y, v))
    else:
        solver.set_operator(apply)
    pre = _Unflagged() if precond == "unflagged" else None

    def run():
        try:
            return ("ok", solver.solve(b, x, rtol=1e-10, atol=0.0, precond=pre))
        except Exception as exc:  # the test compares what each rank raised
            return (type(exc).__name__, str(exc))

    return run


MISMATCHES = {
    "fgmres_vs_gmres": ({"cls": GMRESSolver, "restart": 20}, "CollectiveFailure", "solver class"),
    "fgmres_vs_cg": ({"cls": CGPCGSolver}, "CollectiveFailure", "solver class"),
    "restart": ({"restart": 7}, "CollectiveFailure", "restart"),
    "host_stop_check": ({"host_stop_check": False}, "CollectiveFailure", "host_stop_check"),
    "masked_operator": ({"masked": True}, "CollectiveFailure", "masked operator"),
    # A rank at default_fp=ti.f32 would round rtol and atol to f32 in its kernels.
    "default_fp": ({"default_fp_as": "f32"}, "CollectiveFailure", "default_fp"),
    "unflagged_preconditioner": (
        {"precond": "unflagged"},
        "DistributedReductionsUnsupported",
        "_Unflagged",
    ),
}


@pytest.mark.parametrize("name", sorted(MISMATCHES))
def test_one_rank_s_fgmres_setting_is_the_same_error_on_every_rank(monkeypatch, name):
    import _helpers.fake_ranks as fake_ranks

    monkeypatch.setattr(fake_ranks, "WAIT_TIMEOUT_S", 20.0)
    overrides, expected, fragment = MISMATCHES[name]
    world = LockstepWorld(2)
    results = world.run([_agreement_program(world, 0), _agreement_program(world, 1, **overrides)])
    assert [r[0] for r in results] == [expected, expected], results
    assert any(fragment in r[1] for r in results), results


def test_an_unflagged_preconditioner_on_every_rank_is_refused_on_every_rank():
    world = LockstepWorld(2)
    results = world.run(
        [_agreement_program(world, r, precond="unflagged") for r in range(world.size)]
    )
    assert [r[0] for r in results] == ["DistributedReductionsUnsupported"] * 2, results


# Rank 1's differences from rank 0 that change no collective, and so pass the agreement.
IGNORED_DIFFERENCES = {
    "matching": {},
    "reduction_mode": {"reduction_mode": "pairwise"},
    "max_restart": {"max_restart": 40},
}


@pytest.mark.parametrize("name", sorted(IGNORED_DIFFERENCES))
def test_options_that_change_no_collective_pass_the_agreement(name):
    world = LockstepWorld(2)
    results = world.run(
        [
            _agreement_program(world, 0),
            _agreement_program(world, 1, **IGNORED_DIFFERENCES[name]),
        ]
    )
    assert [r[0] for r in results] == ["ok", "ok"], results
    assert results[0][1][0] == 0

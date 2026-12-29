"""CG, PCG, BiCGSTAB and MINRES on tidist loopback ranks, through a ``CollectiveSpace``.

The application composes the two libraries: ``ctx.reductions`` (``CommReductions``) is the
space's provider, the space's ownership is the owned-row mask of a tidist node layout, and
the operator is an element-by-element assembly of a 13-node chain mesh whose matvec
refreshes the input's ghost rows and sums the replica rows into their owners through
``DistributedField``s. Three ranks hold unequal pieces; the middle one owns no node and
holds two replica rows only. Scalar and 3-vector unknowns, f64 and f32.

Element ``e`` joining nodes ``(i, j)`` contributes
``(k_e [[1, -1], [-1, 1]] + shift m_e [[2, 1], [1, 2]] / 6 + c_e [[-1, 1], [-1, 1]] / 2)``,
times a seeded SPD ``3 x 3`` block ``C_e`` for vector unknowns: SPD with ``shift = 1``
and ``c = 0``, nonsymmetric with ``c != 0``, indefinite with ``shift = -3``. The diagonal
and the ``3 x 3`` diagonal blocks for the preconditioners are assembled the same way, so
they are complete on owned rows. The right-hand side is nonzero on the nodes of one owner
(rank 2) only; every non-owned row of every solver input holds NaN.

Oracles: ``numpy.linalg.solve`` on the assembled global matrix, with
``|d - s| <= rtol |s| + rtol max|s|`` (rtol 1e-10 f64, 1e-5 f32), and the true residual of
the gathered solution. Every rank must return the same ``(info, iterations, residual)``
and see the same sequence of reduced values, bit for bit. The plan's exit check: with
these replica rows, ``recurrence_backend="auto"`` selects the host recurrence and
``"device"`` raises ``DistributedReductionsUnsupported``. The deliberately broken case
skips the refresh of the input's ghost rows and misses the dense solution by more than
10^3 times the tolerance.

The rank function runs in spawned processes and is unpickled by module name, so this
module stays importable from the public root. Ranks initialise Taichi on CUDA when
``TI_ARCH=cuda``, otherwise on the CPU.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

_PUBLIC_ROOT = Path(__file__).resolve().parents[2]
for _src in (
    _PUBLIC_ROOT / "libs" / "tidist" / "src",
    _PUBLIC_ROOT / "libs" / "tisolvers" / "src",
    _PUBLIC_ROOT,
):
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

WORLD = 3
CHAIN = np.array([[i, i + 1] for i in range(5)] + [[2, 4]] + [[i, i + 1] for i in range(5, 12)])
CHAIN_LABELS = np.array([0] * 5 + [1] + [2] * 7)
N_NODES = 13
FORCED_RANK = 2
DTYPES = ("float64", "float32")

# name: (solver, components, preconditioner, shift, convection, solver rtol)
CASES = {
    "cg-scalar": ("cg", (), None, 1.0, 0.0, 1e-13),
    "cg-vector": ("cg", (3,), None, 1.0, 0.0, 1e-13),
    "pcg-diag-scalar": ("cg", (), "diag", 1.0, 0.0, 1e-13),
    "pcg-diag-vector": ("cg", (3,), "diag", 1.0, 0.0, 1e-13),
    "pcg-block3-vector": ("cg", (3,), "block", 1.0, 0.0, 1e-13),
    "bicgstab-scalar": ("bicgstab", (), None, 1.0, 0.7, 1e-12),
    "bicgstab-diag-vector": ("bicgstab", (3,), "diag", 1.0, 0.7, 1e-12),
    "bicgstab-block3-vector": ("bicgstab", (3,), "block", 1.0, 0.7, 1e-12),
    "minres-scalar": ("minres", (), None, -3.0, 0.0, 1e-13),
    "minres-vector": ("minres", (3,), None, -3.0, 0.0, 1e-13),
}
F32_CASES = {
    "cg-scalar": ("cg", (), None, 1.0, 0.0, 5e-7),
    "pcg-diag-vector": ("cg", (3,), "diag", 1.0, 0.0, 5e-7),
    "bicgstab-scalar": ("bicgstab", (), None, 1.0, 0.7, 5e-7),
    # f32 MINRES on the vector chain stalls above a 5e-7 residual; the scalar chain does not.
    "minres-scalar": ("minres", (), None, 1.0, 0.0, 5e-7),
}
STALE_CASE = "cg-scalar"
MATVECS_RECORDED = 12


def _cases(dtype_name):
    return CASES if dtype_name == "float64" else F32_CASES


def _rtol(dtype_name):
    return 1e-10 if dtype_name == "float64" else 1e-5


def _arch_name() -> str:
    return "cuda" if os.environ.get("TI_ARCH", "cpu").strip().lower() == "cuda" else "cpu"


# ---------------------------------------------------------------------------
# The mesh problem (shared by the ranks and the oracle).
# ---------------------------------------------------------------------------


def element_data(ncomp: int):
    rng = np.random.default_rng(31)
    k = rng.uniform(1.0, 2.0, len(CHAIN))
    m = rng.uniform(0.5, 1.0, len(CHAIN))
    c = rng.uniform(0.5, 1.5, len(CHAIN))
    q = rng.standard_normal((len(CHAIN), 3, 3))
    blocks = np.einsum("eij,ekj->eik", q, q) / 3.0 + 0.5 * np.eye(3)
    return k, m, c, (blocks if ncomp == 3 else np.ones((len(CHAIN), 1, 1)))


def element_matrix(e, k, m, c, blocks, shift, conv):
    small = (
        k[e] * np.array([[1.0, -1.0], [-1.0, 1.0]])
        + shift * m[e] * np.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0
        + conv * c[e] * np.array([[-1.0, 1.0], [-1.0, 1.0]]) / 2.0
    )
    return np.kron(small, blocks[e])


def global_matrix(comps, shift, conv):
    """The assembled matrix of every element, global node order."""
    ncomp = comps[0] if comps else 1
    k, m, c, blocks = element_data(ncomp)
    A = np.zeros((N_NODES * ncomp, N_NODES * ncomp))
    for e, rows in enumerate(CHAIN):
        idx = np.concatenate([np.arange(r * ncomp, (r + 1) * ncomp) for r in rows])
        A[np.ix_(idx, idx)] += element_matrix(e, k, m, c, blocks, shift, conv)
    return A


def global_rhs(comps, owned_by_forced):
    rng = np.random.default_rng(5)
    b = rng.standard_normal((N_NODES, *comps))
    b[~owned_by_forced] = 0.0
    return b


def forced_nodes():
    from tidist.partition import NodePartition

    piece = NodePartition.from_element_labels(CHAIN, CHAIN_LABELS, num_nodes=N_NODES)[FORCED_RANK]
    mask = np.zeros(N_NODES, dtype=bool)
    mask[piece.node_ids[piece.owned_mask]] = True
    return mask


# ---------------------------------------------------------------------------
# Rank program.
# ---------------------------------------------------------------------------


class _Recording:
    """Forwards to ``ctx.reductions`` and records every reduced float."""

    def __init__(self, inner):
        self.inner = inner
        self.log = []

    def world_size(self):
        return self.inner.world_size()

    def sum_floats(self, values):
        out = self.inner.sum_floats(values)
        self.log.append(np.asarray(out, dtype=np.float64).tobytes())
        return out

    def max_floats(self, values):
        out = self.inner.max_floats(values)
        self.log.append(np.asarray(out, dtype=np.float64).tobytes())
        return out

    def min_floats(self, values):
        out = self.inner.min_floats(values)
        self.log.append(np.asarray(out, dtype=np.float64).tobytes())
        return out

    def or_bits(self, value):
        return self.inner.or_bits(value)

    def reduce_lanes(self, field, lanes, op):
        self.log.append(f"lanes{lanes}{op}".encode())
        return self.inner.reduce_lanes(field, lanes, op)


def _init_taichi(arch_name, dtype_name):
    import taichi as ti

    kwargs = {"offline_cache": False, "default_fp": ti.f32 if dtype_name == "float32" else ti.f64}
    if arch_name == "cuda":
        ti.init(arch=ti.cuda, **kwargs)
    else:
        ti.init(arch=ti.cpu, cpu_max_num_threads=1, **kwargs)
    return str(ti.lang.impl.current_cfg().arch)


def _storage(ti, comps, dtype, n):
    if len(comps) == 2:
        return ti.Matrix.field(*comps, dtype, shape=(n,))
    if len(comps) == 1:
        return ti.Vector.field(comps[0], dtype, shape=(n,))
    return ti.field(dtype, shape=(n,))


def _solve_case(ctx, pool, piece, name, case, dtype_name, *, stale=False):
    import taichi as ti

    from tidist.field import DistributedField, Footprint
    from tisolvers.linear import (
        BiCGSTABSolver,
        BlockJacobiPreconditioner,
        CGPCGSolver,
        DiagonalPreconditioner,
        LayoutSpec,
        MINRESSolver,
    )
    from tisolvers.utils.collective import CollectiveSpace

    solver_name, comps, pre, shift, conv, rtol = case
    dtype = ti.f32 if dtype_name == "float32" else ti.f64
    n = piece.num_nodes
    ncomp = comps[0] if comps else 1
    owned = piece.owned_mask
    tag = f"{name}{'-stale' if stale else ''}"

    def bind(storage, field_comps, footprint, suffix, field_dtype=dtype_name):
        layout = piece.layout("node", field_comps, field_dtype)
        return DistributedField.bind(
            storage, layout, schedule=pool, footprint=footprint, name=f"{tag}-{suffix}"
        )

    xs = _storage(ti, comps, dtype, n)
    ys = _storage(ti, comps, dtype, n)
    xf = bind(xs, comps, Footprint(depth=1), "x")
    yf = bind(ys, comps, Footprint(depth=0, assemble=True), "y")
    # This piece's elements only, in local rows: replica rows get partial sums.
    local = np.zeros((n * ncomp, n * ncomp))
    k, m, c, blocks = element_data(ncomp)
    for e_local, e in enumerate(piece.element_ids):
        rows = piece.connectivity[e_local]
        idx = np.concatenate([np.arange(r * ncomp, (r + 1) * ncomp) for r in rows])
        local[np.ix_(idx, idx)] += element_matrix(int(e), k, m, c, blocks, shift, conv)

    matvecs = []

    def apply(y, x):
        xs.copy_from(x)
        if stale:
            # The refresh is skipped: the ghost rows keep finite stale values (the zeros
            # they held before any refresh) instead of their owners' current ones.
            held = xs.to_numpy()
            held[~owned] = 0.0
            xs.from_numpy(held)
        else:
            xf.refresh()
        xh = xs.to_numpy().astype(np.float64).reshape(-1)
        pending = yf.prepare_assembly()
        ys.from_numpy((local @ xh).reshape(ys.to_numpy().shape).astype(ys.to_numpy().dtype))
        yf.assemble(pending=pending)
        y.copy_from(ys)
        if len(matvecs) < MATVECS_RECORDED:
            matvecs.append((x.to_numpy()[owned].astype(np.float64), ys.to_numpy()[owned]))

    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar" if not comps else "vector", vec_dim=ncomp)
    provider = _Recording(ctx.reductions)
    space = CollectiveSpace(layout, owned.astype(np.int32), provider, dtype=dtype)
    cls = {"cg": CGPCGSolver, "bicgstab": BiCGSTABSolver, "minres": MINRESSolver}[solver_name]
    solver = cls(layout, dtype=dtype, space=space)
    solver.set_operator(apply)

    b = _storage(ti, comps, dtype, n)
    x = _storage(ti, comps, dtype, n)
    np_dtype = np.float32 if dtype_name == "float32" else np.float64
    bg = global_rhs(comps, forced_nodes())
    bh = np.full((n, *comps), np.nan)
    bh[owned] = bg[piece.node_ids[owned]]
    b.from_numpy(bh.astype(np_dtype))
    x.fill(0.0)

    precond = None
    if pre is not None:
        # Partial diagonal (blocks) of this piece's elements, summed into the owners.
        nrow = ncomp
        diag_blocks = np.stack(
            [local[r * nrow : (r + 1) * nrow, r * nrow : (r + 1) * nrow] for r in range(n)]
        )
        if pre == "diag":
            ds = _storage(ti, comps, dtype, n)
            df = bind(ds, comps, Footprint(depth=0, assemble=True), "diag")
            values = np.einsum("rii->ri", diag_blocks).reshape((n, *comps))
            pending = df.prepare_assembly()
            ds.from_numpy(values.astype(np_dtype))
            df.assemble(pending=pending)
            precond = DiagonalPreconditioner(layout, ds)
        else:
            ms = _storage(ti, (3, 3), ti.f64, n)
            mf = bind(ms, (3, 3), Footprint(depth=0, assemble=True), "blocks", "float64")
            pending = mf.prepare_assembly()
            ms.from_numpy(diag_blocks)
            mf.assemble(pending=pending)
            precond = BlockJacobiPreconditioner(layout)
            precond.set_assembler(lambda M: M.copy_from(ms))
            precond.assemble()

    out = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=600, precond=precond)
    xh = x.to_numpy().astype(np.float64)
    return {
        "out": out,
        "x": xh[owned],
        "ids": piece.node_ids[owned],
        "log": b"|".join(provider.log),
        "backend": getattr(solver, "recurrence_backend", None),
        "matvecs": matvecs,
    }


def _block_apply(ctx, pool, piece):
    """Both block preconditioners on blocks assembled over the ranks, applied to the owned
    rows of a seeded global vector (NaN elsewhere); the owned results come back."""
    import taichi as ti

    from tidist.field import DistributedField, Footprint
    from tisolvers.linear import BlockJacobiCholesky, BlockJacobiPreconditioner, LayoutSpec

    n = piece.num_nodes
    owned = piece.owned_mask
    k, m, c, blocks = element_data(3)
    partial = np.zeros((n, 3, 3))
    for e_local, e in enumerate(piece.element_ids):
        Ke = element_matrix(int(e), k, m, c, blocks, 1.0, 0.0)
        for a, row in enumerate(piece.connectivity[e_local]):
            partial[row] += Ke[3 * a : 3 * a + 3, 3 * a : 3 * a + 3]
    ms = ti.Matrix.field(3, 3, ti.f64, shape=(n,))
    mf = DistributedField.bind(
        ms,
        piece.layout("node", (3, 3), "float64"),
        schedule=pool,
        footprint=Footprint(depth=0, assemble=True),
        name="block-apply",
    )
    pending = mf.prepare_assembly()
    ms.from_numpy(partial)
    mf.assemble(pending=pending)
    layout = LayoutSpec(ndim=1, dims=(n,), kind="vector", vec_dim=3)
    r = ti.Vector.field(3, ti.f64, shape=(n,))
    z = ti.Vector.field(3, ti.f64, shape=(n,))
    rh = np.full((n, 3), np.nan)
    rh[owned] = block_rhs()[piece.node_ids[owned]]
    r.from_numpy(rh)
    out = {"ids": piece.node_ids[owned]}
    for name, cls in (("block", BlockJacobiPreconditioner), ("cholesky", BlockJacobiCholesky)):
        precond = cls(layout)
        precond.set_assembler(lambda M: M.copy_from(ms))
        precond.assemble()
        precond.apply(z, r)
        out[name] = z.to_numpy()[owned]
    return out


def block_rhs():
    return np.random.default_rng(11).standard_normal((N_NODES, 3))


def _backend_selection(ctx, piece):
    """What a space-backed CG/BiCGSTAB selects on 'auto', and what 'device' does."""
    import taichi as ti

    from tisolvers.linear import BiCGSTABSolver, CGPCGSolver, LayoutSpec
    from tisolvers.linear._device_recurrence import resolve_recurrence_backend
    from tisolvers.utils.collective import CollectiveSpace, DistributedReductionsUnsupported

    layout = LayoutSpec(ndim=1, dims=(piece.num_nodes,), kind="scalar")
    out = {"serial_auto": resolve_recurrence_backend("auto", ti.f64)}
    for cls in (CGPCGSolver, BiCGSTABSolver):
        mask = piece.owned_mask.astype(np.int32)
        auto = cls(layout, space=CollectiveSpace(layout, mask, ctx.reductions))
        # On more than one rank the refusal comes at the solve's agreement, on every rank.
        device = cls(
            layout,
            space=CollectiveSpace(layout, mask, ctx.reductions),
            recurrence_backend="device",
        )
        b = ti.field(ti.f64, shape=(piece.num_nodes,))
        x = ti.field(ti.f64, shape=(piece.num_nodes,))
        device.set_operator(lambda y, v: y.copy_from(v))
        try:
            device.solve(b, x)
            outcome = "accepted"
        except DistributedReductionsUnsupported as exc:
            outcome = f"refused: {exc}"
        out[cls.__name__] = (auto.recurrence_backend, device.recurrence_backend, outcome)
    return out


def rank_krylov(ctx, dtype_name: str, arch_name: str) -> dict:
    from tidist.field import SchedulePool
    from tidist.partition import NodePartition

    arch = _init_taichi(arch_name, dtype_name)
    piece = NodePartition.from_element_labels(CHAIN, CHAIN_LABELS, num_nodes=N_NODES)[ctx.rank]
    pool = SchedulePool(ctx)
    results = {"arch": arch, "owned": int(piece.owned_mask.sum()), "nodes": piece.num_nodes}
    for name, case in _cases(dtype_name).items():
        results[name] = _solve_case(ctx, pool, piece, name, case, dtype_name)
    if dtype_name == "float64":
        results["stale"] = _solve_case(
            ctx, pool, piece, STALE_CASE, CASES[STALE_CASE], dtype_name, stale=True
        )
        results["block_apply"] = _block_apply(ctx, pool, piece)
    results["backend_selection"] = _backend_selection(ctx, piece)
    return results


# ---------------------------------------------------------------------------
# Runs and the oracle.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", params=DTYPES)
def ranks(request):
    from tidist.testing import run_ranks

    return request.param, run_ranks(
        WORLD, rank_krylov, request.param, _arch_name(), init_taichi=False, timeout=1800
    )


def _gathered(ranks_out, name, comps):
    x = np.full((N_NODES, *comps), np.nan)
    for r in ranks_out:
        x[r[name]["ids"]] = r[name]["x"]
    return x


def _excess(value, expected, rtol):
    bound = rtol * np.abs(expected) + rtol * np.abs(expected).max()
    return float(np.max(np.abs(value - expected) / bound))


@pytest.mark.integration
def test_the_mesh_has_replicas_and_a_rank_that_owns_nothing(ranks):
    _, out = ranks
    assert [r["owned"] for r in out] == [6, 0, 7]
    assert out[1]["nodes"] == 2
    for r in out:
        assert ("cuda" in r["arch"]) == (_arch_name() == "cuda"), r["arch"]


@pytest.mark.integration
def test_auto_selects_host_collectives_and_device_raises(ranks):
    _, out = ranks
    for r in out:
        sel = r["backend_selection"]
        for cls in ("CGPCGSolver", "BiCGSTABSolver"):
            auto, placed, outcome = sel[cls]
            assert auto == "host" and placed == "host"
            assert outcome.startswith("refused"), outcome
    # The rank that asked raised the refusal itself; its peers raised the same type.
    assert any("device recurrence" in r["backend_selection"]["CGPCGSolver"][2] for r in out)
    print("serial auto resolves to", out[0]["backend_selection"]["serial_auto"])


@pytest.mark.integration
def test_every_rank_takes_the_same_decisions_bit_for_bit(ranks):
    dtype_name, out = ranks
    for name in _cases(dtype_name):
        first = out[0][name]
        assert first["log"], name
        for other in out[1:]:
            assert other[name]["log"] == first["log"], name
            got = other[name]["out"]
            assert got[:2] == first["out"][:2], name
            assert np.float64(got[2]).tobytes() == np.float64(first["out"][2]).tobytes()


@pytest.mark.integration
def test_solutions_match_the_dense_global_solve(ranks):
    dtype_name, out = ranks
    rtol = _rtol(dtype_name)
    forced = forced_nodes()
    for name, (solver, comps, _, shift, conv, srtol) in _cases(dtype_name).items():
        info, it, res = out[0][name]["out"]
        assert info == 0, (name, out[0][name]["out"])
        if solver != "minres":
            assert out[0][name]["backend"] == "host"
        A = global_matrix(comps, shift, conv)
        b = global_rhs(comps, forced)
        expected = np.linalg.solve(A, b.ravel()).reshape(b.shape)
        x = _gathered(out, name, comps)
        assert _excess(x, expected, rtol) <= 1.0, (name, _excess(x, expected, rtol))
        true_res = np.linalg.norm(b.ravel() - A @ x.ravel())
        assert true_res <= 10.0 * srtol * np.linalg.norm(b), (name, true_res)
        print(f"{dtype_name} {name}: info {info}, iterations {it}, residual {res:.3e}")


@pytest.mark.integration
def test_a_skipped_ghost_refresh_misses_the_dense_solution_by_far(ranks):
    dtype_name, out = ranks
    if dtype_name != "float64":
        pytest.skip("the broken case runs in f64")
    _, comps, _, shift, conv, _ = CASES[STALE_CASE]
    b = global_rhs(comps, forced_nodes())
    expected = np.linalg.solve(global_matrix(comps, shift, conv), b.ravel()).reshape(b.shape)
    x = _gathered(out, "stale", comps)
    assert np.all(np.isfinite(x))
    assert _excess(x, expected, 1e-10) > 1e3
    # Matvec by matvec against A @ p on the gathered operand: the refreshed run matches
    # every recorded one; the stale run matches until its first affected one, which
    # misses by far.
    A = global_matrix(comps, shift, conv)
    good = _matvec_excess(out, STALE_CASE, A)
    assert max(good) <= 1.0, good
    stale = _matvec_excess(out, "stale", A)
    first = next(i for i, e in enumerate(stale) if e > 1.0)
    assert max(stale[:first], default=0.0) <= 1.0
    assert stale[first] > 1e3, stale


def _matvec_excess(out, name, A):
    excess = []
    for i in range(len(out[0][name]["matvecs"])):
        p = np.zeros(N_NODES)
        y = np.zeros(N_NODES)
        for r in out:
            ids = r[name]["ids"]
            p[ids] = r[name]["matvecs"][i][0]
            y[ids] = r[name]["matvecs"][i][1]
        expected = A @ p
        if not np.any(expected):
            excess.append(0.0 if not np.any(y) else np.inf)
            continue
        excess.append(_excess(y, expected, 1e-10))
    return excess


@pytest.mark.integration
def test_block_preconditioners_apply_the_completed_dense_blocks_on_owned_rows(ranks):
    dtype_name, out = ranks
    if dtype_name != "float64":
        pytest.skip("the block preconditioners are f64 only")
    A = global_matrix((3,), 1.0, 0.0)
    blocks = np.stack([A[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] for i in range(N_NODES)])
    rhs = block_rhs()
    tr = np.einsum("nii->n", blocks)
    regular = blocks + np.maximum(1e-10 * np.abs(tr) / 3.0, 1e-30)[:, None, None] * np.eye(3)
    expected = {
        "block": np.linalg.solve(regular, rhs[..., None])[..., 0],
        "cholesky": np.linalg.solve(blocks, rhs[..., None])[..., 0],
    }
    for name, want in expected.items():
        got = np.full((N_NODES, 3), np.nan)
        for r in out:
            got[r["block_apply"]["ids"]] = r["block_apply"][name]
        assert _excess(got, want, 1e-10) <= 1.0, name

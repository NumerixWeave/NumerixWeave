"""Work-vector layout, register fold and MINRES pass structure leave every bit unchanged.

Each case solves the same problem twice on CPU: with the library class, and with the frozen
reference of :mod:`_helpers.legacy_layout` (array-of-structs workspace, fold through global
memory, and for MINRES the copying iteration). Iterates, iteration counts, residuals and the
reduced ``||b||`` must agree bit for bit, with strict math.

Taichi runs on one CPU thread here. With several threads the order of the atomic adds into
one partial slot (or into the single ``pairwise`` scalar) depends on scheduling, so a solve
does not always reproduce itself; one thread takes that out and leaves only the arithmetic
being compared.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers.fake_ranks import LockstepWorld
from _helpers.legacy_layout import LegacyMINRES, aos_variant, legacy_kahan_fold_into

import tisolvers.linear.gmres as gmres_module
import tisolvers.linear.minres as minres_module
from tisolvers.damage import DamageLayout, FISTASolver, PDASCGSolver
from tisolvers.linear import (
    BiCGSTABSolver,
    CGPCGSolver,
    DiagonalPreconditioner,
    FGMRESSolver,
    GMRESSolver,
    GMRESSolverFused,
    GMRESSolverFusedV2,
    LayoutSpec,
    MINRESSolver,
)
from tisolvers.nonlinear import FRNCGOptimizer, LBFGSAdapter, NewtonKrylov, NonlinLayout
from tisolvers.utils.reductions import fast_math_enabled, kahan_fold_into

pytestmark = pytest.mark.bit_identity

DIMS_2D = (40, 36)
DIMS_3D = (16, 14, 12)
# Spectrum of the 2-D Dirichlet operator below: about 0.013 to 8; the shift makes it indefinite.
SHIFT = 0.37


@pytest.fixture
def one_thread_cpu(taichi_suite_init):
    """Re-initialise Taichi on one CPU thread, using strict math."""
    if ti.lang.impl.current_cfg().arch != ti.cpu:
        pytest.skip("bitwise layout pins are CPU-only")
    taichi_suite_init(arch=ti.cpu, default_fp=ti.f64, cpu_max_num_threads=1)


def _bits(value) -> str:
    return np.float64(value).tobytes().hex()


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _shifted_laplacian(shift: float, ndim: int = 2):
    """``y = (-Laplacian_h - shift) x`` with zero Dirichlet values outside the grid."""

    @ti.kernel
    def apply(y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            nb = x[I] * 0.0
            diag = 0.0
            for d in ti.static(range(ndim)):
                e = ti.Vector.unit(ndim, d, ti.i32)
                if I[d] > 0:
                    nb += x[I - e]
                if I[d] < x.shape[d] - 1:
                    nb += x[I + e]
                diag += 2.0
            y[I] = (diag - shift) * x[I] - nb

    return apply


def _advection_diffusion(ndim: int = 2):
    """Nonsymmetric upwind advection-diffusion, Dirichlet outside the grid."""

    @ti.kernel
    def apply(y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            nb = 0.0
            adv = 0.0
            for d in ti.static(range(ndim)):
                e = ti.Vector.unit(ndim, d, ti.i32)
                upwind = 0.0
                if I[d] > 0:
                    nb += x[I - e]
                    upwind = x[I - e]
                if I[d] < x.shape[d] - 1:
                    nb += x[I + e]
                adv += (0.6 + 0.2 * d) * (x[I] - upwind)
            y[I] = (2.0 * ndim + 0.05) * x[I] - nb + adv

    return apply


def _host_rhs(shape, seed=7):
    return np.random.default_rng(seed).standard_normal(shape) + 0.3


def _host_diag(shape, seed=3):
    return 1.0 + np.random.default_rng(seed).random(shape)


def _fields(solver, names):
    fs = [solver.build_field(n) for n in names]
    solver.place_fields(*fs)
    solver.finalize()
    return fs


def _linear_solve(cls, *, dims, kind, op, mode, precond, kwargs=None, maxiter=150, rtol=1e-12):
    layout = (
        LayoutSpec(ndim=len(dims), dims=dims, kind="vector", vec_dim=2)
        if kind == "vector"
        else LayoutSpec(ndim=len(dims), dims=dims, kind="scalar")
    )
    solver = cls(layout, reduction_mode=mode, **(kwargs or {}))
    solver.set_operator(op)
    b, x, diag = _fields(solver, ["b", "x", "diag"])
    shape = tuple(dims) + ((2,) if kind == "vector" else ())
    b.from_numpy(_host_rhs(shape))
    diag.from_numpy(_host_diag(shape))
    pc = DiagonalPreconditioner(layout, diag) if precond == "diagonal" else None
    info, iters, res = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=maxiter, precond=pc)
    rhs_norm = getattr(solver, "last_rhs_norm", None)
    return (info, iters, _bits(res), rhs_norm and _bits(rhs_norm)), x.to_numpy()


def _assert_same(current, reference):
    (scalars_c, x_c), (scalars_r, x_r) = current, reference
    assert scalars_c == scalars_r
    assert _same_bits(x_c, x_r), np.max(np.abs(x_c - x_r))


# ---------------------------------------------------------------------------
# MINRES: SoA workspace, register fold, no identity copies, rotation and fused x update.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precond", ["identity", "diagonal"])
@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize(
    ("dims", "kind"),
    [(DIMS_2D, "scalar"), (DIMS_3D, "scalar"), (DIMS_2D, "vector")],
    ids=["2d", "3d", "2d-vector"],
)
def test_minres_matches_the_copying_aos_iteration(one_thread_cpu, dims, kind, mode, precond):
    op = _shifted_laplacian(SHIFT, len(dims))
    case = {"dims": dims, "kind": kind, "op": op, "mode": mode, "precond": precond}
    current = _linear_solve(MINRESSolver, **case)
    reference = _linear_solve(LegacyMINRES, **case)
    # The case must exercise the loop, not stop before it.
    assert current[0][1] > 25
    _assert_same(current, reference)


@pytest.mark.parametrize("precond", ["identity", "diagonal"])
@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
def test_f32_minres_matches_the_copying_aos_iteration(one_thread_cpu, mode, precond):
    # Solver dtype f32 under ``default_fp=f64``: the direction vector is stored rounded to f32,
    # and the fused ``x`` update must use that rounded value, as the copying form does.
    op = _shifted_laplacian(SHIFT)
    case = {
        "dims": DIMS_2D,
        "kind": "scalar",
        "op": op,
        "mode": mode,
        "precond": precond,
        "kwargs": {"dtype": ti.f32},
        "maxiter": 60,
        "rtol": 1e-12,
    }
    current = _linear_solve(MINRESSolver, **case)
    reference = _linear_solve(LegacyMINRES, **case)
    assert current[0][1] > 25
    assert current[1].dtype == np.float32
    _assert_same(current, reference)


@pytest.mark.parametrize("precond", ["identity", "diagonal"])
@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
def test_unfused_minres_matches_the_copying_aos_iteration(one_thread_cpu, mode, precond):
    results = []
    for cls in (MINRESSolver, LegacyMINRES):
        layout = LayoutSpec(ndim=2, dims=DIMS_2D, kind="scalar")
        solver = cls(layout, reduction_mode=mode)
        solver._fused = False
        solver.set_operator(_shifted_laplacian(SHIFT))
        b, x, diag = _fields(solver, ["b", "x", "diag"])
        b.from_numpy(_host_rhs(DIMS_2D))
        diag.from_numpy(_host_diag(DIMS_2D))
        pc = DiagonalPreconditioner(layout, diag) if precond == "diagonal" else None
        info, iters, res = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=150, precond=pc)
        results.append(((info, iters, _bits(res)), x.to_numpy()))
    _assert_same(*results)


def _apply_global(x: np.ndarray) -> np.ndarray:
    p = np.pad(x, 1)
    return (4.0 - SHIFT) * x - (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])


def _two_rank_solve(cls, mode):
    world = LockstepWorld(2)
    bounds = (0, 17, DIMS_2D[0])
    rhs = _host_rhs(DIMS_2D)

    def program(rank):
        lo, hi = bounds[rank], bounds[rank + 1]
        layout = LayoutSpec(ndim=2, dims=(hi - lo, DIMS_2D[1]), kind="scalar")
        solver = cls(layout, reduction_mode=mode, reductions=world.reductions(rank))

        def apply(y, x):
            full = np.concatenate(world.allgather(rank, x.to_numpy()), axis=0)
            y.from_numpy(_apply_global(full)[lo:hi])

        solver.set_operator(apply)
        b, x = _fields(solver, ["b", "x"])
        b.from_numpy(rhs[lo:hi])

        def run():
            info, iters, res = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=150)
            return (info, iters, _bits(res), _bits(solver.last_rhs_norm)), x.to_numpy()

        return run

    results = world.run([program(0), program(1)])
    return [s for s, _ in results], np.concatenate([x for _, x in results], axis=0)


@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
def test_two_rank_minres_matches_the_copying_aos_iteration(one_thread_cpu, mode):
    current = _two_rank_solve(MINRESSolver, mode)
    reference = _two_rank_solve(LegacyMINRES, mode)
    assert current[0][0] == current[0][1]
    _assert_same(current, reference)


# ---------------------------------------------------------------------------
# Other solver families: SoA workspace and register fold only.
# ---------------------------------------------------------------------------

LINEAR_FAMILIES = {
    "cg": (CGPCGSolver, "spd", {}),
    "bicgstab": (BiCGSTABSolver, "nonsymmetric", {}),
    "gmres": (GMRESSolver, "nonsymmetric", {"restart": 15}),
    "gmres_fused": (GMRESSolverFused, "nonsymmetric", {"restart": 15}),
    "gmres_fused_v2": (GMRESSolverFusedV2, "nonsymmetric", {"restart": 15}),
    "fgmres": (FGMRESSolver, "nonsymmetric", {"restart": 15}),
}


@pytest.mark.parametrize(
    ("mode", "precond"), [("kahan", "identity"), ("pairwise", "diagonal")], ids=["kahan", "pw"]
)
@pytest.mark.parametrize("family", sorted(LINEAR_FAMILIES))
def test_linear_family_matches_the_aos_workspace(one_thread_cpu, family, mode, precond):
    cls, operator, kwargs = LINEAR_FAMILIES[family]
    if family == "cg" and precond == "diagonal":
        kwargs = {**kwargs, "use_precond": True}

    def solve(solver_cls):
        op = _shifted_laplacian(-0.05) if operator == "spd" else _advection_diffusion()
        return _linear_solve(
            solver_cls,
            dims=DIMS_2D,
            kind="scalar",
            op=op,
            mode=mode,
            precond=precond,
            kwargs=kwargs,
            maxiter=400,
            rtol=1e-11,
        )

    current = solve(cls)
    reference = solve(aos_variant(cls))
    assert current[0][0] == 0
    _assert_same(current, reference)


def _newton_krylov(method, monkeypatch, legacy):
    if legacy:
        monkeypatch.setattr(minres_module, "MINRESSolver", LegacyMINRES)
        monkeypatch.setattr(gmres_module, "GMRESSolver", aos_variant(GMRESSolver))
    n = 300
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    cls = aos_variant(NewtonKrylov) if legacy else NewtonKrylov
    solver = cls(layout, method=method, krylov_maxiter=200)
    x, F = _fields(solver, ["x", "F"])

    @ti.kernel
    def residual():
        # Symmetric Jacobian (MINRES needs one): F_i = x_i^3 + 3 x_i - x_{i-1} - x_{i+1} - 1.
        for i in range(n):
            value = x[i] ** 3 + 3.0 * x[i] - 1.0 - 0.01 * i
            if i > 0:
                value -= x[i - 1]
            if i < n - 1:
                value -= x[i + 1]
            F[i] = value

    solver.set_residual(residual)
    x.from_numpy(np.zeros(n))
    result = solver.solve(x, F, max_iters=30, tol=1e-12)
    scalars = sorted(
        (k, repr(v)) for k, v in result.items() if isinstance(v, (int, float)) and "time" not in k
    )
    monkeypatch.undo()
    return scalars, x.to_numpy()


@pytest.mark.parametrize("method", ["minres", "gmres"])
def test_newton_krylov_matches_the_aos_workspace(one_thread_cpu, monkeypatch, method):
    current = _newton_krylov(method, monkeypatch, legacy=False)
    reference = _newton_krylov(method, monkeypatch, legacy=True)
    _assert_same(current, reference)


N_DAMAGE = 65


def _damage_solve(cls, run):
    layout = DamageLayout(ndim=1, dims=(N_DAMAGE,), kind="scalar")
    solver = cls(layout, dtype=ti.f64)

    @ti.kernel
    def apply(y: ti.template(), x: ti.template()):
        for i in range(N_DAMAGE):
            if i == 0 or i == N_DAMAGE - 1:
                y[i] = x[i]
            else:
                y[i] = 2.0 * x[i] - x[i - 1] - x[i + 1] + 1e-3 * x[i]

    d = ti.field(ti.f64, shape=(N_DAMAGE,))
    lb = ti.field(ti.f64, shape=(N_DAMAGE,))
    rhs = ti.field(ti.f64, shape=(N_DAMAGE,))
    solver.set_operator(apply)
    solver.finalize()
    s = np.linspace(0.0, 1.0, N_DAMAGE)
    rhs.from_numpy(1.5e-3 * (1.0 + np.sin(7.0 * s)))
    lb.from_numpy(0.3 * (1.0 - s**2) ** 2)
    d.from_numpy(np.maximum(0.3 * (1.0 - s**2) ** 2, 0.5))
    solver.set_rhs(rhs)
    result = run(solver, d, lb)
    scalars = sorted(
        (k, repr(v))
        for k, v in result.items()
        if isinstance(v, (int, float, bool, str)) and k != "wall_time"
    )
    return scalars, d.to_numpy()


DAMAGE_FAMILIES = {
    "fista": (
        FISTASolver,
        lambda s, d, lb: s.solve(d, lb, lipschitz=4.0, max_iter=500, tol=1e-9, verbose=0),
    ),
    "pdas_cg": (
        PDASCGSolver,
        lambda s, d, lb: s.solve(
            d, lb, max_pdas_iter=20, max_cg_iter=200, tol_pdas=1e-8, verbose=0
        ),
    ),
}


@pytest.mark.parametrize("family", sorted(DAMAGE_FAMILIES))
def test_damage_family_matches_the_aos_workspace(one_thread_cpu, family):
    cls, run = DAMAGE_FAMILIES[family]
    _assert_same(_damage_solve(cls, run), _damage_solve(aos_variant(cls), run))


def _optimise(cls, **kwargs):
    n = 200
    solver = cls(NonlinLayout(ndim=1, dims=(n,), kind="scalar"), **kwargs)
    x = solver.build_field("x")
    g = solver.build_field("g")
    solver.place_fields(x, g)
    loss = ti.field(dtype=ti.f64)
    solver.builder.place(loss)

    @ti.kernel
    def energy():
        e = 0.0
        for i in range(n):
            left = 0.0
            if i > 0:
                left = x[i - 1]
            e += 0.5 * (x[i] - left) ** 2 + 0.25 * x[i] ** 4 - (1.0 + 0.01 * i) * x[i]
        loss[None] = e

    @ti.kernel
    def gradient():
        for i in range(n):
            left = 0.0
            if i > 0:
                left = x[i - 1]
            value = (x[i] - left) + x[i] ** 3 - (1.0 + 0.01 * i)
            if i < n - 1:
                value -= x[i + 1] - x[i]
            g[i] = value

    solver.set_objective(energy, gradient)
    solver.finalize()
    x.from_numpy(np.zeros(n))
    result = solver.solve(x, g, loss, max_iters=300)
    scalars = sorted(
        (k, repr(v))
        for k, v in result.items()
        if isinstance(v, (int, float, bool, str)) and "time" not in k
    )
    return scalars, x.to_numpy()


OPTIMISERS = {
    "lbfgs": (LBFGSAdapter, {"history_size": 8, "line_search": "armijo"}),
    "fr_ncg": (FRNCGOptimizer, {"tol_grad": 1e-10}),
}


@pytest.mark.parametrize("family", sorted(OPTIMISERS))
def test_nonlinear_family_matches_the_aos_workspace(one_thread_cpu, family):
    cls, kwargs = OPTIMISERS[family]
    _assert_same(_optimise(cls, **kwargs), _optimise(aos_variant(cls), **kwargs))


# ---------------------------------------------------------------------------
# The fold itself, including output fields narrower or wider than the bank.
# ---------------------------------------------------------------------------

FOLD_COUNT = 4096


@pytest.mark.parametrize("guarded", ["suite", True], ids=["guard-suite", "guard-on"])
@pytest.mark.parametrize("stride", [1, 16])
@pytest.mark.parametrize(
    ("bank_dtype", "out_dtype"),
    [(ti.f64, ti.f64), (ti.f32, ti.f32), (ti.f64, ti.f32), (ti.f32, ti.f64)],
    ids=["f64", "f32", "f64-into-f32", "f32-into-f64"],
)
def test_register_fold_matches_the_global_memory_fold(bank_dtype, out_dtype, stride, guarded):
    guard = fast_math_enabled() if guarded == "suite" else True
    fold_dtype = ti.f64 if ti.f64 in (bank_dtype, out_dtype) else ti.f32
    np_bank = np.float64 if bank_dtype == ti.f64 else np.float32
    rng = np.random.default_rng(11)
    host = np.zeros((2, FOLD_COUNT * stride))
    # Magnitudes spread over 16 decades, so the compensation carries real bits.
    host[1, ::stride] = rng.standard_normal(FOLD_COUNT) * 10.0 ** rng.integers(-8, 8, FOLD_COUNT)
    bank = ti.field(bank_dtype, shape=host.shape)
    bank.from_numpy(host.astype(np_bank))
    outs = [ti.field(out_dtype, shape=()) for _ in range(4)]

    @ti.kernel
    def fold_both(lane: ti.i32):
        kahan_fold_into(outs[0], outs[1], bank, lane, FOLD_COUNT, stride, lane, guard, fold_dtype)
        legacy_kahan_fold_into(
            outs[2], outs[3], bank, lane, FOLD_COUNT, stride, lane, guard, fold_dtype
        )

    fold_both(1)
    values = [f.to_numpy() for f in outs]
    assert _same_bits(values[0], values[2])
    assert _same_bits(values[1], values[3])

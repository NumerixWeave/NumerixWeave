"""f64 data under ``default_fp=ti.f32``: kernel locals and scalar arguments keep f64.

A float literal (``acc = 0.0``), a ``float`` argument and ``ti.cast(x, float)`` take
default_fp, so under an f32 default they rounded f64 field values and f64 reductions to
f32. One test per family of fixed sites; each fails on the old kernels on every machine
(the values are normal f32 numbers or overflow, so flushing subnormals plays no part).
The GMRES projection coefficient has its own test in ``unit/linear/test_gmres.py``.
"""

import math

import numpy as np
import pytest
import taichi as ti

from tisolvers import _nw_engine
from tisolvers.eigen import LOBPCGSolver
from tisolvers.linear import CGPCGSolver, LayoutSpec
from tisolvers.linear import projected_block_diagonal as _pbd
from tisolvers.linear.chebyshev_semi_iteration import _scale
from tisolvers.linear.deflation import _normalise_into
from tisolvers.linear.projected_block_diagonal import ProjectedBlockDiagonalPreconditioner
from tisolvers.nonlinear import ArcLengthSolver, NonlinLayout
from tisolvers.nonlinear.arc_length import (
    _DDLAM,
    _DLAM,
    _G,
    _NPAR,
    _P_CLAM,
    _P_DS,
    _P_FLOOR,
    _P_PSI,
    _P_TOL,
    _P_TOLC,
    _PIVOT,
    _SPHERICAL,
)
from tisolvers.utils.eig3 import sym_eig3
from tisolvers.utils.signed_reduction import SignedCompensatedReduction

pytestmark = pytest.mark.unit

# 1 + 2^-40 is exact in f64 and rounds to 1 in f32.
FINE = 1.0 + 2.0**-40


def _cg(n, reduction_mode="kahan"):
    solver = CGPCGSolver(
        LayoutSpec(ndim=1, dims=(n,), kind="scalar"), dtype=ti.f64, reduction_mode=reduction_mode
    )
    fields = [solver.build_field(name) for name in ("x", "y")]
    solver.place_fields(*fields)
    solver.finalize()
    return solver, fields


@pytest.mark.parametrize("reduction_mode", ["kahan", "pairwise"])
def test_dot_products_keep_f64_products(taichi_suite_init, reduction_mode):
    """Per-entry product locals of the dot, norm and fused-update kernels."""
    taichi_suite_init(default_fp=ti.f32)
    n = 64
    solver, (x, y) = _cg(n, reduction_mode)
    rng = np.random.default_rng(7)
    a, b = 1.0 + rng.random(n), 1.0 + rng.random(n)
    x.from_numpy(a)
    y.from_numpy(b)
    exact = math.fsum(p * q for p, q in zip(a.tolist(), b.tolist(), strict=True))
    assert abs(solver.dot(x, y) - exact) / exact < 1e-13


def test_coefficient_arguments_keep_f64(taichi_suite_init):
    """``float`` kernel arguments that scale f64 fields (step lengths, coefficients)."""
    taichi_suite_init(default_fp=ti.f32)
    solver, (x, y) = _cg(4)
    x.fill(1.0)
    y.fill(0.0)
    solver.axpy(y, FINE, x)
    assert y.to_numpy().tolist() == [FINE] * 4
    solver.axpy(y, 2.0**140, x)  # outside the f32 range
    assert y.to_numpy().tolist() == [FINE + 2.0**140] * 4


def test_coefficient_arguments_keep_their_f32_kernel_for_f32_fields(taichi_suite_init):
    taichi_suite_init(default_fp=ti.f32)
    solver = CGPCGSolver(LayoutSpec(ndim=1, dims=(4,), kind="scalar"), dtype=ti.f32)
    x, y = (solver.build_field(name) for name in ("x", "y"))
    solver.place_fields(x, y)
    solver.finalize()
    x.fill(3.0)
    y.fill(0.0)
    # 0.3, not 0.1: 0.1 * 3 stores the same f32 whichever kernel runs, 0.3 * 3 does not.
    solver.axpy(y, 0.3, x)
    assert y.to_numpy().tolist() == [float(np.float32(0.3) * np.float32(3.0))] * 4


@pytest.mark.parametrize("form", ["positional", "keyword"])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32-fields", "f64-fields"])
def test_coefficient_kernel_reads_the_field_in_either_calling_form(taichi_suite_init, dtype, form):
    """``k(dst, a)`` and ``k(dst=dst, a=a)`` run the same variant of a module-level kernel."""
    taichi_suite_init(default_fp=ti.f32)
    dst = ti.field(dtype, shape=2)
    dst.fill(3.0)
    coefficient = 0.3
    if form == "positional":
        _scale(dst, coefficient)
    else:
        _scale(dst=dst, a=coefficient)
    want = 0.3 * 3.0 if dtype == ti.f64 else float(np.float32(0.3) * np.float32(3.0))
    assert dst.to_numpy().tolist() == [want] * 2


def test_coefficient_kernel_across_reset_and_reinit(taichi_suite_init):
    """Each program compiles only the variant it calls, and a reset drops both.

    f32 default, then f64, then f32 again in one process: the f64 default compiles the
    kernel as written and nothing else, and the third program recompiles the f64 form
    instead of reusing one from a destroyed program.
    """
    for default_fp in (ti.f32, ti.f64, ti.f32):
        taichi_suite_init(default_fp=default_fp)
        assert (
            not _scale.narrow._primal.compiled_kernels and not _scale.wide._primal.compiled_kernels
        )
        dst = ti.field(ti.f64, shape=2)
        dst.fill(1.0)
        _scale(dst, FINE)
        _scale(dst=dst, a=1.0)
        assert dst.to_numpy().tolist() == [FINE] * 2
        wide = default_fp != ti.f64
        assert len(_scale.wide._primal.compiled_kernels) == int(wide)
        assert len(_scale.narrow._primal.compiled_kernels) == int(not wide)


@pytest.mark.parametrize("reduction_mode", ["kahan", "pairwise"])
def test_an_f64_reduction_output_does_not_widen_an_f32_update(taichi_suite_init, reduction_mode):
    # The fused CG update writes ||r||^2 into an f64 accumulator; its f32 fields must keep
    # the f32 coefficient kernel, as before.
    taichi_suite_init(default_fp=ti.f32)
    solver = CGPCGSolver(
        LayoutSpec(ndim=1, dims=(2,), kind="scalar"), dtype=ti.f32, reduction_mode=reduction_mode
    )
    fields = [solver.build_field(name) for name in ("x", "r", "p", "ap", "r2")]
    x, r, p, ap, _ = fields
    solver.place_fields(*fields)
    solver.finalize()
    x.fill(0.0)
    r.fill(1.0)
    p.fill(3.0)
    ap.fill(3.0)
    out = ti.field(ti.f64, shape=())
    # 0.3: rounding it to f32 first changes the f32 product (an f64 coefficient would not).
    solver._update_x_r_and_r2(x, r, 0.3, p, ap, out)
    step = np.float32(0.3) * np.float32(3.0)
    assert x.to_numpy().tolist() == [float(step)] * 2
    assert r.to_numpy().tolist() == [float(np.float32(1.0) - step)] * 2


def test_maximum_magnitude_keeps_f64_values(taichi_suite_init):
    """Max seeds started from ``0.0`` (``norm_inf``, projected-gradient maxima)."""
    taichi_suite_init(default_fp=ti.f32)
    solver = ArcLengthSolver(NonlinLayout(ndim=1, dims=(3,), kind="scalar"), dtype=ti.f64)
    u = solver.build_field("u")
    solver.place_fields(u)
    solver.finalize()
    u.from_numpy(np.array([0.5, -FINE, 0.25]))
    assert solver.norm_inf(u) == FINE
    u.from_numpy(np.array([0.5, -1e300, 0.25]))
    assert solver.norm_inf(u) == 1e300


def test_device_held_scale_keeps_f64(taichi_suite_init):
    """Scalars computed on the device from f64 data (deflation, PCG beta, L-BFGS casts)."""
    taichi_suite_init(default_fp=ti.f32)
    src = ti.field(ti.f64, shape=3)
    dst = ti.field(ti.f64, shape=3)
    sq = ti.field(ti.f64, shape=2)
    src.from_numpy(np.array([1.0, 2.0, -3.0]))
    sq.from_numpy(np.array([2.0**-300, 0.0]))  # 1 / sqrt = 2^150: not an f32 number
    _normalise_into(dst, src, sq, 0)
    assert dst.to_numpy().tolist() == [2.0**150, 2.0**151, -3.0 * 2.0**150]


@ti.kernel
def _identity_projector(out: ti.template(), v: ti.template()):
    for I in ti.grouped(out):
        out[I] = v[I]


@pytest.fixture(params=["native", "reference"])
def block_route(request):
    """Both inversion routes of the block preconditioner: the engine's Cholesky and the
    unrolled reference (the default; its substitution sums are the edited locals)."""
    path = _nw_engine.NATIVE if request.param == "native" else _nw_engine.REFERENCE
    previous = _nw_engine.set_path_override(path)
    yield path
    _nw_engine.set_path_override(previous)


def _require_route(path):
    if path == _nw_engine.NATIVE:
        arch = _nw_engine.current_arch_name()
        operations = (_pbd.CHOLESKY_FACTOR, _pbd.CHOLESKY_SOLVE)
        if _nw_engine.engine() is None or not all(
            _nw_engine.supports(op, dtype="f64", arch=arch) for op in operations
        ):
            pytest.skip("no native f64 Cholesky on this backend")
    assert _pbd.selected_path(ti.f64) == path


def _block_preconditioner(values, relative_floor=1.0e-10):
    dims = values.shape[:3]
    blocks = ti.Matrix.field(6, 6, ti.f64, shape=dims)
    blocks.from_numpy(values)
    shape_field = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    precond = ProjectedBlockDiagonalPreconditioner(
        blocks, shape_field, _identity_projector, lambda: None, relative_floor=relative_floor
    )
    precond.assemble()
    return precond


def test_small_block_inverse_keeps_f64(taichi_suite_init, block_route):
    """Accumulators and the pivot scale of the 6x6 Cholesky inverse, on both routes."""
    taichi_suite_init(default_fp=ti.f32)
    rng = np.random.default_rng(3)
    raw = rng.normal(size=(2, 1, 1, 6, 6))
    values = np.einsum("...ik,...jk->...ij", raw, raw) + 6.0 * np.eye(6)
    _require_route(block_route)
    precond = _block_preconditioner(values)
    assert precond.fallback_voxels == 0
    got = precond.inverse.to_numpy()
    want = np.linalg.inv(values)
    assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-12


def test_block_solve_mandel_scaling_keeps_f64(taichi_suite_init):
    """The ``sqrt(2)`` of the Mandel 6-vector in ``_block_solve`` (a module constant, an f32
    literal under an f32 default: 1.5e-8 relative on f64 fields), against the exact map."""
    taichi_suite_init(default_fp=ti.f32)
    rng = np.random.default_rng(3)
    precond = _block_preconditioner(np.broadcast_to(np.eye(6), (2, 1, 1, 6, 6)).copy())
    inverse = rng.normal(size=(2, 1, 1, 6, 6))
    tensor = rng.normal(size=(2, 1, 1, 3, 3))
    precond.inverse.from_numpy(inverse)
    precond.scratch.from_numpy(tensor)
    precond._block_solve()
    s = math.sqrt(2.0)
    t = tensor
    rhs = np.stack(
        [t[..., 0, 0], t[..., 1, 1], t[..., 2, 2]]
        + [s * 0.5 * (t[..., i, j] + t[..., j, i]) for i, j in ((0, 1), (0, 2), (1, 2))],
        axis=-1,
    )
    o = np.einsum("...ij,...j->...i", inverse, rhs)
    want = np.stack(
        [
            np.stack([o[..., 0], o[..., 3] / s, o[..., 4] / s], -1),
            np.stack([o[..., 3] / s, o[..., 1], o[..., 5] / s], -1),
            np.stack([o[..., 4] / s, o[..., 5] / s, o[..., 2]], -1),
        ],
        axis=-2,
    )
    got = precond.scratch.to_numpy()
    assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-14


def test_block_fallback_floor_keeps_f64(taichi_suite_init, block_route):
    """The magnitude floor of the not-positive-definite fallback, on both routes.

    ``diag(0, 1, ..., 1)`` fails the Cholesky; its zero diagonal entry is floored at
    ``relative_floor * peak = 2^-150``, which an f32 argument would round to 0 (and the
    entry would fall back to 1).
    """
    taichi_suite_init(default_fp=ti.f32)
    values = np.diag([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]).reshape(1, 1, 1, 6, 6)
    _require_route(block_route)
    precond = _block_preconditioner(values, relative_floor=2.0**-150)
    assert precond.fallback_voxels == 1
    np.testing.assert_array_equal(
        precond.inverse.to_numpy()[0, 0, 0], np.diag([2.0**150, 1.0, 1.0, 1.0, 1.0, 1.0])
    )


def test_compensated_sum_keeps_f64(taichi_suite_init):
    """Neumaier total and correction of the signed reduction (f64 terms)."""
    taichi_suite_init(default_fp=ti.f32)
    values = np.array([2.0**54, 1.0, FINE, -(2.0**54), 2.0**-60])
    reducer = SignedCompensatedReduction(values.size, group_size=2)
    reducer.terms.from_numpy(values)
    out = ti.field(ti.f64, shape=())
    reducer.reduce_into(out)
    assert out[None] == math.fsum(values.tolist())


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32-fields", "f64-fields"])
def test_arc_length_step_length_keeps_the_reduction_dtype(taichi_suite_init, dtype):
    """``ds`` through the tangent and secant predictors and the corrector's check and closure.

    The continuation scalars live in the reduction dtype; ``ds = 1 + 2^-40`` must reach
    them whole (rounded to f32 it is 1, and every result below would be 1 or 0). The step's
    scalars reach the kernels through the solver's parameter block ``par`` (reduction
    dtype), uploaded from the host as ``step`` does it.
    """
    taichi_suite_init(default_fp=ti.f32)
    solver = ArcLengthSolver(NonlinLayout(ndim=1, dims=(2,), kind="scalar"), dtype=dtype, psi=0.0)
    u = solver.build_field("u")
    solver.place_fields(u)
    solver.finalize()
    if solver._reduce_dtype != ti.f64:
        pytest.skip("this backend reduces in f32")
    ds = FINE
    par = np.zeros(_NPAR, dtype=np.float64)
    par[_P_DS] = ds
    par[_P_PSI] = 0.0
    par[_P_CLAM] = 0.0
    par[_P_TOL] = 1e-8
    par[_P_TOLC] = 1e-10
    par[_P_FLOOR] = 1e-14
    solver.par.from_numpy(par)
    assert solver.par[_P_DS] == ds
    # Tangent predictor: Dlambda = sign ds / sqrt(|b|^2 + psi^2), with |b|^2 = 3.
    solver._acc_bb[None] = 3.0
    solver._k_predict_tangent(_SPHERICAL, 1.0, 0, 0)
    assert solver.sc[_DLAM] == ds / math.sqrt(3.0)
    # Secant predictor: Dlambda = ds / sqrt(prev_norm2 + psi^2 Dlambda_prev^2) * Dlambda_prev.
    solver.prev_norm2[None] = 1.0
    solver.dlam_prev[None] = 1.0
    solver._k_predict_secant(_SPHERICAL)
    assert solver.sc[_DLAM] == ds
    # Corrector: g = |Du|^2 + psi^2 Dlambda^2 - ds^2, then the linearised closure
    # ddlam = (-g - 2 Du.a) / (2 Du.b + 2 psi^2 Dlambda) with Du.a = 0, 2 Du.b = 1.
    solver.sc[_DLAM] = 0.0
    solver._acc_dudu[None] = 1.0
    solver._acc_bb[None] = 1.0
    solver._acc_dua[None] = 0.0
    solver._acc_dub[None] = 0.5
    solver._k_check(_SPHERICAL, 0)
    g = 1.0 - ds * ds
    # Not exact: g = |Du|^2 - ds^2 is exactly -2^-39 - 2^-80. The separately rounded ds * ds
    # drops the 2^-80; on CUDA a fused multiply-add keeps it (the CUDA value is the more
    # accurate one). Since g itself is only 2^-39, that is 2^-41 = 4.5e-13 relative, so a
    # 1e-14 bound would still fail there. Any f32 step gives a relative error of about 1
    # instead: ds = 1 + 2^-40 rounds to 1 in f32 (off by about 1e-12 relative, i.e. 2^-40),
    # and g becomes 0. 1e-11 relative separates the two and still proves the f64 path.
    assert solver.sc[_G] == pytest.approx(g, rel=1e-11, abs=0.0)
    solver._k_closure(_SPHERICAL, False, 0)
    assert solver.sc[_PIVOT] == 0.0
    assert solver.sc[_DDLAM] == pytest.approx(-g, rel=1e-11, abs=0.0)


def _half_determinant(m):
    """``det((A - qI) / p) / 2`` of ``sym_eig3`` on ``m`` scaled to unit entries: its sign picks
    the root taken from ``acos`` (the larger one for >= 0, the smaller with ``2π/3`` added for
    < 0)."""
    m = m / np.abs(m).max()
    b = m - np.trace(m) / 3.0 * np.eye(3)
    return 0.5 * np.linalg.det(b / np.sqrt(np.sum(b * b) / 6.0))


def _eig3_cases():
    """Random symmetric matrices (both signs of the half-determinant), near-degenerate pairs
    (low and high, gaps 1e-3 to 1e-12), and the random ones scaled from 1e-150 to 1e250."""
    rng = np.random.default_rng(20261220)
    g = rng.normal(size=(200, 3, 3))
    cases = {"random": 0.5 * (g + g.transpose(0, 2, 1))}
    q, _ = np.linalg.qr(rng.normal(size=(60, 3, 3)))
    gaps = 10.0 ** -rng.uniform(3, 12, size=60)
    roots = np.array(
        [[1.0, 1.0 + e, 3.0] if k % 2 else [1.0, 3.0, 3.0 + e] for k, e in enumerate(gaps)]
    )
    cases["near_degenerate"] = np.einsum("nij,nj,nkj->nik", q, roots, q)
    for scale in (1e-150, 1e-30, 1e30, 1e100, 1e250):
        cases[f"scaled_{scale:g}"] = cases["random"][:40] * scale
    return cases


@pytest.mark.parametrize("default_fp", [ti.f32, ti.f64], ids=["f32_default", "f64_default"])
def test_eig3_scale_keeps_f64(taichi_suite_init, default_fp):
    """The magnitude seed of ``sym_eig3`` (a max started from ``0.0``) and its f64 constants
    (``2π/3``, used whenever the half-determinant is negative, was an f32 literal under an f32
    default: 3e-8 relative). Roots against ``numpy.linalg.eigh`` at 1e-13 of the largest root,
    and the reconstruction from the eigenvectors at the same level."""
    taichi_suite_init(default_fp=default_fp)
    out = ti.Vector.field(3, ti.f64, shape=())
    a = ti.Matrix.field(3, 3, ti.f64, shape=())
    a.from_numpy(np.diag([1e300, 2e300, 3e300]))

    @ti.kernel
    def run():
        values, _ = sym_eig3(a[None])
        out[None] = values

    run()
    np.testing.assert_allclose(out.to_numpy(), [1e300, 2e300, 3e300], rtol=1e-12)

    cases = _eig3_cases()
    halves = np.array([_half_determinant(m) for m in cases["random"]])
    assert (halves < 0).sum() > 50 and (halves > 0).sum() > 50
    stack = np.concatenate(list(cases.values()))
    n = len(stack)
    matrices = ti.Matrix.field(3, 3, ti.f64, shape=n)
    values = ti.Vector.field(3, ti.f64, shape=n)
    vectors = ti.Matrix.field(3, 3, ti.f64, shape=n)
    matrices.from_numpy(stack)

    @ti.kernel
    def decompose():
        for i in range(n):
            vals, vecs = sym_eig3(matrices[i])
            values[i] = vals
            vectors[i] = vecs

    decompose()
    got, basis = values.to_numpy(), vectors.to_numpy()
    want = np.linalg.eigvalsh(stack)
    scale = np.abs(want).max(axis=1)
    value_error = np.abs(got - want).max(axis=1) / scale
    rebuilt = np.einsum("nij,nj,nkj->nik", basis, got, basis)
    rebuilt_error = np.abs(rebuilt - stack).max(axis=(1, 2)) / scale
    start = 0
    for name, block in cases.items():
        part = slice(start, start + len(block))
        start += len(block)
        assert value_error[part].max() < 1e-13, (name, value_error[part].max())
        assert rebuilt_error[part].max() < 1e-13, (name, rebuilt_error[part].max())


def _lobpcg_state(reuse):
    """Four LOBPCG steps on ``diag(linspace(-2, 12, 24))`` (f64 fields, a fixed operator)."""
    matrix = np.diag(np.linspace(-2.0, 12.0, 24))
    n, b = matrix.shape[0], 3
    storage = ti.field(ti.f64, shape=matrix.shape)
    storage.from_numpy(matrix)

    @ti.kernel
    def action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            value = ti.cast(0.0, ti.f64)
            for j in range(n):
                value += storage[i, j] * inp[j]
            out[i] = value

    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(74).normal(size=(n, b)))
    solver = LOBPCGSolver(
        n,
        nev=2,
        block_size=b,
        maxiter=4,
        rtol=1e-8,
        atol=1e-10,
        reuse_operator_images=reuse,
        image_refresh_interval=2,
    )
    solver.set_operator(action, fixed_linear=True)
    result = solver.solve_device(start)
    state = {name: getattr(solver, name).to_numpy() for name in ("X", "AX", "P", "AP", "AU")}
    state["values"] = result.values.to_numpy()
    state["residuals"] = result.residuals.to_numpy()
    return state


@pytest.mark.parametrize("reuse", [False, True], ids=["applied-images", "reused-images"])
def test_lobpcg_keeps_f64_under_an_f32_default(taichi_suite_init, reuse):
    """Compensated totals, operator images and Ritz-update seeds of the eigen package.

    The eigen solvers keep f64 fields whatever the default; their ``0.0`` locals were
    f32 under an f32 default (the projected solve then did not even compile). Four steps
    with and without image reuse must give the bits of the f64-default run.
    """
    taichi_suite_init(default_fp=ti.f64)
    want = _lobpcg_state(reuse)
    taichi_suite_init(default_fp=ti.f32)
    got = _lobpcg_state(reuse)
    for name, value in want.items():
        np.testing.assert_array_equal(got[name], value, err_msg=name)


# Literal thresholds and floors (INV-NUM-1: constants enter as ``ti.f64(C)``). Each value
# below sits between the threshold and its f32 rounding, so the old ``ti.cast(C, ...)`` or
# bare literal decided the other way.
F32_OF_1E_8 = 45035996 * 2.0**-52  # float32(1e-8), exactly, just below 1e-8


def test_floor_constant_is_exact_and_normal_in_its_dtype():
    """``floor_constant``: one rounding to the target dtype; a floor that f32 cannot hold as a
    normal number (``1e-300``) is the smallest normal f32 there, not 0."""
    from tisolvers.utils.backend import floor_constant

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False)
    wide = ti.field(ti.f64, shape=2)
    narrow = ti.field(ti.f32, shape=2)

    @ti.kernel
    def run():
        wide[0] = floor_constant(1e-12, ti.f64)
        wide[1] = floor_constant(1e-300, ti.f64)
        narrow[0] = floor_constant(1e-12, ti.f32)
        narrow[1] = floor_constant(1e-300, ti.f32)

    run()
    assert wide.to_numpy().tolist() == [1e-12, 1e-300]
    assert narrow.to_numpy().tolist() == [float(np.float32(1e-12)), 2.0**-126]


def test_lbfgs_curvature_floor_is_the_f64_constant(taichi_suite_init):
    """``s^T y > 1e-12 max(1, |s||y|)`` on the device history: ``s^T y`` between f32(1e-12)
    and 1e-12 is a rejected pair (the f32 floor accepted it)."""
    from _helpers.lbfgs import require_device_history

    from tisolvers.nonlinear.lbfgs_adapt import LBFGSAdapter

    taichi_suite_init(default_fp=ti.f32)
    require_device_history()
    solver = LBFGSAdapter(
        NonlinLayout(ndim=1, dims=(1,), kind="scalar"), dtype=ti.f64, history_backend="device"
    )
    x, g = solver.build_field("x"), solver.build_field("g")
    solver.place_fields(x, g)
    solver.x, solver.g, solver.loss = x, g, ti.field(ti.f64, shape=())
    solver.finalize()
    solver.reset()
    if solver._reduce_dtype != ti.f64:
        pytest.skip("this backend reduces in f32")
    below = 9.99999998e-13
    assert float(np.float32(1e-12)) < below < 1e-12
    # from_numpy, not fill: Field.fill passes its value as a default_fp argument, so under an
    # f32 default it would round ``below`` to f32(1e-12) before the kernel sees it.
    solver.q.from_numpy(np.array([1.0]))
    solver.p.from_numpy(np.array([below]))
    solver._update_history(solver.q, solver.p)
    assert solver.sTy[None] == below
    assert solver.curvature_ok_flag[None] == 0
    solver.p.from_numpy(np.array([1.0000000001e-12]))
    solver._update_history(solver.q, solver.p)
    assert solver.curvature_ok_flag[None] == 1


def test_batched_lobpcg_column_threshold_is_the_f64_constant():
    """``norm > 1e-24 * original``: a norm between 1e-24 and f32(1e-24) is accepted."""
    from tisolvers.eigen import BatchedLOBPCGSolver

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False)
    solver = BatchedLOBPCGSolver(8, 1, block_size=1, maxiter=0)
    norm = 1.00000001e-24
    assert 1e-24 < norm < float(np.float32(1e-24))
    parts = np.zeros((1, 4, solver.chunks))
    parts[0, 1, 0] = norm
    solver.norm_parts.from_numpy(parts)
    solver.original_norm.from_numpy(np.ones(1))
    solver.status.from_numpy(np.zeros(1, dtype=np.int32))
    solver._decide_column(False)
    assert solver.accept.to_numpy().tolist() == [1]


def _orthogonality_probe(n):
    """One column with ``x.x = 1 + float32(1e-8)`` exactly, ``A x = 2 x``: converged, and
    orthogonal to within 1e-8 but not to within its f32 rounding."""
    column = np.zeros(n)
    column[0], column[1] = 1.0, math.sqrt(F32_OF_1E_8)
    assert 1.0 + column[1] ** 2 == 1.0 + F32_OF_1E_8
    return column


def test_batched_lobpcg_orthogonality_gate_is_the_f64_constant():
    from tisolvers.eigen import BatchedLOBPCGSolver

    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False)
    solver = BatchedLOBPCGSolver(8, 1, block_size=1, maxiter=0)
    x = _orthogonality_probe(8).reshape(1, 8, 1)
    solver.X.from_numpy(x)
    solver.AX.from_numpy(2.0 * x)
    solver.values.from_numpy(np.full((1, 1), 2.0))
    solver.status.from_numpy(np.zeros(1, dtype=np.int32))
    solver._certificate(False)
    assert solver.orthogonality.to_numpy()[0] == F32_OF_1E_8
    assert solver.status.to_numpy().tolist() == [1]


def test_lobpcg_certificate_constants_are_f64(taichi_suite_init):
    """The orthogonality gate (``< 1e-8``) and the floor of the normalised residual
    (``max(denominator, 1e-300)``, an f32 0 before: 0/0 gave NaN for a zero column)."""
    taichi_suite_init(default_fp=ti.f32)
    solver = LOBPCGSolver(8, nev=1, block_size=1, maxiter=0)
    x = _orthogonality_probe(8).reshape(8, 1)
    solver.X.from_numpy(x)
    solver.AX.from_numpy(2.0 * x)
    solver.values.from_numpy(np.full(1, 2.0))
    solver.status[None] = 0
    solver._residual_certificate(False, False)
    assert solver.orthogonality[None] == F32_OF_1E_8
    assert solver.status[None] == 1

    solver.X.from_numpy(np.zeros((8, 1)))
    solver.AX.from_numpy(np.zeros((8, 1)))
    solver.values.from_numpy(np.zeros(1))
    solver.status[None] = 0
    solver._residual_certificate(False, False)
    assert solver.normalized_residuals.to_numpy().tolist() == [0.0]


def test_pdas_cg_curvature_guard_is_the_f64_constant(taichi_suite_init):
    """A curvature of at most 1e-14 of the first one stops the CG step; a ratio between
    f32(1e-14) and 1e-14 does."""
    from tisolvers.damage import DamageLayout, PDASCGSolver

    taichi_suite_init(default_fp=ti.f32)
    solver = PDASCGSolver(DamageLayout.scalar(ndim=1, dims=(4,)), dtype=ti.f64)
    solver.finalize()
    if solver._reduce_dtype != ti.f64:
        pytest.skip("this backend reduces in f32")
    value = 9.9999999e-15
    assert float(np.float32(1e-14)) < value < 1e-14
    solver._pAp_dev[None] = value
    solver._rz_dev[None] = 1.0
    solver._curvature_ref[None] = 1.0
    solver._cg_alpha_from_dots(0)
    assert solver._cg_check[1] == 1.0 and solver._alpha_field[None] == 0.0


def test_block_cholesky_pivot_tolerance_is_the_f64_constant(taichi_suite_init, block_route):
    """Pivot ``<= 1e-12 * peak`` fails the Cholesky: a last pivot between f32(1e-12) and 1e-12
    takes the fallback (the f32 tolerance let it through)."""
    taichi_suite_init(default_fp=ti.f32)
    pivot = 9.99999998e-13
    assert float(np.float32(1e-12)) < pivot < 1e-12
    values = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, pivot]).reshape(1, 1, 1, 6, 6)
    _require_route(block_route)
    precond = _block_preconditioner(values)
    assert precond.fallback_voxels == 1

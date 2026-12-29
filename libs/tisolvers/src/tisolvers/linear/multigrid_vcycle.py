"""Recursive symmetric AMG V-cycle preconditioner.

Entry points: :class:`MultigridVCyclePreconditioner`,
:func:`build_vcycle_preconditioner`. ``M^-1`` is SPD because pre- and
post-smoothing counts are equal, each Chebyshev-Jacobi sweep is symmetric and
``R_l = P_l^T``; the coarsest level is one dense inverse applied on device.
Internals are flat scalar; a vector fine layout is scattered node-major x dim
(see lesson L035).
"""

import functools
import gc
import time

import numpy as np
import taichi as ti

from ..utils.backend import resolve_reduce_dtype
from ..utils.csr_rowsums import csr_abs_row_sums
from ..utils.eig3 import sym_eig3 as _sym_eig3
from ..utils.eig3 import sym_invsqrt3_nw, use_native_eig3
from ..utils.layout import Layout
from ..utils.reductions import csr_row_dot
from ..utils.snode_trees import OwnedFields
from ..utils.spd_contract import SPDContract
from ._csr import as_npcsr
from .base import LayoutSpec, PreconditionerBase
from .bsr import BSR3Operator, scalar_csr_to_bsr_arrays
from .chebyshev_jacobi import ChebyshevJacobi
from .smoothed_aggregation import AMGLevel, build_hierarchy


def _layout_from_block_size(block_size: int, ndof: int) -> Layout:
    """``block_size`` -> :class:`Layout`: scalar for 1, else vector (``vec_dim = block_size``)."""
    if block_size <= 1:
        return Layout(ndim=1, dims=(ndof,), kind="scalar")
    if ndof % block_size != 0:
        raise ValueError(
            f"fine DOF count {ndof} is not a multiple of block_size {block_size} "
            "(node-major x dim layout required for a vector V-cycle)."
        )
    return Layout(ndim=1, dims=(ndof // block_size,), kind="vector", vec_dim=block_size)


def _gershgorin_lambda_max(A_csr) -> float:
    """Guaranteed upper bound ``max_i sum_j |A_ij| / |A_ii|`` on ``lambda_max(D^-1 A)``.

    A ``beta`` below ``lambda_max`` makes the Chebyshev smoother amplify the top
    of the spectrum, which power iteration risks on coarse Galerkin operators.
    """
    A = A_csr.tocsr()
    d = A.diagonal()
    n = A.shape[0]
    # The "add_at" method is part of the qualified V-cycle's beta: do not change it.
    abs_row_sum = csr_abs_row_sums(A.indptr, A.data, n, method="add_at")
    d_abs = np.abs(np.where(np.abs(d) > 0.0, d, 1.0))
    return float(np.max(abs_row_sum / d_abs)) if n > 0 else 1.0


def default_chebyshev_smoother_factory(degree: int = 3):
    """Per-level degree-``degree`` Chebyshev-Jacobi smoother factory with a Gershgorin ``beta``.

    Returns ``factory(level, diag_field, selection) -> PreconditionerBase``.
    """

    def factory(level: AMGLevel, diag_field, selection=None):
        layout = LayoutSpec(ndim=1, dims=(level.ndof,), kind="scalar")
        prec = ChebyshevJacobi(
            layout,
            level.matvec,
            diag_field,
            degree=degree,
            selection=selection,
            dtype=level.dtype,
        )
        # Gershgorin brackets lambda_max on every level; power iteration can under-estimate
        # it on coarse Galerkin operators and make the smoother diverge.
        prec.set_spectrum(_gershgorin_lambda_max(level.A_csr))
        # Read by MultigridVCyclePreconditioner.spd_contract.
        prec.lambda_max_is_upper_bound = True
        prec.refresh_from_level = _point_refresh(prec)
        return prec

    return factory


def _point_refresh(prec):
    """In-place refresh hook of a point smoother: ``diag`` was updated by the V-cycle."""

    def refresh(level) -> None:
        prec.rebuild_scaling()
        prec.set_spectrum(_gershgorin_lambda_max(level.A_csr))

    return refresh


# O(nnz) only, no dense intermediates: see lesson L390
def _block_gershgorin_lambda_max(A_csr, block_size: int, *, bsr=None, dtype=None) -> float:
    """Gershgorin bound on ``lambda_max(G^-1 A)``, ``G`` the per-node ``B x B`` diagonal blocks.

    Returns ``max`` abs row sum of ``R sym(A) R`` with ``R_a = (G_a + eps_a I)^-1/2``,
    ``eps_a = max(1e-10 |tr G_a| / B, 1e-30)``. ``O(nnz)`` memory, on device;
    reads ``bsr`` fields directly when its dtype matches, else uploads ``A_csr``
    as BSR ndarrays. A compiling call ends with ``gc.collect()`` (see
    lesson L399).

    Args:
        A_csr: scalar node-major x dim CSR; may be ``None`` when ``bsr`` is given.
        bsr: device BSR view of the same operator, block columns sorted per row.
        dtype: compute dtype; default f64, f32 on Metal/Vulkan.
    """
    B = int(block_size)
    dt = resolve_reduce_dtype(ti.f32) if dtype is None else dtype
    if bsr is not None and int(bsr.block_size) != B:
        raise ValueError(f"block-Gershgorin: bsr block size {bsr.block_size} != block_size {B}.")
    use_bsr = bsr is not None and bsr.dtype == dt
    if use_bsr:
        n = int(bsr.ndof)
        if A_csr is not None and int(A_csr.shape[0]) != n:
            raise ValueError(f"block-Gershgorin: bsr has {n} DOF, A_csr {A_csr.shape[0]}.")
        A = None
    else:
        if A_csr is None:
            raise ValueError(
                "block-Gershgorin: A_csr is required when no bsr of the compute dtype is given."
            )
        A = as_npcsr(A_csr.tocsr())
        n = int(A.shape[0])
    if n == 0:
        return 1.0
    if n % B != 0:
        raise ValueError(
            f"block-Gershgorin: operator size {n} is not a multiple of block_size {B}."
        )
    runtime = ti.lang.impl.get_runtime()
    n_compiled = runtime.get_num_compiled_functions()
    value = _bg_launch(A, bsr if use_bsr else None, B, dt, n // B)
    if runtime.get_num_compiled_functions() != n_compiled:
        # A compiling launch keeps its arguments (our ndarrays) in a reference
        # cycle; collect it now, while this Taichi program is still the live one.
        gc.collect()
    return value


def _bg_launch(A, bsr, B: int, dt, nb: int) -> float:
    """Stage work buffers (and, without ``bsr``, the operator) and run the kernels."""
    # The eigen path is part of the kernel cache key: a cached kernel keeps the path it was
    # compiled with, so the choice is made here, before a kernel pair is picked.
    native_eig3 = B == 3 and dt == ti.f64 and use_native_eig3()
    kern_fields, kern_nd = _bg_kernels(B, dt, native_eig3)
    if bsr is not None:
        if int(bsr.n_blocknnz) == 0:
            return 0.0
        R, rs, out = _bg_work(B, dt, nb)
        kern_fields(
            bsr._block_indptr, bsr._block_indices, bsr._block_data, R, rs, out, nb, 1e-10, 1e-30
        )
        return float(out.to_numpy()[0])
    bindptr, bindices, bdata = scalar_csr_to_bsr_arrays(A, block_size=B)
    if bindices.size == 0:
        return 0.0
    ip = ti.ndarray(ti.i32, shape=(nb + 1,))
    ip.from_numpy(np.ascontiguousarray(bindptr, dtype=np.int32))
    ix = ti.ndarray(ti.i32, shape=(bindices.size,))
    ix.from_numpy(np.ascontiguousarray(bindices, dtype=np.int32))
    bd = ti.Matrix.ndarray(B, B, dt, shape=(bindices.size,))
    bd.from_numpy(np.ascontiguousarray(bdata, dtype=np.float64 if dt == ti.f64 else np.float32))
    R, rs, out = _bg_work(B, dt, nb)
    kern_nd(ip, ix, bd, R, rs, out, nb, 1e-10, 1e-30)
    return float(out.to_numpy()[0])


def _bg_work(B: int, dt, nb: int):
    """Work buffers: ``R_a`` per block row, per-row abs sums, the scalar result."""
    return (
        ti.Matrix.ndarray(B, B, dt, shape=(nb,)),
        ti.Vector.ndarray(B, dt, shape=(nb,)),
        ti.ndarray(dt, shape=(1,)),
    )


# Fixed cyclic-Jacobi sweeps (B != 3 or f32); 2-3 reach the f64 floor for B <= 6.
_BG_JACOBI_SWEEPS = 12


@functools.cache
def _bg_kernels(B: int, dt, native_eig3: bool = False):
    """``(kern_fields, kern_nd)`` block-Gershgorin kernels for ``(B, dt)``, operator in fields or ndarrays.

    Passes: ``R_a`` per block row; ``rs[a] = sum_b |R_a S_ab R_b|`` with
    ``S_ab = (A_ab + A_ba^T) / 2`` (no atomics); mirrored blocks for a
    structurally unsymmetric ``A`` (atomic); ``out = max rs`` (atomic max).
    ``native_eig3`` (only with ``B == 3`` and f64) forms ``R_a`` from one NW_Engine
    decomposition (``utils/eig3.sym_invsqrt3_nw``) instead of ``sym_eig3``, with the same floor.
    """
    use_eig3 = B == 3 and dt == ti.f64  # sym_eig3 hard-codes f64 (utils/eig3.py)
    use_native = use_eig3 and native_eig3
    mat_t = ti.types.matrix(B, B, dt)
    vec_t = ti.types.vector(B, dt)

    @ti.func
    def _find(ip: ti.template(), ix: ti.template(), row, col):
        lo = ip[row]
        hi = ip[row + 1]
        while lo < hi:
            mid = (lo + hi) // 2
            if ix[mid] < col:
                lo = mid + 1
            else:
                hi = mid
        res = -1
        # Nested on purpose: Taichi does not short-circuit `and`, and ix[lo] is out
        # of bounds when lo == ip[row + 1] == nnz.
        if lo < ip[row + 1]:  # noqa: SIM102
            if ix[lo] == col:
                res = lo
        return res

    @ti.func
    def _sym_eig(G: ti.template()):
        w = ti.Vector.zero(dt, B)
        V = ti.Matrix.identity(dt, B)
        if ti.static(use_eig3):
            w3, V3 = _sym_eig3(G)
            w = w3
            V = V3
        elif ti.static(B == 1):
            w[0] = G[0, 0]
        else:
            Aj = G
            for _sweep in range(_BG_JACOBI_SWEEPS):
                for p in ti.static(range(B - 1)):
                    for q in ti.static(range(p + 1, B)):
                        apq = Aj[p, q]
                        if apq != 0.0:
                            # Golub & Van Loan sym.schur2: J^T A J zeroes a_pq.
                            tau = (Aj[q, q] - Aj[p, p]) / (2.0 * apq)
                            t = 1.0 / (ti.abs(tau) + ti.sqrt(1.0 + tau * tau))
                            if tau < 0.0:
                                t = -t
                            c = 1.0 / ti.sqrt(1.0 + t * t)
                            s = t * c
                            for k in ti.static(range(B)):
                                akp = Aj[k, p]
                                akq = Aj[k, q]
                                Aj[k, p] = c * akp - s * akq
                                Aj[k, q] = s * akp + c * akq
                            for k in ti.static(range(B)):
                                apk = Aj[p, k]
                                aqk = Aj[q, k]
                                Aj[p, k] = c * apk - s * aqk
                                Aj[q, k] = s * apk + c * aqk
                            for k in ti.static(range(B)):
                                vkp = V[k, p]
                                vkq = V[k, q]
                                V[k, p] = c * vkp - s * vkq
                                V[k, q] = s * vkp + c * vkq
            for k in ti.static(range(B)):
                w[k] = Aj[k, k]
        return w, V

    @ti.func
    def _r_block(a, ip: ti.template(), ix: ti.template(), bd: ti.template(), eps_rel, eps_abs):
        """``R_a = (G_a + eps_a I)^-1/2`` with eigenvalues floored at ``eps_a``."""
        G = ti.Matrix.zero(dt, B, B)
        kd = _find(ip, ix, a, a)
        if kd >= 0:
            G = 0.5 * (bd[kd] + bd[kd].transpose())
        tr = ti.cast(0.0, dt)
        for i in ti.static(range(B)):
            tr += G[i, i]
        eps = ti.max(eps_rel * ti.abs(tr) / B, eps_abs)
        # Element-wise: ``G += eps * I`` is silently dropped for a 1 x 1 ``G`` in a
        # ti.func (Taichi 1.7.4).
        for i in ti.static(range(B)):
            G[i, i] += eps
        Ra = ti.Matrix.zero(dt, B, B)
        if ti.static(use_native):
            # NaN for non-finite G, as the reference's arithmetic gives.
            Ra = sym_invsqrt3_nw(G, eps)
        else:
            w, V = _sym_eig(G)
            s = ti.Vector.zero(dt, B)
            for k in ti.static(range(B)):
                s[k] = 1.0 / ti.sqrt(ti.max(w[k], eps))
            for i in ti.static(range(B)):
                for j in ti.static(range(B)):
                    acc = ti.cast(0.0, dt)
                    for k in ti.static(range(B)):
                        acc += V[i, k] * s[k] * V[j, k]
                    Ra[i, j] = acc
        return Ra

    @ti.func
    def _abs_row_sums(M: ti.template()):
        rsum = ti.Vector.zero(dt, B)
        for i in ti.static(range(B)):
            for j in ti.static(range(B)):
                rsum[i] += ti.abs(M[i, j])
        return rsum

    @ti.func
    def _own_rows(a, ip: ti.template(), ix: ti.template(), bd: ti.template(), R: ti.template()):
        acc = ti.Vector.zero(dt, B)
        for k in range(ip[a], ip[a + 1]):
            b = ix[k]
            kt = _find(ip, ix, b, a)
            S = 0.5 * bd[k]
            if kt >= 0:
                S = 0.5 * (bd[k] + bd[kt].transpose())
            acc += _abs_row_sums(R[a] @ S @ R[b])
        return acc

    @ti.func
    def _mirror_rows(
        a,
        ip: ti.template(),
        ix: ti.template(),
        bd: ti.template(),
        R: ti.template(),
        rs: ti.template(),
    ):
        for k in range(ip[a], ip[a + 1]):
            b = ix[k]
            if b != a and _find(ip, ix, b, a) < 0:
                rs[b] += _abs_row_sums(R[b] @ (0.5 * bd[k].transpose()) @ R[a])

    @ti.kernel
    def kern_fields(
        ip: ti.template(),
        ix: ti.template(),
        bd: ti.template(),
        R: ti.types.ndarray(dtype=mat_t, ndim=1),
        rs: ti.types.ndarray(dtype=vec_t, ndim=1),
        out: ti.types.ndarray(dtype=dt, ndim=1),
        nb: ti.i32,
        eps_rel: dt,
        eps_abs: dt,
    ):
        for a in range(nb):
            R[a] = _r_block(a, ip, ix, bd, eps_rel, eps_abs)
        for a in range(nb):
            rs[a] = _own_rows(a, ip, ix, bd, R)
        for a in range(nb):
            _mirror_rows(a, ip, ix, bd, R, rs)
        out[0] = 0.0
        for a in range(nb):
            ti.atomic_max(out[0], rs[a].max())

    @ti.kernel
    def kern_nd(
        ip: ti.types.ndarray(dtype=ti.i32, ndim=1),
        ix: ti.types.ndarray(dtype=ti.i32, ndim=1),
        bd: ti.types.ndarray(dtype=mat_t, ndim=1),
        R: ti.types.ndarray(dtype=mat_t, ndim=1),
        rs: ti.types.ndarray(dtype=vec_t, ndim=1),
        out: ti.types.ndarray(dtype=dt, ndim=1),
        nb: ti.i32,
        eps_rel: dt,
        eps_abs: dt,
    ):
        for a in range(nb):
            R[a] = _r_block(a, ip, ix, bd, eps_rel, eps_abs)
        for a in range(nb):
            rs[a] = _own_rows(a, ip, ix, bd, R)
        for a in range(nb):
            _mirror_rows(a, ip, ix, bd, R, rs)
        out[0] = 0.0
        for a in range(nb):
            ti.atomic_max(out[0], rs[a].max())

    return kern_fields, kern_nd


def block_chebyshev_smoother_factory(bsr_fine: BSR3Operator, degree: int = 3):
    """Smoother factory: block Chebyshev-Jacobi on the fine vector level, point on coarse levels.

    The fine level (``level.ndof == bsr_fine.ndof``) uses the per-node block
    diagonal of ``bsr_fine`` and the block Gershgorin ``beta``; coarse levels have
    another block size and no BSR view, and keep the point smoother.
    """
    B = int(bsr_fine.block_size)
    fine_ndof = int(bsr_fine.ndof)

    def factory(level: AMGLevel, diag_field, selection=None):
        if int(level.ndof) == fine_ndof:
            nnodes = fine_ndof // B
            layout = LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=B)
            block_diag = bsr_fine.extract_block_diagonal()
            prec = ChebyshevJacobi(
                layout,
                bsr_fine.matvec_flat,
                block_diag,
                degree=degree,
                selection=selection,
                dtype=level.dtype,
            )
            prec.set_spectrum(_block_gershgorin_lambda_max(level.A_csr, B, bsr=bsr_fine))
            prec.lambda_max_is_upper_bound = True

            def refresh(lvl) -> None:
                # bsr_fine was updated in place first; refill the same block buffer
                bsr_fine.extract_block_diagonal(diag=block_diag)
                prec.rebuild_scaling()
                prec.set_spectrum(_block_gershgorin_lambda_max(lvl.A_csr, B, bsr=bsr_fine))

            prec.refresh_from_level = refresh
            return prec
        layout = LayoutSpec(ndim=1, dims=(level.ndof,), kind="scalar")
        prec = ChebyshevJacobi(
            layout,
            level.matvec,
            diag_field,
            degree=degree,
            selection=selection,
            dtype=level.dtype,
        )
        prec.set_spectrum(_gershgorin_lambda_max(level.A_csr))
        prec.lambda_max_is_upper_bound = True
        prec.refresh_from_level = _point_refresh(prec)
        return prec

    return factory


@ti.data_oriented
class _TransferOp:
    """On-device race-free CSR transfer (``P_l`` or ``R_l``), shape ``(n_out, n_in)``."""

    def __init__(self, T_csr, dtype=ti.f64):
        T = T_csr.tocsr()
        T.sort_indices()
        self.dtype = dtype
        self.n_out = int(T.shape[0])
        self.n_in = int(T.shape[1])
        self.nnz = int(T.nnz)

        indptr = np.ascontiguousarray(T.indptr, dtype=np.int32)
        indices = np.ascontiguousarray(T.indices, dtype=np.int32)
        data = np.ascontiguousarray(T.data, dtype=np.float64)
        nnz_alloc = max(self.nnz, 1)
        owned = OwnedFields()
        self._indptr = owned.scalar(ti.i32, self.n_out + 1)
        self._indices = owned.scalar(ti.i32, nnz_alloc)
        self._data = owned.scalar(self.dtype, nnz_alloc)
        self._owned = owned.finalize()
        self._indptr.from_numpy(indptr)
        if self.nnz > 0:
            self._indices.from_numpy(indices)
            self._data.from_numpy(data)

    def release(self) -> None:
        self._owned.release()

    @ti.kernel
    def _spmv(
        self,
        out: ti.template(),
        x: ti.template(),
        indptr: ti.template(),
        indices: ti.template(),
        data: ti.template(),
        n_out: ti.i32,
    ):
        ti.loop_config(block_dim=256)
        for i in range(n_out):
            out[i] = csr_row_dot(indptr, indices, data, x, i, self.dtype)

    def matvec(self, out, x) -> None:
        self._spmv(out, x, self._indptr, self._indices, self._data, self.n_out)


# Largest coarsest level that gets a dense inverse. At 4000 unknowns the inverse takes
# 128 MB in f64; its cost grows with the cube of the size and is paid at every refresh.
MAX_DENSE_COARSE_NDOF = 4000


def _check_dense_coarse_size(level_ndofs) -> None:
    """Raise ``ValueError`` if the last of ``level_ndofs`` is too large for a dense inverse."""
    n = int(level_ndofs[-1])
    if n <= MAX_DENSE_COARSE_NDOF:
        return
    raise ValueError(
        f"the coarsest multigrid level has {n} unknowns, above the limit of "
        f"{MAX_DENSE_COARSE_NDOF} for a dense coarse solve; level sizes: "
        f"{' -> '.join(str(int(m)) for m in level_ndofs)}. The coarsening stalled, or "
        "max_coarse is too large or the level cap too small for this operator."
    )


@ti.data_oriented
class _CoarseDirectSolve:
    """Coarsest-level solve: dense inverse factored once, symmetrised, applied on device.

    Refuses more than :data:`MAX_DENSE_COARSE_NDOF` unknowns.
    """

    def __init__(self, A_csr, dtype=ti.f64):
        self.dtype = dtype
        self.ndof = int(A_csr.shape[0])
        _check_dense_coarse_size([self.ndof])
        self.factor_count = 0
        self._owned = OwnedFields()
        self._Ainv = self._owned.scalar(self.dtype, (self.ndof, self.ndof))
        self._owned.finalize()
        try:
            self.refresh(A_csr)
        except BaseException:
            # A singular coarsest operator must not leave the inverse field allocated.
            self.release()
            raise

    def refresh(self, A_csr) -> None:
        """Re-factor a same-size coarsest operator into the existing inverse field."""
        if int(A_csr.shape[0]) != self.ndof:
            raise ValueError("_CoarseDirectSolve.refresh needs the same coarse size.")
        Ainv = np.linalg.inv(np.ascontiguousarray(A_csr.toarray(), dtype=np.float64))
        Ainv = 0.5 * (Ainv + Ainv.T)
        self.factor_count += 1
        self._Ainv.from_numpy(np.ascontiguousarray(Ainv))

    def release(self) -> None:
        self._owned.release()

    @ti.kernel
    def _dense_solve(self, x: ti.template(), b: ti.template(), Ainv: ti.template(), n: ti.i32):
        ti.loop_config(block_dim=256)
        for i in range(n):
            acc = ti.cast(0.0, self.dtype)
            for j in range(n):
                acc += Ainv[i, j] * b[j]
            x[i] = acc

    def solve(self, x, b) -> None:
        self._dense_solve(x, b, self._Ainv, self.ndof)


class _FineBSRLevelView:
    """Fine :class:`AMGLevel` view whose ``matvec`` is the BSR block SpMV of the same operator."""

    def __init__(self, level: AMGLevel, fine_matvec):
        self._level = level
        self.matvec = fine_matvec

    def __getattr__(self, name):
        return getattr(self._level, name)


@ti.data_oriented
class MultigridVCyclePreconditioner(PreconditionerBase):
    """Recursive symmetric AMG V-cycle as an SPD ``PreconditionerBase``.

    One V-cycle from ``x_0 = 0`` per :meth:`apply`; the caller's ``r`` is read-only.

    Args:
        levels: smoothed-aggregation hierarchy, ``levels[0]`` fine.
        smoother_factory: ``factory(level, diag_field, selection)`` building a
            symmetric smoother; default degree-3 Chebyshev-Jacobi.
        num_post: must equal ``num_pre``.
        selection: fine Dirichlet selection (1 free, 0 fixed), vector or flat scalar.
        layout: fine-level layout of the ``apply`` fields (``scalar`` or ``vector``);
            derived from ``block_size`` when ``None``.
        bsr_fine: BSR view of ``levels[0].A_csr``, used for fine-level matvecs.
    """

    def __init__(
        self,
        levels: list[AMGLevel],
        smoother_factory=None,
        num_pre: int = 1,
        num_post: int = 1,
        selection=None,
        layout: Layout | None = None,
        block_size: int = 1,
        bsr_fine: BSR3Operator | None = None,
        dtype=ti.f64,
        coarse_solver_factory=None,
    ):
        if not levels:
            raise ValueError("MultigridVCyclePreconditioner needs a non-empty hierarchy.")
        if num_pre != num_post:
            # Unequal pre/post smoothing makes M^-1 nonsymmetric and CG stalls.
            raise ValueError(
                "num_pre must equal num_post for a symmetric V-cycle (M^{-1} SPD); "
                f"got num_pre={num_pre}, num_post={num_post}."
            )
        coarse_factory = (
            _CoarseDirectSolve if coarse_solver_factory is None else coarse_solver_factory
        )
        # Checked before any field is allocated, and here because only the cycle knows
        # every level size.
        if isinstance(coarse_factory, type) and issubclass(coarse_factory, _CoarseDirectSolve):
            _check_dense_coarse_size([lvl.ndof for lvl in levels])
        self.levels = levels
        self.last_refresh_timings: dict = {}
        self.num_pre = int(num_pre)
        self.num_post = int(num_post)
        self.selection = selection
        self.dtype = dtype

        nlev = len(levels)
        self.coarsest_index = nlev - 1
        self.coarsest_ndof = int(levels[-1].ndof)
        fine_ndof = int(levels[0].ndof)

        if layout is None:
            layout = _layout_from_block_size(block_size, fine_ndof)
        if layout.kind not in ("scalar", "vector"):
            raise NotImplementedError(
                "MultigridVCyclePreconditioner supports kind in {scalar, vector}; "
                f"got kind={layout.kind!r}."
            )
        if layout.total_dof() != fine_ndof:
            raise ValueError(
                f"layout total_dof()={layout.total_dof()} does not match the fine "
                f"operator DOF count {fine_ndof}."
            )
        self.layout = layout
        self._kind = layout.kind
        self._vec_dim = int(layout.vec_dim) if layout.kind == "vector" else 1
        self._is_vector = layout.kind == "vector"

        self.bsr_fine = bsr_fine
        if bsr_fine is not None:
            if int(bsr_fine.ndof) != fine_ndof:
                raise ValueError(
                    f"bsr_fine.ndof={bsr_fine.ndof} does not match the fine operator "
                    f"DOF count {fine_ndof}; bsr_fine must be the BSR view of "
                    "levels[0].A_csr (same operator, two-reference rule)."
                )
            self._fine_matvec = bsr_fine.matvec_flat
        else:
            self._fine_matvec = levels[0].matvec

        if smoother_factory is None:
            smoother_factory = default_chebyshev_smoother_factory()

        # Upload every level CSR this cycle multiplies with now, so apply() stays
        # device-only (a BSR fine level and the dense coarsest never upload theirs).
        for li in range(nlev - 1):
            if not (li == 0 and bsr_fine is not None) and hasattr(levels[li], "ensure_device"):
                levels[li].ensure_device()

        # Diagonals, the flat selection and the per-level work vectors share one owned
        # tree, freed by release(). see lesson L20261105-zh4p
        owned = OwnedFields()
        self._diag_fields: list = [owned.scalar(self.dtype, lvl.ndof) for lvl in levels[:-1]]
        self._diag_fields.append(None)
        # The point smoother is flat-scalar only: flatten a vector selection (node-major x dim).
        flat_selection = None
        if isinstance(selection, ti.MatrixField):
            flat_selection = owned.scalar(self.dtype, fine_ndof)
        # x (iterate), b (rhs), r (residual), t (scratch); flat scalar on every level.
        self._x: list = [owned.scalar(self.dtype, lvl.ndof) for lvl in levels]
        self._b: list = [owned.scalar(self.dtype, lvl.ndof) for lvl in levels]
        self._r: list = [owned.scalar(self.dtype, lvl.ndof) for lvl in levels]
        self._t: list = [owned.scalar(self.dtype, lvl.ndof) for lvl in levels]
        self._owned = owned.finalize()

        # From here on a failure releases what was built so far, so a refused cycle
        # leaves no field tree behind; release() skips the parts still unset.
        self.smoothers: list = [None] * nlev
        self._prolong: list = [None] * nlev
        self._restrict: list = [None] * nlev
        self.coarse_solver = None
        try:
            smoother_selection = selection
            if flat_selection is not None:
                flat_selection.from_numpy(
                    np.ascontiguousarray(selection.to_numpy(), dtype=np.float64).reshape(-1)
                )
                smoother_selection = flat_selection

            for li in range(nlev - 1):
                lvl = levels[li]
                self._diag_fields[li].from_numpy(
                    np.ascontiguousarray(lvl.A_csr.diagonal(), dtype=np.float64)
                )
                diag = self._diag_fields[li]
                sel = smoother_selection if li == 0 else None
                # The fine smoother applies the fine operator through BSR when ``bsr_fine`` is set.
                sm_lvl = lvl
                if li == 0 and bsr_fine is not None:
                    sm_lvl = _FineBSRLevelView(lvl, self._fine_matvec)
                self.smoothers[li] = smoother_factory(sm_lvl, diag, sel)

            # P_l: (ndof_l, ndof_{l+1}); R_l = P_l^T: (ndof_{l+1}, ndof_l).
            for li in range(nlev - 1):
                lvl = levels[li]
                self._prolong[li] = _TransferOp(lvl.P_csr, dtype=self.dtype)
                self._restrict[li] = _TransferOp(lvl.R_csr, dtype=self.dtype)

            self.coarse_solver = coarse_factory(levels[-1].A_csr, dtype=self.dtype)
            self.direct_factor_count = self.coarse_solver.factor_count

            self._nnodes = fine_ndof // self._vec_dim if self._is_vector else fine_ndof
        except BaseException:
            self.release()
            raise

    def can_refresh_numeric(self) -> bool:
        """True iff every smoother and the coarse solver can be refreshed in place."""
        smoothers_ok = all(
            hasattr(sm, "refresh_from_level") for sm in self.smoothers[: self.coarsest_index]
        )
        return smoothers_ok and hasattr(self.coarse_solver, "refresh")

    def refresh_numeric(self, fine_block_data=None, fine_bsr_current: bool = False) -> None:
        """Re-read the numbers of ``self.levels`` (updated in place, same patterns) into this cycle.

        Reuses every field and compiled kernel: diagonals, the BSR fine data, smoother
        scaling and spectrum bound, and the coarsest inverse. The transfers are unchanged
        (fixed ``P_l``). Check :meth:`can_refresh_numeric` first.

        Args:
            fine_block_data: optional device ndarray ``(n_blocks, B, B)`` holding the fine
                BSR values in ``bsr_fine``'s block pattern (the caller checked it). The BSR
                data and the fine diagonal are then copied on the device instead of being
                converted from ``levels[0].A_csr`` on the host. Needs ``bsr_fine``.
            fine_bsr_current: ``bsr_fine`` already holds the new fine values (a caller
                wrote them in place); only the fine diagonal is taken from it, on the device.
        """
        if not self.can_refresh_numeric():
            raise RuntimeError(
                "this V-cycle has a smoother or coarse solver without a refresh hook"
            )
        t0 = time.perf_counter()
        levels = self.levels
        first_host_diag = 0
        if fine_block_data is not None or fine_bsr_current:
            if self.bsr_fine is None:
                raise ValueError("a device fine refresh needs a V-cycle with a BSR fine operator")
            if not fine_bsr_current:
                self.bsr_fine.adopt_block_data(fine_block_data)
            if self.coarsest_index > 0:
                self.bsr_fine.extract_scalar_diagonal(self._diag_fields[0])
                first_host_diag = 1
        elif self.bsr_fine is not None:
            self.bsr_fine.update_values(levels[0].A_csr)
        ti.sync()
        t1 = time.perf_counter()
        for li in range(self.coarsest_index):
            if li >= first_host_diag:
                self._diag_fields[li].from_numpy(
                    np.ascontiguousarray(levels[li].A_csr.diagonal(), dtype=np.float64)
                )
        ti.sync()
        t2 = time.perf_counter()
        for li in range(self.coarsest_index):
            sm_lvl = levels[li]
            if li == 0 and self.bsr_fine is not None:
                sm_lvl = _FineBSRLevelView(levels[li], self._fine_matvec)
            self.smoothers[li].refresh_from_level(sm_lvl)
        ti.sync()
        t3 = time.perf_counter()
        self.coarse_solver.refresh(levels[-1].A_csr)
        self.direct_factor_count = self.coarse_solver.factor_count
        ti.sync()
        # Seconds, each after a device sync: fine BSR values, level diagonals, smoother
        # scaling and spectrum bounds, coarsest solve refactor.
        self.last_refresh_timings = {
            "bsr_s": t1 - t0,
            "diagonals_s": t2 - t1,
            "smoothers_s": t3 - t2,
            "coarse_solve_s": time.perf_counter() - t3,
        }

    def release(self) -> None:
        """Destroy the fields this cycle allocated (idempotent); ``levels`` and ``bsr_fine`` stay.

        Smoothers and a coarse solver without ``release`` are left to their owner.
        """
        for obj in (*self.smoothers, *self._prolong, *self._restrict, self.coarse_solver):
            release = getattr(obj, "release", None)
            if release is not None:
                release()
        self._owned.release()

    @property
    def spd_contract(self):
        """:class:`SPDContract` when the cycle is provably fixed SPD now, else ``None``.

        Requires ``num_pre == num_post >= 1``, Chebyshev-Jacobi smoothers with a
        rigorous ``beta >= lambda_max``, the dense coarsest solve, and no fine
        ``selection`` (wrap a masked cycle in ``DeclaredSPDAction`` after probing).
        """
        if self.num_pre != self.num_post:
            return None
        if len(self.levels) > 1 and self.num_pre < 1:
            return None
        if self.selection is not None:
            return None
        if not isinstance(self.coarse_solver, _CoarseDirectSolve):
            return None
        for li in range(len(self.levels) - 1):
            sm = self.smoothers[li]
            if not isinstance(sm, ChebyshevJacobi):
                return None
            if not getattr(sm, "lambda_max_is_upper_bound", False):
                return None
            if not getattr(sm, "beta", 0.0) >= getattr(sm, "lambda_max", np.inf):
                return None
        return SPDContract(
            f"multigrid_vcycle[levels={len(self.levels)}, nu={self.num_pre}]",
            fixed=True,
            linear=True,
            symmetric=True,
            positive_definite=True,
        )

    @ti.kernel
    def _scatter_to_flat(self, flat: ti.template(), vec: ti.template()):
        """``flat[i * vec_dim + c] = vec[i][c]``."""
        ti.loop_config(block_dim=256)
        for i in vec:
            for c in ti.static(range(self._vec_dim)):
                flat[i * self._vec_dim + c] = vec[i][c]

    @ti.kernel
    def _gather_from_flat(self, vec: ti.template(), flat: ti.template()):
        """``vec[i][c] = flat[i * vec_dim + c]``."""
        ti.loop_config(block_dim=256)
        for i in vec:
            for c in ti.static(range(self._vec_dim)):
                vec[i][c] = flat[i * self._vec_dim + c]

    @ti.kernel
    def _zero(self, v: ti.template()):
        ti.loop_config(block_dim=256)
        for i in v:
            v[i] = ti.cast(0.0, self.dtype)

    @ti.kernel
    def _copy(self, dst: ti.template(), src: ti.template()):
        ti.loop_config(block_dim=256)
        for i in src:
            dst[i] = src[i]

    @ti.kernel
    def _residual(self, r: ti.template(), b: ti.template(), Ax: ti.template()):
        ti.loop_config(block_dim=256)
        for i in r:
            r[i] = b[i] - Ax[i]

    @ti.kernel
    def _add(self, x: ti.template(), c: ti.template()):
        ti.loop_config(block_dim=256)
        for i in x:
            x[i] += c[i]

    def _smooth(self, li: int, num: int) -> None:
        """``num`` sweeps of ``x_l += S (b_l - A_l x_l)`` on device."""
        smoother = self.smoothers[li]
        x, b, r, t = self._x[li], self._b[li], self._r[li], self._t[li]
        matvec = self._fine_matvec if li == 0 else self.levels[li].matvec
        for _ in range(num):
            matvec(t, x)
            self._residual(r, b, t)
            smoother.apply(t, r)
            self._add(x, t)

    def _vcycle(self, li: int) -> None:
        """One recursive V-cycle for ``A_l x_l = b_l`` from ``x_l = 0``."""
        if li == self.coarsest_index:
            self.coarse_solver.solve(self._x[li], self._b[li])
            return

        lvl = self.levels[li]
        matvec = self._fine_matvec if li == 0 else lvl.matvec

        self._smooth(li, self.num_pre)

        matvec(self._t[li], self._x[li])
        self._residual(self._r[li], self._b[li], self._t[li])

        self._restrict[li].matvec(self._b[li + 1], self._r[li])

        self._zero(self._x[li + 1])
        self._vcycle(li + 1)

        self._prolong[li].matvec(self._t[li], self._x[li + 1])
        self._add(self._x[li], self._t[li])

        self._smooth(li, self.num_post)

    def apply(self, z, r) -> None:
        """``z = M^-1 r`` via one symmetric V-cycle; ``r`` is not mutated.

        A vector layout scatters ``r`` / gathers ``z`` node-major x dim; copying a
        vector field into the scalar slot directly crashes (SIGBUS).
        """
        if self._is_vector:
            self._scatter_to_flat(self._b[0], r)
        else:
            self._copy(self._b[0], r)
        self._zero(self._x[0])
        self._vcycle(0)
        if self._is_vector:
            self._gather_from_flat(z, self._x[0])
        else:
            self._copy(z, self._x[0])


def build_vcycle_preconditioner(
    A1_csr,
    *,
    smoother_factory=None,
    num_pre: int = 1,
    num_post: int = 1,
    theta: float = 0.08,
    omega_factor: float = 4.0 / 3.0,
    max_coarse: int = 32,
    max_levels: int = 25,
    block_size: int = 1,
    layout: Layout | None = None,
    near_nullspace=None,
    coords=None,
    selection=None,
    use_bsr_fine: bool = False,
    use_block_smoother: bool = False,
    block_smoother_degree: int = 3,
    dtype=ti.f64,
) -> MultigridVCyclePreconditioner:
    """Build the smoothed-aggregation hierarchy and wrap it in a :class:`MultigridVCyclePreconditioner`.

    ``block_size`` drives aggregation (nodal graph, rigid-body near-null space
    from ``coords`` or ``near_nullspace``); ``layout`` independently sets the
    ``apply`` I/O fields. ``use_bsr_fine`` / ``use_block_smoother`` need
    ``block_size > 1``.
    """
    levels = build_hierarchy(
        A1_csr,
        theta=theta,
        omega_factor=omega_factor,
        max_coarse=max_coarse,
        max_levels=max_levels,
        block_size=block_size,
        near_nullspace=near_nullspace,
        coords=coords,
        dtype=dtype,
    )
    bsr_fine = None
    if use_bsr_fine or use_block_smoother:
        if block_size <= 1:
            raise ValueError(
                "use_bsr_fine / use_block_smoother requires block_size > 1 (a BSR "
                "fine operator is the 3-D elasticity / vector format win; a scalar "
                "operator has no block structure to exploit)."
            )
        bsr_fine = BSR3Operator(levels[0].A_csr, block_size=block_size, dtype=dtype)
    if use_block_smoother and smoother_factory is None:
        smoother_factory = block_chebyshev_smoother_factory(bsr_fine, degree=block_smoother_degree)
    return MultigridVCyclePreconditioner(
        levels,
        smoother_factory=smoother_factory,
        num_pre=num_pre,
        num_post=num_post,
        selection=selection,
        layout=layout,
        bsr_fine=bsr_fine,
        dtype=dtype,
    )

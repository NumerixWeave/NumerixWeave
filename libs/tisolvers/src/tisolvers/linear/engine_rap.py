"""Numeric Galerkin refresh on the NW Engine fixed-pattern SpGEMM.

:class:`EngineSpGEMMNumericRefresh` computes the same coarse operators as
:class:`~tisolvers.linear.base.TaichiRAPNumericRefresh` (``R (A P)`` with
``R = P^T``, then ``0.5 (A_c + A_c^T)``, exact zeros kept) but does all symbolic work
once per topology. Per refresh it uploads the fine values, runs two
``taichi.nw.sparse.spgemm_values_into`` products per level into fixed output patterns
and symmetrises with a precomputed gather, so the coarse values stay on the device
from one level to the next and only come back to the host once per level for
:class:`~tisolvers.linear.smoothed_aggregation.AMGLevel`.

The engine op exists only in NW Engine builds; on stock Taichi and older engines the
backend refuses to be constructed. :func:`refresh_path` says whether it is chosen, with
the rule of :mod:`tisolvers._nw_engine`: the engine must describe the operation for the
dtype and backend, and the triple must be in :data:`QUALIFIED`.
"""

import gc
import logging
import time

import numpy as np
import taichi as ti

from .. import _nw_engine
from .base import NonfiniteOperator, NumericRefreshBackend, TaichiRAPNumericRefresh

__all__ = [
    "QUALIFIED",
    "SPGEMM_OPERATION",
    "EngineSpGEMMNumericRefresh",
    "engine_path",
    "engine_spgemm_available",
    "refresh_path",
]

logger = logging.getLogger(__name__)

SPGEMM_OPERATION = "sparse.spgemm_values_into"

# (operation, dtype, backend) triples with native qualification evidence. CUDA f64: on
# one GB10 the hp_multigrid refresh with the device tangent assembly took 1.73 s instead
# of 22.5 s on the host route, with the same results.
QUALIFIED = frozenset({(SPGEMM_OPERATION, "f64", "cuda")})


def _engine_sparse():
    """The ``taichi.nw.sparse`` module, or ``None`` when this Taichi build lacks it."""
    try:
        from taichi.nw import sparse
    except ImportError:
        return None
    if not hasattr(sparse, "spgemm_values_into"):
        return None
    return sparse


def engine_spgemm_available() -> bool:
    """True when ``taichi.nw.sparse.spgemm_values_into`` can be imported."""
    return _engine_sparse() is not None


def engine_path(operations, qualified, dtype, importable: bool) -> tuple[str, str | None]:
    """``("native", None)`` or ``("reference", reason)`` for a group of engine operations.

    The group takes the native path only when :func:`tisolvers._nw_engine.select_path`
    selects every operation for ``dtype`` on the current backend and ``importable`` (the
    caller could import the operations) is true. ``reason`` names the first thing missing,
    for a log line or :attr:`~tisolvers.linear.base.NumericRefreshBackend.last_fallback_reason`.
    The path override of :mod:`tisolvers._nw_engine` applies; an override to ``"native"``
    for an operation the engine does not describe raises ``RuntimeError``.
    """
    name = str(dtype)
    arch = _nw_engine.current_arch_name()
    for operation in operations:
        if _nw_engine.select_path(operation, qualified, dtype=name, arch=arch) == _nw_engine.NATIVE:
            continue
        if _nw_engine._override == _nw_engine.REFERENCE:
            return _nw_engine.REFERENCE, "the tisolvers._nw_engine path override is 'reference'"
        if _nw_engine.engine() is None:
            return _nw_engine.REFERENCE, "this Taichi is not an NW Engine build (no taichi.nw)"
        if not _nw_engine.supports(operation):
            return _nw_engine.REFERENCE, f"the engine does not provide {operation}"
        if not _nw_engine.supports(operation, dtype=name, arch=arch):
            return (
                _nw_engine.REFERENCE,
                f"the engine does not provide {operation} for {name} on {arch}",
            )
        return _nw_engine.REFERENCE, f"{operation} is not qualified for {name} on {arch}"
    if not importable:
        return _nw_engine.REFERENCE, f"taichi.nw.sparse cannot provide {', '.join(operations)}"
    return _nw_engine.NATIVE, None


def refresh_path(dtype) -> tuple[str, str | None]:
    """``("native", None)`` when :class:`EngineSpGEMMNumericRefresh` is the choice for
    ``dtype`` on the current backend, else ``("reference", reason)`` (see :func:`engine_path`).
    """
    return engine_path((SPGEMM_OPERATION,), QUALIFIED, dtype, engine_spgemm_available())


@ti.kernel
def _symmetrise_gather(
    out: ti.types.ndarray(ndim=1),
    ac: ti.types.ndarray(ndim=1),
    slot_ij: ti.types.ndarray(ndim=1),
    slot_ji: ti.types.ndarray(ndim=1),
    dt: ti.template(),
):
    """``out[t] = 0.5 * (0 + Ac[i, j] + Ac[j, i])`` over the symmetrised pattern.

    A negative slot is an entry absent from ``Ac``. The sum is taken in the order
    the host path uses (``A_c`` first, then ``A_c^T``), so values agree bit for bit
    when the products do.
    """
    for t in range(out.shape[0]):
        x = ti.cast(ti.f64(0.0), dt)
        s = slot_ij[t]
        if s >= 0:
            x += ac[s]
        s = slot_ji[t]
        if s >= 0:
            x += ac[s]
        out[t] = ti.cast(ti.f64(0.5), dt) * x


def _device(host, dtype):
    """A device ndarray holding ``host`` (one-dimensional, non-empty)."""
    arr = ti.ndarray(dtype, shape=(int(host.shape[0]),))
    arr.from_numpy(np.ascontiguousarray(host))
    return arr


def _same_csr(A, indptr, indices, data=None) -> bool:
    """Exact equality of a sorted CSR with stored arrays (values too when ``data`` is given)."""
    if not (np.array_equal(A.indptr, indptr) and np.array_equal(A.indices, indices)):
        return False
    return data is None or np.array_equal(A.data, data)


def _slots(indptr, indices, rows, cols, n_cols):
    """Position of each ``(rows[k], cols[k])`` in a sorted CSR, or -1 when not stored."""
    row_of = np.repeat(np.arange(indptr.shape[0] - 1, dtype=np.int64), np.diff(indptr))
    keys = row_of * np.int64(n_cols) + indices.astype(np.int64)
    want = rows.astype(np.int64) * np.int64(n_cols) + cols.astype(np.int64)
    pos = np.searchsorted(keys, want)
    found = pos < keys.shape[0]
    found[found] = keys[pos[found]] == want[found]
    return np.where(found, pos, -1).astype(np.int32)


class _Level:
    """Device arrays of one non-coarsest level's two products and its symmetrising gather."""


class _Plan:
    """Everything fixed by one (fine pattern, prolongators) topology."""

    def __init__(self):
        self.fine_indptr = None
        self.fine_indices = None
        self.P_host = []  # (shape, indptr, indices, data) of each cached P, for change detection
        self.P_refs = []  # the P objects the plan was built from (or last matched), by identity
        self.levels: list[_Level] = []
        # Sorted pattern (indptr, indices) of every level, fine first.
        self.patterns: list[tuple[np.ndarray, np.ndarray]] = []
        self.fine_values = None  # device values of A_0
        self.dtype = None
        # The (indptr, indices) arrays a device refresh last used, compared by identity.
        self.device_key = None


class EngineSpGEMMNumericRefresh(NumericRefreshBackend):
    """Numeric refresh through ``taichi.nw.sparse.spgemm_values_into``.

    Select it on a preconditioner with
    ``prec.set_numeric_backend(EngineSpGEMMNumericRefresh())`` when :func:`refresh_path`
    says ``"native"`` (tifem's ``hp_multigrid`` does so by itself). The first refresh, and
    any refresh whose fine pattern or prolongators differ from the previous one
    (exact array compare, values of ``P`` included), builds a plan: ``R = P^T``, the
    patterns of ``A P``, ``R (A P)`` and the symmetrised coarse operator on the host,
    device arrays for every operand and output, and the gather that turns ``R A P``
    into ``0.5 (A_c + A_c^T)``. Later refreshes do no symbolic work and allocate
    nothing on the device.

    Every coarse operator keeps the symbolic pattern of
    :func:`~tisolvers.linear.spgemm.galerkin_rap` (the union of the patterns of ``A_c``
    and ``A_c^T``, entries that come out exactly zero kept), which depends only on the
    patterns of ``A`` and ``P``. The returned levels therefore have the patterns of the
    hierarchy ``build_hierarchy`` made and are adopted in place on every refresh. Dropping
    exact zeros instead would tie the pattern to rounding: an entry that cancels to 0.0
    in one summation order and to 1e-20 in another would force a rebuild.

    The prolongators are compared by identity first: the preconditioner passes the same
    cached ``P`` objects on every refresh and never changes them in place. Other objects
    are compared by value.

    A nonzero engine status raises: the coarse operators of that call are not valid,
    and the host reference would not make them valid either. Status 2 (a nonfinite
    value) raises :class:`~tisolvers.linear.base.NonfiniteOperator` and keeps the plan;
    any other status (22: an invalid plan) raises ``RuntimeError`` and drops the plan,
    so a later call rebuilds it. A topology the engine products cannot take (a level
    with an empty operand or product) is refused when the plan is built; that call is
    then computed by :class:`TaichiRAPNumericRefresh`, the reason is kept in
    :attr:`last_fallback_reason` and logged once per reason.

    Attributes:
        last_timings: per-level wall times of the last device refresh, a list of
            dicts with ``level, n, nnz_A, nnz_P, nnz_AP, nnz_Ac, ap_s, rap_s, post_s``
            (seconds, each measured after a device sync). Empty after a fallback.
        last_upload_s: time to upload the fine values in the last device refresh.
        last_plan_s: time of the last plan build (0.0 when the plan was reused).
        last_check_s, last_products_s, last_host_copy_s, last_post_s: plan check,
            device products, coarse host copies and result building of the last
            :meth:`refresh_device`.
        last_fallback_reason: why the last call fell back, or ``None``.
        n_plan_builds, n_device_refreshes, n_fallbacks: counters.

    Raises:
        RuntimeError: on construction, when ``taichi.nw.sparse`` is not available, and
            from a refresh on a nonzero engine status other than 2.
        NonfiniteOperator: from a refresh on engine status 2.
    """

    def __init__(self):
        sparse = _engine_sparse()
        if sparse is None:
            raise RuntimeError(
                "EngineSpGEMMNumericRefresh needs taichi.nw.sparse.spgemm_values_into, "
                "which only NW Engine builds provide; this Taichi build does not have it. "
                "Use TaichiRAPNumericRefresh instead."
            )
        self._sparse = sparse
        self._reference = TaichiRAPNumericRefresh()
        self._plan: _Plan | None = None
        self.last_timings: list[dict] = []
        self.last_upload_s = 0.0
        self.last_plan_s = 0.0
        self.last_products_s = 0.0
        self.last_host_copy_s = 0.0
        self.last_check_s = 0.0
        self.last_post_s = 0.0
        self.last_fallback_reason: str | None = None
        self.n_plan_builds = 0
        self.n_device_refreshes = 0
        self.n_fallbacks = 0
        self._logged_reasons: set[str] = set()

    def release(self) -> None:
        """Drop the plan and its device arrays; the next refresh rebuilds it."""
        self._plan = None
        gc.collect()

    # ------------------------------------------------------------------ plan

    def _prolongators_match(self, cached_P) -> bool:
        """True iff ``cached_P`` are the plan's prolongators (identity, else exact values)."""
        plan = self._plan
        if len(plan.P_host) != len(cached_P):
            return False
        if all(P is ref for P, ref in zip(cached_P, plan.P_refs, strict=True)):
            return True
        for P, (shape, indptr, indices, data) in zip(cached_P, plan.P_host, strict=True):
            if tuple(P.shape) != shape or not _same_csr(P, indptr, indices, data):
                return False
        # Same values in new objects: remember them, so the next call is an identity check.
        plan.P_refs = list(cached_P)
        return True

    def _plan_matches(self, A, cached_P, dtype) -> bool:
        plan = self._plan
        if plan is None or plan.dtype != dtype:
            return False
        if not _same_csr(A, plan.fine_indptr, plan.fine_indices):
            return False
        return self._prolongators_match(cached_P)

    def _build_plan(self, A, cached_P, dtype) -> _Plan:
        """Host symbolic products and device arrays for every level of this topology."""
        from ._csr import NpCSR
        from .spgemm import _csr_transpose, spgemm_csr

        np_dt = np.float64 if dtype == ti.f64 else np.float32
        plan = _Plan()
        plan.dtype = dtype
        plan.fine_indptr = A.indptr.copy()
        plan.fine_indices = A.indices.copy()
        plan.P_refs = list(cached_P)

        cur_indptr = np.ascontiguousarray(A.indptr, dtype=np.int32)
        cur_indices = np.ascontiguousarray(A.indices, dtype=np.int32)
        cur_data = np.ascontiguousarray(A.data, dtype=np.float64)
        plan.fine_values = _device(cur_data.astype(np_dt), dtype)
        a_values = plan.fine_values
        plan.patterns.append((cur_indptr, cur_indices))

        for P in cached_P:
            n, nc = int(P.shape[0]), int(P.shape[1])
            p_indptr = np.ascontiguousarray(P.indptr, dtype=np.int32)
            p_indices = np.ascontiguousarray(P.indices, dtype=np.int32)
            p_data = np.ascontiguousarray(P.data, dtype=np.float64)
            plan.P_host.append((tuple(P.shape), p_indptr.copy(), p_indices.copy(), p_data.copy()))

            r_indptr, r_indices, r_data = _csr_transpose(p_indptr, p_indices, p_data, n, nc)
            ap_indptr, ap_indices, ap_data = spgemm_csr(
                cur_indptr, cur_indices, cur_data, p_indptr, p_indices, p_data, n, nc, dtype=dtype
            )
            ac_indptr, ac_indices, ac_data = spgemm_csr(
                r_indptr, r_indices, r_data, ap_indptr, ap_indices, ap_data, nc, nc, dtype=dtype
            )
            Ac = NpCSR((ac_data, ac_indices, ac_indptr), shape=(nc, nc))
            Ac.sort_indices()
            sym = 0.5 * (Ac + Ac.T)
            sym.sort_indices()
            empty = min(cur_indices.size, p_indices.size, ap_indices.size, ac_indices.size)
            if empty == 0:
                raise ValueError(
                    "a level has an empty operand or product; the engine SpGEMM needs "
                    "non-empty arrays"
                )

            rows = np.repeat(np.arange(nc, dtype=np.int64), np.diff(sym.indptr.astype(np.int64)))
            cols = sym.indices.astype(np.int64)

            lvl = _Level()
            lvl.n, lvl.nc = n, nc
            lvl.nnz_A, lvl.nnz_P = int(cur_indices.size), int(p_indices.size)
            lvl.nnz_AP, lvl.nnz_Ac = int(ap_indices.size), int(ac_indices.size)
            lvl.a_ptr = _device(cur_indptr, ti.i32)
            lvl.a_col = _device(cur_indices, ti.i32)
            lvl.a = a_values
            lvl.p_ptr = _device(p_indptr, ti.i32)
            lvl.p_col = _device(p_indices, ti.i32)
            lvl.p = _device(p_data.astype(np_dt), dtype)
            lvl.r_ptr = _device(np.ascontiguousarray(r_indptr, dtype=np.int32), ti.i32)
            lvl.r_col = _device(r_indices, ti.i32)
            lvl.r = _device(r_data.astype(np_dt), dtype)
            lvl.ap_ptr = _device(np.ascontiguousarray(ap_indptr, dtype=np.int32), ti.i32)
            lvl.ap_col = _device(ap_indices, ti.i32)
            lvl.ap = ti.ndarray(dtype, shape=(lvl.nnz_AP,))
            lvl.ac_ptr = _device(np.ascontiguousarray(ac_indptr, dtype=np.int32), ti.i32)
            lvl.ac_col = _device(ac_indices, ti.i32)
            lvl.ac = ti.ndarray(dtype, shape=(lvl.nnz_Ac,))
            lvl.slot_ij = _device(_slots(ac_indptr, ac_indices, rows, cols, nc), ti.i32)
            lvl.slot_ji = _device(_slots(ac_indptr, ac_indices, cols, rows, nc), ti.i32)
            lvl.coarse = ti.ndarray(dtype, shape=(int(sym.nnz),))
            lvl.status_ap = ti.ndarray(ti.i32, shape=())
            lvl.status_rap = ti.ndarray(ti.i32, shape=())
            # Kept host side so the returned level does not transpose P again.
            lvl.P = P
            lvl.R = NpCSR((r_data, r_indices, r_indptr), shape=(nc, n))
            plan.levels.append(lvl)

            cur_indptr = np.ascontiguousarray(sym.indptr, dtype=np.int32)
            cur_indices = np.ascontiguousarray(sym.indices, dtype=np.int32)
            cur_data = np.ascontiguousarray(sym.data, dtype=np.float64)
            plan.patterns.append((cur_indptr, cur_indices))
            a_values = lvl.coarse
        return plan

    # ------------------------------------------------------------------ refresh

    def _fall_back(self, reason, A_fine_csr, cached_P, dtype):
        self.last_fallback_reason = reason
        self.last_timings = []
        self.n_fallbacks += 1
        if reason not in self._logged_reasons:
            self._logged_reasons.add(reason)
            logger.warning("engine SpGEMM refresh: host reference used (%s)", reason)
        return self._reference.refresh(A_fine_csr, cached_P, dtype)

    def refresh(self, A_fine_csr, cached_P, dtype):
        """Return refreshed ``list[AMGLevel]`` (fine first); ``A_fine_csr`` is not mutated."""
        from ._csr import NpCSR, as_npcsr
        from .smoothed_aggregation import AMGLevel

        self.last_fallback_reason = None
        self.last_plan_s = 0.0
        A = as_npcsr(A_fine_csr).copy()
        A.sort_indices()
        cached_P = [as_npcsr(P) for P in cached_P]

        if not self._plan_matches(A, cached_P, dtype):
            self._plan = None
            t0 = time.perf_counter()
            try:
                self._plan = self._build_plan(A, cached_P, dtype)
            except (ValueError, OverflowError) as exc:
                return self._fall_back(f"plan build refused: {exc}", A_fine_csr, cached_P, dtype)
            ti.sync()
            self.last_plan_s = time.perf_counter() - t0
            self.n_plan_builds += 1
        plan = self._plan
        np_dt = np.float64 if dtype == ti.f64 else np.float32
        # A device refresh may have pointed level 0 at a caller's ndarray: never write there.
        if plan.levels:
            plan.levels[0].a = plan.fine_values
        plan.device_key = None

        t0 = time.perf_counter()
        plan.fine_values.from_numpy(np.ascontiguousarray(A.data, dtype=np_dt))
        ti.sync()
        self.last_upload_s = time.perf_counter() - t0

        spgemm = self._sparse.spgemm_values_into
        timings = []
        host_values = [np.ascontiguousarray(A.data, dtype=np.float64)]
        for index, lvl in enumerate(plan.levels):
            t0 = time.perf_counter()
            spgemm(
                lvl.ap, lvl.a_ptr, lvl.a_col, lvl.a, lvl.p_ptr, lvl.p_col, lvl.p,
                lvl.ap_ptr, lvl.ap_col, lvl.status_ap,
                a_shape=(lvl.n, lvl.n), b_shape=(lvl.n, lvl.nc),
            )  # fmt: skip
            ti.sync()
            status = int(lvl.status_ap[None])
            t1 = time.perf_counter()
            if status != 0:
                self._status_error(status, index, "A P")
            spgemm(
                lvl.ac, lvl.r_ptr, lvl.r_col, lvl.r, lvl.ap_ptr, lvl.ap_col, lvl.ap,
                lvl.ac_ptr, lvl.ac_col, lvl.status_rap,
                a_shape=(lvl.nc, lvl.n), b_shape=(lvl.n, lvl.nc),
            )  # fmt: skip
            ti.sync()
            status = int(lvl.status_rap[None])
            t2 = time.perf_counter()
            if status != 0:
                self._status_error(status, index, "R (A P)")
            _symmetrise_gather(lvl.coarse, lvl.ac, lvl.slot_ij, lvl.slot_ji, dtype)
            host_values.append(np.ascontiguousarray(lvl.coarse.to_numpy(), dtype=np.float64))
            t3 = time.perf_counter()
            timings.append(
                {
                    "level": index,
                    "n": lvl.n,
                    "nnz_A": lvl.nnz_A,
                    "nnz_P": lvl.nnz_P,
                    "nnz_AP": lvl.nnz_AP,
                    "nnz_Ac": lvl.nnz_Ac,
                    "ap_s": t1 - t0,
                    "rap_s": t2 - t1,
                    "post_s": t3 - t2,
                }
            )

        levels = []
        for index, ((indptr, indices), data) in enumerate(
            zip(plan.patterns, host_values, strict=True)
        ):
            n = int(indptr.shape[0] - 1)
            A_l = NpCSR.__new__(NpCSR)
            A_l.shape = (n, n)
            A_l.indptr = indptr
            A_l.indices = indices
            A_l.data = data
            level = AMGLevel(A_l, None, dtype=dtype)
            if index < len(plan.levels):
                level.P_csr = plan.levels[index].P
                level.R_csr = plan.levels[index].R
            levels.append(level)
        self.last_timings = timings
        self.n_device_refreshes += 1
        return levels

    def refresh_device(self, fine_values, fine_csr, cached_P, dtype):
        """Coarse operators from fine values that are already on the device.

        ``fine_values`` is a scalar ndarray in ``dtype`` holding the values of ``fine_csr``'s
        pattern (sorted CSR). It becomes the left operand of the first product directly, so
        nothing is uploaded. ``fine_csr.data`` is read only to build a plan (first call, or a
        new pattern or prolongators); a :class:`~tisolvers.linear.device_fine.DeviceBackedCSR`
        then copies the values back once. The pattern check is skipped while ``fine_csr``
        keeps the same ``indptr`` and ``indices`` objects.

        Returns the coarse operators (``NpCSR``, level 1 first, on the plan's fixed patterns,
        which they share: treat ``indptr`` and ``indices`` as read-only), the same as
        ``[lvl.A_csr for lvl in self.refresh(...)[1:]]``. A plan the engine cannot take is
        computed by the host reference, as in :meth:`refresh`; a nonzero engine status
        raises ``RuntimeError``.

        Besides :attr:`last_timings`, sets (seconds): :attr:`last_check_s` (plan and
        prolongator check), :attr:`last_products_s` (engine products and the symmetrising
        gather, device synced), :attr:`last_host_copy_s` (coarse values copied to the host)
        and :attr:`last_post_s` (building the returned ``NpCSR``).
        """
        from ._csr import NpCSR, as_npcsr

        self.last_fallback_reason = None
        self.last_plan_s = 0.0
        self.last_upload_s = 0.0
        self.last_products_s = 0.0
        self.last_host_copy_s = 0.0
        self.last_post_s = 0.0
        t_check = time.perf_counter()
        cached_P = [as_npcsr(P) for P in cached_P]
        key = (fine_csr.indptr, fine_csr.indices)
        plan = self._plan
        reuse = plan is not None and plan.device_key is not None and plan.dtype == dtype
        reuse = reuse and plan.device_key[0] is key[0] and plan.device_key[1] is key[1]
        reuse = reuse and self._prolongators_match(cached_P)
        self.last_check_s = time.perf_counter() - t_check
        if not reuse and not self._plan_matches(fine_csr, cached_P, dtype):
            self._plan = None
            t0 = time.perf_counter()
            try:
                self._plan = self._build_plan(fine_csr, cached_P, dtype)
            except (ValueError, OverflowError) as exc:
                return self._coarse_fallback(
                    f"plan build refused: {exc}", fine_csr, cached_P, dtype
                )
            ti.sync()
            self.last_plan_s = time.perf_counter() - t0
            self.n_plan_builds += 1
        plan = self._plan
        plan.device_key = key
        if not plan.levels:
            self.last_timings = []
            self.n_device_refreshes += 1
            return []
        if fine_values.dtype != dtype or tuple(fine_values.shape) != (plan.levels[0].nnz_A,):
            raise ValueError(
                f"device fine values ({fine_values.dtype}, shape {tuple(fine_values.shape)}) "
                f"do not match the plan ({dtype}, {plan.levels[0].nnz_A} values)"
            )
        plan.levels[0].a = fine_values

        spgemm = self._sparse.spgemm_values_into
        timings = []
        coarse = []
        for index, lvl in enumerate(plan.levels):
            t0 = time.perf_counter()
            spgemm(
                lvl.ap, lvl.a_ptr, lvl.a_col, lvl.a, lvl.p_ptr, lvl.p_col, lvl.p,
                lvl.ap_ptr, lvl.ap_col, lvl.status_ap,
                a_shape=(lvl.n, lvl.n), b_shape=(lvl.n, lvl.nc),
            )  # fmt: skip
            spgemm(
                lvl.ac, lvl.r_ptr, lvl.r_col, lvl.r, lvl.ap_ptr, lvl.ap_col, lvl.ap,
                lvl.ac_ptr, lvl.ac_col, lvl.status_ap,
                a_shape=(lvl.nc, lvl.n), b_shape=(lvl.n, lvl.nc), chain=True,
            )  # fmt: skip
            _symmetrise_gather(lvl.coarse, lvl.ac, lvl.slot_ij, lvl.slot_ji, dtype)
            ti.sync()
            t1 = time.perf_counter()
            # One status read per level; chain=True skipped R (A P) after a failed A P.
            status = int(lvl.status_ap[None])
            if status != 0:
                self._status_error(status, index, "A P or R (A P)")
            values = np.ascontiguousarray(lvl.coarse.to_numpy(), dtype=np.float64)
            t2 = time.perf_counter()
            indptr, indices = plan.patterns[index + 1]
            A_l = NpCSR.__new__(NpCSR)
            A_l.shape = (lvl.nc, lvl.nc)
            A_l.indptr = indptr
            A_l.indices = indices
            A_l.data = values
            coarse.append(A_l)
            t3 = time.perf_counter()
            self.last_products_s += t1 - t0
            self.last_host_copy_s += t2 - t1
            self.last_post_s += t3 - t2
            timings.append(
                {
                    "level": index,
                    "n": lvl.n,
                    "nnz_A": lvl.nnz_A,
                    "nnz_P": lvl.nnz_P,
                    "nnz_AP": lvl.nnz_AP,
                    "nnz_Ac": lvl.nnz_Ac,
                    "products_s": t1 - t0,
                    "copy_s": t2 - t1,
                    "post_s": t3 - t2,
                }
            )
        self.last_timings = timings
        self.n_device_refreshes += 1
        return coarse

    def _coarse_fallback(self, reason, fine_csr, cached_P, dtype):
        levels = self._fall_back(reason, fine_csr, cached_P, dtype)
        return [lvl.A_csr for lvl in levels[1:]]

    def _status_error(self, status, index, product):
        if status == 2:
            raise NonfiniteOperator(
                f"engine SpGEMM status 2: a nonfinite value in {product} on level {index} "
                "(a nonfinite tangent or an overflowing product)"
            )
        # An invalid plan does not heal by itself: rebuild it on the next call.
        self._plan = None
        meaning = "an invalid plan" if status == 22 else ""
        raise RuntimeError(
            f"engine SpGEMM status {status}{f' ({meaning})' if meaning else ''} in {product} "
            f"on level {index}; the coarse operators of this refresh are not valid"
        )

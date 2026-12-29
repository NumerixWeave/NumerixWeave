"""Sparse direct linear solver on an assembled CSR: :class:`SparseDirectSolver` (experimental).

The matrix comes from a zero-argument CSR provider, the same protocol as
:class:`~tisolvers.linear.SmoothedAggregationAMGPreconditioner`. The pattern is analysed
once; :meth:`SparseDirectSolver.factorize` refactorises the numbers whenever they change
and refuses a changed pattern. :meth:`SparseDirectSolver.solve` has the Krylov solvers'
signature and return triple and certifies the caller's ``b`` and the stored ``x`` before
reporting success.

Two backends (:class:`SparseDirectBackend`), chosen by ``backend="auto"``:

* :class:`TaichiLUBackend` on a CPU arch: ``ti.linalg.SparseSolver`` with LU and AMD
  ordering (Eigen ``SparseLU``).
* :class:`EngineDirectBackend` on another arch, when NW_Engine provides the operation
  ``sparse.direct_solver`` (capability version 32; cuDSS on CUDA) for the dtype and arch
  and the triple is in :data:`ENGINE_DIRECT_QUALIFIED`. Anything else is refused.

With the engine backend the values can also come from a device source
(:meth:`SparseDirectSolver.set_device_source`): a fixed-pattern f64 values ndarray filled on
the device and factorised in place, so a refresh copies nothing to or from the host. The
right-hand side and the solution always pass through two persistent backend ndarrays by
one gather and one scatter kernel.

Facts about ``ti.linalg.SparseSolver`` this module relies on (Taichi 1.7.4, CPU, checked
by the unit tests or by probes recorded in the docs page):

* ``factorize`` on a new matrix with the analysed pattern and new values is exact; the
  analysis (the AMD column ordering) is reused. The symbolic part of LU (supernodes, row
  pivoting) is redone inside every ``factorize``, so the analysis saves little time.
* ``info()`` before the first ``factorize``, and ``solve`` after a ``factorize`` that
  reported failure, trip an Eigen assertion that aborts the process. The backend never
  makes either call.
* ``SparseMatrix.build_from_ndarray`` crashed the process (f64, and a second f32 build),
  so matrices are built through ``SparseMatrixBuilder`` and a fill kernel. Explicit zeros
  stay stored, so a value passing through zero keeps the pattern.
* On CUDA, ``"LDLT"`` runs Cholesky, the matrix builder is f32 only, ``"LU"`` runs on the
  host and ``factorize`` after a value change reuses stale data. The Taichi backend
  refuses every non-CPU arch by name.
"""

import math
import time
from collections.abc import Callable

import numpy as np
import taichi as ti
from taichi.lang import impl as _ti_impl
from taichi.lang.exception import TaichiRuntimeError
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField

from .. import _nw_engine
from ..utils.collective import (
    DistributedReductionsUnsupported,
    ReductionProvider,
    refuse_distributed_solver,
)
from ..utils.reductions import finite_as
from ._csr import NpCSR
from .base import LayoutSpec, LinearSolverBase, PreconditionerBase

__all__ = [
    "DIRECT_CERTIFIED",
    "DIRECT_NO_SOLUTION",
    "DIRECT_UNCERTIFIED",
    "ENGINE_DIRECT_OPERATION",
    "ENGINE_DIRECT_QUALIFIED",
    "EngineDirectBackend",
    "SparseDirectBackend",
    "SparseDirectSolver",
    "SparseDirectUnsupported",
    "TaichiLUBackend",
]

#: ``info`` of :meth:`SparseDirectSolver.solve`: ``x`` solves the system and passed the check.
DIRECT_CERTIFIED = 0
#: No usable solution: the factorisation failed, or ``b`` or the solution is not finite.
#: ``x`` is left untouched. The same value Krylov solvers use for a breakdown.
DIRECT_NO_SOLUTION = 2
#: ``x`` holds the direct solution but its residual check failed or could not be formed.
#: Deliberately not ``1``: Newton-Krylov reads ``1`` as an iteration cap.
DIRECT_UNCERTIFIED = 5

_RESIDUAL_CHECKS = ("operator", "matrix", "none", "auto")


class SparseDirectUnsupported(NotImplementedError):
    """The sparse direct solver was asked to run where its backend cannot (a non-CPU arch)."""


def _cpu_archs() -> frozenset:
    return frozenset(a for a in (getattr(ti, n, None) for n in ("x64", "arm64")) if a is not None)


def _current_arch():
    return ti.lang.impl.current_cfg().arch


def _arch_name(arch) -> str:
    from taichi._lib import core as _ti_core

    return _ti_core.arch_name(arch)


def _dtype_name(dtype) -> str:
    return "f64" if dtype == ti.f64 else "f32"


#: NW_Engine operation of ``ti.nw.sparse.DirectSolver`` (capability version 32 and later):
#: Eigen SparseLU on x64 and arm64, cuDSS on CUDA, f64 only.
ENGINE_DIRECT_OPERATION = "sparse.direct_solver"
#: ``(operation, dtype, arch)`` triples ``backend="auto"`` takes the engine for. Only CUDA
#: f64 is qualified; on a CPU ``"auto"`` keeps :class:`TaichiLUBackend`.
ENGINE_DIRECT_QUALIFIED = frozenset({(ENGINE_DIRECT_OPERATION, "f64", "cuda")})


def refuse_non_cpu_arch(owner: str) -> None:
    """Raise :class:`SparseDirectUnsupported` unless the active Taichi arch is a CPU."""
    arch = _current_arch()
    if arch in _cpu_archs():
        return
    raise SparseDirectUnsupported(
        f"{owner}: the sparse direct solver runs on CPU only (backend 'taichi_lu', "
        f"ti.linalg.SparseSolver LU/AMD); the active arch is {arch}. On CUDA, Taichi's "
        "SparseSolver runs 'LDLT' as Cholesky, builds f32 matrices only, runs 'LU' on the "
        "host and reuses stale data when factorize() is called after a value change, so it "
        "is never used here. On CUDA, backend 'auto' or 'engine' uses NW_Engine's "
        f"{ENGINE_DIRECT_OPERATION} (cuDSS) where the engine provides it."
    )


@ti.kernel
def _fill_builder(
    K: ti.types.sparse_matrix_builder(),
    rows: ti.types.ndarray(),
    cols: ti.types.ndarray(),
    vals: ti.types.ndarray(),
):
    for i in range(rows.shape[0]):
        K[rows[i], cols[i]] += vals[i]


# Module-level kernels: a data_oriented method kernel walks the solver's attributes on
# every launch (about 0.5 ms here), more than the copy itself.
_KIND_CODE = {"scalar": 0, "vector": 1, "matrix": 2}


@ti.func
def _point_index(I, shape: ti.template()):
    lin = 0
    for d in ti.static(range(len(shape))):
        lin = lin * shape[d] + I[d]
    return lin


@ti.kernel
def _gather(out: ti.types.ndarray(), f: ti.template(), kind: ti.template()):
    """``out[p * ncomp + c] = f[I][c]``: point-major, components row-major."""
    for I in ti.grouped(f):
        p = _point_index(I, ti.static(f.shape))
        if ti.static(kind == 0):
            out[p] = f[I]
        elif ti.static(kind == 1):
            for c in ti.static(range(f.n)):
                out[p * f.n + c] = f[I][c]
        else:
            for a in ti.static(range(f.n)):
                for c in ti.static(range(f.m)):
                    out[(p * f.n + a) * f.m + c] = f[I][a, c]


@ti.kernel
def _scatter(f: ti.template(), src: ti.types.ndarray(), kind: ti.template()):
    """Inverse of :func:`_gather`."""
    for I in ti.grouped(f):
        p = _point_index(I, ti.static(f.shape))
        if ti.static(kind == 0):
            f[I] = src[p]
        elif ti.static(kind == 1):
            for c in ti.static(range(f.n)):
                f[I][c] = src[p * f.n + c]
        else:
            for a in ti.static(range(f.n)):
                for c in ti.static(range(f.m)):
                    f[I][a, c] = src[(p * f.n + a) * f.m + c]


@ti.kernel
def _count_nonfinite(a: ti.types.ndarray(), dtype: ti.template()) -> ti.i32:
    """Entries of a 1-D array that are NaN or infinite (exponent-bit test, fast-math safe)."""
    bad = 0
    for i in range(a.shape[0]):
        if not finite_as(a[i], dtype):
            bad += 1
    return bad


@ti.kernel
def _count_nonfinite_field(f: ti.template(), kind: ti.template(), dtype: ti.template()) -> ti.i32:
    """Components of a scalar (kind 0) or vector (kind 1) field that are NaN or infinite."""
    bad = 0
    for I in ti.grouped(f):
        if ti.static(kind == 0):
            if not finite_as(f[I], dtype):
                bad += 1
        else:
            for c in ti.static(range(f.n)):
                if not finite_as(f[I][c], dtype):
                    bad += 1
    return bad


class SparseDirectBackend:
    """Factorisation backend of :class:`SparseDirectSolver`.

    The solver hands it a square CSR (sorted, fixed pattern) as COO triplets, already cast
    to :attr:`dtype` and checked finite, and owns every other check; the backend owns the
    factorisation and its own architecture policy (refuse in the constructor where it
    cannot run). Vectors are 1-D ``ti.ndarray`` of :attr:`dtype`: the solver gathers the
    right-hand side into :attr:`rhs` and scatters the array :meth:`solve` returns, so a
    device backend never needs a host round trip.
    """

    #: Name reported in diagnostics and error messages.
    name = "abstract"
    #: Precision of the factorisation and of the vectors (``ti.f32`` or ``ti.f64``).
    dtype = ti.f64
    #: True when the backend factorises a device values array it does not own, in place
    #: (:meth:`analyze_device` and :meth:`factorize_device`).
    accepts_device_values = False

    def analyze(self, n: int, rows: np.ndarray, cols: np.ndarray, data: np.ndarray) -> None:
        """Symbolic analysis of the ``n x n`` pattern ``(rows, cols)``; ``data`` are first values."""
        raise NotImplementedError

    def factorize(self, data: np.ndarray) -> bool:
        """Numeric factorisation with new values on the analysed pattern; False on failure."""
        raise NotImplementedError

    def analyze_device(self, n: int, indptr: np.ndarray, indices: np.ndarray, values) -> None:
        """Bind the CSR pattern ``(indptr, indices)`` and the caller's values ndarray.

        The backend reads ``values`` in place at every :meth:`factorize_device` and keeps no
        copy, so the caller must not change it between a factorisation and the last solve
        that uses it. Only backends with :attr:`accepts_device_values` implement this.
        """
        raise NotImplementedError(f"backend {self.name!r} takes no device values")

    def factorize_device(self) -> bool:
        """Numeric factorisation of the current contents of the bound values; False on failure."""
        raise NotImplementedError(f"backend {self.name!r} takes no device values")

    @property
    def rhs(self):
        """Owned 1-D ``ti.ndarray`` the solver gathers the right-hand side into."""
        raise NotImplementedError

    def solve(self):
        """Solve with :attr:`rhs`; return a 1-D ``ti.ndarray``. Only after a successful factorize."""
        raise NotImplementedError

    #: True when :meth:`solve_fields` may be tried (the solver still checks the layout).
    field_operands = False

    def note_rejected_solve(self) -> None:
        """The solver rejected the last solve on the current factors (the native solve failed,
        the solution was not finite, or the residual check failed). The factors stay usable
        for further solves; a backend may start its next factorisation afresh."""

    def solve_fields(self, b, x):
        """Solve reading ``b`` and writing ``x`` (the caller's fields) in place.

        Returns ``None`` when the backend refuses these fields before any work (nothing is
        written; the solver then uses :attr:`rhs` and :meth:`solve`), True when ``x`` holds
        the solution, False when the native solve failed (``x`` may have been written).
        """
        return None

    def release(self) -> None:
        """Drop the analysis and factors; the next :meth:`analyze` starts over."""

    def diagnostics(self) -> dict:
        """Facts of the backend's last factorisation or solve; empty when it reports none."""
        return {}


class TaichiLUBackend(SparseDirectBackend):
    """``ti.linalg.SparseSolver(solver_type="LU", ordering="AMD")`` on CPU (Eigen ``SparseLU``).

    General pivoting, so symmetric indefinite and unsymmetric matrices factorise. Every
    :meth:`factorize` builds a new ``SparseMatrix`` from the cached index arrays and the
    new values (one builder kernel); the analysis is the AMD ordering of the first one.

    Raises:
        SparseDirectUnsupported: the active arch is not a CPU.
    """

    name = "taichi_lu"

    def __init__(self, dtype=ti.f64):
        refuse_non_cpu_arch("TaichiLUBackend")
        if dtype not in (ti.f32, ti.f64):
            raise ValueError(f"TaichiLUBackend: dtype must be ti.f32 or ti.f64, got {dtype}")
        self.dtype = dtype
        self._np_dtype = np.float64 if dtype == ti.f64 else np.float32
        self.release()

    def release(self) -> None:
        self._n = 0
        self._rows = None
        self._cols = None
        self._vals = None
        self._rhs = None
        self._matrix = None
        self._solver = None
        self._factorized = False

    def _build(self, data: np.ndarray):
        self._vals.from_numpy(np.ascontiguousarray(data, dtype=self._np_dtype))
        builder = ti.linalg.SparseMatrixBuilder(
            self._n, self._n, max_num_triplets=int(self._rows.shape[0]), dtype=self.dtype
        )
        _fill_builder(builder, self._rows, self._cols, self._vals)
        return builder.build(dtype=self.dtype)

    def analyze(self, n, rows, cols, data) -> None:
        refuse_non_cpu_arch("TaichiLUBackend.analyze")
        self.release()
        try:
            nnz = int(rows.shape[0])
            self._n = int(n)
            self._rows = ti.ndarray(ti.i32, shape=nnz)
            self._cols = ti.ndarray(ti.i32, shape=nnz)
            self._vals = ti.ndarray(self.dtype, shape=nnz)
            self._rhs = ti.ndarray(self.dtype, shape=self._n)
            self._rows.from_numpy(np.ascontiguousarray(rows, dtype=np.int32))
            self._cols.from_numpy(np.ascontiguousarray(cols, dtype=np.int32))
            self._solver = ti.linalg.SparseSolver(
                dtype=self.dtype, solver_type="LU", ordering="AMD"
            )
            self._matrix = self._build(data)
            self._solver.analyze_pattern(self._matrix)
        except BaseException:
            self.release()
            raise

    def factorize(self, data) -> bool:
        if self._solver is None:
            raise RuntimeError("TaichiLUBackend.factorize called before analyze")
        self._factorized = False
        self._matrix = self._build(data)
        self._solver.factorize(self._matrix)
        # info() is safe only after factorize; solve() only after a successful one.
        self._factorized = bool(self._solver.info())
        return self._factorized

    @property
    def rhs(self):
        return self._rhs

    def solve(self):
        if not self._factorized:
            raise RuntimeError(
                "TaichiLUBackend.solve without a successful factorisation (Eigen would abort)"
            )
        return self._solver.solve(self._rhs)


#: Engine capability version from which ``DirectSolver`` takes a contiguous dense f64 field
#: (a scalar field, or a ``Vector.field`` read as its flat storage) for ``values``, ``b``
#: and ``x``, not only an ndarray.
ENGINE_FIELD_OPERANDS_VERSION = 49


def _engine_capabilities_version() -> int:
    """``taichi.nw.CAPABILITIES_VERSION`` of the running engine; 0 without one (a test seam)."""
    nw = _nw_engine.engine()
    try:
        return int(getattr(nw, "CAPABILITIES_VERSION", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _operand_refusals() -> tuple:
    """Exceptions the engine raises, before any device work, for an operand it cannot read."""
    try:
        from taichi.nw.linalg import FieldLayoutError
    except ImportError:
        return (TypeError,)
    return (FieldLayoutError, TypeError)


#: ``ti.nw.sparse.DirectSolver`` status codes the engine backend acts on.
_ENGINE_OK = 0
_ENGINE_SINGULAR = 19
_ENGINE_INACCURATE = 23


def _engine_direct_solver_class():
    """``ti.nw.sparse.DirectSolver`` of the running engine (a seam for tests)."""
    return _nw_engine.engine().sparse.DirectSolver


def _engine_refusal(
    owner: str,
    dtype_name: str,
    arch_name: str,
    reason: str,
    remedy: str = "Use an iterative solver here.",
) -> str:
    return (
        f"{owner}: no sparse direct backend for {dtype_name} on arch {arch_name}. The Taichi "
        "backend 'taichi_lu' runs on CPU only (on CUDA, Taichi's SparseSolver runs 'LDLT' as "
        "Cholesky, builds f32 matrices only, runs 'LU' on the host and reuses stale data after "
        "a value change). The engine backend needs NW_Engine's "
        f"{ENGINE_DIRECT_OPERATION} (capability version 32 or later; cuDSS on CUDA) for "
        f"{dtype_name} on {arch_name}: {reason}. {remedy}"
    )


class EngineDirectBackend(SparseDirectBackend):
    """NW_Engine ``ti.nw.sparse.DirectSolver``: cuDSS on CUDA, Eigen SparseLU on a CPU (f64).

    The engine is CSR-native: :meth:`analyze` turns the solver's COO triplets (CSR order)
    back into an i32 ``indptr`` / ``indices`` pair once, and keeps one f64 values ndarray
    that every :meth:`factorize` overwrites in place, so the engine's matrix keeps reading
    the same buffer. Factorisation is ``general`` by default (pivoted LU): assembled
    cohesive and contact tangents are not symmetric in general. ``"symmetric"`` takes both
    triangles and factorises symmetric indefinite matrices; Cholesky is never used.

    Phases. The first :meth:`factorize` after :meth:`analyze` runs ``analyse`` then
    ``factorise`` on its values; later ones run ``refactorise`` (same analysis, new values),
    or ``factorise`` after a failed one. Status 19 (a zero or perturbed pivot) from
    ``factorise`` or ``refactorise`` on an analysis made from older values runs ``analyse``
    and ``factorise`` again on the new values, because cuDSS chooses its pivot matching
    from the values of the analysis; 19 again means singular. Every nonzero status, and an
    engine error raised during a numeric phase, makes :meth:`factorize` return False and
    never raises; the engine solver is then rebuilt at the next :meth:`factorize`.

    Field operands. From engine capability version :data:`ENGINE_FIELD_OPERANDS_VERSION`
    (:attr:`field_operands`, read at construction) :meth:`solve_fields` passes the solver's
    ``b`` and ``x`` fields to the engine, which reads and writes their device storage: no
    copy kernels. Older engines keep :attr:`rhs` and :meth:`solve`.

    Device values. :meth:`analyze_device` binds the caller's f64 values ndarray instead of
    an owned one, and :meth:`factorize_device` runs the same phase ladder on it with no
    upload: the engine reads the array's device address. :meth:`release` unbinds it.

    Rejected solves. cuDSS can factorise an exactly singular matrix (a zero row) with status
    0, and its analysis then carries a pivot matching built from those values. Refactorising
    a later, regular matrix on that analysis can again report status 0 with a factor that
    does not solve. So after :meth:`note_rejected_solve` the next factorisation closes the
    engine solver and runs ``analyse`` and ``factorise`` on its own values
    (``n_fresh_after_rejection`` counts these). Engines after the capability-49 wheel return
    19 for a zero row from ``analyse`` or the first numeric phase instead; a 19 from
    ``analyse`` leaves this backend unanalysed and the next factorisation analyses again. A
    zero column is not detected by the engine; only the solver's residual check catches it.

    :meth:`solve` returns the solution of status 0 and of status 23 (backward error above
    the engine's check tolerance): :class:`SparseDirectSolver` certifies it against its own
    residual tolerance. Any other nonzero status gives a NaN solution, which the solver
    reports as :data:`DIRECT_NO_SOLUTION`. :meth:`diagnostics` holds the engine's last
    ``diagnostics()`` (``status``, ``eta`` backward error, ``wall_times``, cuDSS
    ``npivots`` / ``inertia`` / ``lu_nnz``) plus the counters of this backend.

    Raises:
        SparseDirectUnsupported: the engine does not provide ``sparse.direct_solver`` for
            ``dtype`` on the active arch (stock Taichi, an older engine, or f32).
        ValueError: ``dtype`` or ``matrix_type`` is not one of the accepted values.
    """

    name = "engine"
    accepts_device_values = True

    def __init__(self, dtype=ti.f64, *, matrix_type: str = "general"):
        if dtype not in (ti.f32, ti.f64):
            raise ValueError(f"EngineDirectBackend: dtype must be ti.f32 or ti.f64, got {dtype}")
        if matrix_type not in ("general", "symmetric"):
            raise ValueError(
                f"EngineDirectBackend: matrix_type must be 'general' or 'symmetric', got "
                f"{matrix_type!r}"
            )
        dtype_name, arch_name = _dtype_name(dtype), _arch_name(_current_arch())
        if not _nw_engine.supports(ENGINE_DIRECT_OPERATION, dtype=dtype_name, arch=arch_name):
            reason = (
                "this Taichi is not NW_Engine"
                if _nw_engine.engine() is None
                else "this engine does not provide it"
            )
            raise SparseDirectUnsupported(
                _engine_refusal("EngineDirectBackend", dtype_name, arch_name, reason)
            )
        self.dtype = dtype
        self.matrix_type = matrix_type
        self.field_operands = _engine_capabilities_version() >= ENGINE_FIELD_OPERANDS_VERSION
        self._solver = None
        self.n_analyses = 0
        self.n_reanalyses = 0
        self.n_engine_errors = 0
        self.n_fresh_after_rejection = 0
        self._fresh_next = False
        self._last: dict = {}
        self.release()

    def release(self) -> None:
        self._close()
        self._fresh_next = False
        self._n = 0
        self._nnz = 0
        self._indptr = None
        self._indices = None
        self._values = None
        self._rhs = None
        self._sol = None
        self._factorized = False

    def _close(self) -> None:
        solver, self._solver = self._solver, None
        self._analysed = False
        self._engine_factorised = False
        if solver is not None:
            solver.close()

    def analyze(self, n, rows, cols, data) -> None:
        self.release()
        try:
            rows = np.asarray(rows, dtype=np.int64)
            n = int(n)
            if rows.size and np.any(np.diff(rows) < 0):
                raise ValueError("EngineDirectBackend.analyze: triplets must be in row order")
            indptr = np.zeros(n + 1, dtype=np.int32)
            indptr[1:] = np.cumsum(np.bincount(rows, minlength=n))
            self._n, self._nnz = n, int(rows.shape[0])
            self._indptr = ti.ndarray(ti.i32, shape=n + 1)
            self._indptr.from_numpy(indptr)
            self._rhs = ti.ndarray(ti.f64, shape=n)
            self._sol = ti.ndarray(ti.f64, shape=n)
            if self._nnz:
                self._indices = ti.ndarray(ti.i32, shape=self._nnz)
                self._indices.from_numpy(np.ascontiguousarray(cols, dtype=np.int32))
                self._values = ti.ndarray(ti.f64, shape=self._nnz)
                self._open()
        except BaseException:
            self.release()
            raise

    def _open(self) -> None:
        cls = _engine_direct_solver_class()
        self._solver = cls(self._indptr, self._indices, n=self._n, matrix_type=self.matrix_type)

    def _numeric(self) -> int:
        """Run the phase ladder on :attr:`_values`; return the final engine status."""
        if self._solver is None:
            self._open()
        solver, values = self._solver, self._values
        fresh = False
        if not self._analysed:
            status = solver.analyse(values)
            self.n_analyses += 1
            if status != _ENGINE_OK:
                return status
            self._analysed = fresh = True
        phase = solver.refactorise if self._engine_factorised else solver.factorise
        status = phase(values)
        if status == _ENGINE_SINGULAR and not fresh:
            self.n_reanalyses += 1
            self._engine_factorised = False
            status = solver.analyse(values)
            self.n_analyses += 1
            self._analysed = status == _ENGINE_OK
            if status == _ENGINE_OK:
                status = solver.factorise(values)
        self._engine_factorised = status == _ENGINE_OK
        return status

    def analyze_device(self, n, indptr, indices, values) -> None:
        n = int(n)
        indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        indices = np.ascontiguousarray(indices, dtype=np.int32)
        nnz = int(indices.shape[0])
        if indptr.shape != (n + 1,) or int(indptr[-1]) != nnz:
            raise ValueError(
                f"EngineDirectBackend.analyze_device: indptr of shape {indptr.shape} does not "
                f"describe {nnz} entries in {n} rows"
            )
        if not isinstance(values, ti.Ndarray) or tuple(values.shape) != (nnz,):
            raise ValueError(
                "EngineDirectBackend.analyze_device: values must be a scalar Taichi ndarray of "
                f"shape ({nnz},); got {type(values).__name__} of shape "
                f"{tuple(getattr(values, 'shape', ()))}"
            )
        if values.dtype != ti.f64:
            raise ValueError(
                f"EngineDirectBackend.analyze_device: values must be f64, got {values.dtype}"
            )
        self.release()
        try:
            self._n, self._nnz = n, nnz
            self._indptr = ti.ndarray(ti.i32, shape=n + 1)
            self._indptr.from_numpy(indptr)
            self._rhs = ti.ndarray(ti.f64, shape=n)
            self._sol = ti.ndarray(ti.f64, shape=n)
            if nnz:
                self._indices = ti.ndarray(ti.i32, shape=nnz)
                self._indices.from_numpy(indices)
                self._values = values
                self._open()
        except BaseException:
            self.release()
            raise

    def factorize(self, data) -> bool:
        if self._indptr is None:
            raise RuntimeError("EngineDirectBackend.factorize called before analyze")
        if self._nnz:
            self._values.from_numpy(np.ascontiguousarray(data, dtype=np.float64))
        return self._factorize_values()

    def factorize_device(self) -> bool:
        if self._indptr is None:
            raise RuntimeError("EngineDirectBackend.factorize_device called before analyze_device")
        return self._factorize_values()

    def note_rejected_solve(self) -> None:
        self._fresh_next = True

    def _factorize_values(self) -> bool:
        self._factorized = False
        if self._fresh_next:
            # The analysis may belong to a matrix whose factor did not solve: start over.
            self._fresh_next = False
            self.n_fresh_after_rejection += 1
            self._close()
        if not self._nnz:
            self._last = {"status": _ENGINE_SINGULAR, "error": "the matrix has no entries"}
            return False
        try:
            status = self._numeric()
        except TaichiRuntimeError as exc:
            # A cuDSS execution error leaves the engine solver unusable; rebuild it next time.
            self.n_engine_errors += 1
            self._last = {"status": None, "error": f"{type(exc).__name__}: {exc}"}
            self._close()
            return False
        self._last = self._solver.diagnostics()
        self._factorized = status == _ENGINE_OK
        return self._factorized

    @property
    def rhs(self):
        return self._rhs

    def solve(self):
        if not self._factorized:
            raise RuntimeError("EngineDirectBackend.solve without a successful factorisation")
        try:
            status = self._solver.solve(self._rhs, self._sol)
        except TaichiRuntimeError as exc:
            self.n_engine_errors += 1
            self._last = {"status": None, "error": f"{type(exc).__name__}: {exc}"}
            self._close()
            self._factorized = False
            self._sol.fill(float("nan"))
            return self._sol
        self._last = self._solver.diagnostics()
        if status not in (_ENGINE_OK, _ENGINE_INACCURATE):
            self._sol.fill(float("nan"))
        return self._sol

    def solve_fields(self, b, x):
        if not self._factorized:
            raise RuntimeError("EngineDirectBackend.solve without a successful factorisation")
        try:
            status = self._solver.solve(b, x)
        except _operand_refusals():
            return None
        except TaichiRuntimeError as exc:
            self.n_engine_errors += 1
            self._last = {"status": None, "error": f"{type(exc).__name__}: {exc}"}
            self._close()
            self._factorized = False
            return False
        self._last = self._solver.diagnostics()
        return status in (_ENGINE_OK, _ENGINE_INACCURATE)

    def diagnostics(self) -> dict:
        return {
            **self._last,
            "n_analyses": self.n_analyses,
            "n_reanalyses": self.n_reanalyses,
            "n_engine_errors": self.n_engine_errors,
            "n_fresh_after_rejection": self.n_fresh_after_rejection,
        }


#: Names ``backend=`` accepts.
BACKEND_NAMES = ("auto", "taichi_lu", "engine")


def auto_backend_class(dtype=ti.f64, owner: str = "SparseDirectSolver") -> type:
    """The backend class ``backend="auto"`` builds for ``dtype`` on the active arch.

    :class:`TaichiLUBackend` on a CPU arch. Elsewhere :class:`EngineDirectBackend` when
    ``_nw_engine.select_path`` picks the native path: the engine provides
    :data:`ENGINE_DIRECT_OPERATION` for the dtype and arch and the triple is in
    :data:`ENGINE_DIRECT_QUALIFIED`.

    Raises:
        SparseDirectUnsupported: no backend for this arch and dtype; the message names the
            missing engine capability, or the path override when that alone rules the engine
            out.
    """
    arch = _current_arch()
    if arch in _cpu_archs():
        return TaichiLUBackend
    dtype_name, arch_name = _dtype_name(dtype), _arch_name(arch)
    path = _nw_engine.select_path(
        ENGINE_DIRECT_OPERATION, ENGINE_DIRECT_QUALIFIED, dtype=dtype_name, arch=arch_name
    )
    if path == _nw_engine.NATIVE:
        return EngineDirectBackend
    if _nw_engine.engine() is None:
        reason = "this Taichi is not NW_Engine"
    elif not _nw_engine.supports(ENGINE_DIRECT_OPERATION, dtype=dtype_name, arch=arch_name):
        reason = "this engine does not provide it"
    elif (
        _nw_engine.path_override() == _nw_engine.REFERENCE
        and (ENGINE_DIRECT_OPERATION, dtype_name, arch_name) in ENGINE_DIRECT_QUALIFIED
    ):
        raise SparseDirectUnsupported(
            _engine_refusal(
                owner,
                dtype_name,
                arch_name,
                "the engine provides it, but the reference path was forced with "
                "tisolvers._nw_engine.set_path_override('reference')",
                "Undo that with set_path_override(None), or pass backend='engine', which does "
                "not read the override.",
            )
        )
    else:
        reason = (
            f"the engine provides it but it is not qualified (qualified: "
            f"{sorted(ENGINE_DIRECT_QUALIFIED)})"
        )
    raise SparseDirectUnsupported(_engine_refusal(owner, dtype_name, arch_name, reason))


def _select_backend(backend, dtype, owner: str) -> SparseDirectBackend:
    """The architecture policy: a named backend refuses where it cannot run; an object decides."""
    if isinstance(backend, SparseDirectBackend):
        if getattr(backend, "dtype", dtype) != dtype:
            raise ValueError(
                f"{owner}: the backend factorises in {backend.dtype} but the solver dtype is "
                f"{dtype}"
            )
        return backend
    if backend == "auto":
        return auto_backend_class(dtype, owner)(dtype)
    if backend == "taichi_lu":
        return TaichiLUBackend(dtype)
    if backend == "engine":
        return EngineDirectBackend(dtype)
    raise ValueError(
        f"{owner}: backend must be one of {BACKEND_NAMES} or a SparseDirectBackend, got {backend!r}"
    )


@ti.data_oriented
class SparseDirectSolver(LinearSolverBase):
    """Sparse direct solve ``A x = b`` from an assembled CSR (experimental, one rank).

    Refresh contract. The factors always belong to one known provider state:

    * :meth:`factorize` (alias :meth:`assemble`) marks the current factors unusable first
      and publishes them only after the whole refresh succeeded; an exception anywhere
      (revision lookup, provider, validation, pattern check, backend) leaves no usable
      factors, and the next :meth:`solve` retries the refresh.
    * :meth:`solve` refreshes first when the solver is dirty (:meth:`set_csr_provider`,
      :meth:`invalidate`, a failed refresh) or the revision changed.
    * Without a ``revision_provider`` the solver cannot see a new tangent: call
      :meth:`factorize` once per new matrix, then solve every right-hand side of it.
      The default ``residual_check="operator"`` detects a forgotten refresh (the operator
      moved on, the factors did not) and reports :data:`DIRECT_UNCERTIFIED`.

    Args:
        layout: layout of the unknown, as for the Krylov solvers. DOF ``k`` of the CSR is
            component ``c`` at grid point ``p`` (row-major over ``layout.dims``) with
            ``k = p * ncomp + c``: node-major for a vector layout, as the FE tangent CSR.
        dtype: ``ti.f64`` or ``ti.f32``: the factorisation precision, and the dtype both
            ``b`` and ``x`` must have (mixed precision is refused).
        csr_provider: zero-argument callable returning the current matrix: an ``NpCSR``,
            any CSR-like object (``indptr``, ``indices``, ``data``, ``shape``), or a
            ``SparseA1Operator`` after ``assemble()``. Dirichlet rows are taken as given.
            The values are copied at each refresh, so the provider may reuse its buffers.
        revision_provider: zero-argument callable returning the matrix revision; it must
            change whenever any contribution to the matrix changes.
        backend: ``"auto"`` (:class:`TaichiLUBackend` on a CPU, :class:`EngineDirectBackend`
            where the engine qualifies it, refused elsewhere), ``"taichi_lu"`` (CPU only),
            ``"engine"`` (:class:`EngineDirectBackend` wherever the engine provides
            ``sparse.direct_solver``, qualified or not), or a :class:`SparseDirectBackend`
            object, which then owns the arch policy.
        residual_check: how :meth:`solve` certifies the stored ``x`` against the caller's
            ``b``. ``"operator"`` (default): with the operator of :meth:`set_operator`;
            catches a stale or wrong matrix; :meth:`solve` raises without an operator.
            ``"matrix"``: with the snapshot of the factorised CSR, on the host; catches an
            inaccurate factorisation, not a stale one. ``"none"``: no residual; ``info`` is
            0 for a finite ``x`` but :attr:`last_solve_certified` is False. ``"auto"``:
            ``"operator"`` if an operator is set at solve time, else ``"matrix"``.
        residual_rtol, residual_atol: acceptance ``||r|| <= max(atol, rtol * ||b||)``;
            ``None`` takes the ``rtol`` / ``atol`` passed to :meth:`solve`.
        reductions: a multi-rank provider is refused (one rank only).
        space: refused when given; a ``CollectiveSpace`` means a distributed solve.

    Raises:
        SparseDirectUnsupported: a named backend cannot run on the active arch, or
            ``"auto"`` finds none; the message names the missing engine capability.
        DistributedReductionsUnsupported: ``reductions`` spans more than one rank, or a
            ``space`` was given.
        ValueError: unknown ``backend`` or ``residual_check``, or a backend of another dtype.
    """

    ROUTES_DISTRIBUTED_REDUCTIONS = False
    #: Integrations test this to treat any nonzero ``info`` as a rejected direction.
    IS_DIRECT = True

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        *,
        csr_provider: Callable[[], object] | None = None,
        revision_provider: Callable[[], object] | None = None,
        backend: str | SparseDirectBackend = "auto",
        residual_check: str = "operator",
        residual_rtol: float | None = None,
        residual_atol: float | None = None,
        reduction_mode: str = "kahan",
        name: str = "SparseDirect",
        reductions: ReductionProvider | None = None,
        space=None,
    ):
        owner = type(self).__name__
        if space is not None:
            raise DistributedReductionsUnsupported(
                f"{owner} is a single-rank solver: a sparse direct factorisation needs the "
                f"whole matrix on one rank, so it takes no CollectiveSpace (got "
                f"{type(space).__name__}). Use MINRESSolver for a distributed solve."
            )
        if reductions is not None:
            size = reductions.world_size()
            if isinstance(size, int) and not isinstance(size, bool) and size > 1:
                refuse_distributed_solver(
                    owner, size, "a sparse direct factorisation needs the whole matrix on one rank"
                )
        if residual_check not in _RESIDUAL_CHECKS:
            raise ValueError(
                f"{owner}: residual_check must be one of {_RESIDUAL_CHECKS}, got {residual_check!r}"
            )
        if dtype not in (ti.f32, ti.f64):
            raise ValueError(f"{owner}: dtype must be ti.f32 or ti.f64, got {dtype}")
        self.backend = _select_backend(backend, dtype, owner)
        self.residual_check = residual_check
        self.residual_rtol = residual_rtol
        self.residual_atol = residual_atol
        self._csr_provider = csr_provider
        self._revision_provider = revision_provider
        self.ndof = int(layout.total_dof())
        self._np_dtype = np.float64 if dtype == ti.f64 else np.float32

        # Pattern of the analysis, snapshot of the CSR last factorised, and its state.
        self._ref_indptr: np.ndarray | None = None
        self._ref_indices: np.ndarray | None = None
        self._csr: NpCSR | None = None
        # Device values source (set_device_source) and the (source, pattern_revision) of the
        # analysis made from it; None on the host route.
        self._device_source = None
        self._device_key = None
        # True: usable factors. False: the last refresh failed numerically (solve -> 2).
        # None: no factors (never factorised, released, or a refresh raised).
        self._factor_ok: bool | None = None
        self._built_revision = None
        self._dirty = True
        self.n_analyses = 0
        self.n_factorizations = 0
        self.n_failed_factorizations = 0
        self.n_skipped = 0
        self.n_solves = 0
        self.last_factorize_seconds = float("nan")
        self.last_solve_diagnostics: dict = {}
        self.last_solve_certified = False

        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
        )
        # The workspace is fixed (one residual field); finalising here leaves no open
        # FieldsBuilder behind, so callers can allocate their own fields straight away.
        self.finalize()
        # Cached fields, ndarrays and native factors belong to this runtime only.
        self._runtime = _ti_impl.get_runtime()

    # ------------------------------------------------------------------ guards
    def _check_runtime(self) -> None:
        if _ti_impl.get_runtime() is not self._runtime:
            raise RuntimeError(
                f"{type(self).__name__}: the Taichi runtime changed (ti.reset() or ti.init()) "
                "after this solver was built; its fields and factors are gone. Build a new "
                "solver."
            )

    def _validate_field(self, label: str, f) -> None:
        owner = type(self).__name__
        kind = self.layout.kind
        if kind == "scalar":
            ok_kind = isinstance(f, ScalarField)
            want = "a scalar field"
        elif kind == "vector":
            ok_kind = isinstance(f, MatrixField) and f.ndim == 1 and f.n == self._vdim
            want = f"a Vector.field({self._vdim})"
        else:
            ok_kind = (
                isinstance(f, MatrixField)
                and f.ndim == 2
                and f.n == self._mdim
                and f.m == self._mdim
            )
            want = f"a Matrix.field({self._mdim}, {self._mdim})"
        if not ok_kind:
            raise ValueError(f"{owner}: {label} must be {want} for this layout, got {f!r}")
        if tuple(f.shape) != tuple(self.layout.dims):
            raise ValueError(
                f"{owner}: {label} field has shape {tuple(f.shape)}, the layout "
                f"{tuple(self.layout.dims)}"
            )
        if f.dtype != self.dtype:
            raise ValueError(
                f"{owner}: {label} field has dtype {f.dtype} but the solver runs in "
                f"{self.dtype}; mixed precision is not supported"
            )

    # ------------------------------------------------------------------ matrix
    def set_csr_provider(
        self,
        provider: Callable[[], object] | None,
        revision_provider: Callable[[], object] | None = None,
    ) -> None:
        """Register the CSR source (and optionally its revision); the next solve refreshes."""
        self._csr_provider = provider
        self._revision_provider = revision_provider
        self._dirty = True

    def set_device_source(self, source) -> None:
        """Take the matrix values from a device source instead of the CSR provider.

        ``source`` follows the device fine source protocol of
        :mod:`tisolvers.linear.device_fine` without the block part: ``shape``, host int32
        ``indptr`` / ``indices`` (sorted, no duplicates), ``values`` (a scalar f64
        ``ti.ndarray`` of length ``nnz``), ``pattern_revision`` and ``refresh()``. Every
        :meth:`factorize` without an explicit matrix calls ``source.refresh()`` and has the
        backend factorise ``source.values`` in place: no host copy of the matrix, no upload.
        The pattern is analysed once per ``pattern_revision``; a new revision is analysed
        again (the host route refuses a changed pattern instead). A ``NonfiniteOperator``
        from the refresh, or a nonfinite value, is a failed factorisation (``False``), as on
        the host route.

        The source's ``values`` must not change between a :meth:`factorize` and the last
        :meth:`solve` that uses it: give every solver its own source (or its own values),
        and refresh it only through this solver. ``None`` returns to the CSR provider. The
        next refresh analyses again either way.

        Raises:
            SparseDirectUnsupported: the backend does not take device values (only
                :class:`EngineDirectBackend` does), or the solver is not f64.
            ValueError: the source's shape does not match the layout.
        """
        if source is not None:
            owner = type(self).__name__
            if not getattr(self.backend, "accepts_device_values", False):
                raise SparseDirectUnsupported(
                    f"{owner}.set_device_source: backend {self.backend.name!r} factorises host "
                    "values only; device values need the engine backend (EngineDirectBackend)"
                )
            if self.dtype != ti.f64:
                raise SparseDirectUnsupported(
                    f"{owner}.set_device_source: device values are f64 only; this solver "
                    f"runs in {self.dtype}"
                )
            shape = tuple(int(s) for s in source.shape)
            if shape != (self.ndof, self.ndof):
                raise ValueError(
                    f"{owner}.set_device_source: the source is {shape[0]} x {shape[1]} but "
                    f"the layout has {self.ndof} DOFs"
                )
        self.release()
        self._device_source = source

    @property
    def device_source(self):
        """The device values source of :meth:`set_device_source`, or ``None``."""
        return self._device_source

    def invalidate(self) -> None:
        """Mark the factors out of date: the next :meth:`solve` or :meth:`factorize` refreshes."""
        self._dirty = True

    def release(self) -> None:
        """Drop the analysis, the factors and the reference pattern.

        The next :meth:`factorize` analyses again; this is the way to accept a new pattern.
        """
        self.backend.release()
        self._ref_indptr = None
        self._ref_indices = None
        self._device_key = None
        self._csr = None
        self._factor_ok = None
        self._built_revision = None
        self._dirty = True

    @property
    def is_factorized(self) -> bool:
        """True while usable factors exist: a refresh succeeded and nothing dropped them or
        marked them out of date since (:meth:`invalidate`, :meth:`set_csr_provider`).

        A ``revision_provider`` is not called here; a moved revision shows at the next
        :meth:`factorize` or :meth:`solve`.
        """
        return self._factor_ok is True and not self._dirty

    def _drop_factors(self) -> None:
        self._factor_ok = None
        self._csr = None
        self._dirty = True

    def _pull(self, A):
        from .base import SmoothedAggregationAMGPreconditioner

        if A is None:
            if self._csr_provider is None:
                raise RuntimeError(
                    f"{type(self).__name__}: no matrix: pass csr_provider= (or call "
                    "set_csr_provider) or give factorize() a CSR."
                )
            A = self._csr_provider()
        csr = SmoothedAggregationAMGPreconditioner._as_csr(A)
        m, n = (int(s) for s in csr.shape)
        if m != n:
            raise ValueError(f"{type(self).__name__}: the matrix must be square, got {m} x {n}")
        if n != self.ndof:
            raise ValueError(
                f"{type(self).__name__}: the matrix is {n} x {n} but the layout has "
                f"{self.ndof} DOFs"
            )
        return csr

    def factorize(self, A=None, *, force: bool = False) -> bool:
        """Factorise the provider's current matrix (or ``A``); return True on success.

        The first call (or the first after :meth:`release`) analyses the pattern; later
        calls refactorise the numbers on it. With a ``revision_provider`` an unchanged
        revision is skipped unless ``force``, :meth:`invalidate` or a failed refresh.
        Values that are not finite in the factorisation precision, or a failed
        factorisation, return False; :meth:`solve` then reports
        :data:`DIRECT_NO_SOLUTION` until a later refresh succeeds. With a device source
        (:meth:`set_device_source`) the values come from ``source.refresh()`` instead.

        Raises:
            RuntimeError: no ``A`` and no provider, or the Taichi runtime changed.
            ValueError: the matrix is not square, does not match the layout, or its pattern
                differs from the analysed one (call :meth:`release` first to accept it);
                ``A`` given while a device source is set.
            Anything the revision provider, the provider, the source or the backend raises. Every
            exception leaves the solver without usable factors.
        """
        self._check_runtime()
        if A is not None and self._device_source is not None:
            raise ValueError(
                f"{type(self).__name__}.factorize: a matrix was given while a device source is "
                "set; the backend would write it into the source's values. Call "
                "set_device_source(None) first."
            )
        revision = None
        if A is None and self._revision_provider is not None:
            try:
                revision = self._revision_provider()
            except BaseException:
                self._drop_factors()
                raise
            if (
                not force
                and not self._dirty
                and self._factor_ok is not None
                and self._built_revision is not None
                and revision == self._built_revision
            ):
                self.n_skipped += 1
                return bool(self._factor_ok)
        self._drop_factors()
        t0 = time.perf_counter()
        if self._device_source is not None:
            return self._factorize_device(revision, t0)
        csr = self._pull(A)
        indptr = np.asarray(csr.indptr, dtype=np.int64)
        indices = np.asarray(csr.indices, dtype=np.int64)
        # Cast first, then check: a finite f64 value can overflow the f32 factorisation.
        data = np.array(csr.data, dtype=self._np_dtype, copy=True)
        if self._ref_indptr is not None and not (
            np.array_equal(indptr, self._ref_indptr) and np.array_equal(indices, self._ref_indices)
        ):
            raise ValueError(
                f"{type(self).__name__}: the matrix pattern changed after the analysis "
                f"(nnz {indices.shape[0]} vs {self._ref_indices.shape[0]}). The analysis is "
                "kept for a fixed pattern; call release() to analyse the new one."
            )
        if not np.all(np.isfinite(data)):
            self._publish_failure(revision, t0)
            return False
        try:
            if self._ref_indptr is None:
                rows = np.repeat(np.arange(self.ndof, dtype=np.int64), np.diff(indptr))
                self.backend.analyze(self.ndof, rows, indices, data)
                self._ref_indptr = indptr.copy()
                self._ref_indices = indices.copy()
                self.n_analyses += 1
            ok = bool(self.backend.factorize(data))
        except BaseException:
            # The backend's state is unknown: drop the analysis too.
            self.backend.release()
            self._ref_indptr = None
            self._ref_indices = None
            raise
        self.n_factorizations += 1
        if not ok:
            self._publish_failure(revision, t0)
            return False
        # Snapshot for the matrix check: the values that were factorised, owned here.
        self._csr = NpCSR(
            (data.astype(np.float64), indices.astype(np.int32), indptr.astype(np.int32)),
            shape=(self.ndof, self.ndof),
        )
        self._built_revision = revision
        self.last_factorize_seconds = time.perf_counter() - t0
        self._factor_ok = True
        self._dirty = False
        return True

    def _factorize_device(self, revision, t0) -> bool:
        """The :meth:`factorize` refresh from the device source; the factors are dropped."""
        from .base import NonfiniteOperator

        source = self._device_source
        if self._device_key is not None and self._device_key != (source, source.pattern_revision):
            # A new pattern from the source: analyse it again.
            self.backend.release()
            self._device_key = None
        try:
            source.refresh()
        except NonfiniteOperator:
            self._publish_failure(revision, t0)
            return False
        values = source.values
        if _count_nonfinite(values, self.dtype):
            self._publish_failure(revision, t0)
            return False
        try:
            if self._device_key is None:
                indptr = np.ascontiguousarray(source.indptr, dtype=np.int32)
                indices = np.ascontiguousarray(source.indices, dtype=np.int32)
                self.backend.analyze_device(self.ndof, indptr, indices, values)
                self._ref_indptr, self._ref_indices = indptr, indices
                self._device_key = (source, source.pattern_revision)
                self.n_analyses += 1
            ok = bool(self.backend.factorize_device())
        except BaseException:
            self.backend.release()
            self._device_key = None
            self._ref_indptr = None
            self._ref_indices = None
            raise
        self.n_factorizations += 1
        if not ok:
            self._publish_failure(revision, t0)
            return False
        # The "matrix" check copies the values to the host only when it runs (_matrix_csr).
        self._built_revision = revision
        self.last_factorize_seconds = time.perf_counter() - t0
        self._factor_ok = True
        self._dirty = False
        return True

    def _matrix_csr(self) -> NpCSR:
        """Host snapshot of the factorised matrix, for the ``"matrix"`` check.

        On the device route it is copied from the source's values at its first use after a
        refresh; they are the factorised values, since only :meth:`factorize` refreshes the
        source.
        """
        if self._csr is None and self._device_source is not None:
            self._csr = NpCSR(
                (
                    self._device_source.values.to_numpy().astype(np.float64),
                    self._ref_indices,
                    self._ref_indptr,
                ),
                shape=(self.ndof, self.ndof),
            )
        return self._csr

    def _publish_failure(self, revision, t0) -> None:
        self.n_failed_factorizations += 1
        self._csr = None
        self._built_revision = revision
        self.last_factorize_seconds = time.perf_counter() - t0
        self._factor_ok = False
        self._dirty = False

    def assemble(self) -> None:
        """Per-Newton refresh hook (same name as the preconditioners'): :meth:`factorize`."""
        self.factorize()

    def _refresh_if_needed(self) -> None:
        if self._dirty or self._factor_ok is None or self._revision_provider is not None:
            self.factorize()  # skips by itself when the revision is unchanged

    @property
    def backend_diagnostics(self) -> dict:
        """The backend's facts of its last factorisation or solve (empty for ``taichi_lu``)."""
        return self.backend.diagnostics()

    def _note_backend(self, diag: dict) -> None:
        facts = self.backend.diagnostics()
        if facts:
            diag["backend_diagnostics"] = facts

    # ------------------------------------------------------------------ solve
    def _field_operands_qualify(self) -> bool:
        """Whether ``b`` and ``x`` go to the backend as fields, without copy kernels.

        Only with a backend that has :attr:`SparseDirectBackend.field_operands` (the engine
        from capability version :data:`ENGINE_FIELD_OPERANDS_VERSION`), in f64, and for the
        layouts whose field storage is the DOF order ``k = p * ncomp + c``: a 1-D scalar
        field of length ``n``, or a 1-D ``Vector.field(3)`` of ``n / 3`` points. Every other
        layout, and a field the engine refuses, uses the copy kernels. The engine writes ``x``
        itself, so after a failed native solve ``x`` is not left untouched.
        """
        if not getattr(self.backend, "field_operands", False) or self.dtype != ti.f64:
            return False
        if self.layout.ndim != 1:
            return False
        return self._kind == "scalar" or (self._kind == "vector" and self._vdim == 3)

    def solve(
        self,
        b,
        x,
        rtol: float = 1e-8,
        atol: float = 1e-12,
        maxiter: int = 1,
        precond: PreconditionerBase | None = None,
    ) -> tuple[int, int, float]:
        """Write ``x = A^-1 b`` and return ``(info, iterations, residual)``.

        ``x`` is overwritten (its start value is ignored); ``maxiter`` and ``precond``
        are accepted for signature compatibility and ignored. Refreshes the factors first
        when they are missing, dirty or of an older revision (see the class docstring).

        ``info``: :data:`DIRECT_CERTIFIED` (0) accepted; :data:`DIRECT_UNCERTIFIED` (5)
        ``x`` holds the direct solution but the residual check failed or gave a non-finite
        value; :data:`DIRECT_NO_SOLUTION` (2) the factorisation failed or ``b`` or the
        solution is not finite, ``x`` untouched, except after a failed native solve on
        field operands (see :meth:`_field_operands_qualify`), which may have written ``x``.
        ``iterations`` is 1 when the backend
        solved, 0 otherwise. ``residual`` is ``||b - A x||`` of the caller's ``b`` and the
        stored ``x`` (NaN with ``residual_check="none"`` or without a solution).
        :attr:`last_solve_certified` is True only for a checked, accepted solution.

        Raises:
            RuntimeError: the Taichi runtime changed; ``"operator"`` check without an
                operator; nothing factorised and no provider.
            ValueError: ``b`` or ``x`` does not match the layout or the dtype, or ``b is x``.
            Anything a refresh raises (the factors are then unusable).
        """
        self._check_runtime()
        self.last_solve_certified = False
        mode = self.residual_check
        if mode == "auto":
            mode = "operator" if self._A_apply is not None else "matrix"
        if mode == "operator" and self._A_apply is None:
            raise RuntimeError(
                f"{type(self).__name__}: residual_check='operator' needs set_operator() first"
            )
        self._validate_field("b", b)
        self._validate_field("x", x)
        if b is x:
            # The scatter would overwrite b, and the check would then certify x against itself.
            raise ValueError(
                f"{type(self).__name__}.solve: b and x alias one field; pass a separate "
                "solution field"
            )
        diag = {
            "backend": self.backend.name,
            "residual_check": mode,
            "info": DIRECT_NO_SOLUTION,
            "certified": False,
            "residual": float("nan"),
            "b_norm": float("nan"),
            "threshold": float("nan"),
            "solve_seconds": float("nan"),
        }
        self.last_solve_diagnostics = diag
        self._refresh_if_needed()
        self._note_backend(diag)
        if self._factor_ok is not True:
            return DIRECT_NO_SOLUTION, 0, float("nan")

        t0 = time.perf_counter()
        kind = _KIND_CODE[self._kind]
        failed = None
        operands = None
        if self._field_operands_qualify():
            # The engine reads b and writes x in place; nothing is gathered or scattered.
            if _count_nonfinite_field(b, kind, self.dtype):
                diag["failure"] = "non_finite_rhs"
                return DIRECT_NO_SOLUTION, 0, float("nan")
            ran = self.backend.solve_fields(b, x)
            if ran is not None:
                operands = "fields"
                self.n_solves += 1
                self._note_backend(diag)
                if not ran or _count_nonfinite_field(x, kind, self.dtype):
                    failed = "non_finite_solution" if ran else "native_solve_failed"
        if operands is None:
            operands = "copies"
            rhs = self.backend.rhs
            _gather(rhs, b, kind)
            if _count_nonfinite(rhs, self.dtype):
                diag["failure"] = "non_finite_rhs"
                return DIRECT_NO_SOLUTION, 0, float("nan")
            sol = self.backend.solve()
            self.n_solves += 1
            self._note_backend(diag)
            if _count_nonfinite(sol, self.dtype):
                failed = "non_finite_solution"
            else:
                _scatter(x, sol, kind)
        diag["operands"] = operands
        if failed is not None:
            diag["failure"] = failed
            self.backend.note_rejected_solve()
            return DIRECT_NO_SOLUTION, 1, float("nan")
        diag["solve_seconds"] = time.perf_counter() - t0

        if mode == "none":
            diag["info"] = DIRECT_CERTIFIED
            return DIRECT_CERTIFIED, 1, float("nan")
        rtol = float(rtol if self.residual_rtol is None else self.residual_rtol)
        atol = float(atol if self.residual_atol is None else self.residual_atol)
        if mode == "operator":
            self.recompute_residual(self.tmp, b, x)
            rnorm = self.norm2(self.tmp)
            bnorm = self.norm2(b)
        else:  # matrix: the caller's b and the stored x against the factorised snapshot
            b_np = b.to_numpy().reshape(-1).astype(np.float64)
            x_np = x.to_numpy().reshape(-1).astype(np.float64)
            rnorm = float(np.linalg.norm(b_np - self._matrix_csr() @ x_np))
            bnorm = float(np.linalg.norm(b_np))
        threshold = max(atol, rtol * bnorm) if math.isfinite(bnorm) else float("nan")
        diag.update(residual=rnorm, b_norm=bnorm, threshold=threshold)
        if math.isfinite(rnorm) and math.isfinite(threshold) and rnorm <= threshold:
            diag.update(info=DIRECT_CERTIFIED, certified=True)
            self.last_solve_certified = True
            return DIRECT_CERTIFIED, 1, rnorm
        diag["info"] = DIRECT_UNCERTIFIED
        self.backend.note_rejected_solve()
        return DIRECT_UNCERTIFIED, 1, rnorm

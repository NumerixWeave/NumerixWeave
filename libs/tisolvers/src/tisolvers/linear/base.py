import math
import os
import time
from collections import Counter
from collections.abc import Callable

import taichi as ti

from ..utils.backend import resolve_reduce_dtype
from ..utils.collective import ReductionProvider, resolve_reductions
from ..utils.layout import Layout
from ..utils.partials import TwoPhasePartialsMixin
from ..utils.reductions import finite_as
from ..utils.snode_trees import finalize_tree, place_each

LayoutSpec = Layout

# Opt-in call-site counter; env read once at import, zero cost when unset.
_DOT_TRACE: bool = bool(os.environ.get("TISOLVERS_DOT_TRACE", ""))

_dot_call_log = Counter() if _DOT_TRACE else None
_dot_time_log = {} if _DOT_TRACE else None


def _record_dot(solver_name: str, label: str, elapsed_s: float) -> None:
    """Increment the per-call-site counter (only when _DOT_TRACE)."""
    key = (solver_name, label)
    _dot_call_log[key] += 1  # type: ignore[index]
    _dot_time_log[key] = _dot_time_log.get(key, 0.0) + elapsed_s  # type: ignore[index]


def get_dot_log() -> dict[tuple[str, str], dict]:
    """Snapshot ``{(solver, label): {calls, total_s}}``; empty when tracing is off."""
    if not _DOT_TRACE:
        return {}
    assert _dot_call_log is not None and _dot_time_log is not None
    return {
        k: {"calls": _dot_call_log[k], "total_s": _dot_time_log.get(k, 0.0)}
        for k in set(_dot_call_log) | set(_dot_time_log)
    }


def reset_dot_log() -> None:
    """Clear the call-site log."""
    if _DOT_TRACE:
        assert _dot_call_log is not None and _dot_time_log is not None
        _dot_call_log.clear()
        _dot_time_log.clear()


@ti.data_oriented
class PreconditionerBase:
    """SPD preconditioner interface for solvers that care about symmetry."""

    def apply(self, z: ti.template(), r: ti.template()) -> None:
        """``z = M^-1 r``."""
        raise NotImplementedError

    def apply_masked(self, z, r, active) -> None:
        """Apply for a fixed-work solver slot; stateful preconditioners must override
        this and leave their state unchanged when ``active[None] == 0``.
        """
        self.apply(z, r)

    # Metric action M x: MINRES needs it to keep <x, y>_M = x^T M y symmetric.
    def apply_metric(self, mz: ti.template(), x: ti.template()) -> None:
        """``mz = M x`` (identity by default)."""
        self._copy(mz, x)

    def has_metric(self) -> bool:
        """True if :meth:`apply_metric` is a true M action, not the identity stub."""
        return False

    @ti.kernel
    def _copy(self, z: ti.template(), r: ti.template()):
        for I in ti.grouped(r):
            z[I] = r[I]

    def assemble(self) -> None:
        """Rebuild internal state from the current operator (no-op for stateless ones)."""
        pass

    def apply_and_rz(self, z, r, out_rz) -> bool:
        return False


@ti.data_oriented
class IdentityPreconditioner(PreconditionerBase):
    """M = I, M^{-1} = I."""

    def apply(self, z, r):
        self._copy(z, r)

    def apply_masked(self, z, r, active):
        self._copy_masked(z, r, active)

    @ti.kernel
    def _copy_masked(self, z: ti.template(), r: ti.template(), active: ti.template()):
        for I in ti.grouped(r):
            if active[None] != 0:
                z[I] = r[I]
            else:
                z[I] = 0.0

    def apply_metric(self, mz, x):
        self._copy(mz, x)

    def has_metric(self) -> bool:
        return True


@ti.data_oriented
class DiagonalPreconditioner(PreconditionerBase):
    """``M = diag(max(d, eps))`` and ``M^-1 = diag(1 / max(d, eps))`` for a diagonal field ``d``."""

    def __init__(self, layout, diag_field: ti.template(), eps: float = 1e-12):
        self.layout = layout
        self.diag = diag_field
        self.eps = eps

    @ti.kernel
    def _apply_inv(self, z: ti.template(), r: ti.template(), d: ti.template(), eps: ti.f64):
        ti.loop_config(block_dim=256)
        for I in ti.grouped(r):
            z[I] = r[I] / ti.max(d[I], eps)

    @ti.kernel
    def _apply_inv_and_rz(
        self,
        z: ti.template(),
        r: ti.template(),
        d: ti.template(),
        eps: ti.f64,
        out_rz: ti.template(),
    ):
        out_rz[None] = 0.0
        ti.loop_config(block_dim=256)
        for I in ti.grouped(r):
            inv_r = r[I] / ti.max(d[I], eps)
            z[I] = inv_r

            s = 0.0
            if ti.static(self.layout.kind == "scalar"):
                s = r[I] * inv_r
            elif ti.static(self.layout.kind == "vector"):
                for p in ti.static(range(self.layout.vec_dim)):
                    s += r[I][p] * inv_r[p]
            else:
                for p in ti.static(range(self.layout.mat_dim)):
                    for q in ti.static(range(self.layout.mat_dim)):
                        s += r[I][p, q] * inv_r[p, q]
            ti.atomic_add(out_rz[None], s)

    @ti.kernel
    def _apply_metric(self, mz: ti.template(), x: ti.template(), d: ti.template(), eps: ti.f64):
        # The same clamped diagonal as apply(), so M and M^-1 stay exact inverses (and M
        # stays SPD) when d has entries below eps, e.g. zero or negative tangent diagonals.
        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            mz[I] = ti.max(d[I], eps) * x[I]

    def apply(self, z, r):
        self._apply_inv(z, r, self.diag, self.eps)

    def apply_masked(self, z, r, active):
        self._apply_inv_masked(z, r, self.diag, self.eps, active)

    @ti.kernel
    def _apply_inv_masked(
        self,
        z: ti.template(),
        r: ti.template(),
        d: ti.template(),
        eps: ti.f64,
        active: ti.template(),
    ):
        ti.loop_config(block_dim=256)
        for I in ti.grouped(r):
            if active[None] != 0:
                z[I] = r[I] / ti.max(d[I], eps)
            else:
                z[I] = 0.0

    def apply_and_rz(self, z, r, out_rz) -> bool:
        """``z = M^-1 r`` and ``out_rz = r^T z`` in one kernel (saves a pass for PCG)."""
        self._apply_inv_and_rz(z, r, self.diag, self.eps, out_rz)
        return True

    def apply_metric(self, mz, x):
        self._apply_metric(mz, x, self.diag, self.eps)

    def has_metric(self) -> bool:
        return True


# Re-export placed after PreconditionerBase: block_jacobi imports it from here (cycle).
from .block_jacobi import BlockJacobiPreconditioner  # noqa: F401,E402


# Per-Newton re-setup: the symbolic part (aggregation, P_l / R_l, near-nullspace) is
# built once; only the numeric Galerkin operators are recomputed per tangent, behind
# this one backend seam.
class NumericRefreshBackend:
    """Recompute the numeric Galerkin hierarchy over a FIXED symbolic topology.

    Reuses the cached ``P_csr`` / ``R_csr`` byte-for-byte and returns levels with
    fresh ``A_l``.
    """

    def refresh(self, A_fine_csr, cached_P, dtype):
        """Return refreshed ``list[AMGLevel]`` (fine first) for a new fine operator.

        ``cached_P`` holds one prolongator per non-coarsest level, fine to coarse;
        they must be reused as given, never re-derived. ``A_fine_csr`` is not mutated.
        """
        raise NotImplementedError


class TaichiRAPNumericRefresh(NumericRefreshBackend):
    """Host numeric refresh: ``A_{l+1} = R_l A_l P_l`` via the Taichi SpGEMM :func:`galerkin_rap`.

    Same recipe as :func:`build_hierarchy` (``R @ (A @ P)``, symmetrise,
    ``eliminate_zeros``) over the fixed cached ``P``. Also exported as
    ``HostScipyNumericRefresh``.
    """

    def refresh(self, A_fine_csr, cached_P, dtype):
        # Lazy imports: base is imported very early.
        from ._csr import as_npcsr
        from .smoothed_aggregation import AMGLevel
        from .spgemm import galerkin_rap

        A = as_npcsr(A_fine_csr).copy()
        A.sort_indices()
        levels: list = []
        for P in cached_P:
            A_coarse = galerkin_rap(A, P, dtype=dtype)
            levels.append(AMGLevel(A, P, dtype=dtype))
            A = A_coarse
        levels.append(AMGLevel(A, None, dtype=dtype))
        return levels


# Back-compat alias.
HostScipyNumericRefresh = TaichiRAPNumericRefresh


def _csr_pattern_fingerprint(A_csr) -> tuple:
    """``(shape, nnz, indptr_hash, indices_hash)`` of a CSR sparsity pattern.

    Equal fingerprints mean a reusable symbolic topology (``_guard_contract`` also
    compares the arrays exactly); a differing one forces a full rebuild.
    """
    import numpy as np

    A = A_csr.tocsr()
    A.sort_indices()
    indptr = np.ascontiguousarray(A.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(A.indices, dtype=np.int64)
    return (
        tuple(A.shape),
        int(A.nnz),
        hash(indptr.tobytes()),
        hash(indices.tobytes()),
    )


@ti.data_oriented
class SmoothedAggregationAMGPreconditioner(PreconditionerBase):
    """Smoothed-aggregation AMG preconditioner: one symmetric V-cycle per :meth:`apply`.

    Builds strength-of-connection aggregation, smoothed prolongators ``P_l``,
    ``R_l = P_l^T`` and Galerkin ``A_{l+1} = R_l A_l P_l`` (host Taichi SpGEMM) from
    an assembled fine operator (``SparseA1Operator`` or CSR-like).

    Args:
        num_levels: hard cap on levels; coarsening may stop earlier.
        block_size: nodal block size for node-major vector operators (1 = scalar).
        use_bsr_fine: fine-level matvec through a 3x3 :class:`BSR3Operator`.
        use_block_smoother: Chebyshev block-Jacobi fine smoother on the nodal
            blocks (implies BSR); partial-node Dirichlet blocks are masked first.
        near_nullspace, coords: fine near-nullspace ``(ndof, n_modes)``, or nodal
            coordinates to build rigid-body modes; built once.
        selection: scalar field, 1 on free and 0 on Dirichlet DOFs; constrained
            DOFs are never corrected.
        csr_provider, revision_provider: zero-arg callbacks for the current tangent
            CSR and its revision; :meth:`assemble` refreshes only on a new revision.
        frozen: keep the first hierarchy (reference-operator preconditioner for
            spectrally equivalent ``a K0 <= K <= b K0``).

    Device storage: a numeric refresh whose level patterns are unchanged writes the
    new numbers into the existing fields and keeps the V-cycle (no allocation, no
    recompilation); any other rebuild destroys the replaced hierarchy's SNode trees
    first. :meth:`release` frees everything. see lesson L20261105-zh4p
    """

    def __init__(
        self,
        layout: LayoutSpec,
        num_levels: int,
        smoother_steps: int = 1,
        fine_operator=None,
        theta: float = 0.08,
        omega_factor: float = 4.0 / 3.0,
        max_coarse: int = 32,
        block_size: int = 1,
        use_bsr_fine: bool = False,
        use_block_smoother: bool = False,
        block_smoother_degree: int = 3,
        near_nullspace=None,
        coords=None,
        selection=None,
        csr_provider: Callable[[], object] | None = None,
        revision_provider: Callable[[], object] | None = None,
        frozen: bool = False,
        dtype=ti.f64,
    ):
        self.layout = layout
        self._revision_provider = revision_provider
        self.frozen = bool(frozen)
        # Revision the current hierarchy was built from (None = unknown), and counters.
        self._built_revision = None
        self._stale = False
        self.n_builds = 0
        self.n_refreshes = 0
        self.n_skipped = 0
        # V-cycles built (lazily, on apply); an in-place numeric refresh builds none.
        self.n_vcycle_builds = 0
        self.num_levels = num_levels
        self.smoother_steps = smoother_steps
        self.theta = float(theta)
        self.omega_factor = float(omega_factor)
        self.max_coarse = int(max_coarse)
        self.block_size = int(block_size)
        self.use_bsr_fine = bool(use_bsr_fine)
        # The block smoother takes its nodal blocks from the BSR fine op.
        self.use_block_smoother = bool(use_block_smoother)
        self.block_smoother_degree = int(block_smoother_degree)
        self.near_nullspace = near_nullspace
        self.coords = coords
        self.selection = selection
        self.dtype = dtype
        self.levels = None
        # Built lazily on the first apply(), with the BSR view of the fine operator.
        self._vcycle = None
        self._bsr_fine = None
        # Scratch for the masked input S .* r, so the caller's r is never mutated.
        self._r_masked = None

        # None -> assemble() is a no-op.
        self._csr_provider: Callable[[], object] | None = csr_provider
        self._numeric_backend: NumericRefreshBackend = TaichiRAPNumericRefresh()
        # Fixed symbolic topology reused across refreshes: prolongators, pattern
        # fingerprint and the exact reference pattern.
        self._cached_P: list | None = None
        self._pattern_fp: tuple | None = None
        self._ref_indptr = None
        self._ref_indices = None

        if fine_operator is not None:
            self.setup(fine_operator)

    @staticmethod
    def _as_csr(fine_operator):
        """Coerce a ``SparseA1Operator`` (its ``A1_csr``), an ``NpCSR`` or a CSR-like object to :class:`NpCSR`."""
        from ._csr import NpCSR, as_npcsr

        if hasattr(fine_operator, "A1_csr"):
            A1 = fine_operator.A1_csr
            if A1 is None:
                raise RuntimeError(
                    "fine_operator has no assembled A1_csr; call its assemble() "
                    "before handing it to SmoothedAggregationAMGPreconditioner."
                )
            return as_npcsr(A1)
        if isinstance(fine_operator, NpCSR) or (
            hasattr(fine_operator, "indptr")
            and hasattr(fine_operator, "indices")
            and hasattr(fine_operator, "data")
        ):
            return as_npcsr(fine_operator)
        raise TypeError(
            "fine_operator must be a SparseA1Operator (assembled), an NpCSR, or a "
            f"CSR-like sparse matrix; got {type(fine_operator).__name__}"
        )

    def setup(self, fine_operator) -> None:
        """Build the hierarchy from ``A_1`` on the host and cache its symbolic topology.

        The cached prolongators and pattern fingerprint let :meth:`assemble` refresh
        numbers without re-deriving the aggregation.
        """
        from .smoothed_aggregation import build_hierarchy

        A1_csr = self._as_csr(fine_operator)
        self._built_revision = None  # an eager setup() is not tied to a provider revision

        self._release_hierarchy()
        self.levels = build_hierarchy(
            A1_csr,
            theta=self.theta,
            omega_factor=self.omega_factor,
            max_coarse=self.max_coarse,
            max_levels=self.num_levels,
            block_size=self.block_size,
            near_nullspace=self.near_nullspace,
            coords=self.coords,
            dtype=self.dtype,
        )
        self._cache_symbolic_topology(A1_csr)
        self.n_builds += 1

    def _release_vcycle(self) -> None:
        """Destroy the V-cycle and its BSR fine operator (rebuilt lazily on the next apply)."""
        if self._vcycle is not None:
            self._vcycle.release()
        if self._bsr_fine is not None:
            self._bsr_fine.release()
        self._vcycle = None
        self._bsr_fine = None

    def _release_hierarchy(self) -> None:
        """Destroy the V-cycle and every level's device storage."""
        self._release_vcycle()
        for lvl in self.levels or ():
            lvl.release()
        self.levels = None

    def release(self) -> None:
        """Free all device storage and the cached topology; the next :meth:`assemble` rebuilds."""
        self._release_hierarchy()
        self._cached_P = None
        self._pattern_fp = None
        self._ref_indptr = None
        self._ref_indices = None
        self._built_revision = None

    def _cache_symbolic_topology(self, A1_csr) -> None:
        """Snapshot the per-level ``P_l`` (shared, never mutated) and the fine pattern."""
        import numpy as np

        self._cached_P = [lvl.P_csr for lvl in self.levels[:-1]]
        A = A1_csr.tocsr()
        A.sort_indices()
        self._pattern_fp = _csr_pattern_fingerprint(A)
        self._ref_indptr = np.ascontiguousarray(A.indptr, dtype=np.int64)
        self._ref_indices = np.ascontiguousarray(A.indices, dtype=np.int64)

    def set_csr_provider(self, provider: Callable[[], object] | None) -> None:
        """Register (or clear with None) the zero-arg fine-CSR source :meth:`assemble` pulls from.

        Every refresh checks the returned CSR's shape, dtype and pattern.
        """
        self._csr_provider = provider

    def set_selection(self, selection) -> None:
        """Register (or clear) the fine Dirichlet selection ``S`` (1 free, 0 constrained).

        Drops the cached V-cycle, which snapshots the selection when it is built.
        """
        self.selection = selection
        self._release_vcycle()

    def set_numeric_backend(self, backend: NumericRefreshBackend) -> None:
        """Swap the numeric-refresh backend used by :meth:`assemble`."""
        self._numeric_backend = backend

    def assemble(self) -> None:
        """Refresh the hierarchy from the current tangent (zero-arg per-Newton hook).

        No-op without a ``csr_provider``, or when built and ``frozen``, or when the
        revision is unchanged (unless :meth:`invalidate` was called). Otherwise the
        fresh CSR is pulled and contract-checked; an unchanged pattern refreshes
        only the numeric operators over the cached ``P_l``, a changed one rebuilds.
        """
        if self._csr_provider is None:
            return

        built = self.levels is not None and self._cached_P is not None
        if built and not self._stale:
            if self.frozen:
                self.n_skipped += 1
                return  # reference-operator mode: keep the hierarchy
            if (
                self._revision_provider is not None
                and self._built_revision is not None
                and self._revision_provider() == self._built_revision
            ):
                self.n_skipped += 1
                return  # same operator as the current hierarchy: nothing to do
        revision = self._revision_provider() if self._revision_provider is not None else None

        A_fresh = self._as_csr(self._csr_provider())
        self._stale = False

        if not built or not self._pattern_matches(A_fresh):
            # First build or pattern change: the cached topology is invalid.
            self.setup(A_fresh)
            self._built_revision = revision
            return

        # Pattern unchanged -> refresh numbers over the FIXED symbolic topology.
        self._guard_contract(A_fresh)
        self._adopt_levels(self._refresh_numeric(A_fresh))
        self._built_revision = revision
        self.n_refreshes += 1

    def _adopt_levels(self, new_levels) -> None:
        """Install refreshed levels, in place when every level keeps its pattern.

        In place, the existing levels take the new numbers and the V-cycle re-reads
        them into its own fields; the new level objects never touch the device.
        Otherwise the old hierarchy is destroyed and ``new_levels`` replace it.
        """
        old = self.levels
        in_place = old is not None and len(old) == len(new_levels)
        in_place = in_place and all(
            o.same_pattern(n.A_csr) for o, n in zip(old, new_levels, strict=True)
        )
        if not in_place:
            self._release_hierarchy()
            self.levels = new_levels
            return
        for o, n in zip(old, new_levels, strict=True):
            o.update_values(n.A_csr)
        if self._vcycle is not None:
            if self._vcycle.can_refresh_numeric():
                self._vcycle.refresh_numeric()
            else:
                self._release_vcycle()

    def freeze(self) -> None:
        """Keep the current hierarchy across later :meth:`assemble` calls (built on the next one if absent)."""
        self.frozen = True

    def unfreeze(self) -> None:
        """Return to refreshing on :meth:`assemble` (revision-gated if a provider is set)."""
        self.frozen = False

    def invalidate(self) -> None:
        """Make the next :meth:`assemble` pull the operator even when frozen or at the same revision."""
        self._stale = True

    def _pattern_matches(self, A_csr) -> bool:
        """True iff the fingerprint of ``A_csr`` matches the cached topology."""
        return _csr_pattern_fingerprint(A_csr) == self._pattern_fp

    def _guard_contract(self, A_csr) -> None:
        """Raise ``ValueError`` unless the provider's CSR matches the cached shape, dtype and pattern.

        see lesson L041
        """
        import numpy as np

        fine = self.levels[0]
        expected_shape = (fine.ndof, fine.ndof)
        if tuple(A_csr.shape) != expected_shape:
            raise ValueError(
                "csr_provider returned an operator with shape "
                f"{tuple(A_csr.shape)}, but the cached topology expects "
                f"{expected_shape}.  A changed shape needs a full rebuild."
            )
        if np.dtype(A_csr.dtype) != np.dtype(np.float64):
            raise ValueError(
                "csr_provider must return a float64 CSR (the staged operators "
                f"are float64); got dtype {A_csr.dtype}."
            )
        A = A_csr.tocsr()
        A.sort_indices()
        if A.nnz != int(self._ref_indptr[-1]):
            raise ValueError(
                f"csr_provider returned nnz={A.nnz}, but the cached topology has "
                f"nnz={int(self._ref_indptr[-1])}.  A changed sparsity pattern "
                "needs a full rebuild."
            )
        # Exact pattern compare (rules out a fingerprint hash collision).
        if not (
            np.array_equal(np.asarray(A.indptr, dtype=np.int64), self._ref_indptr)
            and np.array_equal(np.asarray(A.indices, dtype=np.int64), self._ref_indices)
        ):
            raise ValueError(
                "csr_provider returned a CSR whose sparsity pattern differs from "
                "the cached topology despite a matching fingerprint.  A changed "
                "pattern needs a full rebuild."
            )

    def _refresh_numeric(self, A_fine_csr) -> list:
        """Recompute the numeric hierarchy over ``self._cached_P`` via the numeric backend."""
        return self._numeric_backend.refresh(A_fine_csr, self._cached_P, self.dtype)

    def _ensure_vcycle(self):
        """Build the symmetric V-cycle over ``self.levels`` lazily (pre = post = ``smoother_steps``)."""
        if self._vcycle is not None:
            return
        if self.levels is None:
            raise RuntimeError(
                "SmoothedAggregationAMGPreconditioner.apply called before setup(); "
                "build the hierarchy first (pass fine_operator or call setup())."
            )
        from .multigrid_vcycle import (
            MultigridVCyclePreconditioner,
            block_chebyshev_smoother_factory,
        )

        # Optional BSR view of the SAME fine operator (fine level only); refreshed in
        # place with the V-cycle, rebuilt with it otherwise.
        self._release_vcycle()  # a stale BSR view without a V-cycle
        bsr_fine = None
        if self.use_bsr_fine or self.use_block_smoother:
            if self.block_size <= 1:
                raise ValueError(
                    "use_bsr_fine / use_block_smoother requires block_size > 1 (a "
                    "BSR fine operator is the 3-D elasticity / vector format win; a "
                    "scalar operator has no block structure to exploit)."
                )
            from .bsr import BSR3Operator

            bsr_fine = BSR3Operator(
                self.levels[0].A_csr, block_size=self.block_size, dtype=self.dtype
            )
            self._bsr_fine = bsr_fine

        # Block-Jacobi Chebyshev on the fine level, point Chebyshev-Jacobi on coarse levels.
        smoother_factory = None
        if self.use_block_smoother:
            smoother_factory = block_chebyshev_smoother_factory(
                bsr_fine, degree=self.block_smoother_degree
            )

        self._vcycle = MultigridVCyclePreconditioner(
            self.levels,
            smoother_factory=smoother_factory,
            num_pre=self.smoother_steps,
            num_post=self.smoother_steps,
            selection=self.selection,
            bsr_fine=bsr_fine,
            # This preconditioner's apply layout: a vector layout indexes the caller's
            # ti.Vector.field directly.
            layout=self.layout,
            dtype=self.dtype,
        )
        self.n_vcycle_builds += 1

    @ti.kernel
    def _mask_into(self, out: ti.template(), src: ti.template(), sel: ti.template()):
        """``out[i] = sel[i] * src[i]`` (apply the fine-level selection)."""
        ti.loop_config(block_dim=256)
        for i in src:
            out[i] = sel[i] * src[i]

    @ti.kernel
    def _mask_inplace(self, v: ti.template(), sel: ti.template()):
        """``v[i] *= sel[i]`` (mask in place)."""
        ti.loop_config(block_dim=256)
        for i in v:
            v[i] = sel[i] * v[i]

    def apply(self, z, r):
        """``z = M^-1 r`` via one symmetric AMG V-cycle; ``r`` is never mutated.

        With a selection ``S`` the action is ``z = S .* V(S .* r)``: masking both
        sides keeps ``M^-1`` symmetric and SPD on the free subspace and leaves
        ``z = 0`` on constrained DOFs.
        """
        self._ensure_vcycle()
        if self.selection is None:
            self._vcycle.apply(z, r)
            return
        # Mask into owned scratch of this layout's kind, so r is never mutated.
        if getattr(self, "_r_masked", None) is None:
            if self.layout.kind == "vector":
                self._r_masked = ti.Vector.field(
                    self.layout.vec_dim, self.dtype, shape=self.layout.dims
                )
            else:
                self._r_masked = ti.field(self.dtype, shape=(self.levels[0].ndof,))
        self._mask_into(self._r_masked, r, self.selection)
        self._vcycle.apply(z, self._r_masked)
        self._mask_inplace(z, self.selection)


@ti.data_oriented
class LinearSolverBase(TwoPhasePartialsMixin):
    """Layout-aware Krylov base for scalar, vector or matrix unknowns on an ndim grid."""

    #: True only on a class whose every global reduction goes through :meth:`dot` /
    #: :meth:`norm2` (and so through ``self.reductions``). Read from the class itself, not
    #: inherited: a subclass that adds a reduction site must opt in again after routing it.
    ROUTES_DISTRIBUTED_REDUCTIONS = False

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode: str = "kahan",
        name: str = "LinearSolverBase",
        *,
        reductions: ReductionProvider | None = None,
    ):
        """
        Args:
            reduction_mode: ``"kahan"`` (default) writes per-partition partial sums in
                parallel and folds them with Kahan compensation on device;
                ``"pairwise"`` is a single-scalar ``ti.atomic_add`` (not pairwise
                summation), slower and less accurate on CPU, kept for A/B runs.
            reductions: how rank-local inner products become global ones
                (:mod:`tisolvers.utils.collective`); ``None`` is the serial identity.
                A provider with ``world_size() > 1`` is accepted only by solvers that
                route every reduction (``MINRESSolver``); the others raise
                ``DistributedReductionsUnsupported`` here, before allocating anything.

        Raises:
            DistributedReductionsUnsupported: ``reductions`` spans more than one rank and
                this solver class does not route its reductions.
        """
        self.reductions = resolve_reductions(
            reductions,
            solver=type(self).__name__,
            routed=bool(type(self).__dict__.get("ROUTES_DISTRIBUTED_REDUCTIONS", False)),
        )
        # Cached once: on one rank the provider is the identity and is never called, so
        # the serial path keeps its exact host traffic and results.
        self._distributed = self.reductions.world_size() > 1
        assert reduction_mode in ("pairwise", "kahan")
        self.layout = layout
        self._kind = layout.kind
        self._vdim = layout.vec_dim
        self._mdim = layout.mat_dim
        self.dtype = dtype
        self.name = name
        self.reduction_mode = reduction_mode
        self.builder = ti.FieldsBuilder()
        self._finalized = False
        self.fields = None

        self._A_apply: Callable[[ti.template(), ti.template()], None] | None = None
        self._A_apply_masked = None
        self._precond: PreconditionerBase | None = None

        # Reduction scalars: f64 even for f32 fields; ``self.dtype`` on Metal/Vulkan (no f64).
        self._reduce_dtype = resolve_reduce_dtype(self.dtype)
        self.dot_acc = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_dot_acc")
        self.dot_comp = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_dot_comp")

        self._total_elements = 1
        for d in self.layout.dims:
            self._total_elements *= d

        # Fused kernels keep the elementwise update fully parallel and scatter into
        # P partial accumulators folded afterwards (``utils.partials``); one lane
        # per fused scalar output (``_partials_lanes_needed``).
        self._init_partials(self.builder, lanes=self._partials_lanes_needed())

        self.builder.place(self.dot_acc, self.dot_comp)
        self.tmp, self.tmp2 = self.build_field("tmp"), self.build_field("tmp2")
        self.place_fields(self.tmp, self.tmp2)

        self.allocate_workspace()

    def finalize(self):
        if self.builder is not None and not getattr(self.builder, "finalized", False):
            self.fields = finalize_tree(self.builder)
        self._finalized = getattr(self.builder, "finalized", False)
        return self.fields

    def _ensure_open_builder(self):
        if self.builder is None or getattr(self.builder, "finalized", False):
            self.builder = ti.FieldsBuilder()
            self._finalized = False

    def build_field(self, name: str):
        k = self.layout.kind
        d = self.layout.vec_dim
        m = self.layout.mat_dim
        if k == "scalar":
            return ti.field(dtype=self.dtype, name=name)
        if k == "vector":
            return ti.Vector.field(d, dtype=self.dtype, name=name)
        return ti.Matrix.field(m, m, dtype=self.dtype, name=name)

    def place_fields(self, *fields):
        """Place grid fields on the solver's builder, one dense node each (see ``place_each``).

        Reopens a builder if the current one is finalized, so fields placed after
        :meth:`finalize` land in a new tree.
        """
        self._ensure_open_builder()
        place_each(self.builder, self.layout.axes(), self.layout.dims, fields)

    def build_and_place(self, *names):
        """Convenience: create fields with solver layout and place them. Returns list."""
        fs = [self.build_field(n) for n in names]
        self.place_fields(*fs)
        return fs

    def set_operator(
        self,
        A_apply: Callable[[ti.template(), ti.template()], None],
        *,
        masked_apply=None,
    ):
        self._A_apply = A_apply
        # Replace both: a new plain callback must not keep the previous masked one.
        self._A_apply_masked = masked_apply

    def set_preconditioner(self, precond: PreconditionerBase | None):
        self._precond = precond

    def allocate_workspace(self):
        pass

    def solve(self, b, x, rtol=1e-8, atol=1e-12, maxiter=500):
        raise NotImplementedError

    def apply_A(self, y, x):
        assert self._A_apply is not None, "Operator not set"
        self._A_apply(y, x)

    def apply_precond(self, z, r):
        if self._precond is None:
            self.copy(z, r)
        else:
            self._precond.apply(z, r)

    @ti.kernel
    def _assign(self, y: ti.template(), x: ti.template()):
        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            y[I] = x[I]

    def copy(self, y, x):
        self._assign(y, x)

    @ti.kernel
    def _axpy(self, y: ti.template(), a: float, x: ti.template()):
        # `a` must be a runtime float, not ti.template(): a template scalar recompiles per value.
        ti.loop_config(block_dim=256)
        for I in ti.grouped(y):
            y[I] += a * x[I]

    def axpy(self, y, a: float, x):
        self._axpy(y, a, x)

    @ti.kernel
    def _xpay(self, x: ti.template(), a: float, y: ti.template()):
        # Runtime float `a`: as a template it compiled one variant per call (122,843 in one run).
        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            x[I] = a * x[I] + y[I]

    def xpay(self, x, a: float, y):
        self._xpay(x, a, y)

    @ti.kernel
    def _update_x_r(
        self,
        x: ti.template(),
        r: ti.template(),
        alpha: float,
        p: ti.template(),
        Ap: ti.template(),
    ):
        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            x[I] += alpha * p[I]
            r[I] -= alpha * Ap[I]

    def update_x_r(self, x, r, alpha: float, p, Ap):
        self._update_x_r(x, r, alpha, p, Ap)

    def recompute_residual(self, r, b, x):
        self.apply_A(r, x)  # r = A x
        self._residual_from_Ax(r, b)  # r = b - A x

    @ti.kernel
    def _residual_from_Ax(self, r: ti.template(), b: ti.template()):
        ti.loop_config(block_dim=256)
        for I in ti.grouped(r):
            r[I] = b[I] - r[I]

    @ti.kernel
    def _update_x_r_and_r2_atomic(
        self,
        x: ti.template(),
        r: ti.template(),
        alpha: float,
        p: ti.template(),
        Ap: ti.template(),
        out_r2: ti.template(),
    ):
        """Fused update with ||r||^2 into ONE scalar via atomics (``"pairwise"`` only).

        Anti-scales on CPU: every thread contends for one cache line.
        """
        out_r2[None] = 0.0
        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            x[I] += alpha * p[I]
            r[I] -= alpha * Ap[I]

            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = r[I] * r[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    s += r[I][k] * r[I][k]
            else:
                for p_ in ti.static(range(self._mdim)):
                    for q_ in ti.static(range(self._mdim)):
                        s += r[I][p_, q_] * r[I][p_, q_]

            ti.atomic_add(out_r2[None], s)

    @ti.kernel
    def _update_x_r_and_r2_partials(
        self,
        x: ti.template(),
        r: ti.template(),
        alpha: float,
        p: ti.template(),
        Ap: ti.template(),
    ):
        """Fused update, ||r||^2 scattered into partials lane 0 (folded by :meth:`_reduce_lane`).

        Each slot is a plain chain of length ``n/P``, so the error is
        ``O((n/P + P) eps)``; atomic order inside a slot is nondeterministic.
        """
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            x[I] += alpha * p[I]
            r[I] -= alpha * Ap[I]

            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = r[I] * r[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    s += r[I][k] * r[I][k]
            else:
                for p_ in ti.static(range(self._mdim)):
                    for q_ in ti.static(range(self._mdim)):
                        s += r[I][p_, q_] * r[I][p_, q_]

            ti.atomic_add(self.acc_partials[0, self._partial_slot(self._lin_index(I))], s)

    def _update_x_r_and_r2(self, x, r, alpha: float, p, Ap, out_r2):
        """``x += alpha*p``; ``r -= alpha*Ap``; ``out_r2[None] = ||r||^2``."""
        if self.reduction_mode == "pairwise":
            self._update_x_r_and_r2_atomic(x, r, alpha, p, Ap, out_r2)
        else:
            self._update_x_r_and_r2_partials(x, r, alpha, p, Ap)
            self._reduce_lane(out_r2, self.dot_comp, 0)

    @ti.kernel
    def _dot_pairwise(self, out: ti.template(), x: ti.template(), y: ti.template()):
        out[None] = 0.0
        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = x[I] * y[I]
            elif ti.static(self._kind == "vector"):
                for p in ti.static(range(self._vdim)):
                    s += x[I][p] * y[I][p]
            else:  # matrix, Frobenius inner product
                for p in ti.static(range(self._mdim)):
                    for q in ti.static(range(self._mdim)):
                        s += x[I][p, q] * y[I][p, q]
            ti.atomic_add(out[None], s)

    def dot(self, x, y, _label: str = "") -> float:
        """Global ``x:y`` (Frobenius for matrix unknowns), the same float on every rank.

        The local sum over this rank's entries is read back from ``dot_acc``; with more
        than one rank it then goes through ``self.reductions.sum_floats``.
        """
        if _DOT_TRACE:
            _t0 = time.perf_counter()
        self._dot_to_acc(x, y)
        if _DOT_TRACE:
            _record_dot(self.name, _label or "dot", time.perf_counter() - _t0)  # type: ignore[possibly-undefined]
        if self._distributed:
            # Local partial sum in the reduce dtype, summed over the ranks in float64.
            return self.reductions.sum_floats((float(self.dot_acc[None]),))[0]
        return float(self.dot_acc[None])

    def _dot_to_acc(self, x, y) -> None:
        """Reduce ``x:y`` into the device scalar without reading it back."""
        if self.reduction_mode == "pairwise":
            self._dot_pairwise(self.dot_acc, x, y)
        else:
            self._dot_two_phase(self.dot_acc, x, y)

    def norm2(self, x, _label: str = "") -> float:
        """Global ``||x||``: the square root of the reduced :meth:`dot`."""
        return self.dot(x, x, _label=_label or "norm2") ** 0.5

    # The finite test is the IEEE exponent-bit ``finite_as``: under fast math
    # LLVM may fold ``r2 == r2`` (and the ordered ``r2 >= 0.0``) as if NaN
    # could not occur, which accepted a NaN residual.
    @ti.kernel
    def _stopping_from_dot_f32(self, threshold: ti.f32, inputs_valid: ti.i32) -> ti.i32:
        accepted = 0
        r2 = ti.cast(self.dot_acc[None], ti.f32)
        if inputs_valid == 1 and finite_as(r2, ti.f32) and r2 >= 0.0 and ti.sqrt(r2) <= threshold:
            accepted = 1
        return accepted

    @ti.kernel
    def _stopping_from_dot_f64(self, threshold: ti.f64, inputs_valid: ti.i32) -> ti.i32:
        accepted = 0
        r2 = ti.cast(self.dot_acc[None], ti.f64)
        if inputs_valid == 1 and finite_as(r2, ti.f64) and r2 >= 0.0 and ti.sqrt(r2) <= threshold:
            accepted = 1
        return accepted

    def norm2_and_stopping(
        self,
        x,
        r0_norm: float,
        b_norm: float,
        rtol: float,
        atol: float,
        *,
        _label: str = "verified_norm2",
    ) -> tuple[float, bool]:
        """Reduce ``||x||`` and take the finite stopping decision on device.

        Invalid references or tolerances reject. see lesson L316
        """
        values = (r0_norm, b_norm, rtol, atol)
        inputs_valid = int(
            all(math.isfinite(float(v)) for v in values)
            and float(r0_norm) >= 0.0
            and float(b_norm) >= 0.0
            and float(rtol) >= 0.0
            and float(atol) >= 0.0
        )
        threshold = 0.0
        if inputs_valid:
            threshold, _ = self.stopping_threshold(r0_norm, b_norm, rtol, atol)
            inputs_valid = int(math.isfinite(threshold) and threshold >= 0.0)

        if _DOT_TRACE:
            _t0 = time.perf_counter()
        self._dot_to_acc(x, x)
        if _DOT_TRACE:
            _record_dot(self.name, _label, time.perf_counter() - _t0)  # type: ignore[possibly-undefined]
        if self._distributed:
            # The device decision below must read the global value on every rank.
            self.dot_acc[None] = self.reductions.sum_floats((float(self.dot_acc[None]),))[0]

        if self._reduce_dtype == ti.f32:
            accepted = bool(self._stopping_from_dot_f32(threshold, inputs_valid))
        else:
            accepted = bool(self._stopping_from_dot_f64(threshold, inputs_valid))
        r2 = float(self.dot_acc[None])
        if math.isnan(r2) or r2 < 0.0:
            return float("nan"), False
        return math.sqrt(r2), accepted

    @ti.kernel
    def _zero_field(self, f: ti.template()):
        ti.loop_config(block_dim=256)
        for I in ti.grouped(f):
            f[I] = f[I] * 0.0

    def zero_fields(self, *fs):
        for f in fs:
            self._zero_field(f)

    def _begin_gmres_diagnostics(self) -> None:
        """Reset the per-call GMRES work ledger used by coupled-run evidence."""
        self.last_solve_diagnostics = {
            "arnoldi_operator_applications": 0,
            "true_residual_verification_applications": 0,
            "estimated_pass_true_fail_events": 0,
            "residual_replacement_restarts": 0,
            "singular_pivot_rejections": 0,
            "initial_true_residual": float("nan"),
            "final_true_residual": float("nan"),
            "acceptance_threshold": float("nan"),
            "info": -1,
            "iterations": 0,
        }

    def _count_gmres_work(self, key: str) -> None:
        self.last_solve_diagnostics[key] = int(self.last_solve_diagnostics[key]) + 1

    def _finish_gmres(
        self,
        info: int,
        iterations: int,
        true_residual: float,
    ) -> tuple[int, int, float]:
        """Finalize the GMRES work ledger without changing the solve API."""
        self.last_solve_diagnostics.update(
            {
                "final_true_residual": float(true_residual),
                "info": int(info),
                "iterations": int(iterations),
            }
        )
        return int(info), int(iterations), float(true_residual)

    @staticmethod
    def stopping_threshold(
        r0_norm: float,
        b_norm: float,
        rtol: float,
        atol: float,
    ) -> tuple[float, float]:
        """``(max(atol, rtol * scale), scale)`` with ``scale = max(r0_norm, b_norm)``.

        No unit floor: norms carry the operator's units, so an absolute floor goes in
        ``atol``. see lesson L302
        """
        relative_scale = max(float(r0_norm), float(b_norm))
        return max(float(atol), float(rtol) * relative_scale), relative_scale

    @staticmethod
    def stopping(res_norm: float, r0_norm: float, b_norm: float, rtol: float, atol: float) -> bool:
        values = (res_norm, r0_norm, b_norm, rtol, atol)
        if not all(math.isfinite(float(v)) for v in values):
            return False
        if res_norm < 0.0 or r0_norm < 0.0 or b_norm < 0.0 or rtol < 0.0 or atol < 0.0:
            return False
        thresh, _ = LinearSolverBase.stopping_threshold(r0_norm, b_norm, rtol, atol)
        if not math.isfinite(thresh) or thresh < 0.0:
            return False
        return res_norm <= thresh

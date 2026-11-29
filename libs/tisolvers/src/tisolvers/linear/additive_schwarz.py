"""Overlapping-block additive Schwarz preconditioner on structured grids.

Entry points: :class:`AdditiveSchwarzPreconditioner`, :class:`AdditiveSchwarzPartition`.
``apply(z, r)`` = extract -> local solve -> scatter on padded 4-axis local buffers
``(num_blocks, n0, n1, n2)``, in ``'weighted'`` (partition of unity) or ``'restricted'`` mode.
"""

from dataclasses import dataclass

import numpy as np
import taichi as ti

from .base import LayoutSpec, PreconditionerBase


@dataclass(frozen=True)
class AdditiveSchwarzPartition:
    """Packed graph partition (CSR offsets of length ``num_subdomains + 1``).

    ``core_indices`` lists each owned node exactly once; ``patch_indices`` holds
    each subdomain's overlap-expanded patch. Indices are global node ids.
    """

    core_offsets: np.ndarray
    core_indices: np.ndarray
    patch_offsets: np.ndarray
    patch_indices: np.ndarray
    num_subdomains: int
    num_nodes: int

    def __post_init__(self) -> None:
        core_offsets = _as_i32_1d(self.core_offsets, "core_offsets")
        core_indices = _as_i32_1d(self.core_indices, "core_indices")
        patch_offsets = _as_i32_1d(self.patch_offsets, "patch_offsets")
        patch_indices = _as_i32_1d(self.patch_indices, "patch_indices")

        if self.num_subdomains <= 0:
            raise ValueError("num_subdomains must be > 0")
        if self.num_nodes <= 0:
            raise ValueError("num_nodes must be > 0")
        expected_offsets = self.num_subdomains + 1
        if len(core_offsets) != expected_offsets:
            raise ValueError("core_offsets length must equal num_subdomains + 1")
        if len(patch_offsets) != expected_offsets:
            raise ValueError("patch_offsets length must equal num_subdomains + 1")
        _validate_offsets(core_offsets, len(core_indices), "core_offsets")
        _validate_offsets(patch_offsets, len(patch_indices), "patch_offsets")
        _validate_node_indices(core_indices, self.num_nodes, "core_indices")
        _validate_node_indices(patch_indices, self.num_nodes, "patch_indices")
        if len(np.unique(core_indices)) != len(core_indices):
            raise ValueError("core_indices must not contain duplicates")

        object.__setattr__(self, "core_offsets", core_offsets)
        object.__setattr__(self, "core_indices", core_indices)
        object.__setattr__(self, "patch_offsets", patch_offsets)
        object.__setattr__(self, "patch_indices", patch_indices)

    def core_nodes(self, subdomain: int) -> np.ndarray:
        """Return the core node slice for ``subdomain``."""
        self._validate_subdomain(subdomain)
        start, end = self.core_offsets[subdomain : subdomain + 2]
        return self.core_indices[start:end]

    def patch_nodes(self, subdomain: int) -> np.ndarray:
        """Return the overlap patch node slice for ``subdomain``."""
        self._validate_subdomain(subdomain)
        start, end = self.patch_offsets[subdomain : subdomain + 2]
        return self.patch_indices[start:end]

    def overlap_counts(self) -> np.ndarray:
        """Count how many graph patches include each node."""
        counts = np.zeros(self.num_nodes, dtype=np.int32)
        for subdomain in range(self.num_subdomains):
            np.add.at(counts, self.patch_nodes(subdomain), 1)
        return counts

    def overlap_weights(self) -> np.ndarray:
        """Partition-of-unity weights ``1 / overlap_count``; 0 on nodes in no patch."""
        counts = self.overlap_counts()
        weights = np.zeros(self.num_nodes, dtype=np.float64)
        covered = counts > 0
        weights[covered] = 1.0 / counts[covered].astype(np.float64)
        return weights

    def _validate_subdomain(self, subdomain: int) -> None:
        if not 0 <= subdomain < self.num_subdomains:
            raise IndexError(f"subdomain must be in [0, {self.num_subdomains}); got {subdomain}")


def _as_i32_1d(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.int32)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    return arr


def _validate_offsets(offsets: np.ndarray, data_len: int, name: str) -> None:
    if offsets[0] != 0:
        raise ValueError(f"{name}[0] must be 0")
    if offsets[-1] != data_len:
        raise ValueError(f"{name}[-1] must equal data length {data_len}")
    if np.any(np.diff(offsets) < 0):
        raise ValueError(f"{name} must be nondecreasing")


def _validate_node_indices(indices: np.ndarray, num_nodes: int, name: str) -> None:
    if len(indices) == 0:
        raise ValueError(f"{name} must not be empty")
    if np.any(indices < 0) or np.any(indices >= num_nodes):
        raise ValueError(f"{name} entries must be in [0, {num_nodes})")


def _field_component_count(field) -> int:
    """Component count of a Taichi field (1 for scalar fields)."""
    return int(getattr(field, "n", 1))


def _default_eps_for_dtype(ti_type) -> float:
    """Diagonal-clamp epsilon for the dtype."""
    if ti_type is ti.f32:
        return 1.0e-6
    return 1.0e-12


@ti.data_oriented
class AdditiveSchwarzPreconditioner(PreconditionerBase):
    """Overlapping-block additive Schwarz preconditioner (rectangular blocks).

    Keyword Args:
        overlap: per-axis overlap half-width (``int`` broadcasts), ``<= block_shape // 2``.
        mode: ``'weighted'`` (partition-of-unity sum) or ``'restricted'`` (core stores).
        local_solver: ``'identity'``, ``'diagonal'``, ``'jacobi'`` / ``'symmetric_jacobi'``
            (scalar ``D^-1``), ``'block_diagonal'`` (vector, inverse nodal blocks) or
            ``'python_jacobi_debug'`` (callback Jacobi, diagnostics only).
        eps: diagonal clamp; defaults to 1e-12 for f64, 1e-6 for f32.
    """

    def __init__(
        self,
        layout: LayoutSpec,
        block_shape: tuple[int, ...],
        overlap: tuple[int, ...] | int = 1,
        *,
        mode: str = "weighted",
        local_solver: str = "identity",
        local_sweeps: int = 2,
        omega: float = 0.8,
        eps: float | None = None,
        ti_type=ti.f64,
        partition: AdditiveSchwarzPartition | None = None,
    ) -> None:
        if layout.ndim not in {1, 2, 3}:
            raise ValueError(f"layout.ndim must be 1, 2, or 3; got {layout.ndim!r}")

        if len(block_shape) != layout.ndim:
            raise ValueError(
                f"len(block_shape) must equal layout.ndim ({layout.ndim}); "
                f"got len(block_shape)={len(block_shape)}"
            )
        for d, bs in enumerate(block_shape):
            if bs <= 0:
                raise ValueError(f"block_shape[{d}] must be > 0; got {bs!r}")

        if isinstance(overlap, int):
            overlap = (overlap,) * layout.ndim
        if len(overlap) != layout.ndim:
            raise ValueError(
                f"len(overlap) must equal layout.ndim ({layout.ndim}); "
                f"got len(overlap)={len(overlap)}"
            )
        for d, ov in enumerate(overlap):
            if ov < 0:
                raise ValueError(f"overlap[{d}] must be >= 0; got {ov!r}")
            half = block_shape[d] // 2
            if ov > half:
                raise ValueError(
                    f"overlap[{d}] must be <= block_shape[{d}]//2 ({half}); got {ov!r}"
                )
        overlap = tuple(overlap)

        if mode not in {"weighted", "restricted"}:
            raise ValueError(f"mode must be 'weighted' or 'restricted'; got {mode!r}")
        if local_solver not in {
            "identity",
            "diagonal",
            "jacobi",
            "block_diagonal",
            "symmetric_jacobi",
            "python_jacobi_debug",
        }:
            raise ValueError(
                "local_solver must be 'identity', 'diagonal', 'jacobi', "
                f"'block_diagonal', 'symmetric_jacobi', or 'python_jacobi_debug'; got {local_solver!r}"
            )

        self.layout = layout
        self.block_shape = block_shape
        self.overlap = overlap
        self.mode = mode
        self.local_solver = local_solver
        self.local_sweeps = local_sweeps
        self.omega = omega
        self.ti_type = ti_type
        self.eps = _default_eps_for_dtype(ti_type) if eps is None else float(eps)
        self._eps_defaulted = eps is None
        self.apply_count = 0
        self.assemble_count = 0
        self._assembled = local_solver != "block_diagonal"
        self._needs_rebuild = local_solver == "block_diagonal"
        self.partition = partition
        if partition is not None:
            expected_nodes = int(np.prod(layout.dims))
            if partition.num_nodes != expected_nodes:
                raise ValueError(
                    f"partition.num_nodes ({partition.num_nodes}) must match "
                    f"prod(layout.dims) ({expected_nodes})"
                )

        self.diagonal_global = None

        # Per-node vec_dim x vec_dim INVERSE blocks for local_solver='block_diagonal'.
        self.block_diagonal_global = None

        self._local_operator_callback = None

        self._build_partition_metadata()
        self._allocate_metadata_fields()
        self._build_overlap_fields()
        if self.partition is not None:
            self._allocate_graph_partition_fields(self.partition)
        self._allocate_local_buffers()

    def _allocate_graph_partition_fields(self, partition: AdditiveSchwarzPartition) -> None:
        """Upload the packed graph partition to device fields."""
        self.graph_core_offsets = ti.field(ti.i32, shape=partition.core_offsets.shape)
        self.graph_core_indices = ti.field(ti.i32, shape=partition.core_indices.shape)
        self.graph_patch_offsets = ti.field(ti.i32, shape=partition.patch_offsets.shape)
        self.graph_patch_indices = ti.field(ti.i32, shape=partition.patch_indices.shape)
        self.graph_overlap_count = ti.field(ti.i32, shape=(partition.num_nodes,))
        self.graph_overlap_weight = ti.field(self.ti_type, shape=(partition.num_nodes,))

        self.graph_core_offsets.from_numpy(partition.core_offsets)
        self.graph_core_indices.from_numpy(partition.core_indices)
        self.graph_patch_offsets.from_numpy(partition.patch_offsets)
        self.graph_patch_indices.from_numpy(partition.patch_indices)
        self.graph_overlap_count.from_numpy(partition.overlap_counts())
        self.graph_overlap_weight.from_numpy(partition.overlap_weights().astype(np.float64))

    def _build_partition_metadata(self) -> None:
        """Rectangular partition metadata (row-major block order, exclusive ends).

        ``core = [b * block_shape, min(core_start + block_shape, dims))``,
        ``patch = core`` widened by ``overlap`` and clipped to ``[0, dims)``.
        """
        dims = self.layout.dims
        block_shape = self.block_shape
        overlap = self.overlap
        ndim = self.layout.ndim

        blocks_per_axis = tuple(
            (dims[d] + block_shape[d] - 1) // block_shape[d] for d in range(ndim)
        )
        num_blocks = 1
        for n in blocks_per_axis:
            num_blocks *= n

        core_start_py: list[tuple[int, ...]] = []
        core_end_py: list[tuple[int, ...]] = []
        patch_start_py: list[tuple[int, ...]] = []
        patch_end_py: list[tuple[int, ...]] = []

        for flat in range(num_blocks):
            multi = _unravel(flat, blocks_per_axis)
            cs = tuple(multi[d] * block_shape[d] for d in range(ndim))
            ce = tuple(min(cs[d] + block_shape[d], dims[d]) for d in range(ndim))
            ps = tuple(max(cs[d] - overlap[d], 0) for d in range(ndim))
            pe = tuple(min(ce[d] + overlap[d], dims[d]) for d in range(ndim))
            core_start_py.append(cs)
            core_end_py.append(ce)
            patch_start_py.append(ps)
            patch_end_py.append(pe)

        self.blocks_per_axis = blocks_per_axis
        self.num_blocks = num_blocks
        self.core_start_py = core_start_py
        self.core_end_py = core_end_py
        self.patch_start_py = patch_start_py
        self.patch_end_py = patch_end_py

    def _allocate_metadata_fields(self) -> None:
        """Upload metadata as ``(num_blocks, 3)`` i32 fields; unused axes are ``[0, 1)``."""
        n = self.num_blocks
        self.core_start = ti.field(ti.i32, shape=(n, 3))
        self.core_end = ti.field(ti.i32, shape=(n, 3))
        self.patch_start = ti.field(ti.i32, shape=(n, 3))
        self.patch_end = ti.field(ti.i32, shape=(n, 3))

        cs_np, ce_np, ps_np, pe_np = _pack_metadata_arrays(
            self.num_blocks,
            self.layout.ndim,
            self.core_start_py,
            self.core_end_py,
            self.patch_start_py,
            self.patch_end_py,
        )
        self.core_start.from_numpy(cs_np)
        self.core_end.from_numpy(ce_np)
        self.patch_start.from_numpy(ps_np)
        self.patch_end.from_numpy(pe_np)

    def _build_overlap_fields(self) -> None:
        """Global ``overlap_count`` and ``overlap_weight = 1 / max(count, 1)`` over ``layout.dims``."""
        self.overlap_count = ti.field(ti.i32, shape=self.layout.dims)
        self.overlap_weight = ti.field(self.ti_type, shape=self.layout.dims)
        self._zero_overlap_count()
        self._accumulate_overlap_count()
        self._compute_overlap_weight()

    @ti.kernel
    def _zero_overlap_count(self):
        for I in ti.grouped(self.overlap_count):
            self.overlap_count[I] = 0

    @ti.kernel
    def _accumulate_overlap_count(self):
        # Parallel over blocks; atomic_add resolves nodes shared by overlapping patches.
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.patch_start[b, 0], self.patch_end[b, 0]):
                    ti.atomic_add(self.overlap_count[d0], 1)
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                ):
                    ti.atomic_add(self.overlap_count[d0, d1], 1)
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                    (self.patch_start[b, 2], self.patch_end[b, 2]),
                ):
                    ti.atomic_add(self.overlap_count[d0, d1, d2], 1)

    @ti.kernel
    def _compute_overlap_weight(self):
        for I in ti.grouped(self.overlap_weight):
            c = ti.max(self.overlap_count[I], 1)
            self.overlap_weight[I] = 1.0 / c

    def _allocate_local_buffers(self) -> None:
        """Allocate padded local buffers ``(num_blocks, n0, n1, n2)``, ``n_d = min(block + 2*overlap, dims)``.

        Inactive trailing axes have size 1, so one shape serves 1D/2D/3D.
        """
        dims = self.layout.dims
        block_shape = self.block_shape
        overlap = self.overlap
        ndim = self.layout.ndim

        max_patch_shape = tuple(min(block_shape[d] + 2 * overlap[d], dims[d]) for d in range(ndim))
        self.max_patch_shape = max_patch_shape

        n0 = max_patch_shape[0] if ndim >= 1 else 1
        n1 = max_patch_shape[1] if ndim >= 2 else 1
        n2 = max_patch_shape[2] if ndim >= 3 else 1

        buf_shape = (self.num_blocks, n0, n1, n2)
        self.local_r = ti.field(self.ti_type, shape=buf_shape)
        self.local_u = ti.field(self.ti_type, shape=buf_shape)
        self.local_tmp = ti.field(self.ti_type, shape=buf_shape)
        self.local_Au = ti.field(self.ti_type, shape=buf_shape)

        # Vector layouts get vec_dim local buffers; Jacobi is scalar-only.
        if self.layout.kind == "vector":
            vec_dim = self.layout.vec_dim
            self.local_r_vec = ti.Vector.field(vec_dim, self.ti_type, shape=buf_shape)
            self.local_u_vec = ti.Vector.field(vec_dim, self.ti_type, shape=buf_shape)

    def has_metric(self) -> bool:
        """False: no metric action."""
        return False

    def is_symmetric(self) -> bool:
        """True iff ``M^-1`` is symmetric: weighted mode with a symmetric local solver.

        Restricted AS is reported nonsymmetric (use GMRES / BiCGSTAB); the Python
        callback debug path is never advertised as symmetric.
        """
        return self.mode == "weighted" and self.local_solver in {
            "identity",
            "diagonal",
            "block_diagonal",
            "symmetric_jacobi",
            "jacobi",
        }

    def set_diagonal(self, diag_field: ti.template()) -> None:
        """Hold (not copy) the global diagonal used by the diagonal / Jacobi local solvers.

        Raises:
            ValueError: shape or component count does not match the layout.
        """
        if tuple(diag_field.shape) != tuple(self.layout.dims):
            raise ValueError(
                f"diag_field.shape ({tuple(diag_field.shape)}) must match "
                f"layout.dims ({tuple(self.layout.dims)})"
            )

        ncomp = _field_component_count(diag_field)
        if self.layout.kind == "scalar" and ncomp != 1:
            raise ValueError("scalar AS requires scalar diagonal field")
        if self.layout.kind == "vector" and ncomp != self.layout.vec_dim:
            raise ValueError(
                f"vector AS requires diagonal vec_dim={self.layout.vec_dim}; got {ncomp}"
            )
        self.diagonal_global = diag_field
        self.mark_needs_rebuild()

    def set_block_diagonal(self, block_diag_field: ti.template()) -> None:
        """Hold per-node INVERSE ``vec_dim x vec_dim`` blocks for ``local_solver='block_diagonal'``.

        Same semantics as :class:`BlockJacobiPreconditioner`'s post-``assemble`` buffer.
        """
        if self.layout.kind != "vector":
            raise ValueError("block_diagonal AS requires vector layout")
        if tuple(block_diag_field.shape) != tuple(self.layout.dims):
            raise ValueError(
                f"block_diag_field.shape ({tuple(block_diag_field.shape)}) must match "
                f"layout.dims ({tuple(self.layout.dims)})"
            )

        rows = int(getattr(block_diag_field, "n", 1))
        cols = int(getattr(block_diag_field, "m", 1))
        if rows != self.layout.vec_dim or cols != self.layout.vec_dim:
            raise ValueError(
                "block_diagonal AS requires block matrix shape "
                f"({self.layout.vec_dim}, {self.layout.vec_dim}); got ({rows}, {cols})"
            )
        self.block_diagonal_global = block_diag_field
        self._assembled = False
        self.mark_needs_rebuild()

    def mark_needs_rebuild(self) -> None:
        """Mark numeric local AS state stale after tangent/diagonal data changes."""
        self._needs_rebuild = True

    def assemble(self) -> None:
        """Validate the registered diagonal/block/callback references and clear the stale flag."""
        if (
            self.local_solver in {"diagonal", "jacobi", "symmetric_jacobi", "python_jacobi_debug"}
            and self.diagonal_global is None
        ):
            raise RuntimeError(
                "AdditiveSchwarzPreconditioner.assemble requires set_diagonal(diag_field) "
                f"before local_solver={self.local_solver!r}."
            )
        if self.local_solver == "block_diagonal" and self.block_diagonal_global is None:
            raise RuntimeError(
                "AdditiveSchwarzPreconditioner.assemble requires "
                "set_block_diagonal(block_diag_field) before block_diagonal apply."
            )
        if self.local_solver == "python_jacobi_debug" and self._local_operator_callback is None:
            raise RuntimeError(
                "AdditiveSchwarzPreconditioner.assemble requires "
                "set_local_operator(callback) for python_jacobi_debug."
            )
        self.assemble_count += 1
        self._assembled = True
        self._needs_rebuild = False

    def diagnostics(self) -> dict[str, object]:
        """Return lightweight AS counters and rebuild state."""
        return {
            "apply_count": self.apply_count,
            "assemble_count": self.assemble_count,
            "num_subdomains": self.num_blocks,
            "mode": self.mode,
            "local_solver": self.local_solver,
            "assembled": self._assembled,
            "needs_rebuild": self._needs_rebuild,
            "eps": self.eps,
        }

    def set_local_operator(self, callback) -> None:
        """Register ``callback(s, local_u, local_Au)`` for ``local_solver='python_jacobi_debug'``.

        It must write ``local_Au[s, ...] = A_local local_u[s, ...]`` over the actual
        patch extents (local index ``li = d - patch_start[s, 0]``) and not modify
        ``local_u``. Called once per sweep per block.
        """
        if not callable(callback):
            raise TypeError(
                f"set_local_operator: callback must be callable; got {type(callback).__name__}"
            )
        self._local_operator_callback = callback

    def apply_kernel_launch_count_upper_bound(self) -> int | None:
        """Kernel-launch bound per production apply, independent of ``num_blocks``.

        None for ``python_jacobi_debug`` (a Python loop over blocks).
        """
        if self.local_solver == "python_jacobi_debug":
            return None
        if self.layout.kind == "scalar":
            return 4
        if self.layout.kind == "vector":
            return 4
        return None

    def apply(self, z: ti.template(), r: ti.template()) -> None:
        """``z = sum_s R_s^T W_s B_s^-1 R_s r`` with a bounded number of kernel launches."""
        if self.layout.kind not in {"scalar", "vector"}:
            raise NotImplementedError(
                "AdditiveSchwarzPreconditioner.apply currently supports "
                f"layout.kind in {{'scalar', 'vector'}}; got {self.layout.kind!r}."
            )

        production_scalar_smoothers = {"jacobi", "symmetric_jacobi"}
        valid_solvers = {
            "identity",
            "diagonal",
            "jacobi",
            "block_diagonal",
            "symmetric_jacobi",
            "python_jacobi_debug",
        }
        if self.local_solver not in valid_solvers:
            raise NotImplementedError(
                "AdditiveSchwarzPreconditioner.apply currently supports "
                "local_solver in {'identity', 'diagonal', 'jacobi', 'block_diagonal', "
                f"'symmetric_jacobi', 'python_jacobi_debug'}}; got {self.local_solver!r}."
            )

        if (
            self.local_solver in {"diagonal", *production_scalar_smoothers}
            and self.diagonal_global is None
        ):
            raise RuntimeError(
                "AdditiveSchwarzPreconditioner.apply: local_solver='diagonal', "
                "'jacobi', or 'symmetric_jacobi' requires set_diagonal(diag_field) "
                "to be called first."
            )

        if self.local_solver == "block_diagonal":
            if self.layout.kind != "vector":
                raise NotImplementedError(
                    "AdditiveSchwarzPreconditioner.apply: local_solver='block_diagonal' "
                    f"requires vector layout; got layout.kind={self.layout.kind!r}."
                )
            if self.block_diagonal_global is None:
                raise RuntimeError(
                    "AdditiveSchwarzPreconditioner.apply: local_solver='block_diagonal' "
                    "requires set_block_diagonal(block_diag_field) to be called first."
                )
            if not self._assembled or self._needs_rebuild:
                raise RuntimeError(
                    "AdditiveSchwarzPreconditioner.apply: local_solver='block_diagonal' "
                    "requires assemble() after set_block_diagonal() or tangent rebuild."
                )

        if self.local_solver in production_scalar_smoothers and self.layout.kind != "scalar":
            raise NotImplementedError(
                "AdditiveSchwarzPreconditioner.apply: local_solver='jacobi' / "
                "'symmetric_jacobi' is scalar-only in v1; "
                f"got layout.kind={self.layout.kind!r}."
            )

        if self.local_solver == "python_jacobi_debug":
            if self.layout.kind != "scalar":
                raise NotImplementedError(
                    "AdditiveSchwarzPreconditioner.apply: "
                    "local_solver='python_jacobi_debug' is scalar-only; "
                    f"got layout.kind={self.layout.kind!r}."
                )
            if self._local_operator_callback is None:
                raise RuntimeError(
                    "AdditiveSchwarzPreconditioner.apply: "
                    "local_solver='python_jacobi_debug' requires "
                    "set_local_operator(callback) to be called first."
                )
            if self.diagonal_global is None:
                raise RuntimeError(
                    "AdditiveSchwarzPreconditioner.apply: "
                    "local_solver='python_jacobi_debug' requires "
                    "set_diagonal(diag_field) to be called first."
                )

        self.apply_count += 1

        if self.layout.kind == "scalar":
            self._zero_field(z)
            self._extract_scalar(r)
            if self.local_solver == "identity":
                self._local_solve_identity()
            elif self.local_solver == "diagonal":
                self._local_solve_scalar_diagonal(self.diagonal_global, self.eps)
            elif self.local_solver in production_scalar_smoothers:
                self._local_solve_scalar_symmetric_jacobi(self.diagonal_global, self.eps)
            else:
                self._local_solve_scalar_python_jacobi_debug(
                    self.diagonal_global, self.omega, self.eps
                )
            if self.mode == "weighted":
                self._scatter_scalar_weighted(z)
            else:
                self._scatter_scalar_restricted(z)
        else:
            self._zero_vector_field(z)
            self._extract_vector(r)
            if self.local_solver == "identity":
                self._local_solve_vector_identity()
            elif self.local_solver == "diagonal":
                self._local_solve_vector_diagonal(self.diagonal_global, self.eps)
            else:
                self._local_solve_vector_block_diagonal(self.block_diagonal_global)
            if self.mode == "weighted":
                self._scatter_vector_weighted(z)
            else:
                self._scatter_vector_restricted(z)

    @ti.kernel
    def _zero_field(self, z: ti.template()):
        for I in ti.grouped(z):
            z[I] = 0.0

    @ti.kernel
    def _extract_scalar(self, r: ti.template()):
        # Zero padded entries too, so nothing outside a patch leaks into the scatter.
        for I in ti.grouped(self.local_r):
            self.local_r[I] = 0.0
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.patch_start[b, 0], self.patch_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    self.local_r[b, li, 0, 0] = r[d0]
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    self.local_r[b, li, lj, 0] = r[d0, d1]
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                    (self.patch_start[b, 2], self.patch_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    self.local_r[b, li, lj, lk] = r[d0, d1, d2]

    @ti.kernel
    def _local_solve_identity(self):
        for I in ti.grouped(self.local_r):
            self.local_u[I] = self.local_r[I]

    @ti.kernel
    def _local_solve_scalar_diagonal(self, diag: ti.template(), eps: ti.f64):
        # Padded entries are left untouched; the scatters read actual extents only.
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.patch_start[b, 0], self.patch_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    self.local_u[b, li, 0, 0] = self.local_r[b, li, 0, 0] / ti.max(diag[d0], eps)
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    self.local_u[b, li, lj, 0] = self.local_r[b, li, lj, 0] / ti.max(
                        diag[d0, d1], eps
                    )
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                    (self.patch_start[b, 2], self.patch_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    self.local_u[b, li, lj, lk] = self.local_r[b, li, lj, lk] / ti.max(
                        diag[d0, d1, d2], eps
                    )

    @ti.kernel
    def _zero_local_u(self):
        """Zero ``local_u``: every Jacobi apply starts from ``u_0 = 0``."""
        for I in ti.grouped(self.local_u):
            self.local_u[I] = 0.0

    @ti.kernel
    def _zero_local_Au(self):
        """Zero ``local_Au`` so local buffers carry no state across applies."""
        for I in ti.grouped(self.local_Au):
            self.local_Au[I] = 0.0

    @ti.kernel
    def _jacobi_update_scalar(self, diag: ti.template(), omega: ti.f64, eps: ti.f64):
        """``local_tmp = local_u + omega (local_r - local_Au) / max(diag, eps)`` over patch extents."""
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.patch_start[b, 0], self.patch_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    d_clamped = ti.max(diag[d0], eps)
                    self.local_tmp[b, li, 0, 0] = (
                        self.local_u[b, li, 0, 0]
                        + omega
                        * (self.local_r[b, li, 0, 0] - self.local_Au[b, li, 0, 0])
                        / d_clamped
                    )
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    d_clamped = ti.max(diag[d0, d1], eps)
                    self.local_tmp[b, li, lj, 0] = (
                        self.local_u[b, li, lj, 0]
                        + omega
                        * (self.local_r[b, li, lj, 0] - self.local_Au[b, li, lj, 0])
                        / d_clamped
                    )
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                    (self.patch_start[b, 2], self.patch_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    d_clamped = ti.max(diag[d0, d1, d2], eps)
                    self.local_tmp[b, li, lj, lk] = (
                        self.local_u[b, li, lj, lk]
                        + omega
                        * (self.local_r[b, li, lj, lk] - self.local_Au[b, li, lj, lk])
                        / d_clamped
                    )

    @ti.kernel
    def _copy_local_tmp_to_u(self):
        """Copy ``local_tmp -> local_u`` over the padded buffer (padded entries stay zero)."""
        for I in ti.grouped(self.local_tmp):
            self.local_u[I] = self.local_tmp[I]

    def _local_solve_scalar_python_jacobi_debug(self, diag, omega: float, eps: float) -> None:
        """Debug Jacobi smoother: ``local_sweeps`` of callback ``A u`` per block, then one update.

        The sweep loop is Python-side because kernels cannot call Python callables.
        """
        self._zero_local_u()
        self._zero_local_Au()
        for _ in range(self.local_sweeps):
            for s in range(self.num_blocks):
                self._local_operator_callback(s, self.local_u, self.local_Au)
            self._jacobi_update_scalar(diag, omega, eps)
            self._copy_local_tmp_to_u()

    @ti.kernel
    def _scatter_scalar_weighted(self, z: ti.template()):
        # Iterates actual patch extents only; atomic_add resolves shared boundary nodes.
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.patch_start[b, 0], self.patch_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    ti.atomic_add(z[d0], self.overlap_weight[d0] * self.local_u[b, li, 0, 0])
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    ti.atomic_add(
                        z[d0, d1],
                        self.overlap_weight[d0, d1] * self.local_u[b, li, lj, 0],
                    )
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                    (self.patch_start[b, 2], self.patch_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    ti.atomic_add(
                        z[d0, d1, d2],
                        self.overlap_weight[d0, d1, d2] * self.local_u[b, li, lj, lk],
                    )

    # Vector kernels mirror the scalar pipeline; per-component loops and atomics keep
    # them backend-portable.

    @ti.kernel
    def _zero_vector_field(self, z: ti.template()):
        for I in ti.grouped(z):
            z[I] = 0.0

    @ti.kernel
    def _extract_vector(self, r: ti.template()):
        for I in ti.grouped(self.local_r_vec):
            self.local_r_vec[I] = 0.0
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.patch_start[b, 0], self.patch_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    self.local_r_vec[b, li, 0, 0] = r[d0]
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    self.local_r_vec[b, li, lj, 0] = r[d0, d1]
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                    (self.patch_start[b, 2], self.patch_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    self.local_r_vec[b, li, lj, lk] = r[d0, d1, d2]

    @ti.kernel
    def _local_solve_vector_identity(self):
        for I in ti.grouped(self.local_r_vec):
            self.local_u_vec[I] = self.local_r_vec[I]

    @ti.kernel
    def _local_solve_vector_diagonal(self, diag: ti.template(), eps: ti.f64):
        vec_dim = ti.static(self.layout.vec_dim)
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.patch_start[b, 0], self.patch_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    for c in ti.static(range(vec_dim)):
                        self.local_u_vec[b, li, 0, 0][c] = self.local_r_vec[b, li, 0, 0][
                            c
                        ] / ti.max(diag[d0][c], eps)
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    for c in ti.static(range(vec_dim)):
                        self.local_u_vec[b, li, lj, 0][c] = self.local_r_vec[b, li, lj, 0][
                            c
                        ] / ti.max(diag[d0, d1][c], eps)
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                    (self.patch_start[b, 2], self.patch_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    for c in ti.static(range(vec_dim)):
                        self.local_u_vec[b, li, lj, lk][c] = self.local_r_vec[b, li, lj, lk][
                            c
                        ] / ti.max(diag[d0, d1, d2][c], eps)

    def _local_solve_scalar_symmetric_jacobi(self, diag, eps: float) -> None:
        """Callback-free symmetric scalar Jacobi: the one-step diagonal action ``D^-1 r``."""
        self._local_solve_scalar_diagonal(diag, eps)

    @ti.kernel
    def _local_solve_vector_block_diagonal(self, block_inv: ti.template()):
        # ``block_inv`` holds INVERSE blocks (BlockJacobiPreconditioner.M after assemble()).
        vec_dim = ti.static(self.layout.vec_dim)
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.patch_start[b, 0], self.patch_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    rv = ti.Vector.zero(self.ti_type, vec_dim)
                    for c in ti.static(range(vec_dim)):
                        rv[c] = self.local_r_vec[b, li, 0, 0][c]
                    uv = block_inv[d0] @ rv
                    for c in ti.static(range(vec_dim)):
                        self.local_u_vec[b, li, 0, 0][c] = uv[c]
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    rv = ti.Vector.zero(self.ti_type, vec_dim)
                    for c in ti.static(range(vec_dim)):
                        rv[c] = self.local_r_vec[b, li, lj, 0][c]
                    uv = block_inv[d0, d1] @ rv
                    for c in ti.static(range(vec_dim)):
                        self.local_u_vec[b, li, lj, 0][c] = uv[c]
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                    (self.patch_start[b, 2], self.patch_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    rv = ti.Vector.zero(self.ti_type, vec_dim)
                    for c in ti.static(range(vec_dim)):
                        rv[c] = self.local_r_vec[b, li, lj, lk][c]
                    uv = block_inv[d0, d1, d2] @ rv
                    for c in ti.static(range(vec_dim)):
                        self.local_u_vec[b, li, lj, lk][c] = uv[c]

    @ti.kernel
    def _scatter_vector_weighted(self, z: ti.template()):
        vec_dim = ti.static(self.layout.vec_dim)
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.patch_start[b, 0], self.patch_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    w = self.overlap_weight[d0]
                    for c in ti.static(range(vec_dim)):
                        ti.atomic_add(z[d0][c], w * self.local_u_vec[b, li, 0, 0][c])
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    w = self.overlap_weight[d0, d1]
                    for c in ti.static(range(vec_dim)):
                        ti.atomic_add(z[d0, d1][c], w * self.local_u_vec[b, li, lj, 0][c])
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.patch_start[b, 0], self.patch_end[b, 0]),
                    (self.patch_start[b, 1], self.patch_end[b, 1]),
                    (self.patch_start[b, 2], self.patch_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    w = self.overlap_weight[d0, d1, d2]
                    for c in ti.static(range(vec_dim)):
                        ti.atomic_add(
                            z[d0, d1, d2][c],
                            w * self.local_u_vec[b, li, lj, lk][c],
                        )

    @ti.kernel
    def _scatter_vector_restricted(self, z: ti.template()):
        # Cores partition the domain: plain stores.
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.core_start[b, 0], self.core_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    z[d0] = self.local_u_vec[b, li, 0, 0]
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.core_start[b, 0], self.core_end[b, 0]),
                    (self.core_start[b, 1], self.core_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    z[d0, d1] = self.local_u_vec[b, li, lj, 0]
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.core_start[b, 0], self.core_end[b, 0]),
                    (self.core_start[b, 1], self.core_end[b, 1]),
                    (self.core_start[b, 2], self.core_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    z[d0, d1, d2] = self.local_u_vec[b, li, lj, lk]

    @ti.kernel
    def _scatter_scalar_restricted(self, z: ti.template()):
        # Cores partition the domain: plain stores. Local origin is patch_start, not core_start.
        for b in range(self.num_blocks):
            if ti.static(self.layout.ndim == 1):
                for d0 in range(self.core_start[b, 0], self.core_end[b, 0]):
                    li = d0 - self.patch_start[b, 0]
                    z[d0] = self.local_u[b, li, 0, 0]
            elif ti.static(self.layout.ndim == 2):
                for d0, d1 in ti.ndrange(
                    (self.core_start[b, 0], self.core_end[b, 0]),
                    (self.core_start[b, 1], self.core_end[b, 1]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    z[d0, d1] = self.local_u[b, li, lj, 0]
            else:
                for d0, d1, d2 in ti.ndrange(
                    (self.core_start[b, 0], self.core_end[b, 0]),
                    (self.core_start[b, 1], self.core_end[b, 1]),
                    (self.core_start[b, 2], self.core_end[b, 2]),
                ):
                    li = d0 - self.patch_start[b, 0]
                    lj = d1 - self.patch_start[b, 1]
                    lk = d2 - self.patch_start[b, 2]
                    z[d0, d1, d2] = self.local_u[b, li, lj, lk]


def _unravel(flat: int, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Row-major unravel, as ``numpy.unravel_index(flat, shape)``."""
    multi = [0] * len(shape)
    for d in range(len(shape) - 1, -1, -1):
        multi[d] = flat % shape[d]
        flat //= shape[d]
    return tuple(multi)


def _pack_metadata_arrays(
    num_blocks: int,
    ndim: int,
    core_start_py: list[tuple[int, ...]],
    core_end_py: list[tuple[int, ...]],
    patch_start_py: list[tuple[int, ...]],
    patch_end_py: list[tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack metadata into ``(num_blocks, 3)`` i32 arrays; unused axes are ``[0, 1)``."""
    cs = np.zeros((num_blocks, 3), dtype=np.int32)
    ce = np.ones((num_blocks, 3), dtype=np.int32)
    ps = np.zeros((num_blocks, 3), dtype=np.int32)
    pe = np.ones((num_blocks, 3), dtype=np.int32)
    for b in range(num_blocks):
        for d in range(ndim):
            cs[b, d] = core_start_py[b][d]
            ce[b, d] = core_end_py[b][d]
            ps[b, d] = patch_start_py[b][d]
            pe[b, d] = patch_end_py[b][d]
    return cs, ce, ps, pe

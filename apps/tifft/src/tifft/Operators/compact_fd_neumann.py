"""Compact FD gradient operator on a lattice subset with natural (no-flux) walls.

``(K_grad phi)_I = sum_{a,+-} W_s (phi_I - phi_J) / h_a^2`` with ``W_s = chi_I chi_J (q_I + q_J)/2``:
pointwise (per unit volume), SPSD, row sums zero, periodic wraps only active-to-active.
Isolated active voxels are rejected unless ``isolated_voxels="local_only"``.
"""

# no ``from __future__ import annotations``: Taichi kernels below.

from dataclasses import dataclass
from typing import Any

import numpy as np
import taichi as ti

__all__ = [
    "CompactFDNeumann",
    "CoverageReport",
    "build_compact_fd_neumann",
    "connected_components",
    "edge_masks",
]


@dataclass(frozen=True)
class CoverageReport:
    """Build-time coverage diagnostic of one subset channel."""

    n_active: int
    n_active_stencils: int  # each edge counted once
    n_isolated: int  # active voxels with no active edge
    isolated_flat_indices: tuple[int, ...]
    policy: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_active": self.n_active,
            "n_active_stencils": self.n_active_stencils,
            "n_isolated": self.n_isolated,
            "isolated_voxels": self.policy,
        }


def edge_masks(active: np.ndarray, periodic: tuple[bool, bool, bool]) -> list[np.ndarray]:
    """Per axis, mask of edges ``(I, I + e_a)`` with both ends active, stored at ``I``; wraps only on periodic axes."""
    act = np.asarray(active, dtype=bool)
    if act.ndim != 3:
        raise ValueError(f"active mask must be 3-D; got shape {act.shape}")
    masks = []
    for a in range(3):
        nxt = np.roll(act, -1, axis=a)
        m = act & nxt
        if not periodic[a]:
            idx = [slice(None)] * 3
            idx[a] = act.shape[a] - 1
            m[tuple(idx)] = False
        masks.append(m)
    return masks


def connected_components(active: np.ndarray, periodic: tuple[bool, bool, bool]) -> np.ndarray:
    """Label connected components over active edges (``int32``, ``-1`` on inactive voxels); host-side."""
    act = np.asarray(active, dtype=bool)
    n = act.size
    parent = np.arange(n, dtype=np.int64)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    flat = np.arange(n).reshape(act.shape)
    for a, m in enumerate(edge_masks(act, periodic)):
        src = flat[m]
        dst = np.roll(flat, -1, axis=a)[m]
        for i, j in zip(src.tolist(), dst.tolist(), strict=True):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    labels = np.full(n, -1, dtype=np.int32)
    roots = {}
    for i in flat[act].tolist():
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels[i] = roots[r]
    return labels.reshape(act.shape)


@ti.data_oriented
class CompactFDNeumann:
    """``y = K_grad x`` on the compact dof vector of one subset channel.

    ``voxel_to_dof`` maps a voxel to its compact dof or ``-1``; ``dof_to_flat`` is the inverse
    (C-order flat index); ``q`` is per-dof and refreshed once per stagger, never in a matvec.
    """

    def __init__(
        self,
        dims: tuple[int, int, int],
        spacing: tuple[float, float, float],
        periodic: tuple[bool, bool, bool],
        voxel_to_dof: Any,
        dof_to_flat: Any,
        q: Any,
        coverage: CoverageReport,
    ) -> None:
        self.dims = tuple(int(v) for v in dims)
        self.spacing = tuple(float(v) for v in spacing)
        self.periodic = tuple(bool(v) for v in periodic)
        self.voxel_to_dof = voxel_to_dof
        self.dof_to_flat = dof_to_flat
        self.q = q
        self.coverage = coverage
        self.ndof = int(dof_to_flat.shape[0])
        self._nx, self._ny, self._nz = self.dims
        self._inv_h2 = tuple(1.0 / (h * h) for h in self.spacing)
        self._per = tuple(1 if p else 0 for p in self.periodic)

    @ti.func
    def _neighbor_dof(self, i, j, k, a: ti.template(), step: ti.template()):
        """Compact dof of ``I + step e_a`` with periodic wrap, ``-1`` if inactive / off-grid."""
        n = ti.static(self.dims[a])
        c = ti.Vector([i, j, k])
        v = c[a] + step
        out = -1
        if v < 0 or v >= n:
            if ti.static(self._per[a] == 1):
                v = (v + n) % n
                c[a] = v
                out = self.voxel_to_dof[c[0], c[1], c[2]]
        else:
            c[a] = v
            out = self.voxel_to_dof[c[0], c[1], c[2]]
        return out

    @ti.kernel
    def apply(self, y: ti.template(), x: ti.template()):
        """``y[d] = sum_{a,+-} [dof_J >= 0] (q_d + q_J)/2 (x_d - x_J) / h_a^2``."""
        ny = ti.static(self._ny)
        nz = ti.static(self._nz)
        for d in range(self.ndof):
            f = self.dof_to_flat[d]
            i = f // (ny * nz)
            j = (f // nz) % ny
            k = f % nz
            acc = 0.0
            for a in ti.static(range(3)):
                for step in ti.static((-1, 1)):
                    dj = self._neighbor_dof(i, j, k, a, step)
                    if dj >= 0:
                        w = 0.5 * (self.q[d] + self.q[dj])
                        acc += w * (x[d] - x[dj]) * ti.static(self._inv_h2[a])
            y[d] = acc

    @ti.kernel
    def apply_add(self, y: ti.template(), x: ti.template()):
        """``y += K_grad x`` (same stencil; lets a caller accumulate onto a mass term)."""
        ny = ti.static(self._ny)
        nz = ti.static(self._nz)
        for d in range(self.ndof):
            f = self.dof_to_flat[d]
            i = f // (ny * nz)
            j = (f // nz) % ny
            k = f % nz
            acc = 0.0
            for a in ti.static(range(3)):
                for step in ti.static((-1, 1)):
                    dj = self._neighbor_dof(i, j, k, a, step)
                    if dj >= 0:
                        w = 0.5 * (self.q[d] + self.q[dj])
                        acc += w * (x[d] - x[dj]) * ti.static(self._inv_h2[a])
            y[d] += acc

    @ti.kernel
    def row_sum_bound(self) -> ti.f64:
        """Gershgorin bound ``max_d sum_{J~d} 2 <q>_s / h_a^2`` on ``lambda_max(K_grad)``."""
        ny = ti.static(self._ny)
        nz = ti.static(self._nz)
        bound = 0.0
        for d in range(self.ndof):
            f = self.dof_to_flat[d]
            i = f // (ny * nz)
            j = (f // nz) % ny
            k = f % nz
            acc = 0.0
            for a in ti.static(range(3)):
                for step in ti.static((-1, 1)):
                    dj = self._neighbor_dof(i, j, k, a, step)
                    if dj >= 0:
                        acc += (self.q[d] + self.q[dj]) * ti.static(self._inv_h2[a])
            ti.atomic_max(bound, acc)
        return bound

    def dense(self) -> np.ndarray:
        """Host assembly of ``K_grad`` ``(ndof, ndof)`` for tests."""
        ndof = self.ndof
        v2d = self.voxel_to_dof.to_numpy().reshape(-1)
        flat = self.dof_to_flat.to_numpy()
        q = self.q.to_numpy()
        nx, ny, nz = self.dims
        K = np.zeros((ndof, ndof), dtype=np.float64)
        for d in range(ndof):
            i, j, k = np.unravel_index(int(flat[d]), (nx, ny, nz))
            for a in range(3):
                for step in (-1, 1):
                    c = [i, j, k]
                    c[a] += step
                    if c[a] < 0 or c[a] >= self.dims[a]:
                        if not self.periodic[a]:
                            continue
                        c[a] %= self.dims[a]
                    dj = int(v2d[np.ravel_multi_index(tuple(c), (nx, ny, nz))])
                    if dj < 0:
                        continue
                    w = 0.5 * (q[d] + q[dj]) / self.spacing[a] ** 2
                    K[d, d] += w
                    K[d, dj] -= w
        return K


def build_compact_fd_neumann(
    active: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    periodic: tuple[bool, bool, bool] = (True, True, True),
    q: np.ndarray | float,
    isolated_voxels: str = "reject",
    dtype=ti.f64,
) -> CompactFDNeumann:
    """Build the operator and its dof map from a full-lattice active mask.

    ``q`` is per-dof (C-order over active voxels) or a scalar. Raises ``ValueError`` on an
    isolated active voxel unless ``isolated_voxels="local_only"``.
    """
    act = np.asarray(active, dtype=bool)
    if act.ndim != 3:
        raise ValueError(f"active mask must be 3-D; got shape {act.shape}")
    if isolated_voxels not in ("reject", "local_only"):
        raise ValueError(
            f"isolated_voxels must be 'reject' or 'local_only'; got {isolated_voxels!r}"
        )
    dims = tuple(int(v) for v in act.shape)
    flat_active = np.flatnonzero(act.reshape(-1)).astype(np.int32)
    ndof = int(flat_active.shape[0])
    if ndof == 0:
        raise ValueError("compact_fd_neumann: the active set is empty")
    masks = edge_masks(act, periodic)
    n_edges = int(sum(int(m.sum()) for m in masks))
    incident = np.zeros(dims, dtype=np.int32)
    for a, m in enumerate(masks):
        incident += m.astype(np.int32)
        incident += np.roll(m, 1, axis=a).astype(np.int32)
    isolated = act & (incident == 0)
    iso_flat = tuple(int(v) for v in np.flatnonzero(isolated.reshape(-1)))
    report = CoverageReport(
        n_active=ndof,
        n_active_stencils=n_edges,
        n_isolated=len(iso_flat),
        isolated_flat_indices=iso_flat,
        policy=isolated_voxels,
    )
    if report.n_isolated and isolated_voxels == "reject":
        raise ValueError(
            f"compact_fd_neumann: {report.n_isolated} active voxel(s) are incident to no "
            "active stencil (isolated); the gradient term vanishes there and the length "
            "scale is undefined. Set isolated_voxels='local_only' to run the local law "
            f"unregularized on them (flat indices {iso_flat[:8]}...)."
        )
    q_arr = np.broadcast_to(np.asarray(q, dtype=np.float64), (ndof,)).copy()
    if not np.all(np.isfinite(q_arr)) or np.any(q_arr < 0.0):
        raise ValueError("q must be finite and >= 0 per dof")
    v2d_np = np.full(act.size, -1, dtype=np.int32)
    v2d_np[flat_active] = np.arange(ndof, dtype=np.int32)
    voxel_to_dof = ti.field(ti.i32)
    dof_to_flat = ti.field(ti.i32)
    q_f = ti.field(dtype)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ijk, dims).place(voxel_to_dof)
    builder.dense(ti.i, ndof).place(dof_to_flat, q_f)
    builder.finalize()
    voxel_to_dof.from_numpy(v2d_np.reshape(dims))
    dof_to_flat.from_numpy(flat_active)
    q_f.from_numpy(q_arr.astype(np.float32 if dtype == ti.f32 else np.float64, copy=False))
    return CompactFDNeumann(dims, spacing, periodic, voxel_to_dof, dof_to_flat, q_f, report)

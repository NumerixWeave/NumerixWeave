"""Deflation coarse space on the percolated crack band (for :mod:`tisolvers.linear.deflation`).

The band is ``s < threshold <s>`` with ``s = tr(C_mandel)/6`` from the six-probe tangent;
its 6-connected periodic components are cut into ``aggregate``-edge tiles, each giving six
columns ``G[chi_t E_a]`` (projected, since ``A = G C G`` vanishes off ``range(G)``).
Iteration counts are not monotone in ``aggregate``: tune it on the real geometry.
"""

# No ``from __future__ import annotations``: kernels below take ``ti.template()`` arguments.

import numpy as np
import taichi as ti

from tifft.Sim_managers.wiring.strain_block import _MANDEL_AXES, _SQRT2, StrainBlockAssembly

# Same tr(C_mandel)/6 as the local scaling weight, so both agree on what "soft" means.
from tifft.Sim_managers.wiring.strain_scaling import _stiffness_scalar

# Label-sweep cap as a multiple of the largest grid dim; exhausting it only over-segments
# (extra tiles) and is reported as ``label_converged``.
LABEL_SWEEP_SLACK = 4


@ti.kernel
def _band_indicator(scalar: ti.template(), band: ti.template(), cut: float, count: ti.template()):
    """``band = 1`` where the voxel stiffness is below ``cut``, and its volume."""
    count[None] = 0.0
    for I in ti.grouped(band):
        inside = 1.0 if scalar[I] < cut else 0.0
        band[I] = inside
        count[None] += inside


@ti.kernel
def _seed_labels(band: ti.template(), label: ti.template(), ny: int, nz: int):
    """Every band voxel starts as its own component, named by its flat index."""
    for i, j, k in band:
        label[i, j, k] = (i * ny + j) * nz + k if band[i, j, k] > 0.5 else -1


@ti.kernel
def _propagate_labels(
    band: ti.template(), label: ti.template(), changed: ti.template(), nx: int, ny: int, nz: int
):
    """One min-propagation sweep over the 6-connected periodic neighbourhood.

    Labels only decrease, so racing on a partially updated neighbour changes the sweep count,
    not the fixed point.
    """
    for i, j, k in band:
        if band[i, j, k] > 0.5:
            best = label[i, j, k]
            for axis in ti.static(range(3)):
                for shift in ti.static((-1, 1)):
                    ii, jj, kk = i, j, k
                    if ti.static(axis == 0):
                        ii = (i + shift + nx) % nx
                    elif ti.static(axis == 1):
                        jj = (j + shift + ny) % ny
                    else:
                        kk = (k + shift + nz) % nz
                    if band[ii, jj, kk] > 0.5 and label[ii, jj, kk] < best:
                        best = label[ii, jj, kk]
            if best < label[i, j, k]:
                label[i, j, k] = best
                changed[None] = 1


@ti.data_oriented
class CrackBandCoarseSpace:
    """Fill a :class:`tisolvers.linear.CoarseSpace` from the band geometry.

    Args:
        threshold: ``s < threshold * <s>`` is the band; ``0 < threshold < 1``.
        aggregate: Tile edge in voxels.
        assemble_hook: Called after each six-probe sweep (cost accounting).

    :meth:`refresh` returns ``6 * tiles``, possibly fewer than the tiling gives: tiles are kept
    largest-first until the coarse space is full.
    """

    def __init__(self, sd, *, threshold: float, aggregate: int, assemble_hook=None):
        if not 0.0 < float(threshold) < 1.0:
            raise ValueError(
                f"the band threshold must satisfy 0 < threshold < 1; got {threshold!r}"
            )
        if int(aggregate) < 1:
            raise ValueError(f"the aggregate edge must be >= 1 voxel; got {aggregate!r}")
        self.sd = sd
        self.threshold = float(threshold)
        self.aggregate = int(aggregate)
        self.assembly = StrainBlockAssembly(sd, assemble_hook=assemble_hook)
        shape = tuple(int(n) for n in self.assembly.blocks.shape)
        if len(shape) != 3:
            raise ValueError(f"the crack-band coarse space needs a 3-D strain lattice; got {shape}")
        self.dims = shape
        self.scalar = ti.field(sd.default_fp, shape=shape)
        self.band = ti.field(sd.default_fp, shape=shape)
        self.label = ti.field(ti.i32, shape=shape)
        self.tag = ti.field(ti.i32, shape=shape)
        self.probe = ti.Matrix.field(3, 3, sd.default_fp, shape=shape)
        self._total = ti.field(ti.f64, shape=())
        self._count = ti.field(ti.f64, shape=())
        self._changed = ti.field(ti.i32, shape=())
        self.voxels = int(np.prod(shape))
        self.refreshes = 0
        self.last_report: dict | None = None

    @ti.kernel
    def _tile_probe(self, tile: int, i: ti.template(), j: ti.template(), scale: float):
        """``probe = chi_tile * E_a``; Mandel scaling makes a tile's six columns orthonormal
        pre-projection.
        """
        for I in ti.grouped(self.probe):
            self.probe[I] = ti.Matrix.zero(self.sd.default_fp, 3, 3)
            if self.tag[I] == tile:
                self.probe[I][i, j] = scale
                self.probe[I][j, i] = scale

    def _label_band(self) -> int:
        nx, ny, nz = self.dims
        _seed_labels(self.band, self.label, ny, nz)
        cap = LABEL_SWEEP_SLACK * max(self.dims)
        sweeps = 0
        for _ in range(cap):
            self._changed[None] = 0
            _propagate_labels(self.band, self.label, self._changed, nx, ny, nz)
            sweeps += 1
            # One host read per sweep: setup at the base linearization only, never per iteration.
            if int(self._changed[None]) == 0:
                break
        return sweeps

    def _tiles(self, max_columns: int):
        """Dense tile numbering on the host, largest tiles first (dense, deterministic,
        volume-ordered).
        """
        labels = self.label.to_numpy()
        inside = labels >= 0
        tag = np.full(self.dims, -1, dtype=np.int32)
        if not inside.any():
            self.tag.from_numpy(tag)
            return 0, 0, 0
        grid = np.indices(self.dims) // self.aggregate
        keys = np.stack([labels[inside], grid[0][inside], grid[1][inside], grid[2][inside]], axis=1)
        unique, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        budget = max(int(max_columns) // 6, 0)
        order = np.argsort(-counts, kind="stable")
        keep = order[:budget]
        rank = np.full(unique.shape[0], -1, dtype=np.int32)
        rank[keep] = np.arange(keep.size, dtype=np.int32)
        tag[inside] = rank[inverse.reshape(-1)]
        self.tag.from_numpy(np.ascontiguousarray(tag))
        return int(keep.size), int(unique.shape[0]), int(counts.max())

    def refresh(self, coarse) -> int:
        """Write ``6 * tiles`` coarse columns into ``coarse``; zero means an empty band (do not
        deflate).
        """
        self.assembly.assemble()
        _stiffness_scalar(self.assembly.blocks, self.scalar, self._total)
        s_ref = float(self._total[None]) / float(self.voxels)
        if not (s_ref > 0.0):
            raise ValueError(
                f"the mean voxel stiffness scalar is not positive ({s_ref!r}); the "
                "crack-band indicator cannot be built from it"
            )
        _band_indicator(self.scalar, self.band, self.threshold * s_ref, self._count)
        band_voxels = int(self._count[None])
        sweeps = self._label_band() if band_voxels else 0
        if band_voxels:
            tiles, tiles_found, largest = self._tiles(coarse.max_dim)
            labels = self.label.to_numpy()
            components = int(np.unique(labels[labels >= 0]).size)
        else:
            tiles, tiles_found, largest, components = 0, 0, 0, 0
        for tile in range(tiles):
            for column, (i, j) in enumerate(_MANDEL_AXES):
                scale = 1.0 if i == j else 1.0 / _SQRT2
                self._tile_probe(tile, i, j, scale)
                self.assembly.project(coarse.column(6 * tile + column), self.probe)
        self.refreshes += 1
        self.last_report = {
            "builder": "band",
            "threshold": self.threshold,
            "aggregate": self.aggregate,
            "mean_stiffness": s_ref,
            "band_voxels": band_voxels,
            "band_fraction": band_voxels / float(self.voxels),
            "components": components,
            "tiles": tiles,
            "tiles_found": tiles_found,
            "tiles_dropped": max(tiles_found - tiles, 0),
            "largest_tile_voxels": largest,
            "label_sweeps": sweeps,
            "label_sweep_cap": LABEL_SWEEP_SLACK * max(self.dims),
            "label_converged": bool(sweeps < LABEL_SWEEP_SLACK * max(self.dims)),
            "columns": 6 * tiles,
            "refreshes": int(self.refreshes),
        }
        return 6 * tiles

    def describe(self) -> dict:
        return {
            "object": type(self).__name__,
            "threshold": self.threshold,
            "aggregate": self.aggregate,
            "indicator": "s = tr(C_mandel)/6 from the six-probe Mandel block",
            "columns": "G[chi_tile * E_a], a = 1..6 Mandel directions per aggregate",
        }

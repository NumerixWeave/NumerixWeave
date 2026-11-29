"""Seed phase-field damage on FE mesh nodes from anisotropic Gaussian blobs with flat-top cutoffs.

Entry points: ``seed_damage_with_gaussians``, ``DamageSeeder``, ``UniformNodeGrid``,
``draw_gaussians_with_poisson``. Setup-only: grid build and parameter upload run on the host;
``DamageSeeder.accumulate_all`` is a pure GPU kernel that atomically adds into ``damage``.
"""

import math

import numpy as np
import taichi as ti


@ti.kernel
def compute_bbox_device(position: ti.template(), bbox_min: ti.template(), bbox_max: ti.template()):
    """Atomic min/max of ``position`` into shape-``()`` vec3 fields (no host sync).

    Pre-fill ``bbox_min`` with ``+1e30`` and ``bbox_max`` with ``-1e30``.
    """
    ti.loop_config(block_dim=256)
    for i in range(position.shape[0]):
        pos = position[i]
        for d in ti.static(range(3)):
            ti.atomic_min(bbox_min[None][d], pos[d])
            ti.atomic_max(bbox_max[None][d], pos[d])


@ti.func
def anisotropic_decay(
    p0,
    p1,
    cutoff_distances,
    decay_rates,
    steepness,
):
    delta = p1 - p0

    gaussian_sum = 0.0
    for i in ti.static(range(3)):
        active = decay_rates[i] > 1e-10
        # Clamp before the division: ``ti.select`` must not be used to hide
        # an invalid denominator because both arms may be evaluated.
        ratio = delta[i] / ti.max(decay_rates[i], 1e-10)
        gaussian_sum += ti.select(active, ratio * ratio, 0.0)
    gaussian_decay = ti.exp(-gaussian_sum)

    cutoff_sum = 0.0
    for i in ti.static(range(3)):
        active = cutoff_distances[i] > 1e-10
        ratio = delta[i] / ti.max(cutoff_distances[i], 1e-10)
        cutoff_sum += ti.select(active, ratio * ratio, 0.0)
    norm_dist_cutoff = ti.sqrt(cutoff_sum)

    window = 1.0 / (1.0 + ti.exp(steepness * (norm_dist_cutoff - 1.0)))

    final_value = window + (1.0 - window) * gaussian_decay
    return final_value


class UniformNodeGrid:
    """Uniform-grid node binning built on the host, stored in Taichi fields for traversal."""

    def __init__(self, position: ti.Field, cell_size: float, pad: float = 0.0):
        self.N = position.shape[0]
        self.fp = position.dtype
        self.i32 = ti.i32

        pos_np = position.to_numpy()  # shape (N, 3)
        pmin = pos_np.min(axis=0)
        pmax = pos_np.max(axis=0)
        pmin = pmin - pad
        pmax = pmax + pad
        self.min_corner_np = pmin.astype(np.float32)

        h = float(cell_size)
        self.cell_size_np = np.array([h, h, h], dtype=np.float32)

        extent = np.maximum(pmax - pmin, 1e-9)
        res = np.ceil(extent / h).astype(np.int32)
        res = np.maximum(res, 1)
        self.res_np = res
        M = int(res[0] * res[1] * res[2])
        self.M = M

        # Row-major (ix, iy, iz) linear cell index.
        rel = (pos_np - pmin) / h
        ijk = np.floor(rel).astype(np.int32)
        ijk = np.clip(ijk, 0, res - 1)
        cell_idx = (ijk[:, 0] * res[1] + ijk[:, 1]) * res[2] + ijk[:, 2]

        # CSR buckets: cell c holds node_ids[cell_start[c] : cell_start[c + 1]].
        counts = np.bincount(cell_idx, minlength=M).astype(np.int32)
        offsets = np.zeros(M + 1, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])
        order = np.argsort(cell_idx, kind="stable")
        node_ids_sorted = np.arange(self.N, dtype=np.int32)[order]

        self.cell_start = ti.field(dtype=self.i32, shape=(M + 1))
        self.node_ids = ti.field(dtype=self.i32, shape=(self.N,))
        self.grid_min = ti.Vector.field(3, dtype=self.fp, shape=())
        self.grid_h = ti.Vector.field(3, dtype=self.fp, shape=())
        self.grid_res = ti.Vector.field(3, dtype=self.i32, shape=())

        self.cell_start.from_numpy(offsets)
        self.node_ids.from_numpy(node_ids_sorted)
        self.grid_min[None] = ti.Vector(self.min_corner_np.tolist())
        self.grid_h[None] = ti.Vector(self.cell_size_np.tolist())
        self.grid_res[None] = ti.Vector(self.res_np.tolist())

    @ti.func
    def _lin(self, ix, iy, iz):
        r = self.grid_res[None]
        return (ix * r[1] + iy) * r[2] + iz


@ti.data_oriented
class DamageSeeder:
    def __init__(self, position: ti.Field, damage: ti.Field, grid: UniformNodeGrid, max_K: int):
        self.position = position
        self.damage = damage
        self.grid = grid
        self.max_K = max_K
        fp = position.dtype

        self.K = ti.field(dtype=ti.i32, shape=())
        self.p0 = ti.Vector.field(3, dtype=fp, shape=max_K)
        self.cutoff = ti.Vector.field(3, dtype=fp, shape=max_K)
        self.decay = ti.Vector.field(3, dtype=fp, shape=max_K)
        self.steep = ti.field(dtype=fp, shape=max_K)

        self.default_steep = ti.field(dtype=fp, shape=())
        self.sigma_mult = ti.field(dtype=fp, shape=())  # sqrt(-ln(threshold))

    def load_gaussians(
        self,
        params_np: np.ndarray,
        default_steepness: float = 15.0,
        gaussian_threshold: float = 1e-4,
    ):
        """Upload up to ``max_K`` rows of ``(K, 10)``: ``p0[3], cutoff[3], decay[3], steepness``."""
        assert params_np.ndim == 2 and params_np.shape[1] == 10
        K = min(params_np.shape[0], self.max_K)
        self.K[None] = K

        # from_numpy needs the full field shape: zero-pad K rows to max_K and use the
        # field dtype (f32 or f64). Rows >= K are never read by accumulate_all.
        # see lesson L485
        buf = np.zeros((self.max_K, 10), dtype=ti.lang.util.to_numpy_type(self.p0.dtype))
        buf[:K] = params_np[:K]
        self.p0.from_numpy(buf[:, 0:3])
        self.cutoff.from_numpy(buf[:, 3:6])
        self.decay.from_numpy(buf[:, 6:9])
        self.steep.from_numpy(np.ascontiguousarray(buf[:, 9]))

        self.default_steep[None] = default_steepness
        sigma_mult = float(math.sqrt(-math.log(max(gaussian_threshold, 1e-12))))
        self.sigma_mult[None] = sigma_mult

    @ti.kernel
    def reset_damage(self):
        for i in range(self.damage.shape[0]):
            self.damage[i] = ti.cast(0, self.damage.dtype)

    @ti.func
    def _cell_bounds_for_gaussian(self, g):
        h = self.grid.grid_h[None]
        r = self.grid.grid_res[None]
        gmin = self.grid.grid_min[None]
        p0 = self.p0[g]
        ext = self.cutoff[g] + self.decay[g] * self.sigma_mult[None]
        lo_f = (p0 - ext - gmin) / h
        hi_f = (p0 + ext - gmin) / h
        lo = ti.Vector(
            [
                ti.max(0, ti.floor(lo_f[0])),
                ti.max(0, ti.floor(lo_f[1])),
                ti.max(0, ti.floor(lo_f[2])),
            ]
        )
        hi = ti.Vector(
            [
                ti.min(r[0] - 1, ti.floor(hi_f[0])),
                ti.min(r[1] - 1, ti.floor(hi_f[1])),
                ti.min(r[2] - 1, ti.floor(hi_f[2])),
            ]
        )
        return lo, hi

    @ti.kernel
    def accumulate_all(self):
        M = self.K[None]
        for g in range(M):
            p0 = self.p0[g]
            c = self.cutoff[g]
            d = self.decay[g]
            s = self.steep[g]
            eff_s = ti.select(s > 0, s, self.default_steep[None])

            lo, hi = self._cell_bounds_for_gaussian(g)
            for ix in range(lo[0], hi[0] + 1):
                for iy in range(lo[1], hi[1] + 1):
                    for iz in range(lo[2], hi[2] + 1):
                        cid = self.grid._lin(ix, iy, iz)
                        start = self.grid.cell_start[cid]
                        end = self.grid.cell_start[cid + 1]
                        for t in range(start, end):
                            i = self.grid.node_ids[t]
                            val = anisotropic_decay(p0, self.position[i], c, d, eff_s)
                            ti.atomic_add(self.damage[i], val)


def poisson_disk_3d(
    min_corner: np.ndarray,
    max_corner: np.ndarray,
    r: float,
    target_count: int | None = None,
    k: int = 30,
    seed: int | None = None,
) -> np.ndarray:
    """Bridson Poisson-disk sampling in a 3D box; returns ``(M, 3)`` float32 points ``>= r`` apart.

    ``k`` is the number of candidates tried per active sample.
    """
    rng = np.random.default_rng(seed)
    box = np.array(max_corner - min_corner, dtype=np.float64)
    if np.any(box <= 0):
        return np.empty((0, 3), dtype=np.float32)

    # Cell edge r/sqrt(3): each cell holds at most one sample.
    a = r / math.sqrt(3.0)
    dims = np.maximum(np.ceil(box / a).astype(int), 1)
    grid = -np.ones(dims, dtype=int)

    def grid_coords(x):
        rel = (x - min_corner) / a
        ijk = np.floor(rel).astype(int)
        return np.clip(ijk, 0, dims - 1)

    samples = []
    active = []

    x0 = min_corner + rng.random(3) * box
    g0 = tuple(grid_coords(x0))
    grid[g0] = 0
    samples.append(x0)
    active.append(0)

    while active and (target_count is None or len(samples) < target_count):
        idx = rng.integers(len(active))
        s_idx = active[idx]
        s = samples[s_idx]
        accepted = False
        for _ in range(k):
            dir_vec = rng.normal(size=3)
            dir_norm = np.linalg.norm(dir_vec) + 1e-12
            dir_vec /= dir_norm
            mag = rng.uniform(r, 2 * r)
            cand = s + dir_vec * mag
            if np.any(cand < min_corner) or np.any(cand > max_corner):
                continue
            gc = grid_coords(cand)
            ok = True
            for ix in range(max(0, gc[0] - 2), min(dims[0], gc[0] + 3)):
                for iy in range(max(0, gc[1] - 2), min(dims[1], gc[1] + 3)):
                    for iz in range(max(0, gc[2] - 2), min(dims[2], gc[2] + 3)):
                        j = grid[ix, iy, iz]
                        if j >= 0:  # noqa: SIM102
                            if np.linalg.norm(cand - samples[j]) < r:
                                ok = False
                                break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                grid[tuple(gc)] = len(samples)
                samples.append(cand)
                active.append(len(samples) - 1)
                accepted = True
                if target_count is not None and len(samples) >= target_count:
                    break
        if not accepted:
            active.pop(idx)

    return np.asarray(samples, dtype=np.float32)


def draw_gaussians_with_poisson(
    K: int,
    min_corner: np.ndarray,
    max_corner: np.ndarray,
    min_distance: float,
    ranges: dict,
    seed: int | None = None,
) -> np.ndarray:
    """Draw up to ``K`` Gaussian sources with Poisson-disk centres as ``(K_actual, 10)`` params.

    Args:
        ranges: ``(min, max)`` per key: ``cx..cz`` cutoff, ``dx..dz`` decay, ``steepness``.
    """
    rng = np.random.default_rng(seed)

    pts = poisson_disk_3d(min_corner, max_corner, min_distance, target_count=K, seed=seed)
    M = pts.shape[0]
    if M == 0:
        return np.empty((0, 10), dtype=np.float32)

    def rr(key):
        a, b = ranges[key]
        return rng.uniform(a, b, size=M).astype(np.float32)

    cx = rr("cx")
    cy = rr("cy")
    cz = rr("cz")
    dx = rr("dx")
    dy = rr("dy")
    dz = rr("dz")
    steep = rr("steepness")

    params = np.column_stack(
        [
            pts.astype(np.float32),
            cx,
            cy,
            cz,
            dx,
            dy,
            dz,
            steep,
        ]
    ).astype(np.float32)
    return params


def seed_damage_with_gaussians(
    position: ti.Field,
    damage: ti.Field,
    params_np: np.ndarray,
    grid_cell_size: float,
    default_steepness: float = 15.0,
    gaussian_threshold: float = 1e-4,
    pad: float = 0.0,
):
    """Build the grid, load ``params_np`` and accumulate into ``damage`` (not cleared first)."""
    grid = UniformNodeGrid(position, grid_cell_size, pad=pad)
    seeder = DamageSeeder(position, damage, grid, max_K=params_np.shape[0])
    seeder.load_gaussians(
        params_np,
        default_steepness=default_steepness,
        gaussian_threshold=gaussian_threshold,
    )
    seeder.accumulate_all()
    return seeder, grid

"""Apply ``physics.damage.initial_damage`` seeds (``tiprpo.pre.damage_seeding``) to SimData.

Voxel arrays are scattered once into the compact PFF fields ``damage[dof]``/``History[dof]``;
a voxel takes part iff ``pff_dof_map.voxel_to_dof[i, j, k] >= 0``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tifft.Sim_managers.config.schema import (
    InitialDamagePatternConfig,
    InitialDamageVoxelConfig,
)

if TYPE_CHECKING:
    from tifft.domains.material_domain_manager import MaterialDomainManager
    from tifft.SimManager.SimData import SimData

logger = logging.getLogger(__name__)

_InitialDamageCfg = InitialDamageVoxelConfig | InitialDamagePatternConfig


def apply_initial_damage(
    cfg: _InitialDamageCfg | list[_InitialDamageCfg],
    sim_data: SimData,
    domain_manager: MaterialDomainManager,
    *,
    grid_dims: tuple[int, int, int],
    grid_spacing: tuple[float, float, float] | float,
    grid_origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Populate ``sim_data.damage`` (and optionally ``History``); multiple seeds merge by ``np.maximum``."""
    if not hasattr(sim_data, "damage"):
        logger.warning(
            "tifft.apply_initial_damage: sim_data has no 'damage' field; "
            "phase-field damage is not active. Skipping."
        )
        return

    cfgs: list[_InitialDamageCfg] = list(cfg) if isinstance(cfg, list) else [cfg]
    if not cfgs:
        return

    spacing = _normalise_spacing(grid_spacing)
    d_acc = np.zeros(tuple(grid_dims), dtype=np.float64)
    H_acc: np.ndarray | None = None

    for entry in cfgs:
        if isinstance(entry, InitialDamageVoxelConfig):
            d_voxel = _load_voxel_npz(entry)
            d_voxel = _resize_or_check(d_voxel, grid_dims)
            H_voxel: np.ndarray | None = None
            clip = entry.clip
        elif isinstance(entry, InitialDamagePatternConfig):
            d_voxel, H_voxel = _evaluate_pattern_on_grid(
                entry, grid_dims=grid_dims, spacing=spacing, origin=grid_origin
            )
            clip = True
        else:  # pragma: no cover - exhaustively typed
            raise TypeError(f"Unknown initial_damage config: {type(entry).__name__}")

        if clip:
            d_voxel = np.clip(d_voxel, 0.0, 1.0 - 1e-6)
        d_acc = np.maximum(d_acc, d_voxel)
        if H_voxel is not None:
            H_acc = H_voxel if H_acc is None else np.maximum(H_acc, H_voxel)

    _write_voxel_to_dof_field(d_acc, sim_data.damage, domain_manager)
    if H_acc is not None and hasattr(sim_data, "History"):
        _write_voxel_to_dof_field(H_acc, sim_data.History, domain_manager)

    logger.info(
        "tifft initial damage: %d seed(s) applied (max(d)=%.3e)",
        len(cfgs),
        float(np.max(d_acc)),
    )


def _load_voxel_npz(cfg: InitialDamageVoxelConfig) -> np.ndarray:
    path = Path(cfg.path)
    if not path.is_file():
        raise FileNotFoundError(f"initial_damage voxel path not found: {path}")
    with np.load(path) as npz:
        if cfg.field not in npz.files:
            raise KeyError(f"NPZ {path.name} has no key '{cfg.field}'. Available: {npz.files}")
        arr = np.asarray(npz[cfg.field], dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"initial_damage voxel: expected 3D array, got shape {arr.shape}.")
    return arr


def _resize_or_check(arr: np.ndarray, grid_dims: tuple[int, int, int]) -> np.ndarray:
    if arr.shape == tuple(grid_dims):
        return arr
    src_shape = arr.shape
    dst = np.empty(grid_dims, dtype=arr.dtype)
    coords = []
    for s_src, s_dst in zip(src_shape, grid_dims, strict=True):
        # dst centre i -> src (i + 0.5) * s_src / s_dst - 0.5 (trilinear)
        c = (np.arange(s_dst, dtype=np.float64) + 0.5) * (s_src / s_dst) - 0.5
        coords.append(np.clip(c, 0.0, s_src - 1.0))
    cx, cy, cz = np.meshgrid(*coords, indexing="ij")
    i0 = np.clip(np.floor(cx).astype(int), 0, src_shape[0] - 2)
    j0 = np.clip(np.floor(cy).astype(int), 0, src_shape[1] - 2)
    k0 = np.clip(np.floor(cz).astype(int), 0, src_shape[2] - 2)
    tx, ty, tz = cx - i0, cy - j0, cz - k0
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
    c000 = arr[i0, j0, k0]
    c100 = arr[i1, j0, k0]
    c010 = arr[i0, j1, k0]
    c110 = arr[i1, j1, k0]
    c001 = arr[i0, j0, k1]
    c101 = arr[i1, j0, k1]
    c011 = arr[i0, j1, k1]
    c111 = arr[i1, j1, k1]
    c00 = c000 * (1 - tx) + c100 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    dst = c0 * (1 - tz) + c1 * tz
    return dst


def _evaluate_pattern_on_grid(
    cfg: InitialDamagePatternConfig,
    *,
    grid_dims: tuple[int, int, int],
    spacing: tuple[float, float, float],
    origin: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    from tiprpo.pre.damage_seeding import (
        PF_PatternSeeder,
        PFAT1SeederFFT,
        PFAT2SeederFFT,
        PFCZMSeederFFT,
    )

    seeder_cls: type[PFCZMSeederFFT]
    if cfg.family == "pfczm":
        seeder_cls = PFCZMSeederFFT
    elif cfg.family == "at1":
        seeder_cls = PFAT1SeederFFT
    else:
        seeder_cls = PFAT2SeederFFT

    seeder = seeder_cls(ell0=cfg.ell0, Gf=cfg.Gf, ft=cfg.ft, E0=cfg.E0)
    pat_seeder = PF_PatternSeeder(seeder)

    nx, ny, nz = grid_dims
    xs = origin[0] + (np.arange(nx) + 0.5) * spacing[0]
    ys = origin[1] + (np.arange(ny) + 0.5) * spacing[1]
    zs = origin[2] + (np.arange(nz) + 0.5) * spacing[2]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    Npoints = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)

    center = np.asarray(cfg.center, dtype=np.float64)
    grid_size = tuple(int(v) for v in cfg.grid_size)
    common: dict[str, Any] = {
        "d0": float(cfg.d0),
        "Npoints": Npoints,
        "ell0": cfg.ell0,
        "profile": cfg.profile,
        "fd_grad": bool(cfg.fd_grad),
        "grid_size": grid_size,
        "spacing": cfg.spacing,
        "residual_tol": cfg.residual_tol,
        "use_laplacian_history": cfg.use_laplacian_history,
    }

    if cfg.pattern == "penny":
        run = pat_seeder.run_penny(
            **common,
            xyz=center,
            center=center,
            normal=np.asarray(cfg.normal, dtype=np.float64),
            radius=float(cfg.radius),
        )
    elif cfg.pattern == "cylinder_conic":
        run = pat_seeder.run_cylinder_conic(
            **common,
            xyz=center,
            center=center,
            axis=np.asarray(cfg.axis, dtype=np.float64),
            radius=float(cfg.radius),
            length=float(cfg.length),
            cone_length=float(cfg.cone_length),
        )
    elif cfg.pattern == "sphere":
        run = pat_seeder.run_sphere(
            **common,
            xyz=center,
            center=center,
            radius=float(cfg.radius),
            surface_eps=cfg.surface_eps,
        )
    elif cfg.pattern == "ellipsoid":
        run = pat_seeder.run_ellipsoid(
            **common,
            xyz=center,
            center=center,
            semi_axes=np.asarray(cfg.semi_axes, dtype=np.float64),
            surface_eps=cfg.surface_eps,
        )
    elif cfg.pattern == "superellipsoid":
        run = pat_seeder.run_superellipsoid(
            **common,
            xyz=center,
            center=center,
            semi_axes=np.asarray(cfg.semi_axes, dtype=np.float64),
            exponent=float(cfg.exponent if cfg.exponent is not None else 2.0),
            surface_eps=cfg.surface_eps,
        )
    else:  # curved_band
        run = pat_seeder.run_curved_band(
            **common,
            xyz=center,
            center=center,
            normal=np.asarray(cfg.normal, dtype=np.float64),
            radius=float(cfg.radius),
            tx=float(cfg.tx),
            ty=float(cfg.ty),
            tz=float(cfg.tz),
            theta0=float(cfg.theta0),
            use_anisotropic_metric=bool(cfg.use_anisotropic_metric),
        )

    res = run.result
    if cfg.pattern in ("sphere", "ellipsoid", "superellipsoid"):
        logger.info(
            "pattern=%s exponent=%s semi_axes=%s profile=%s",
            cfg.pattern,
            cfg.exponent,
            cfg.semi_axes,
            cfg.profile,
        )
    d_voxel = np.asarray(res.d_points, dtype=np.float64).reshape(grid_dims)
    H_voxel = np.asarray(res.H_seed_floor_points, dtype=np.float64).reshape(grid_dims)
    if not res.ok:
        logger.warning("tifft initial damage pattern seeder: %s", res.message)
    return d_voxel, H_voxel


def _normalise_spacing(
    spacing: tuple[float, float, float] | float,
) -> tuple[float, float, float]:
    if isinstance(spacing, (int, float)):
        s = float(spacing)
        return (s, s, s)
    if len(spacing) != 3:
        raise ValueError(f"spacing must be a scalar or 3-tuple, got {spacing!r}")
    return (float(spacing[0]), float(spacing[1]), float(spacing[2]))


def _write_voxel_to_dof_field(
    voxel: np.ndarray,
    target_field: Any,
    domain_manager: MaterialDomainManager,
) -> None:
    """Scatter a (nx,ny,nz) voxel array into a compact ``[dof]`` Taichi field."""
    dof_map = domain_manager.pff_dof_map
    if dof_map is None or dof_map.ndof == 0:
        logger.warning("tifft initial damage: pff_dof_map has 0 DOFs — nothing to write.")
        return
    v2d = dof_map.voxel_to_dof.to_numpy().astype(np.int64)
    if v2d.shape != voxel.shape:
        raise ValueError(
            "Initial damage voxel shape "
            f"{voxel.shape} does not match pff_dof_map shape {v2d.shape}."
        )
    mask = v2d >= 0
    compact = target_field.to_numpy()
    if compact.shape[0] < dof_map.ndof:
        raise RuntimeError(
            f"target field length {compact.shape[0]} < pff_dof_map.ndof "
            f"{dof_map.ndof}; cannot write seeded damage."
        )
    compact[v2d[mask]] = voxel[mask].astype(compact.dtype)
    target_field.from_numpy(compact)

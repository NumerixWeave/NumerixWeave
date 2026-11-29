"""``apply_initial_damage``: seed ``physics.damage.initial_damage`` via ``tiprpo.pre.damage_seeding``.

Writes nodal ``Phi``/``Phi0``; only the pattern path also writes the GP ``History`` floor
(Gaussian and voxel seeds rely on the constitutive ``H = max(psi_plus, H_old)`` update).
Pattern seeds are admitted first (:func:`check_pattern_seeds`): the mesh must resolve
``ell0`` and the seed family must match the material's phase-field family.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from tifem.Sim_managers.config.schema import (
    InitialDamageGaussianConfig,
    InitialDamagePatternConfig,
    InitialDamageVoxelConfig,
)

if TYPE_CHECKING:
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

logger = logging.getLogger(__name__)

_InitialDamageCfg = (
    InitialDamageGaussianConfig | InitialDamagePatternConfig | InitialDamageVoxelConfig
)


def apply_initial_damage(
    cfg: _InitialDamageCfg | list[_InitialDamageCfg],
    sim: UnifiedSimManager,
) -> None:
    """Populate ``Phi``, ``Phi0`` and, when available, ``History`` from one or more seed configs.

    Seeds and any pre-existing values are merged by element-wise ``np.maximum``.
    """
    if not hasattr(sim, "Phi"):
        logger.warning(
            "apply_initial_damage: sim has no 'Phi' field; phase-field is not "
            "active in the configured physics. Skipping."
        )
        return

    cfgs: list[_InitialDamageCfg] = list(cfg) if isinstance(cfg, list) else [cfg]
    if not cfgs:
        return
    check_pattern_seeds(cfgs, sim)

    phi_dtype = _field_np_dtype(sim.Phi)
    phi_acc = sim.Phi.to_numpy().astype(np.float64)
    have_history = hasattr(sim, "History")
    hist_acc: np.ndarray | None = None
    hist_dtype = None
    if have_history:
        hist_dtype = _field_np_dtype(sim.History)
        hist_acc = sim.History.to_numpy().astype(np.float64)

    for entry in cfgs:
        if isinstance(entry, InitialDamageGaussianConfig):
            phi_new, hist_new = _apply_gaussian(entry, sim)
        elif isinstance(entry, InitialDamagePatternConfig):
            phi_new, hist_new = _apply_pattern(entry, sim)
        elif isinstance(entry, InitialDamageVoxelConfig):
            phi_new, hist_new = _apply_voxel(entry, sim)
        else:  # pragma: no cover - exhaustively typed
            raise TypeError(f"Unknown initial_damage config: {type(entry).__name__}")

        phi_acc = np.maximum(phi_acc, phi_new)
        if have_history and hist_acc is not None and hist_new is not None:
            hist_acc = np.maximum(hist_acc, hist_new)

    sim.Phi.from_numpy(phi_acc.astype(phi_dtype))
    _copy_phi_to_phi0(sim)
    if have_history and hist_acc is not None and hist_dtype is not None:
        sim.History.from_numpy(hist_acc.astype(hist_dtype))
        _copy_history_to_history0(sim)


def check_pattern_seeds(cfgs: list[_InitialDamageCfg], sim: UnifiedSimManager) -> None:
    """Refuse a pattern seed the mesh does not resolve or whose family is not the material's.

    ``h`` is :func:`tiprpo.pre.damage_seeding.seed_node_spacing` over the elements inside
    the seed's FFT grid box: the median element extent along the seed's normal for the
    penny and ring patterns, the median longest element edge for the others. The bound is
    ``tiprpo``'s ``MIN_SEED_ELL_OVER_H``. The material family comes from the PF params
    that drive ``Phi`` (the spall block for ``pf_type: coupled``).

    see lesson L20261107-f07t
    """
    from tiprpo.pre.damage_seeding import (
        check_seed_family,
        check_seed_resolution,
        seed_node_spacing,
    )

    patterns = [(i, c) for i, c in enumerate(cfgs) if isinstance(c, InitialDamagePatternConfig)]
    if not patterns:
        return
    node_xyz = sim.position.to_numpy().astype(np.float64)
    icon = sim.ICON.to_numpy().astype(np.int64)
    config = getattr(sim, "config", None)
    material_family = _material_pf_family(config) if config is not None else None
    for i, entry in patterns:
        what = f"initial_damage[{i}] (pattern={entry.pattern}, family={entry.family})"
        spacing = entry.spacing if entry.spacing is not None else entry.ell0 / 3.0
        half = 0.5 * (np.asarray(entry.grid_size, dtype=np.float64) - 1.0) * float(spacing)
        center = np.asarray(entry.center, dtype=np.float64)
        inside = np.all(np.abs(node_xyz - center) <= half, axis=1)
        if int(inside.sum()) < 2:
            raise ValueError(
                f"{what}: the seed grid (centre {center.tolist()}, half-widths "
                f"{half.tolist()}) contains {int(inside.sum())} mesh node(s); the seed "
                "cannot reach the mesh. Move the centre or enlarge grid_size/spacing."
            )
        normal = entry.normal if entry.pattern in _NORMAL_PATTERNS else None
        h = seed_node_spacing(node_xyz, icon, center=center, half_widths=half, normal=normal)
        measure = "along the seed normal" if normal is not None else "largest element edge"
        check_seed_resolution(entry.ell0, h, what=f"{what} [h {measure}]")
        check_seed_family(
            entry.family,
            material_family,
            allow_mismatch=entry.allow_family_mismatch,
            what=what,
        )


# Patterns whose damage band lies across one normal (``cfg.normal``).
_NORMAL_PATTERNS = ("penny", "curved_band")


def _material_pf_family(config: Any) -> str | None:
    """PF family (``at1``/``at2``/``pfczm``) of the materials' ``Phi`` driver, else ``None``.

    ``None`` when no material carries PF params, a canonical ``xi`` is not 0/1/2, or the
    materials disagree (the seed's region is then ambiguous).
    """
    pf_type = getattr(getattr(config.physics, "damage", None), "pf_type", None)
    families: set[str | None] = set()
    for mat in getattr(config, "materials", []) or []:
        pf_model = getattr(mat, "PF_model", None)
        params = getattr(pf_model, "params", None)
        if params is None:
            continue
        if pf_type == "coupled" or hasattr(params, "spall"):
            params = getattr(params, "spall", None)
            if params is None:
                continue
        families.add(_pf_params_family(params))
    if len(families) != 1:
        return None
    return families.pop()


def _pf_params_family(params: Any) -> str | None:
    if getattr(params, "model", "canonical") == "zhang_spall_pfczm":
        return "pfczm"
    xi = float(getattr(params, "xi", 1.0))
    return {0.0: "at2", 1.0: "at1", 2.0: "pfczm"}.get(xi)


def _apply_gaussian(
    cfg: InitialDamageGaussianConfig, sim: UnifiedSimManager
) -> tuple[np.ndarray, None]:
    """Gaussian-blob damage as a ``(Nnodes,)`` array, using ``sim.Phi`` as scratch; no GP history."""
    from tiprpo.pre.damage_seeding import (
        draw_gaussians_with_poisson,
        seed_damage_with_gaussians,
    )

    if cfg.poisson is not None:
        p = cfg.poisson
        params = draw_gaussians_with_poisson(
            K=int(p["K"]),
            min_corner=np.asarray(p["min_corner"], dtype=np.float32),
            max_corner=np.asarray(p["max_corner"], dtype=np.float32),
            min_distance=float(p["min_distance"]),
            ranges=p["ranges"],
            seed=p.get("seed"),
        )
    else:
        params = _build_explicit_gaussian_params(cfg)

    if params.shape[0] == 0:
        logger.warning("apply_initial_damage(gaussian): no sources after sampling.")
        return np.zeros(sim.Phi.shape, dtype=np.float64), None

    grid_cell_size = cfg.grid_cell_size
    if grid_cell_size is None:
        grid_cell_size = float(np.max(params[:, 6:9]))  # max cutoff distance
    if grid_cell_size <= 0:
        raise ValueError("Initial damage gaussian: grid_cell_size must be > 0.")

    # the seeder accumulates into the field: clear it first.
    sim.Phi.fill(0.0)
    seed_damage_with_gaussians(
        position=sim.position,
        damage=sim.Phi,
        params_np=params,
        grid_cell_size=float(grid_cell_size),
        default_steepness=float(cfg.steepness),
        gaussian_threshold=float(cfg.gaussian_threshold),
    )
    phi_np = sim.Phi.to_numpy().astype(np.float64)
    logger.info(
        "Initial damage: gaussian blobs applied (K=%d, max(d)=%.3e)",
        params.shape[0],
        float(np.max(phi_np)),
    )
    return phi_np, None


def _build_explicit_gaussian_params(cfg: InitialDamageGaussianConfig) -> np.ndarray:
    centers = np.asarray(cfg.centers, dtype=np.float32).reshape(-1, 3)
    K = centers.shape[0]
    decay = np.asarray(cfg.decay_rates, dtype=np.float32)
    cutoff = np.asarray(cfg.cutoff_distances, dtype=np.float32)
    if decay.ndim == 1:
        decay = np.broadcast_to(decay.reshape(1, 3), (K, 3)).copy()
    if cutoff.ndim == 1:
        cutoff = np.broadcast_to(cutoff.reshape(1, 3), (K, 3)).copy()
    if decay.shape != (K, 3) or cutoff.shape != (K, 3):
        raise ValueError(
            "Initial damage gaussian: decay_rates/cutoff_distances must broadcast "
            f"to (K,3) with K={K}."
        )
    steep = np.full((K,), float(cfg.steepness), dtype=np.float32)
    return np.column_stack([centers, decay, cutoff, steep]).astype(np.float32)


def _apply_pattern(
    cfg: InitialDamagePatternConfig, sim: UnifiedSimManager
) -> tuple[np.ndarray, np.ndarray | None]:
    """PF-pattern damage as ``(d_nodes, H_grid)``; ``H_grid`` is ``(NELM, nGP)`` or None without ``History``."""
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

    seeder = seeder_cls(
        ell0=cfg.ell0,
        Gf=cfg.Gf,
        ft=cfg.ft,
        E0=cfg.E0,
    )
    pat_seeder = PF_PatternSeeder(seeder)

    node_xyz = sim.position.to_numpy().astype(np.float64)
    gp_xyz = _compute_gp_xyz(sim)
    n_nodes = node_xyz.shape[0]
    n_gp_total = gp_xyz.shape[0]
    npoints = np.concatenate([node_xyz, gp_xyz], axis=0)

    center = np.asarray(cfg.center, dtype=np.float64)
    grid_size = tuple(int(v) for v in cfg.grid_size)
    common: dict[str, Any] = {
        "d0": float(cfg.d0),
        "Npoints": npoints,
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

    d_pts = np.asarray(res.d_points, dtype=np.float64).reshape(-1)
    H_pts = np.asarray(res.H_seed_floor_points, dtype=np.float64).reshape(-1)
    d_nodes = d_pts[:n_nodes]
    H_gp = H_pts[n_nodes : n_nodes + n_gp_total]

    H_grid: np.ndarray | None = None
    if hasattr(sim, "History"):
        nelm = int(sim.NELM)
        ngp = int(sim.element.nGP)
        H_grid = H_gp.reshape(nelm, ngp)

    logger.info(
        "Initial damage: pattern=%s family=%s applied (max(d)=%.3e, residual=%.3e, ok=%s)",
        cfg.pattern,
        cfg.family,
        float(np.max(d_nodes)),
        res.residual_inf_points_clamped,
        res.ok,
    )
    if not res.ok:
        logger.warning("Initial damage pattern seeder reported: %s", res.message)
    return d_nodes, H_grid


def _apply_voxel(cfg: InitialDamageVoxelConfig, sim: UnifiedSimManager) -> tuple[np.ndarray, None]:
    """Voxel-NPZ damage as a ``(Nnodes,)`` array; no GP history (the constitutive update fills it)."""
    path = Path(cfg.path)
    if not path.is_file():
        raise FileNotFoundError(f"initial_damage voxel path not found: {path}")

    with np.load(path) as npz:
        if cfg.field not in npz.files:
            raise KeyError(f"NPZ {path.name} has no key '{cfg.field}'. Available: {npz.files}")
        voxel = np.asarray(npz[cfg.field], dtype=np.float64)
    if voxel.ndim != 3:
        raise ValueError(f"initial_damage voxel: expected 3D array, got shape {voxel.shape}.")

    origin = np.asarray(cfg.origin, dtype=np.float64)
    spacing = float(cfg.spacing)

    node_xyz = sim.position.to_numpy().astype(np.float64)
    d_nodes = _trilinear_interpolate_voxel(voxel, origin, spacing, node_xyz)
    if cfg.clip:
        d_nodes = np.clip(d_nodes, 0.0, 1.0 - 1e-6)

    logger.info(
        "Initial damage: voxel NPZ '%s' applied (max(d)=%.3e)",
        path.name,
        float(np.max(d_nodes)),
    )
    return d_nodes, None


def _trilinear_interpolate_voxel(
    voxel: np.ndarray,
    origin: np.ndarray,
    h: float,
    points: np.ndarray,
) -> np.ndarray:
    nx, ny, nz = voxel.shape
    p = np.asarray(points, dtype=np.float64)
    fx = (p[:, 0] - origin[0]) / h
    fy = (p[:, 1] - origin[1]) / h
    fz = (p[:, 2] - origin[2]) / h
    i0 = np.clip(np.floor(fx).astype(int), 0, nx - 2)
    j0 = np.clip(np.floor(fy).astype(int), 0, ny - 2)
    k0 = np.clip(np.floor(fz).astype(int), 0, nz - 2)
    tx = np.clip(fx - i0, 0.0, 1.0)
    ty = np.clip(fy - j0, 0.0, 1.0)
    tz = np.clip(fz - k0, 0.0, 1.0)
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
    c000 = voxel[i0, j0, k0]
    c100 = voxel[i1, j0, k0]
    c010 = voxel[i0, j1, k0]
    c110 = voxel[i1, j1, k0]
    c001 = voxel[i0, j0, k1]
    c101 = voxel[i1, j0, k1]
    c011 = voxel[i0, j1, k1]
    c111 = voxel[i1, j1, k1]
    c00 = c000 * (1 - tx) + c100 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    return c0 * (1 - tz) + c1 * tz


def _copy_phi_to_phi0(sim: UnifiedSimManager) -> None:
    if hasattr(sim, "Phi0"):
        sim.Phi0.from_numpy(sim.Phi.to_numpy())


def _copy_history_to_history0(sim: UnifiedSimManager) -> None:
    """Commit the seeded history: the first PF pass computes ``max(History0, drive)``."""
    history0 = getattr(sim, "History0", None)
    if history0 is not None and history0 is not sim.History:
        history0.from_numpy(sim.History.to_numpy())


def _field_np_dtype(field: Any) -> np.dtype:
    ti_dtype = field.dtype
    return np.float32 if ti_dtype == ti.f32 else np.float64


def _compute_gp_xyz(sim: UnifiedSimManager) -> np.ndarray:
    """Physical Gauss-point positions, shape ``(NELM * nGP, 3)``, from ``element.N_qp`` and ``ICON``."""
    nelm = int(sim.NELM)
    ngp = int(sim.element.nGP)
    nverts = int(sim.nverts)

    N_qp = sim.element.N_qp.to_numpy().astype(np.float64)  # (nGP, nverts)
    if N_qp.shape != (ngp, nverts):
        raise RuntimeError(
            f"Reference SF table shape mismatch: expected ({ngp},{nverts}), got {N_qp.shape}."
        )
    icon = sim.ICON.to_numpy().astype(np.int64)  # (NELM, nverts)
    xyz = sim.position.to_numpy().astype(np.float64)  # (Nnodes, 3)
    X_elem = xyz[icon]  # (NELM, nverts, 3)
    # gp_pos[elm, gp, dim] = sum_v N_qp[gp, v] * X_elem[elm, v, dim]
    gp_pos = np.einsum("gv,evd->egd", N_qp, X_elem, optimize=True)
    return gp_pos.reshape(nelm * ngp, 3)

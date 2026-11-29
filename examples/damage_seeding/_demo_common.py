"""Shared config-loading / solver-injection / equilibration boilerplate for
the PF-CZM damage-seeding demos (``02_pf_czm_penny_crack``,
``03_pf_czm_curved_band``).

This module is deliberately **outside** ``libs/tiprpo`` (``INV-DG-1``),
mirroring ``_tisolvers_bridge.py``'s app-layer placement: it is demo-driver
boilerplate, not library behavior. It owns the parts of the two ``run.py``
scripts that were byte-identical (config loading, local-grid geometry, the
``implicit`` solver injection via ``TisolversFistaBridge``, the
``RelaxOptions`` translation, and the equilibrate + write-VTI tail); each
``run.py`` keeps only its pattern-specific ``run_penny``/``run_curved_band``
call and the per-demo constants around it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tiprpo.post.voxel.vti_writer import VTIWriter
from tiprpo.pre.damage_seeding import DamageSeedingConfig
from tiprpo.pre.damage_seeding.relaxation import RelaxOptions


def resolve_config_path(config_path: Path | None, demo_dir: Path) -> Path:
    """Default to ``demo_dir/config.yaml``; resolve a bare filename against ``demo_dir``."""
    if config_path is None:
        return demo_dir / "config.yaml"
    config_path = Path(config_path)
    if not config_path.is_absolute() and not config_path.exists():
        return demo_dir / config_path
    return config_path


def load_config(config_path: Path) -> tuple[DamageSeedingConfig, dict[str, Any], dict[str, Any]]:
    """Parse a demo config.yaml into the library-owned seeding config plus the demo's own ``run`` block."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seeding_cfg = DamageSeedingConfig(**raw["seeding"])
    run_cfg = raw["run"]
    pattern_cfg = raw["seeding"]["pattern"]
    return seeding_cfg, run_cfg, pattern_cfg


def grid_geometry(
    run_cfg: dict[str, Any], pattern_cfg: dict[str, Any]
) -> tuple[tuple[int, int, int], float, np.ndarray]:
    """Derive the local FFT grid's ``(grid_size, spacing, centre)`` from ``run``/``pattern`` config."""
    ell0 = float(pattern_cfg["ell0"])
    grid_size = tuple(int(n) for n in run_cfg["grid_size"])
    spacing = ell0 / float(run_cfg["spacing_divisor"])
    bbox = np.array(grid_size, dtype=float) * spacing
    centre = bbox * 0.5
    return grid_size, spacing, centre


def make_point_grid(grid_size: tuple[int, int, int], spacing: float) -> np.ndarray:
    """Build the ``(N, 3)`` cell-centre query points for the local voxel grid."""
    xs = (np.arange(grid_size[0]) + 0.5) * spacing
    ys = (np.arange(grid_size[1]) + 0.5) * spacing
    zs = (np.arange(grid_size[2]) + 0.5) * spacing
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])


def build_solver(
    seeding_cfg: DamageSeedingConfig,
    run_cfg: dict[str, Any],
    grid_size: tuple[int, int, int],
    *,
    name: str,
) -> Any | None:
    """Build the injected ``tisolvers`` bridge when ``equilibrium.method == "implicit"``, else ``None``.

    The injection happens here, in the demo (app layer) — ``tiprpo`` itself
    never imports ``tisolvers`` (``INV-DG-1``).
    """
    if seeding_cfg.equilibrium.method != "implicit":
        return None
    import taichi as ti
    from _tisolvers_bridge import TisolversFistaBridge  # app-layer injection (INV-DG-1)

    ti.init(arch=ti.cpu, default_fp=ti.f64)
    solver_cfg = run_cfg.get("implicit_solver", {})
    return TisolversFistaBridge(
        ti,
        grid_size,
        max_iter=int(solver_cfg.get("max_iter", 3000)),
        tol=float(solver_cfg.get("tol", 1e-7)),
        name=name,
    )


def build_relax_options(seeding_cfg: DamageSeedingConfig) -> RelaxOptions:
    """Translate ``seeding.equilibrium``'s selected engine block into a ``RelaxOptions``."""
    if seeding_cfg.equilibrium.method == "implicit":
        opts_cfg = seeding_cfg.equilibrium.implicit
        return RelaxOptions(outer_iterations=opts_cfg.max_iter, tolerance=opts_cfg.tol)
    opts_cfg = seeding_cfg.equilibrium.explicit_fft
    return RelaxOptions(
        constraint_mode=opts_cfg.constraint_mode,
        max_iterations=opts_cfg.max_iterations,
        tolerance=opts_cfg.tolerance,
        step=opts_cfg.step,
        d_active=opts_cfg.d_active,
        edge_taper_factor=opts_cfg.edge_taper_factor,
        keep_core=opts_cfg.keep_core,
        core_threshold=opts_cfg.core_threshold,
    )


def equilibrate_and_write(
    pat: Any,
    seed_out: Any,
    run_cfg: dict[str, Any],
    spacing: float,
    grid_size: tuple[int, int, int],
    options: RelaxOptions,
    demo_dir: Path,
) -> Path:
    """Run Step 2 (equilibrate the seed cap) and write the resulting damage/history fields to a VTI.

    ``seed_out`` is the ``run_penny``/``run_curved_band`` result from Step 1
    (the pattern-specific analytic seed cap + inverted history); this
    function is the shared tail every demo runs against it.
    """
    d_seed = seed_out.result.d_points.reshape(grid_size)
    H = seed_out.result.H_points.reshape(grid_size)
    print(f"analytic seed: max(d_seed)={d_seed.max():.3f}, max(H)={H.max():.3e}")

    # Start the relaxation AT the analytic seed cap, not from d0=0: H was
    # inverted from the equilibrium equation evaluated at d_seed, so
    # R(d_seed) is already near zero except where H's clamps (>= 0, >= Y0)
    # perturbed it. Starting from zero instead would face the residual's
    # full ~1e8-1e10 physical-unit magnitude (the CZM law's omega'
    # singularity as d -> 1) and never converge in a demo-sized iteration
    # budget.
    d0_field = d_seed.copy()
    result = pat.run_equilibrium(d0_field, d_seed=d_seed, H=H, spacing=spacing, options=options)

    d = result.d.astype(np.float32)
    print(f"equilibrium: converged={result.converged}  iterations={result.iterations}")
    print(f"  final residual = {result.residual_history[-1]:.3e}")
    print(f"damage range: [{d.min():.3f}, {d.max():.3f}]   fraction d>0.5 = {(d > 0.5).mean():.4f}")

    out_path = demo_dir / run_cfg.get("output", "damage.vti")
    VTIWriter.write(
        path=out_path,
        origin=(0.0, 0.0, 0.0),
        spacing=(spacing, spacing, spacing),
        dims=grid_size,
        fields={"damage": d, "history": H.astype(np.float32)},
    )
    print(f"wrote {out_path}")
    return out_path


__all__ = [
    "build_relax_options",
    "build_solver",
    "equilibrate_and_write",
    "grid_geometry",
    "load_config",
    "make_point_grid",
    "resolve_config_path",
]

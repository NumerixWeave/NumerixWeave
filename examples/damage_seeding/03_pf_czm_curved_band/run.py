"""PF-CZM curved-band seeding example — config-driven explicit<->implicit swap.

Plants a ring-shaped (curved-band) damage region into the phase-field
damage variable via ``PF_PatternSeeder.run_curved_band``, then equilibrates
it against the PF-CZM governing balance ``div(q) + Q(d) = 0`` via
``PF_PatternSeeder.run_equilibrium`` — the engine selected by
``config.yaml``'s ``seeding.equilibrium.method`` (``explicit_fft`` default,
or ``implicit`` via ``config_implicit.yaml``). See
``examples/damage_seeding/README.md`` for the full explicit-vs-implicit
engine writeup. The config-loading / solver-injection / equilibrate-and-write
boilerplate shared with ``02_pf_czm_penny_crack`` lives in
``examples/damage_seeding/_demo_common.py``; this shim keeps only the
curved-band-specific ``run_curved_band`` call.

Usage:
    uv run python examples/damage_seeding/03_pf_czm_curved_band/run.py
    uv run python examples/damage_seeding/03_pf_czm_curved_band/run.py config_implicit.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

from tiprpo.pre.damage_seeding import SeederFactory

_DEMO_DIR = Path(__file__).resolve().parent
_DAMAGE_SEEDING_ROOT = _DEMO_DIR.parent
if str(_DAMAGE_SEEDING_ROOT) not in sys.path:
    sys.path.insert(0, str(_DAMAGE_SEEDING_ROOT))

from _demo_common import (  # app-layer shared demo boilerplate (see module docstring)
    build_relax_options,
    build_solver,
    equilibrate_and_write,
    grid_geometry,
    load_config,
    make_point_grid,
    resolve_config_path,
)


def main(config_path: Path | None = None) -> Path:
    config_path = resolve_config_path(config_path, _DEMO_DIR)
    seeding_cfg, run_cfg, pattern_cfg = load_config(config_path)
    grid_size, spacing, centre = grid_geometry(run_cfg, pattern_cfg)

    solver = build_solver(seeding_cfg, run_cfg, grid_size, name="demo03_implicit_bridge")
    # SeederFactory.create is the single config-driven construction path
    # (Task P3-2): explicit_fft owns ExplicitSpectralRelaxation; implicit
    # requires the injected `solver` above.
    pat = SeederFactory.create(seeding_cfg, solver=solver)

    print(
        f"[{seeding_cfg.equilibrium.method}] seeding curved band: "
        f"ring radius={pattern_cfg['radius']:.3e} m, ell0={pattern_cfg['ell0']:.3e} m, "
        f"grid={grid_size}, spacing={spacing:.3e} m"
    )

    # Step 1: analytic seed cap + inverted history on the local grid (seeder
    # built with relax_d=False). Ring placement honors the config's
    # `pattern.center`; `xyz` (the probe point) stays the local grid's own
    # `centre` from grid_geometry.
    seed_out = pat.run_curved_band(
        d0=float(run_cfg["d0"]),
        xyz=centre,
        Npoints=make_point_grid(grid_size, spacing),
        center=tuple(float(c) for c in pattern_cfg["center"]),
        normal=tuple(pattern_cfg["normal"]),
        radius=float(pattern_cfg["radius"]),
        tx=float(pattern_cfg["tx"]),
        ty=float(pattern_cfg["ty"]),
        tz=float(pattern_cfg["tz"]),
        ell0=float(pattern_cfg["ell0"]),
        theta0=float(pattern_cfg.get("theta0", 0.0)),
        profile=pattern_cfg.get("profile", "gaussian"),
        use_anisotropic_metric=bool(pattern_cfg.get("use_anisotropic_metric", True)),
        grid_size=grid_size,
        spacing=spacing,
        residual_tol=float(run_cfg["residual_tol"]),
        use_laplacian_history=bool(run_cfg["use_laplacian_history"]),
    )

    # Step 2: equilibrate the seed cap against the PF-CZM balance through
    # the engine SeederFactory wired above — the explicit<->implicit swap.
    options = build_relax_options(seeding_cfg)
    return equilibrate_and_write(pat, seed_out, run_cfg, spacing, grid_size, options, _DEMO_DIR)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)

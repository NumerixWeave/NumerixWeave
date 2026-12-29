"""Demo 07: Elastic + Phase-Field Fracture (AT1), NPZ-Seeded Damage.

Runs a quasi-static, small-strain FFT-Galerkin homogenization on a
32x32x16 voxel grid with a two-phase random-spheres microstructure and
a pre-existing planar-notch flaw seeded from an NPZ voxel array
(``damage_seed.npz``, built by ``make_damage_seed.py``) instead of an
analytic pattern. Monotonic uniaxial tension drives the seeded notch
to grow under AT1 (linear local dissipation) phase-field fracture.

Per completed load step this prints the required headline:

    loadpath_###_step_# ; converged (0|1): iterations_pf | iterations_mech

Usage:
    TI_BACKEND=cpu uv run python run.py
    TI_BACKEND=cuda uv run python run.py path/to/config.yaml
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import yaml

LOADPATH_ID = 1  # single monotonic uniaxial-tension ramp in this demo


def _resolve_initial_damage_paths(raw: dict, config_path: Path) -> None:
    """Resolve a relative ``initial_damage[].path`` against the config dir.

    Mirrors demo 03's ``_resolve_microstructure_path``: the voxel-NPZ
    loader (``tifft.Sim_managers.initial_damage._load_voxel_npz``) opens
    the path as given (CWD-relative), so a ``./damage_seed.npz`` in the
    YAML would only resolve when run from this directory. Rewriting it to
    an absolute path here lets the demo run from anywhere (e.g. the repo
    root, as the README documents).
    """
    entries = (raw.get("physics") or {}).get("damage", {}).get("initial_damage") or []
    for entry in entries:
        if entry.get("type") != "voxel":
            continue
        path = entry.get("path")
        if path and not Path(path).is_absolute():
            entry["path"] = str((config_path.parent / path).resolve())


def _print_headlines(results: list[Any], loadpath_id: int = LOADPATH_ID) -> None:
    """Print the required per-step console headline.

    ``loadpath_###_step_# ; converged (0|1): iterations_pf | iterations_mech``

    ``iterations_pf`` sums the FISTA ``iterations`` count across every
    outer PFF stagger in the step (``diagnostics["pff"]["fista_diagnostics"]``
    — one entry per stagger); with ``max_stagger: 1`` in this demo's
    config that is just the single stagger's FISTA iteration count.
    ``iterations_mech`` is the step's Newton iteration count
    (``diagnostics["mech"]["newton_iterations"]``).

    PF convergence is read off each stagger's own inner-solver
    ``fista_diagnostics[i]["converged"]`` (FISTA's box-constrained
    optimality check), NOT ``diagnostics["pff"]["converged"]``. That
    outer flag is ``final_delta < stagger_phi_tol`` — a cross-stagger
    fixed-point check meant for ``max_stagger > 1`` coupling. At
    ``max_stagger: 1`` (this demo, matching the proven demo 01/02
    recipe) it degenerates to "did phi stop changing this step", which
    reads False on every step where the seeded flaw is actually
    growing — a config artifact, not a solver failure. See the
    troubleshooting table in README.md.

    A step counts as converged only if both the mechanical Newton
    solve and every PFF stagger's inner FISTA solve converged.
    """
    for result in results:
        step_no = result.step + 1
        mech = result.diagnostics.get("mech") or {}
        pff = result.diagnostics.get("pff") or {}

        mech_converged = bool(mech.get("converged", False))
        mech_iters = int(mech.get("newton_iterations", 0))

        fista_diags = pff.get("fista_diagnostics", []) if pff else []
        if fista_diags:
            pf_converged = all(bool(d.get("converged", False)) for d in fista_diags)
        else:
            # No inner-solve records (e.g. an empty stagger loop): fall
            # back to the outer stagger flag, defaulting to converged
            # when damage is disabled entirely (no "pff" diagnostics).
            pf_converged = bool(pff.get("converged", True)) if pff else True
        pf_iters = sum(int(d.get("iterations", 0)) for d in fista_diags)

        converged = 1 if (mech_converged and pf_converged) else 0
        print(
            f"loadpath_{loadpath_id:03d}_step_{step_no} ; "
            f"converged ({converged}): {pf_iters} | {mech_iters}"
        )


def main(config_path: Path | None = None) -> None:
    import taichi as ti

    from tifft.Sim_managers.config.schema import SimConfig
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }[os.environ.get("TI_BACKEND", "cpu").lower()]
    ti.init(arch=backend, default_fp=ti.f64)
    ti.set_logging_level("critical")

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    _resolve_initial_damage_paths(raw, Path(config_path))
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    results = manager.run()
    _print_headlines(results)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)

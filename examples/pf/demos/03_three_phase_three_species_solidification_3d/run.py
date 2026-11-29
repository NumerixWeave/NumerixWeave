"""Demo 03: Three-phase three-species solidification, 3D — SCAFFOLD.

This slot is a physics scaffold.  The ``config.yaml`` in this directory
contains ``physics_complete: false`` and placeholder TODO values for all
material parameters.  Until the user supplies real physics values and sets
``physics_complete: true``, this script raises :class:`NotImplementedError`.

Transition contract
-------------------
1. **Default (scaffold) state** — ``physics_complete: false`` in config.yaml.
   Running this script raises ``NotImplementedError`` immediately (before
   Taichi is initialised or SimConfig is validated).

2. **Physics-ready state** — user fills in all TODO parameters and sets
   ``physics_complete: true``.  The guard passes; SimConfig validation runs.
   If any placeholder values remain invalid, ``pydantic.ValidationError``
   is raised with a clear field-level message.  Once the config is valid,
   the manager is constructed and ``run()`` is called.

This two-stage contract is covered by the PF examples hygiene tests and by
``tools/run_all_demos.py`` expecting the default scaffold guard.

Usage (once physics is supplied)::

    TI_BACKEND=cpu uv run python examples/pf/demos/03_three_phase_three_species_solidification_3d/run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml


def main(config_path: Path | None = None) -> None:
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"

    # ------------------------------------------------------------------
    # Guard: read the raw YAML first so we can check the sentinel key
    # BEFORE importing Taichi or constructing SimConfig.  SimConfig uses
    # extra="forbid" so the "physics_complete" key must be stripped from
    # the raw dict before model_validate is called (see below).
    # ------------------------------------------------------------------
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    physics_complete = raw.pop("physics_complete", False)

    if not physics_complete:
        raise NotImplementedError(
            "Physics parameters for demo 03 have not been supplied. "
            "Edit config.yaml: replace all TODO markers with real values "
            "and set  physics_complete: true  to unlock the simulation. "
            "See README.md in this directory for the full checklist."
        )

    # ------------------------------------------------------------------
    # Physics-ready path: initialise Taichi, validate config, run.
    # ------------------------------------------------------------------
    from tipf.backend import init_taichi_from_env, with_working_precision
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    # Metal runs in f32 (experimental; no f64 there), CPU/CUDA in f64.
    _, ti_type = init_taichi_from_env()

    # SimConfig.model_validate raises pydantic.ValidationError if any
    # TODO placeholder remains invalid (e.g. null interface_energy).
    cfg = SimConfig.model_validate(raw)
    cfg = with_working_precision(cfg, ti_type)
    manager = UnifiedSimManager(config=cfg)
    manager.run()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)

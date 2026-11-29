"""Demo 24: first-class cohesive-interface demo (GUI Workflows v2, P7-3).

Two linear-elastic HEX8 blocks bonded across a zero-thickness interface by a
STANDALONE cohesive traction-separation material (``materials[].Cohesive``,
plan §3 line 291). The far face of the bottom arm is clamped; the far face of
the top arm is opened in +z by a SHORT PRE-ONSET elastic ramp. The compliant
bulk arms sit in series ahead of the stiff interface and carry nearly all of
the applied opening, so this displacement-controlled solve stays below cohesive
onset: it does NOT drive the interface to ``sigma_n`` or trace softening.
Reaching onset would need a far-field ramp on the order of ``3e-4`` m, and the
post-onset branch is a snap-back that needs arc-length control — both beyond
this config-plus-regression demo's scope.

The mesh authors the interface as two coincident quad4 face sets
(``COHESIVE_QUAD4`` bottom + ``COHESIVE_QUAD4_TOP`` top); the config-aware
loader (``MeshFactory.create`` -> ``populate_cohesive_block``) pairs them into
the ``(n_elem, 2*nface)`` connectivity ``CohesiveInterface`` expects.

The authoritative traction-separation verification for this demo is the
regression ``apps/tifem/tests/regression/test_demo_cohesive_interface.py``,
which drives the real ``CohesiveInterface`` + ``CohesiveLaw`` on these exact
parameters — the same law-level check the shipped cohesive e2e/integration
tests use.

Usage::

    uv run python run.py                         # CPU, config.yaml next to this file
    uv run python run.py path/to/config.yaml     # custom config
    TI_BACKEND=cuda uv run python run.py         # GPU backend
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml


def main(config_path: Path | None = None) -> None:
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }.get(backend_name, ti.cpu)

    ti.init(arch=backend, default_fp=ti.f64, log_level=ti.CRITICAL, offline_cache=True)

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"

    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)

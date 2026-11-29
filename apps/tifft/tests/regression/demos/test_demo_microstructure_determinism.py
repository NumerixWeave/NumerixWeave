"""The seeded PFF demos (01, 02) regenerate their ``random_spheres`` phase deterministically,
byte-identical to the committed ``microstructure.npz`` the goldens are built on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[5]

# Locked golden schema: phase is int of shape grid.dims = (32, 32, 16) for both demos.
LOCKED_PHASE_SHAPE = (32, 32, 16)

DEMO_DIRS = {
    "demo01": REPO_ROOT / "examples/fft/demos/01_elastic_pff_random_spheres",
    "demo02": REPO_ROOT / "examples/fft/demos/02_constrained_damage",
}


def _rebuild_phase(demo_dir: Path) -> np.ndarray:
    """Rebuild a demo's phase through ``SimConfig`` + ``MicrostructureFactory.build`` (the demo path)."""
    from tifft.Sim_managers.config.schema import SimConfig
    from tifft.Sim_managers.factories.microstructure_factory import (
        MicrostructureFactory,
    )

    raw = yaml.safe_load((demo_dir / "config.yaml").read_text(encoding="utf-8"))
    cfg = SimConfig(**raw)
    return np.asarray(MicrostructureFactory.build(cfg.microstructure))


class TestDemoMicrostructureDeterminism:
    @pytest.mark.parametrize("demo", ["demo01", "demo02"])
    def test_demo_microstructure_loaded_deterministically(self, demo: str):
        demo_dir = DEMO_DIRS[demo]
        committed = np.load(demo_dir / "microstructure.npz")["phase"]

        # Locked-schema shape gate (golden phase is int (32, 32, 16)).
        assert committed.shape == LOCKED_PHASE_SHAPE, (
            f"{demo}: committed phase shape {committed.shape} != locked {LOCKED_PHASE_SHAPE}"
        )

        # Rebuild twice: identical to each other (no per-call randomness) and
        # identical to the committed copy (generator determinism contract).
        rebuilt_a = _rebuild_phase(demo_dir)
        rebuilt_b = _rebuild_phase(demo_dir)

        assert rebuilt_a.shape == LOCKED_PHASE_SHAPE, (
            f"{demo}: rebuilt phase shape {rebuilt_a.shape} != locked {LOCKED_PHASE_SHAPE}"
        )
        np.testing.assert_array_equal(
            rebuilt_a,
            rebuilt_b,
            err_msg=f"{demo}: factory.build is non-deterministic across calls",
        )
        np.testing.assert_array_equal(
            rebuilt_a,
            committed,
            err_msg=(
                f"{demo}: runtime-regenerated phase drifted from the committed "
                "microstructure.npz; re-freeze it and rebuild the golden"
            ),
        )

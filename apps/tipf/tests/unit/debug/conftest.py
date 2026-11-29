"""Fixtures for the tipf.debug tests: a live minimal-config manager and an on-simplex snapshot."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# ``tools/`` holds the legacy-case migrator that turns ``minimal_config_dict`` into a SimConfig.
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@pytest.fixture
def live_manager(minimal_config_dict, tmp_path):
    """A live ``UnifiedSimManager`` on the minimal config, writing into ``tmp_path``."""
    from tools.migrate_tipf_case import migrate

    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    nested = migrate(minimal_config_dict, verbose=False)
    nested["name"] = "debug_live"
    nested.setdefault("output", {})
    nested["output"]["directory"] = str(tmp_path)
    return UnifiedSimManager(SimConfig.model_validate(nested))


@pytest.fixture
def minimal_snapshot_npz(tmp_path: Path) -> Path:
    """A 4x4, 3-phase on-simplex snapshot ``.npz`` in the continuous-field schema."""
    import numpy as np

    nx, ny, n_phases = 4, 4, 3
    rng = np.random.default_rng(42)
    raw = rng.random((nx, ny, n_phases)).astype(np.float64)
    raw /= raw.sum(axis=-1, keepdims=True)
    c = rng.random((nx, ny, 1)).astype(np.float64)

    path = tmp_path / "debug_snapshot.npz"
    np.savez(
        path,
        schema_version=np.int32(1),
        dims=np.array([nx, ny], dtype=np.int32),
        phis=raw,
        c=c,
        step=np.int32(0),
        t=np.float64(0.0),
        dt=np.float64(1e-9),
    )
    return path

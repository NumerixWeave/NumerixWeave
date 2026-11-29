"""A manager run with ``output.handoff="both"`` writes tiprpo-readable handoff files."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# see lesson L045
_REPO_ROOT = Path(__file__).resolve().parents[5]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.migrate_tipf_case import migrate

from tipf.Sim_managers.config.schema import SimConfig
from tipf.Sim_managers.handoff import CONTINUOUS_FILENAME, LABEL_FILENAME
from tipf.Sim_managers.unified_manager import UnifiedSimManager
from tiprpo.pre.microstructure.generators import voxel_file
from tiprpo.pre.microstructure.order_parameter_voxel import order_parameter_voxel


@pytest.mark.integration
def test_run_writes_label_and_continuous_handoff_readable_by_tiprpo(
    minimal_config_dict: dict[str, Any], tmp_path: Path, taichi_initialized: Any
) -> None:
    nested = migrate(minimal_config_dict, verbose=False)
    nested["name"] = "handoff"
    nested.setdefault("output", {})
    nested["output"]["directory"] = str(tmp_path)
    nested["output"]["handoff"] = "both"
    cfg = SimConfig.model_validate(nested)
    UnifiedSimManager(cfg).run()

    out_dir = tmp_path / cfg.name
    labels = voxel_file(out_dir / LABEL_FILENAME)
    assert np.issubdtype(labels.dtype, np.integer)
    assert set(np.unique(labels).tolist()) <= set(range(cfg.materials.n_phases))

    phis = order_parameter_voxel(out_dir / CONTINUOUS_FILENAME, fields=("phis", "c"))["phis"]
    assert phis.ndim == 3
    assert phis.shape[-1] == cfg.materials.n_phases
    assert phis.dtype == np.float64  # cfg.optimization.ti_type defaults to f64
    np.testing.assert_allclose(phis.sum(axis=-1), 1.0, atol=1e-6, rtol=0)

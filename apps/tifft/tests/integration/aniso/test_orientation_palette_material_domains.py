"""Live orientation palette: rotation deduplication and palette-bound validation."""

from __future__ import annotations

import numpy as np
import pytest

from tifft.domains import MaterialDomainManager
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    MaterialConfig,
    OrientationConfig,
)


def _elastic_material(
    mat_id: int,
    orientation: OrientationConfig | None = None,
) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=10.0 + mat_id, G=4.0 + mat_id),
        orientation=orientation,
    )


def _explicit_orientation(R: np.ndarray) -> OrientationConfig:
    return OrientationConfig(palette=[{"input_form": "explicit_R", "R": np.asarray(R).tolist()}])


def test_global_palette_deduplicates_rotations_without_merging_material_domains():
    """Identity/shared rotations reuse indices while material domains stay distinct."""
    theta = 0.4
    c, s = np.cos(theta), np.sin(theta)
    shared_R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    materials = [
        _elastic_material(0),
        _elastic_material(1, _explicit_orientation(np.eye(3))),
        _elastic_material(2, _explicit_orientation(shared_R)),
        _elastic_material(3, _explicit_orientation(shared_R.copy())),
    ]
    phases = np.array([0, 1, 2, 3, 3, 2, 1, 0], dtype=np.int32).reshape(2, 2, 2)

    manager = MaterialDomainManager(phases=phases, materials=materials)
    manager.build_domains()

    palette = manager.R_palette.to_numpy()
    orient_ids = manager.orient_id.to_numpy()
    ids_by_material = {
        mat_id: int(np.unique(orient_ids[phases == mat_id]).item()) for mat_id in range(4)
    }

    assert palette.shape == (2, 3, 3)
    assert ids_by_material[0] == ids_by_material[1] == 0
    assert ids_by_material[2] == ids_by_material[3] != 0
    assert np.allclose(palette[0], np.eye(3))
    assert np.allclose(palette[ids_by_material[2]], shared_R)

    assert [domain.mat_id for domain in manager.domains] == [0, 1, 2, 3]
    assert [domain.domain_id for domain in manager.domains] == [0, 1, 2, 3]


def test_setup_orient_rejects_assignment_mutated_out_of_palette_bounds():
    """The live manager fails safely if a validated assignment is later corrupted."""
    orientation = OrientationConfig(
        palette=[{"input_form": "explicit_R", "R": np.eye(3).tolist()}],
        assignments=[{"orient_id": 0, "mat_ids": [0]}],
    )
    material = _elastic_material(0, orientation)
    object.__setattr__(material.orientation.assignments[0], "orient_id", 1)

    with pytest.raises(ValueError, match=r"requested local orient_id=1"):
        MaterialDomainManager(
            phases=np.zeros((1, 1, 1), dtype=np.int32),
            materials=[material],
        )

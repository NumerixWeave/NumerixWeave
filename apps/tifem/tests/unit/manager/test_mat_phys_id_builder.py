"""mat_phys_id_builder.build(config, mesh) returns per-element int32 material indices and
DomainManager physics bitmasks, and raises ConfigError on conflicting, missing or empty
region assignments."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Mesh.DomainManager import DomainManager
from tifem.Sim_managers.allocation.mat_phys_id_builder import ConfigError, build

ELASTIC = DomainManager.PHYS_ELASTIC
PLASTIC = DomainManager.PHYS_PLASTIC
PFF = DomainManager.PHYS_PFF


def _make_mesh(cell_sets_per_type: dict[str, dict[int, list[int]]]) -> SimpleNamespace:
    """Mock mesh from ``{et_name: {region_id: [local_elem_indices]}}``; offsets follow
    insertion order."""
    El_dict: dict[str, dict] = {}
    offset = 0
    for et, cs in cell_sets_per_type.items():
        all_local = [i for idxs in cs.values() for i in idxs]
        num_els = max(all_local) + 1 if all_local else 0
        El_dict[et] = {
            "num_els": num_els,
            "global_offset": offset,
            "cell_sets": {region_id: list(idxs) for region_id, idxs in cs.items()},
        }
        offset += num_els
    return SimpleNamespace(NELM=offset, el_type_names=list(El_dict), El_dict=El_dict)


def _partial_mesh(nelm: int, covered: list[int]) -> SimpleNamespace:
    return SimpleNamespace(
        NELM=nelm,
        el_type_names=["hexahedron"],
        El_dict={"hexahedron": {"num_els": nelm, "global_offset": 0, "cell_sets": {1: covered}}},
    )


def _make_mat(mat_id, regions, has_plastic=False, has_pff=False) -> SimpleNamespace:
    return SimpleNamespace(
        id=mat_id,
        regions=regions,
        Plastic=SimpleNamespace() if has_plastic else None,
        PF_model=SimpleNamespace() if has_pff else None,
    )


def _config(*materials) -> SimpleNamespace:
    return SimpleNamespace(materials=list(materials))


class TestBuild:
    def test_material_index_and_physics_bitmask_per_region(self):
        mesh = _make_mesh({"hexahedron": {1: [0, 1], 2: [2, 3], 3: [4, 5], 4: [6, 7]}})
        config = _config(
            _make_mat(0, [1]),
            _make_mat(1, [2], has_plastic=True),
            _make_mat(2, [3], has_pff=True),
            _make_mat(3, [4], has_plastic=True, has_pff=True),
        )

        mat_id, phys_id = build(config, mesh)

        assert isinstance(mat_id, np.ndarray) and isinstance(phys_id, np.ndarray)
        assert mat_id.dtype == np.int32 and phys_id.dtype == np.int32
        np.testing.assert_array_equal(mat_id, [0, 0, 1, 1, 2, 2, 3, 3])
        expected = [ELASTIC, ELASTIC | PLASTIC, ELASTIC | PFF, ELASTIC | PLASTIC | PFF]
        np.testing.assert_array_equal(phys_id, np.repeat(expected, 2))

    def test_single_material_with_no_regions_covers_all_elements(self):
        mesh = _make_mesh({"hexahedron": {1: [0, 1, 2, 3]}})
        mat_id, phys_id = build(_config(_make_mat(0, None)), mesh)

        np.testing.assert_array_equal(mat_id, 0)
        np.testing.assert_array_equal(phys_id, ELASTIC)
        assert len(mat_id) == 4

    def test_region_conflict_names_region(self):
        mesh = _make_mesh({"hexahedron": {1: [0, 1]}})
        with pytest.raises(ConfigError, match=r"conflict.*region_id=1"):
            build(_config(_make_mat(10, [1]), _make_mat(20, [1])), mesh)

    def test_unassigned_elements_are_reported(self):
        with pytest.raises(ConfigError, match=r"no material assignment.*\[1, 2\]"):
            build(_config(_make_mat(0, [1])), _partial_mesh(3, [0]))

    def test_empty_regions_rejected_in_multi_material_config(self):
        mesh = _make_mesh({"hexahedron": {1: [0, 1, 2, 3]}})
        with pytest.raises(ConfigError, match="empty"):
            build(_config(_make_mat(0, [1]), _make_mat(1, [])), mesh)

    def test_empty_materials_fails_before_assignment(self):
        mesh = _make_mesh({"hexahedron": {1: [0, 1, 2, 3]}})
        with pytest.raises(ConfigError, match=r"config\.materials is empty") as exc_info:
            build(_config(), mesh)
        assert "at least one material" in str(exc_info.value)
        assert "unassigned" not in str(exc_info.value).lower()


def test_output_builds_a_domain_manager():
    mesh = _make_mesh({"hexahedron": {1: [0, 1, 2, 3]}, "tetrahedron": {2: [0, 1, 2, 3]}})
    mat_id, phys_id = build(_config(_make_mat(0, [1]), _make_mat(1, [2])), mesh)

    conn_per_type = {}
    etype_id = np.empty(mesh.NELM, dtype=np.int32)
    for etype_int, et_name in enumerate(mesh.el_type_names):
        entry = mesh.El_dict[et_name]
        n, off = entry["num_els"], entry["global_offset"]
        conn_per_type[etype_int] = np.zeros((n, 8), dtype=np.int32)
        etype_id[off : off + n] = etype_int

    dm = DomainManager(
        conn_per_type=conn_per_type,
        etype_id=etype_id,
        mat_id=mat_id,
        phys_id=phys_id,
        centroids=np.zeros((mesh.NELM, 3), dtype=np.float64),
        nnodes=1,
        enable_permutation=False,
        enable_morton_sort=False,
    )
    dm.build_domains()
    dm.validate_all()

    assert len(dm.domains) == 2

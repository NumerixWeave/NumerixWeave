"""Partition shards per rank, the index and run records written by rank 0, collective failure,
and the run-level ``run_metadata.json`` written once, by rank 0, at the top of the output."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from _helpers.parallel_programs import global_mesh, output_program

from tidist.testing import RankFailure, run_ranks
from tifem.parallel.decomposition import centroid_slab, recursive_bisection
from tifem.parallel.local_mesh import build_local_mesh
from tifem.parallel.output import (
    INDEX_FILE,
    INDEX_FORMAT,
    RUN_METADATA_FILE,
    manager_writes_run_metadata,
    read_partition_shard,
    write_partition_shard,
    write_run_metadata,
    write_shard_index,
)


def test_three_ranks_write_shards_index_and_records(tmp_path):
    entries = run_ranks(3, output_program, str(tmp_path), None, init_taichi=False, timeout=120)
    assert entries[0] == entries[1] == entries[2]
    mesh = global_mesh()
    index = json.loads((tmp_path / INDEX_FILE).read_text())
    assert index["format"] == INDEX_FORMAT and index["format_version"] == 1
    assert index["size"] == 3 and index["axis"] == "x"
    assert index["global_elements"] == len(mesh.connectivity)
    assert index["global_nodes"] == len(mesh.points)
    assert [r["directory"] for r in index["ranks"]] == ["rank0000", "rank0001", "rank0002"]

    # Owned rows of every rank rebuild a global nodal field; element IDs cover every element once.
    field = mesh.points[:, 0] * 10.0 + mesh.points[:, 2]
    rebuilt = np.full(len(mesh.points), np.nan)
    elements = []
    for entry in index["ranks"]:
        shard = read_partition_shard(tmp_path / entry["partition"])
        local_values = field[shard["global_node_ids"]]
        owned = shard["owned_nodes"]
        assert np.all(np.isnan(rebuilt[shard["global_node_ids"][owned]]))
        rebuilt[shard["global_node_ids"][owned]] = local_values[owned]
        elements.extend(shard["global_element_ids"].tolist())
        assert int(shard["rank"]) == entry["rank"] and int(shard["size"]) == 3
    assert np.array_equal(rebuilt, field)
    assert sorted(elements) == list(range(len(mesh.connectivity)))

    run = json.loads((tmp_path / "parallel.json").read_text())
    assert run["elements_per_rank"] == [r["elements"] for r in index["ranks"]]
    assert run["transport"] == "loopback"
    for rank in range(3):
        record = json.loads((tmp_path / f"parallel_rank{rank:04d}.json").read_text())
        assert record["rank"] == rank and record["note"] == "test"
        assert record["nodes"] == record["owned_nodes"] + record["ghost_nodes"]


def test_a_failed_shard_raises_on_every_rank_and_publishes_nothing(tmp_path):
    with pytest.raises(RankFailure) as caught:
        run_ranks(3, output_program, str(tmp_path), 1, init_taichi=False, timeout=120)
    assert str(caught.value).count("rank 1: ") >= 3
    assert not (tmp_path / INDEX_FILE).exists()
    assert not (tmp_path / "rank0000" / "partition.npz").exists()
    assert not (tmp_path / "rank0002" / "partition.npz").exists()


def test_index_checks_rank_order_and_element_count(tmp_path):
    mesh = global_mesh()
    slab = centroid_slab(mesh.points, mesh.connectivity, 2, "x")
    entries = [
        write_partition_shard(
            tmp_path, build_local_mesh(mesh, slab.pieces[r], size=2, owned_only_sets=())
        )
        for r in range(2)
    ]
    with pytest.raises(ValueError, match=r"ranks 0\.\.1"):
        write_shard_index(tmp_path, entries[::-1], axis=0, global_elements=24, output_format="vtu")
    with pytest.raises(ValueError, match="hold 24 elements, the global mesh 25"):
        write_shard_index(tmp_path, entries, axis=0, global_elements=25, output_format="vtu")
    path = write_shard_index(tmp_path, entries, axis=0, global_elements=24, output_format="npz")
    index = json.loads(path.read_text())
    assert index["output_format"] == "npz" and index["decomposition"] == "centroid_slab"


def test_the_index_of_a_bisection_names_it_and_has_no_axis(tmp_path):
    mesh = global_mesh()
    cut = recursive_bisection(mesh.points, mesh.connectivity, 2)
    entries = [
        write_partition_shard(
            tmp_path, build_local_mesh(mesh, cut.pieces[r], size=2, owned_only_sets=())
        )
        for r in range(2)
    ]
    path = write_shard_index(
        tmp_path,
        entries,
        axis=cut.axis,
        global_elements=24,
        output_format="vtu",
        decomposition="recursive_bisection",
    )
    index = json.loads(path.read_text())
    assert index["format"] == INDEX_FORMAT
    assert index["decomposition"] == "recursive_bisection" and index["axis"] is None


def _config(decomposition):
    from tifem.Sim_managers.config.schema import SimConfig

    raw = {
        "name": "slab_run",
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            }
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 1.2e8, "nu": 0.29, "rho": 2700.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [{"field": "displacement", "region": "held", "value": 0.0}]
        },
        "solver": {
            "time": {"total": 3.0e-5, "dt": 1.0e-5},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": "unused", "frequency": 100, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    if decomposition != "none":
        raw["parallel"] = {"decomposition": decomposition}
        raw["allow_experimental"] = True
    return SimConfig(**raw)


def test_run_metadata_is_written_once_by_rank_zero_at_the_top(tmp_path):
    config = _config("centroid_slab")
    assert write_run_metadata(tmp_path, SimpleNamespace(rank=1), config) is None
    assert not (tmp_path / RUN_METADATA_FILE).exists()
    path = write_run_metadata(tmp_path, SimpleNamespace(rank=0), config)
    assert path == tmp_path / RUN_METADATA_FILE
    # The keys of the serial manager's file, so readers need not know the run was distributed.
    assert json.loads(path.read_text()) == {
        "app": "tifem",
        "config_name": "slab_run",
        "experimental_options": ["parallel.decomposition"],
    }
    assert not list(tmp_path.glob("rank*"))


def test_run_metadata_lists_the_law_of_a_law_card(tmp_path):
    """Law cards are refused with a decomposition at present, so the config is a stand-in."""
    params = {"sigma0": 2.0e8, "Q": 1.0e8, "b": 10.0, "backstress": []}
    card = SimpleNamespace(
        id=3,
        type="Law",
        Law=SimpleNamespace(name="Chaboche", params=params),
        Elastic=SimpleNamespace(E=2.0e11, nu=0.3),
        Physical=SimpleNamespace(rho=7850.0),
    )
    config = _config("centroid_slab").model_copy(update={"materials": [card]})
    path = write_run_metadata(tmp_path, SimpleNamespace(rank=0), config)
    (law,) = json.loads(path.read_text())["laws"]
    assert law["material_id"] == 3 and law["name"] == "Chaboche"
    assert law["params"]["sigma0"] == 2.0e8 and "provenance" not in law


def test_the_manager_writes_run_metadata_itself_only_without_a_decomposition():
    assert manager_writes_run_metadata(_config("none"))
    assert not manager_writes_run_metadata(_config("centroid_slab"))
    assert manager_writes_run_metadata(SimpleNamespace())

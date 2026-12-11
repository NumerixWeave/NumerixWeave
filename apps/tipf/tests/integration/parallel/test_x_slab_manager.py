"""``UnifiedSimManager`` with ``parallel.decomposition: x_slab`` on loopback ranks.

Config-to-manager runs at R = 1 and R = 2 through the distributed entry point: the
experimental option is recorded in ``run_metadata.json`` by rank 0 only, every rank writes
its own shards and run record, rank 0 writes the manifests and the serial-format handoff,
and the handoff shards reassemble the serial handoff (the output tests are in
``test_x_slab_output.py``). Refusals happen on every rank alike before any field is
allocated: a mechanical provider injected programmatically, ranks started with different
configs, a multi-rank context without a decomposition, and x_slab without a context. A
rank-local setup failure is raised on every rank with the failure's own exception type.
The shrunk demo configs (periodic 2-D, mixed-boundary 3-D) match their serial runs on two
ranks.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from tipf_slab_programs import (
    STEPS,
    rank_demo,
    rank_refusal,
    rank_run,
    rank_setup_failure,
    scenario_config,
    tolerance,
    violation,
)

from tidist.testing import run_ranks


def _ti_f64() -> dict:
    import taichi as ti

    return {"default_fp": ti.f64}


def _serial_handoff(name: str, directory: Path) -> np.ndarray:
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config(name, directory, decomposition="none", frequency=2)
    UnifiedSimManager(SimConfig.model_validate(raw)).run()
    with np.load(directory / name / "handoff_continuous.npz") as npz:
        return npz["phis"].copy()


@pytest.mark.parametrize("ranks", [1, 2])
def test_config_to_manager_run_writes_rank_safe_output(ranks: int, tmp_path) -> None:
    name = "3d_dirichlet_x_f64"
    results = run_ranks(ranks, rank_run, name, str(tmp_path), ti_init_kwargs=_ti_f64())
    assert [r["steps"] for r in results] == [STEPS] * ranks
    out = tmp_path / "x_slab" / name

    metadata = json.loads((out / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == ["parallel.decomposition"]

    run = json.loads((out / "parallel.json").read_text())
    assert run["ranks"] == ranks and run["decomposition"] == "x_slab"
    ranges = run["owned_ranges"]
    assert ranges[0][0] == 0 and ranges[-1][1] == run["global_shape"][0]
    for rank in range(ranks):
        record = json.loads((out / f"parallel_rank{rank:04d}.json").read_text())
        assert record["owned_range"] == ranges[rank]
        allocations = {entry["field"]: entry for entry in record["allocations"]}
        assert all(entry["int32_ok"] for entry in allocations.values())
        # The explicit run writes its Dirichlet x faces from the face values: no prescribed
        # values, free mask or lift scratch at the storage shape. The neighbor map has one
        # record per axis.
        assert {name for name, entry in allocations.items() if entry["kind"] == "field"} == {
            "phis",
            "phis_rates",
            "energy_density",
            "neighbor_map.x",
            "neighbor_map.y",
            "neighbor_map.z",
        }
        assert allocations["neighbor_map.x"]["components"] == 3
        sent = record["exchange_bytes_per_refresh"]["phis"]["sent"]
        # Dirichlet x: one plane of 5 x 4 f64 values per internal cut side.
        assert sent == (0 if ranks == 1 else 5 * 4 * 8)

    shards = json.loads((out / "shards_manifest.json").read_text())
    assert shards["status"] == "complete"
    assert [s["step"] for s in shards["steps"]] == [0, 2]
    for step in (0, 2):
        for rank in range(ranks):
            assert (out / "shards" / f"{name}_t{step:06d}_rank{rank:04d}.npz").is_file()

    handoff = json.loads((out / "handoff_manifest.json").read_text())
    blocks = []
    for shard in handoff["shards"]:
        with np.load(out / shard["continuous"]) as npz:
            assert int(npz["global_start"]) == shard["owned_range"][0]
            blocks.append(npz["phis"].copy())
    serial = _serial_handoff(name, tmp_path / "serial")
    np.testing.assert_allclose(np.concatenate(blocks, axis=0), serial, rtol=1e-10, atol=1e-10)
    # Rank 0 also streams the shards into the serial-format archive.
    with np.load(out / "handoff_continuous.npz") as npz:
        np.testing.assert_array_equal(npz["phis"], serial)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("mechanical_provider", "mechanical driving force"),
        ("different_configs", "different configurations"),
    ],
)
def test_refusal_is_collective_and_precedes_allocation(case: str, reason: str, tmp_path) -> None:
    results = run_ranks(2, rank_refusal, case, str(tmp_path), ti_init_kwargs=_ti_f64())
    assert {r["type"] for r in results} == {"SlabRefused"}
    assert len({r["message"] for r in results}) == 1
    assert reason in results[0]["message"]
    assert {r["trees_added"] for r in results} == {0}


def test_multi_rank_context_needs_a_decomposition(tmp_path) -> None:
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config("2d_periodic_f64", tmp_path, decomposition="none")

    class _TwoRanks:
        size = 2

    with pytest.raises(ValueError, match=r"parallel\.decomposition is 'none'"):
        UnifiedSimManager(SimConfig.model_validate(raw), context=_TwoRanks())


def test_x_slab_without_a_context_points_to_the_entry_point(tmp_path) -> None:
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config("2d_periodic_f64", tmp_path)
    with pytest.raises(ValueError, match=r"python -m tipf\.parallel"):
        UnifiedSimManager(SimConfig.model_validate(raw))


def test_setup_failure_keeps_its_exception_type(tmp_path) -> None:
    results = run_ranks(2, rank_setup_failure, str(tmp_path), ti_init_kwargs=_ti_f64())
    assert {r["type"] for r in results} == {"ValueError"}
    assert len({r["message"] for r in results}) == 1
    assert results[0]["message"].startswith("rank 1: ")
    assert "injected setup failure" in results[0]["message"]
    assert [r["cause"] for r in results] == [None, "ValueError"]


@pytest.mark.parametrize(
    ("demo", "n_steps", "dt"),
    [
        ("01a_three_phase_liquid_layer_gb_2d/config_binary_ac_periodic.yaml", 10, None),
        # The demo's dt = 1e-9 moves phi by about 1e-20 per step, below f64 resolution; 1.5e9
        # is about half the 3-D explicit limit and relaxes the front measurably.
        ("05_binary_allen_cahn_mixed_bc_3d/config.yaml", 10, 1.5e9),
    ],
    ids=["01a_periodic_2d", "05_mixed_bc_3d"],
)
def test_demo_config_matches_serial_on_two_ranks(
    demo: str, n_steps: int, dt: float | None, tmp_path
) -> None:
    """A demo config with the opt-in and the decomposition added, shortened to ``n_steps``."""
    path = Path(__file__).resolve().parents[5] / "examples/pf/demos" / demo
    results = run_ranks(
        2, rank_demo, str(path), str(tmp_path), n_steps, dt, ti_init_kwargs=_ti_f64(), timeout=300
    )
    assert [r["start"] for r in results] == sorted(r["start"] for r in results)
    distributed = np.concatenate([r["phis"] for r in results], axis=0)
    serial = results[0]["serial"]
    assert distributed.dtype == serial.dtype == np.float64
    ratio = violation(distributed, serial, tolerance(serial.dtype))
    assert ratio <= 1.0, (demo, ratio)
    # The front relaxes by far more than the tolerance over the compared steps.
    assert float(np.max(np.abs(serial - results[0]["serial_ic"]))) > 1.0e-3


def test_demo_config_runs_as_one_slab(tmp_path) -> None:
    """The mixed-BC demo with only the opt-in and decomposition added runs at R = 1."""
    from tidist import serial_context
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    demo = Path(__file__).resolve().parents[5] / (
        "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"
    )
    raw = yaml.safe_load(demo.read_text(encoding="utf-8"))
    raw["output"]["directory"] = str(tmp_path / "slab")
    raw["time"]["n_steps"] = 2
    raw["parallel"] = {"decomposition": "x_slab", "check_halos": True}
    raw["allow_experimental"] = True
    with pytest.warns(Warning, match="parallel.decomposition"):
        manager = UnifiedSimManager(SimConfig.model_validate(raw), context=serial_context())
        manager.run()
    assert manager._grid.owned_count == manager._grid.global_size[0]

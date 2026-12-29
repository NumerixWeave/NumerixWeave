"""``python -m tifem.parallel`` on two loopback CPU ranks, started as a user starts it.

The config is demo 26's ``config_3d_ranks.yaml`` on a coarse mesh of its generator, a few steps
long, with one CPU thread per rank, so that a run repeats bit for bit. Compared are the files:

- with the manager called directly on two ranks: every dump exactly, since the launcher adds
  nothing to the numbers;
- with the manager called directly on one rank: the erosion flags exactly, the other fields
  within 1e-10 (relative, plus 1e-10 of the field's largest value), as in
  ``test_parallel_explicit_coupled.py``.

An exception on one rank ends the job while the other rank is blocked, and a run with more ranks
than elements ends with the reason.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers import parallel_launch
from _helpers.parallel_coupled import DEMO, write_mesh

from tidist.testing import run_ranks

STEPS = 6
RTOL = 1e-10
NODAL = ("displacement", "velocity", "phi_spall", "phi_shear")
ELEMENT = ("peeq", "eroded")
TIMEOUT_S = 1800


@pytest.fixture(scope="module", autouse=True)
def cpu_ranks():
    """CPU ranks with one thread each and no kernel cache, whatever the lane sets.

    ``TI_ARCH`` would override the arch of every ``ti.init``, and ``NW_TIDIST_TRANSPORT`` names
    the transport of an ``auto`` run outside the loopback launcher.
    """
    with pytest.MonkeyPatch.context() as patch:
        for name in ("TI_ARCH", "NW_TIDIST_TRANSPORT"):
            patch.delenv(name, raising=False)
        patch.setenv("TI_BACKEND", "cpu")
        patch.setenv("TI_CPU_MAX_NUM_THREADS", "1")
        patch.setenv("TI_OFFLINE_CACHE", "0")
        yield


def _loopback(ranks, target, *args, limit=TIMEOUT_S):
    """``python -m tidist.loopback`` on ``target``; the launcher itself stops its ranks after
    ``limit`` seconds."""
    command = [sys.executable, "-m", "tidist.loopback", "-n", str(ranks), "--timeout", str(limit)]
    return subprocess.run(
        [*command, str(target), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=limit + 120,
    )


def _write_config(directory: Path, name: str, *, ranks: bool = True, mesh: str = "shell.inp"):
    """The demo's config with the mesh, length and output of this test; returns both paths."""
    raw = yaml.safe_load((DEMO / "config_3d_ranks.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(directory / mesh)
    raw["solver"]["time"]["n_steps"] = STEPS
    output = directory / name
    raw["output"] = {
        "directory": str(output),
        "format": "npz",
        "frequency": 1,
        "fields": [*NODAL, *ELEMENT],
    }
    if not ranks:
        del raw["parallel"], raw["allow_experimental"]
    path = directory / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path, output


def _run_directly(ranks: int, config: Path) -> None:
    run_ranks(
        ranks,
        parallel_launch.run_manager,
        str(config),
        ti_init_kwargs={"default_fp": ti.f64},
        timeout=TIMEOUT_S,
    )


@pytest.fixture(scope="module")
def launched(tmp_path_factory):
    """The directory of the coarse shell and the output of the launched run."""
    directory = tmp_path_factory.mktemp("launcher")
    write_mesh(directory, "shell")
    config, output = _write_config(directory, "launched")
    done = _loopback(2, "tifem.parallel", config)
    assert done.returncode == 0, done.stderr[-8000:]
    return directory, output


def _files(root: Path) -> dict[str, Path]:
    """The partition shard and the dumped fields of both ranks, by path below ``root``."""
    return {
        str(path.relative_to(root)): path
        for rank in range(2)
        for pattern in ("partition.npz", "step_*/*.np[yz]")
        for path in (root / f"rank{rank:04d}").glob(pattern)
    }


def _arrays(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".npy":
        return {"values": np.load(path)}
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def test_the_launched_run_is_the_directly_called_one_bit_for_bit(launched):
    directory, output = launched
    config, direct = _write_config(directory, "direct")
    _run_directly(2, config)
    mine, theirs = _files(output), _files(direct)
    assert mine.keys() == theirs.keys()
    dumps = {name for name in mine if "/step_" in name}
    assert len({Path(name).parent for name in dumps}) >= 2 * STEPS
    for name, path in mine.items():
        got, expected = _arrays(path), _arrays(theirs[name])
        assert got.keys() == expected.keys(), name
        for key in got:
            np.testing.assert_array_equal(got[key], expected[key], err_msg=f"{name}: {key}")


def test_the_launched_run_matches_the_serial_run(launched):
    directory, output = launched
    config, serial = _write_config(directory, "serial", ranks=False)
    _run_directly(1, config)
    steps = sorted(path.name for path in serial.glob("step_*"))
    assert len(steps) >= STEPS
    shards = [_arrays(output / f"rank{rank:04d}" / "partition.npz") for rank in range(2)]
    owned = np.concatenate([s["global_node_ids"][s["owned_nodes"]] for s in shards])
    elements = np.concatenate([s["global_element_ids"] for s in shards])
    last = steps[-1]
    for name in (*NODAL, *ELEMENT):
        reference = np.load(serial / last / f"{name}.npy")
        rows = [np.load(output / f"rank{r:04d}" / last / f"{name}.npy") for r in range(2)]
        if name in NODAL:
            ids = owned
            rows = [row[shard["owned_nodes"]] for row, shard in zip(rows, shards, strict=True)]
        else:
            ids = elements
        assert len(np.unique(ids)) == len(ids) == len(reference), name
        whole = np.empty_like(reference)
        whole[ids] = np.concatenate(rows)
        if name == "eroded":
            np.testing.assert_array_equal(whole, reference)
            continue
        largest = float(np.abs(reference).max())
        np.testing.assert_allclose(whole, reference, rtol=RTOL, atol=RTOL * largest, err_msg=name)
        if name in ("displacement", "velocity"):
            assert largest > 0.0, name


def test_the_launched_run_writes_the_records_of_a_decomposed_run(launched):
    _, output = launched
    metadata = json.loads((output / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == ["parallel.decomposition"]
    assert (output / "shards_index.json").is_file()
    records = [json.loads((output / f"parallel_rank{r:04d}.json").read_text()) for r in range(2)]
    assert [(r["rank"], r["size"], r["transport"]) for r in records] == [
        (0, 2, "loopback"),
        (1, 2, "loopback"),
    ]


def test_an_exception_on_one_rank_ends_all_ranks(tmp_path):
    """Rank 0 sleeps far longer than the limit, so only the end of rank 1 can stop it."""
    config, _ = _write_config(tmp_path, "failing")
    assert parallel_launch.BLOCKED_S > 600
    done = _loopback(2, Path(parallel_launch.__file__), config, limit=600)
    assert done.returncode == 1
    assert "tifem.parallel: exception on rank 1 of 2; aborting the job" in done.stderr
    assert "OSError: no space left for rank 1" in done.stderr
    assert "stopped rank 0" in done.stderr
    assert "timed out" not in done.stderr


def test_more_ranks_than_elements_end_with_the_reason(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("gen_mesh_26", DEMO / "gen_mesh.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    # One element: the target edge is longer than the ring.
    print(generator.write(tmp_path / "one.inp", 1.0e-2, 1, 1.0e-3))
    config, _ = _write_config(tmp_path, "one", mesh="one.inp")
    done = _loopback(2, "tifem.parallel", config, limit=600)
    assert done.returncode == 1
    assert "cannot cut 1 elements into 2 pieces" in done.stderr
    assert "timed out" not in done.stderr


def test_a_refused_run_exits_with_status_two():
    """Outside any launcher: the process itself reports the status."""
    config = DEMO / "config_3d.yaml"
    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")}
    done = subprocess.run(
        [sys.executable, "-m", "tifem.parallel", str(config)],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    assert done.returncode == 2, done.stderr[-4000:]
    assert "refused: the config has no decomposition to run" in done.stderr
    assert "Traceback" not in done.stderr

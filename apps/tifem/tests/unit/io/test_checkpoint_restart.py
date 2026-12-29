"""RestartConfig validation, CheckpointManager save/load/prune and the strategy checkpoint hook."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import (
    RestartConfig,
    SimConfig,
)


@pytest.fixture
def minimal_config_dict(tmp_path):
    return {
        "name": "test_restart",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "quasi_static"},
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ]
        },
        "solver": {"time": {"total": 1.0, "dt": 0.1}},
        "output": {
            "directory": str(tmp_path / "results"),
            "frequency": 5,
            "fields": ["displacement"],
        },
    }


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"checkpoint_frequency": -1}, "checkpoint_frequency"),
        ({"restart_from": Path("/tmp/ckpt"), "restart_step": -10}, "restart_step"),
        ({"keep_last": 0}, "keep_last"),
        ({"checkpoint_freq": 100}, "checkpoint_freq"),
    ],
    ids=["negative_frequency", "negative_restart_step", "keep_last_zero", "unknown_key"],
)
def test_restart_config_rejects_invalid(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        RestartConfig(**kwargs)


def test_simconfig_parses_restart_block(minimal_config_dict):
    minimal_config_dict["restart"] = {
        "checkpoint_frequency": 50,
        "checkpoint_directory": "/tmp/ckpt",
        "keep_last": 5,
    }
    restart = SimConfig.model_validate(minimal_config_dict).restart
    assert restart.checkpoint_frequency == 50
    assert restart.checkpoint_directory == Path("/tmp/ckpt")
    assert restart.keep_last == 5


class TestCheckpointManager:
    def _make_manager(self, tmp_path, frequency=5, keep_last=3):
        from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

        rc = RestartConfig(
            checkpoint_frequency=frequency,
            checkpoint_directory=tmp_path / "checkpoints",
            keep_last=keep_last,
        )
        field_names = frozenset(["Displacement", "Stress", "Velocity"])
        return CheckpointManager(rc, field_names, config_hash="abc123")

    def _make_sim(self, nnodes=10, nelm=4, ngp=8):
        sim = MagicMock()

        disp_data = np.random.rand(nnodes, 3)
        sim.Displacement.to_numpy.return_value = disp_data
        sim.Displacement.from_numpy = MagicMock()

        stress_data = np.random.rand(nelm, ngp, 6)
        sim.Stress.to_numpy.return_value = stress_data
        sim.Stress.from_numpy = MagicMock()

        vel_data = np.random.rand(nnodes, 3)
        sim.Velocity.to_numpy.return_value = vel_data
        sim.Velocity.from_numpy = MagicMock()

        sim.has_field = None
        del sim.has_field

        return sim, disp_data, stress_data, vel_data

    def test_should_save_on_frequency_multiples_only(self, tmp_path):
        from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

        mgr = self._make_manager(tmp_path, frequency=10)
        assert [mgr.should_save(s) for s in (0, 5, 10, 15, 20)] == [False, False, True, False, True]

        disabled = CheckpointManager(RestartConfig(checkpoint_frequency=0), frozenset())
        assert disabled.enabled is False
        assert disabled.should_save(100) is False

    def test_save_creates_files(self, tmp_path):
        mgr = self._make_manager(tmp_path)
        sim, _, _, _ = self._make_sim()

        step_dir = mgr.save(sim, step=100, time=0.05, dt=1e-6)

        assert step_dir.exists()
        assert (step_dir / "fields.npz").exists()
        assert (step_dir / "metadata.json").exists()

        meta = json.loads((step_dir / "metadata.json").read_text())
        assert meta["step"] == 100
        assert meta["time"] == 0.05
        assert meta["dt"] == 1e-6
        assert meta["config_hash"] == "abc123"
        assert meta["n_fields"] == 3

    def test_save_load_roundtrip(self, tmp_path):
        mgr = self._make_manager(tmp_path)
        sim, disp_orig, stress_orig, vel_orig = self._make_sim()

        mgr.save(sim, step=100, time=0.05, dt=1e-6)

        load_sim, _, _, _ = self._make_sim()

        from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

        load_rc = RestartConfig(
            restart_from=tmp_path / "checkpoints",
            restart_step=100,
        )
        load_mgr = CheckpointManager(load_rc, frozenset(), config_hash="abc123")

        step, time, dt = load_mgr.load(load_sim, step=100)

        assert step == 100
        assert time == 0.05
        assert dt == 1e-6

        loaded_disp = load_sim.Displacement.from_numpy.call_args[0][0]
        np.testing.assert_array_equal(loaded_disp, disp_orig)

        loaded_stress = load_sim.Stress.from_numpy.call_args[0][0]
        np.testing.assert_array_equal(loaded_stress, stress_orig)

        loaded_vel = load_sim.Velocity.from_numpy.call_args[0][0]
        np.testing.assert_array_equal(loaded_vel, vel_orig)

    def test_load_latest(self, tmp_path):
        mgr = self._make_manager(tmp_path)
        sim, _, _, _ = self._make_sim()

        mgr.save(sim, step=10, time=0.01, dt=1e-6)
        mgr.save(sim, step=20, time=0.02, dt=1e-6)
        mgr.save(sim, step=30, time=0.03, dt=1e-6)

        from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

        load_rc = RestartConfig(restart_from=tmp_path / "checkpoints")
        load_mgr = CheckpointManager(load_rc, frozenset())

        load_sim, _, _, _ = self._make_sim()

        step, time, _dt = load_mgr.load(load_sim)
        assert step == 30
        assert time == pytest.approx(0.03)

    def test_load_missing_raises(self, tmp_path):
        from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

        load_rc = RestartConfig(restart_from=tmp_path / "nonexistent")
        load_mgr = CheckpointManager(load_rc, frozenset())

        with pytest.raises(FileNotFoundError):
            load_mgr.load(MagicMock(), step=999)

    def test_prune_keeps_n(self, tmp_path):
        mgr = self._make_manager(tmp_path, keep_last=2)
        sim, _, _, _ = self._make_sim()

        for s in [10, 20, 30, 40]:
            mgr.save(sim, step=s, time=s * 0.001, dt=1e-6)

        ckpt_dir = tmp_path / "checkpoints"
        remaining = sorted(d.name for d in ckpt_dir.iterdir() if d.is_dir())
        assert len(remaining) == 2
        assert "step_00000030" in remaining
        assert "step_00000040" in remaining

    def test_checkpoints_set_aside_are_neither_found_nor_pruned(self, tmp_path, caplog):
        from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

        sim, _, _, _ = self._make_sim()
        first = self._make_manager(tmp_path)
        for step in (10, 20, 30):
            first.save(sim, step=step, time=step * 0.001, dt=1e-6)
        folder = tmp_path / "checkpoints"

        def names():
            return sorted(path.name for path in folder.iterdir())

        def manager(directory, frequency=10):
            restart = RestartConfig(
                checkpoint_frequency=frequency,
                checkpoint_directory=directory,
                restart_from=folder,
                keep_last=1,
            )
            return CheckpointManager(restart, frozenset(["Displacement", "Stress", "Velocity"]))

        # A run that writes no checkpoint, or writes them elsewhere, leaves the folder alone.
        before = names()
        manager(folder, frequency=0).set_aside_later(10)
        manager(tmp_path / "other").set_aside_later(10)
        assert names() == before

        resumed = manager(folder)
        with caplog.at_level(logging.WARNING):
            resumed.set_aside_later(10)
        assert names() == ["step_00000010", "superseded_00000020", "superseded_00000030"]
        assert "step_00000030 -> superseded_00000030" in caplog.text
        assert resumed.load(sim)[0] == 10
        resumed.save(sim, step=20, time=0.02, dt=1e-6)  # prunes step 10 and nothing else
        assert names() == ["step_00000020", "superseded_00000020", "superseded_00000030"]
        resumed.set_aside_later(10)  # a second time, under a free name
        assert "superseded_00000020_2" in names() and len(names()) == 3

    def test_a_new_run_sets_the_manifests_of_a_decomposed_run_aside(self, tmp_path):
        """Their shards stay, and a decomposed run does not take them as the latest."""
        from tidist import serial_context
        from tidist.checkpoint import ShardedCheckpoint

        folder = tmp_path / "checkpoints"
        ranks = ShardedCheckpoint(serial_context(), folder, identity={})
        for step in (10, 20):
            ranks.save(step, [])
        shards = sorted(folder.glob("*.npz"))
        assert ranks.steps() == [10, 20] and len(shards) == 2

        new = self._make_manager(tmp_path)
        new.set_aside_later(None)
        assert ranks.steps() == []
        assert len(list(folder.glob("step_*.abandoned_*.json"))) == 2
        ranks.save(5, [])  # deletes every shard that no manifest names
        assert set(shards) < set(folder.glob("*.npz"))

    def test_config_hash_mismatch_warns(self, tmp_path, caplog):
        import logging

        mgr = self._make_manager(tmp_path)
        sim, _, _, _ = self._make_sim()
        mgr.save(sim, step=10, time=0.01, dt=1e-6)

        from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

        load_rc = RestartConfig(restart_from=tmp_path / "checkpoints")
        load_mgr = CheckpointManager(load_rc, frozenset(), config_hash="different_hash")

        load_sim, _, _, _ = self._make_sim()

        with caplog.at_level(logging.WARNING):
            load_mgr.load(load_sim, step=10)

        assert any("hash mismatch" in r.message.lower() for r in caplog.records)


def test_config_hash_is_deterministic_and_content_sensitive():
    from tifem.Sim_managers.strategies.checkpoint import compute_config_hash

    h = compute_config_hash({"name": "a", "dt": 0.001})
    assert h == compute_config_hash({"name": "a", "dt": 0.001})
    assert len(h) == 16
    assert h != compute_config_hash({"name": "b", "dt": 0.001})


#: An elastic configuration and its hashes, computed by the code before mesh.table_element
#: existed. A key added later must leave them unchanged while it is unset, or checkpoints
#: written before it are refused.
_HASHED_CONFIG = {
    "name": "test_ckpt",
    "mesh": {"file": "mesh.inp", "element_type": "hex8"},
    "physics": {"mechanics": {"analysis_type": "quasi_static"}},
    "materials": [
        {
            "id": 0,
            "regions": [1],
            "type": "Elastic",
            "Elastic": {"E": 210000, "nu": 0.3, "rho": 7850},
        }
    ],
    "boundary_conditions": {"dirichlet": [], "loads": []},
    "solver": {"time": {"total": 1.0, "dt": 0.1}},
}
_PINNED_CONFIG_HASH = "5399ea13462c9a0c"
_PINNED_CONSTITUTIVE_HASH = "c933daaddfce4cd6"


def test_an_unset_table_element_leaves_the_checkpoint_hashes_unchanged():
    from tifem.Sim_managers.strategies.checkpoint import (
        compute_config_hash,
        constitutive_hash,
        hashed_config_dict,
    )

    config = SimConfig.model_validate(_HASHED_CONFIG)
    assert config.mesh.table_element is None
    hashed = hashed_config_dict(config)
    assert "table_element" not in hashed["mesh"]
    assert compute_config_hash(hashed) == _PINNED_CONFIG_HASH
    assert constitutive_hash(hashed) == _PINNED_CONSTITUTIVE_HASH
    # once set, the key is part of the configuration hash; the cards and physics are not
    config.mesh.table_element = "hex8_table"
    hashed = hashed_config_dict(config)
    assert hashed["mesh"]["table_element"] == "hex8_table"
    assert compute_config_hash(hashed) != _PINNED_CONFIG_HASH
    assert constitutive_hash(hashed) == _PINNED_CONSTITUTIVE_HASH


def test_the_default_strain_offset_of_a_power_law_card_is_not_hashed():
    """``Plastic.p0`` was added later with the value the law always used."""
    from tifem.Sim_managers.strategies.checkpoint import (
        compute_config_hash,
        constitutive_hash,
        hashed_config_dict,
    )

    def hashed(**extra):
        card = {
            "id": 0,
            "regions": [1],
            "type": "PowerLawSimp",
            "Elastic": {"E": 210000, "nu": 0.3, "rho": 7850},
            "Plastic": {"sigma0": 350.0, "K": 900.0, "n": 0.15, **extra},
            "Thermal": {"specific_heat": 460.0},
        }
        return hashed_config_dict(SimConfig.model_validate({**_HASHED_CONFIG, "materials": [card]}))

    unset = hashed()
    assert "p0" not in unset["materials"][0]["Plastic"]
    assert compute_config_hash(hashed(p0=1.0e-4)) == compute_config_hash(unset)
    other = hashed(p0=2.0e-4)
    assert compute_config_hash(other) != compute_config_hash(unset)
    assert constitutive_hash(other) != constitutive_hash(unset)


def test_the_default_drop_strain_of_a_gtn_card_is_not_hashed():
    """``GTN.coalescence_drop_strain`` was added later: a card without it keeps its hash."""
    from tifem.Sim_managers.strategies.checkpoint import (
        compute_config_hash,
        constitutive_hash,
        hashed_config_dict,
    )

    def hashed(**extra):
        card = {
            "id": 0,
            "regions": [1],
            "type": "PowerLawModel",
            "Elastic": {"E": 210000, "nu": 0.3, "rho": 7850},
            "Plastic": {
                "sigma0": 350.0,
                "eps0": 0.002,
                "n": 0.15,
                "edot0": 1.0,
                "m": 0.0,
                "k": 0.0,
                "T_melt": 1793.0,
            },
            "Thermal": {"specific_heat": 460.0, "QT_factor": 0.0},
            "GTN": {
                "q1": 1.5,
                "q2": 1.0,
                "fc": 0.15,
                "ff": 0.25,
                "f_N": 0.0,
                "initial_void_fraction": 0.01,
                "update_flag": "implicit",
                **extra,
            },
        }
        mechanics = {"analysis_type": "quasi_static", "formulation": "total_lagrangian"}
        physics = {"mechanics": mechanics, "damage": {"enabled": True, "model": "gtn"}}
        raw = {**_HASHED_CONFIG, "materials": [card], "physics": physics}
        return hashed_config_dict(SimConfig.model_validate(raw))

    unset = hashed()
    assert "coalescence_drop_strain" not in unset["materials"][0]["GTN"]
    default = hashed(coalescence_drop_strain=0.05)
    assert compute_config_hash(default) == compute_config_hash(unset)
    other = hashed(coalescence_drop_strain=0.1)
    assert constitutive_hash(other) != constitutive_hash(unset)


def test_an_unset_monolithic_block_is_not_hashed():
    from tifem.Sim_managers.strategies.checkpoint import (
        _drop_unset_solver_keys,
        compute_config_hash,
    )

    def hashed(solver):
        config = {"name": "a", "solver": solver}
        _drop_unset_solver_keys(config)
        return compute_config_hash(config)

    # The hash of {"name": "a", "solver": {"time": {"dt": 0.1}}}, which has no such key.
    without = compute_config_hash({"name": "a", "solver": {"time": {"dt": 0.1}}})
    assert hashed({"time": {"dt": 0.1}, "monolithic": None}) == without
    assert hashed({"time": {"dt": 0.1}, "monolithic": {"max_iters": 30}}) != without


class TestStrategyCheckpointIntegration:
    def _make_strategy(self, tmp_path, ckpt_freq=5):
        from tifem.Sim_managers.strategies.base import (
            SolveStrategyBase,
            StepResult,
        )

        config = SimConfig.model_validate(
            {
                "name": "test_ckpt",
                "mesh": {"file": "mesh.inp", "element_type": "hex8"},
                "physics": {"mechanics": {"analysis_type": "quasi_static"}},
                "materials": [
                    {
                        "id": 0,
                        "regions": [1],
                        "type": "Elastic",
                        "Elastic": {"E": 210000, "nu": 0.3, "rho": 7850},
                    }
                ],
                "boundary_conditions": {"dirichlet": [], "loads": []},
                "solver": {"time": {"total": 1.0, "dt": 0.1}},
                "output": {
                    "directory": str(tmp_path / "out"),
                    "frequency": 100,
                    "fields": ["displacement"],
                },
                "restart": {
                    "checkpoint_frequency": ckpt_freq,
                    "checkpoint_directory": str(tmp_path / "ckpt"),
                    "keep_last": 5,
                },
            }
        )

        class TestStrategy(SolveStrategyBase):
            def __init__(self, cfg, comps):
                super().__init__(cfg, comps)
                self._call_count = 0

            def initialize(self):
                self.dt = self._config.solver.time.dt

            def _step(self):
                self._call_count += 1
                new_time = self._time + self._dt
                return StepResult(step=self._step_count, time=new_time, dt=self._dt, converged=True)

            def _get_output_fields(self):
                return {"displacement": np.zeros((10, 3))}

            def _get_sim(self):
                sim = MagicMock()
                del sim.has_field
                sim.Displacement.to_numpy.return_value = np.zeros((10, 3))
                return sim

        return TestStrategy(config, None)

    @pytest.mark.parametrize(("freq", "expected"), [(5, {"step_00000005"}), (0, set())])
    def test_execute_writes_checkpoints_at_frequency(self, tmp_path, freq, expected):
        self._make_strategy(tmp_path, ckpt_freq=freq).execute()
        ckpt_dir = tmp_path / "ckpt"
        found = {d.name for d in ckpt_dir.iterdir() if d.is_dir()} if ckpt_dir.exists() else set()
        assert expected <= found
        if not expected:
            assert found == set()


class _ArrayField:
    def __init__(self, data):
        self.data = np.array(data)
        self.uploads = 0
        self.reject_next = False

    def to_numpy(self):
        return self.data.view()

    def from_numpy(self, value):
        self.uploads += 1
        self.data[:] = value
        if self.reject_next:
            self.reject_next = False
            raise RuntimeError("simulated upload failure")


def _production_checkpoint(tmp_path, owner):
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout, CheckpointManager

    layout = CheckpointLayout({"storage": "global-original"}, True, "known-legacy-identity")
    directory = tmp_path / "checkpoints"
    restart = RestartConfig(checkpoint_directory=directory, restart_from=directory)
    manager = CheckpointManager(
        restart,
        frozenset({"a", "b"}),
        layout=layout,
    )
    path = manager.save(owner, step=1, time=0.1, dt=0.1)
    return manager, path


@pytest.fixture
def checkpoint_owner():
    from types import SimpleNamespace

    a = _ArrayField([1.0, 2.0])
    b = _ArrayField([3.0, 4.0])
    return SimpleNamespace(a=a, a_old=a, b=b, aliases={"a_old": "a"})


def test_v2_archives_aliases_once_and_restores_live_state(tmp_path, checkpoint_owner):
    manager, path = _production_checkpoint(tmp_path, checkpoint_owner)
    meta = json.loads((path / "metadata.json").read_text())
    assert meta["layout_version"] == 2
    assert meta["aliases"] == {"a_old": "a"}
    assert meta["field_names"] == ["a", "b"]
    checkpoint_owner.a.data[:] = 0
    checkpoint_owner.b.data[:] = 0

    manager.load(checkpoint_owner)
    assert checkpoint_owner.a_old is checkpoint_owner.a
    np.testing.assert_array_equal(checkpoint_owner.a.data, [1, 2])
    np.testing.assert_array_equal(checkpoint_owner.b.data, [3, 4])
    assert checkpoint_owner.a.uploads == checkpoint_owner.b.uploads == 1


@pytest.mark.parametrize(
    "defect", ["missing", "wrong_shape", "wrong_dtype", "legacy_identity", "aliases"]
)
def test_v2_invalid_state_is_rejected_before_any_write(tmp_path, checkpoint_owner, defect):
    manager, path = _production_checkpoint(tmp_path, checkpoint_owner)
    metadata_path = path / "metadata.json"
    meta = json.loads(metadata_path.read_text())
    data = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
    if defect == "missing":
        del data["b"]
        meta["n_fields"] -= 1
        meta["field_names"].remove("b")
        del meta["field_schema"]["b"]
    elif defect == "wrong_shape":
        data["b"] = np.array([3.0])
    elif defect == "wrong_dtype":
        data["b"] = np.array([3, 4])
    elif defect == "aliases":
        meta["aliases"] = {}
    else:
        del meta["layout_version"]
        meta["config_hash"] = "not-this-config"
    np.savez_compressed(path / "fields.npz", **data)
    metadata_path.write_text(json.dumps(meta))
    checkpoint_owner.a.data[:] = -1
    checkpoint_owner.b.data[:] = -1

    with pytest.raises(ValueError, match=r"Checkpoint|Legacy checkpoint"):
        manager.load(checkpoint_owner)

    assert checkpoint_owner.a.uploads == checkpoint_owner.b.uploads == 0
    np.testing.assert_array_equal(checkpoint_owner.a.data, [-1, -1])
    np.testing.assert_array_equal(checkpoint_owner.b.data, [-1, -1])


@pytest.mark.parametrize("defect", ["missing", "wrong_shape", "wrong_dtype", "upload_failure"])
def test_standalone_restore_validates_all_fields_before_upload(tmp_path, checkpoint_owner, defect):
    from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

    directory = tmp_path / "standalone"
    restart = RestartConfig(checkpoint_directory=directory, restart_from=directory)
    manager = CheckpointManager(restart, frozenset({"a", "b"}))
    path = manager.save(checkpoint_owner, step=1, time=0.1, dt=0.1)
    metadata_path = path / "metadata.json"
    meta = json.loads(metadata_path.read_text())
    data = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
    if defect == "missing":
        del data["b"]
        meta["n_fields"] -= 1
        meta["field_names"].remove("b")
    elif defect == "wrong_shape":
        data["b"] = np.array([3.0])
    elif defect == "wrong_dtype":
        data["b"] = np.array([3, 4])
    else:
        checkpoint_owner.b.reject_next = True
    np.savez_compressed(path / "fields.npz", **data)
    metadata_path.write_text(json.dumps(meta))
    checkpoint_owner.a.data[:] = -1
    checkpoint_owner.b.data[:] = -2

    if defect == "upload_failure":
        # A device error after validation propagates; the run aborts on it.
        with pytest.raises(RuntimeError, match="simulated upload failure"):
            manager.load(checkpoint_owner)
        return
    with pytest.raises(ValueError, match="Checkpoint"):
        manager.load(checkpoint_owner)
    assert checkpoint_owner.a.uploads == checkpoint_owner.b.uploads == 0
    np.testing.assert_array_equal(checkpoint_owner.a.data, [-1, -1])
    np.testing.assert_array_equal(checkpoint_owner.b.data, [-2, -2])


def test_production_restart_uses_original_owners_after_reordering(
    tmp_path, minimal_config_dict, monkeypatch
):
    from _helpers.tiny_hex8_mesh import hex8_box

    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    source_mesh = hex8_box((3, 1, 1), (3, 1, 1), {"bottom": "x-"})
    target_mesh = hex8_box((3, 1, 1), (3, 1, 1), {"bottom": "x-"})
    for mesh in (source_mesh, target_mesh):
        mesh.El_dict["hexahedron"]["cell_sets"] = {7: np.array([0, 2]), 101: np.array([1])}

    meshes = iter([source_mesh, target_mesh])
    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _: next(meshes)))
    raw = minimal_config_dict
    raw["physics"]["mechanics"]["formulation"] = "small_strain"
    raw["solver"]["mechanical"] = {
        "type": "newton_krylov",
        "linear_solver": "cg",
        "preconditioner": "diagonal",
        "load_predictor": "tangent",
    }
    raw["optimization"] = {"field_allocation": "global"}
    card = raw["materials"][0]
    raw["materials"] = [
        dict(card, id=7, regions=[7]),
        dict(card, id=101, regions=[101], Elastic=dict(card["Elastic"], E=350000.0)),
    ]
    directory = tmp_path / "restart"
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": directory}
    source = UnifiedSimManager(config=SimConfig.model_validate(raw))
    source.strategy.initialize()
    expected = np.arange(source.Stress.to_numpy().size, dtype=np.float64).reshape(
        source.Stress.to_numpy().shape
    )
    source.Stress.from_numpy(expected)
    source.strategy._time = 0.1
    source.strategy._cutback_dt = 0.05
    source.strategy._cutback_successes = 1
    source.strategy._checkpoint_save(1)
    assert source_mesh.domain_manager.perm2orig.tolist() == [0, 2, 1]

    raw["materials"].reverse()
    raw["optimization"]["enable_permutation"] = False
    raw["restart"] = {"restart_from": directory}
    target = UnifiedSimManager(config=SimConfig.model_validate(raw))
    target.strategy.initialize()
    assert target_mesh.domain_manager.perm2orig.tolist() == [0, 1, 2]
    assert source_mesh.domain_manager.mat_id_orig.tolist() == [0, 1, 0]
    assert target_mesh.domain_manager.mat_id_orig.tolist() == [1, 0, 1]
    assert target.strategy._checkpoint_load() == (1, 0.1, 0.1)
    np.testing.assert_array_equal(target.Stress.to_numpy(), expected)
    assert target.strategy._cutback_dt == 0.05
    assert target.strategy._cutback_successes == 1
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    meta = json.loads((directory / "step_00000001" / "metadata.json").read_text())
    assert meta["identity"]["material_ids"] == identity_array_digest([7, 101, 7])
    assert meta["identity"]["original_element_ids"] == identity_array_digest([0, 1, 2])
    assert "material" not in meta["field_names"]
    assert "orient_id" not in meta["field_names"]

    metadata_path = directory / "step_00000001" / "metadata.json"
    target.Stress.fill(-1)
    for key, incompatible in (
        ("material_ids", [101, 7, 101]),
        ("material_ids", identity_array_digest([101, 7, 101])),
        ("constitutive_hash", "different-cards"),
        ("boundary_hash", "different-boundaries"),
    ):
        tampered_identity = dict(meta["identity"], **{key: incompatible})
        metadata_path.write_text(json.dumps(dict(meta, identity=tampered_identity)))
        with pytest.raises(ValueError, match=key):
            target.strategy._checkpoint_load()
        np.testing.assert_array_equal(target.Stress.to_numpy(), -np.ones_like(expected))

    # The plain list form written by earlier checkpoints is still accepted.
    listed = dict(meta["identity"], material_ids=[7, 101, 7], original_element_ids=[0, 1, 2])
    metadata_path.write_text(json.dumps(dict(meta, identity=listed)))
    assert target.strategy._checkpoint_load() == (1, 0.1, 0.1)
    np.testing.assert_array_equal(target.Stress.to_numpy(), expected)


def _identity_checkpoint(tmp_path, owner, identity):
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout, CheckpointManager

    layout = CheckpointLayout(identity, True, "")
    directory = tmp_path / "checkpoints"
    restart = RestartConfig(checkpoint_directory=directory, restart_from=directory)
    manager = CheckpointManager(restart, frozenset({"a", "b"}), layout=layout)
    return manager, manager.save(owner, step=1, time=0.1, dt=0.1)


def test_solver_setting_change_warns_but_boundary_change_refuses(
    tmp_path, checkpoint_owner, caplog
):
    identity = {"storage": "global-original", "boundary_hash": "bc", "solver_hash": "solver"}
    manager, path = _identity_checkpoint(tmp_path, checkpoint_owner, identity)
    metadata_path = path / "metadata.json"
    meta = json.loads(metadata_path.read_text())

    metadata_path.write_text(json.dumps(dict(meta, identity=dict(identity, solver_hash="other"))))
    checkpoint_owner.a.data[:] = 0
    with caplog.at_level(logging.WARNING):
        manager.load(checkpoint_owner)
    assert any("Solver settings differ" in r.getMessage() for r in caplog.records)
    np.testing.assert_array_equal(checkpoint_owner.a.data, [1, 2])

    metadata_path.write_text(json.dumps(dict(meta, identity=dict(identity, boundary_hash="x"))))
    with pytest.raises(ValueError, match="mismatch for boundary_hash"):
        manager.load(checkpoint_owner)


@pytest.mark.parametrize(
    ("storage", "message"),
    [
        ("global-original", "written by an earlier revision of this work"),
        ("compact-gp", "mismatch for storage"),
    ],
)
def test_combined_route_hash_checkpoints_are_refused(tmp_path, checkpoint_owner, storage, message):
    """A combined-hash checkpoint is refused; a state mismatch in it is still named first."""
    identity = {"storage": "global-original", "boundary_hash": "bc", "solver_hash": "solver"}
    manager, path = _identity_checkpoint(tmp_path, checkpoint_owner, identity)
    metadata_path = path / "metadata.json"
    meta = json.loads(metadata_path.read_text())
    old = {"storage": storage, "route_hash": "combined"}
    metadata_path.write_text(json.dumps(dict(meta, identity=old)))
    checkpoint_owner.a.data[:] = 0
    with pytest.raises(ValueError, match=message):
        manager.load(checkpoint_owner)
    np.testing.assert_array_equal(checkpoint_owner.a.data, [0, 0])


def test_identity_arrays_are_stored_as_digests(tmp_path, checkpoint_owner):
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    ids = list(range(1000))
    identity = {
        "storage": "global-original",
        "original_element_ids": ids,
        "state_blocks": {"plasticity": {"field_names": ["a"], "original_element_ids": ids}},
        "rows": [{"region": "top", "original_node_ids": [3, 4]}],
    }
    _, path = _identity_checkpoint(tmp_path, checkpoint_owner, identity)
    saved = json.loads((path / "metadata.json").read_text())["identity"]
    assert saved["original_element_ids"] == identity_array_digest(ids)
    assert saved["state_blocks"]["plasticity"] == {
        "field_names": ["a"],
        "original_element_ids": identity_array_digest(ids),
    }
    assert saved["rows"] == [{"region": "top", "original_node_ids": identity_array_digest([3, 4])}]
    assert identity_array_digest(ids) != identity_array_digest(ids[::-1])


@pytest.mark.parametrize(
    ("saved", "required", "restored"),
    [
        (
            {"_dt_base": 1e-6},
            {"_dt_base": 2e-6, "_cutback_dt": None, "_cutback_successes": 0},
            {"_dt_base": 1e-6},
        ),
        (
            {"_dt_base": 1e-6, "_cutback_dt": 5e-7, "_cutback_successes": 1},
            {"_dt_base": 2e-6},
            {"_dt_base": 1e-6},
        ),
    ],
)
def test_switching_cutback_does_not_refuse_restart(
    tmp_path, checkpoint_owner, saved, required, restored
):
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout, CheckpointManager

    layout = CheckpointLayout({"storage": "global-original"}, True, "")
    directory = tmp_path / "checkpoints"
    restart = RestartConfig(checkpoint_directory=directory, restart_from=directory)
    manager = CheckpointManager(restart, frozenset({"a", "b"}), layout=layout)
    manager.save(checkpoint_owner, step=1, time=0.1, dt=0.1, controls=saved)
    manager.load(checkpoint_owner, controls=required)
    assert manager.restored_controls == restored
    with pytest.raises(ValueError, match="controller state differs"):
        manager.load(checkpoint_owner, controls={"_dt_base": 1e-6, "_unknown_control": 1.0})


def test_stable_courant_state_is_optional_in_a_checkpoint(tmp_path, checkpoint_owner):
    """A checkpoint without the values of a deformed-mesh measurement loads, and one with them
    returns the array beside the state fields."""
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout, CheckpointManager

    layout = CheckpointLayout({"storage": "global-original"}, True, "")
    directory = tmp_path / "checkpoints"
    restart = RestartConfig(checkpoint_directory=directory, restart_from=directory)
    manager = CheckpointManager(restart, frozenset({"a", "b"}), layout=layout)
    names = ("_stable_courant", "_shape_courant", "_shape_length")
    old = {"_dt_base": 1e-6}
    for prefix in ("", "_explicit"):
        full = {**old, **{prefix + name: 0.5 for name in names}}
        manager.save(checkpoint_owner, step=1, time=0.1, dt=0.1, controls=old)
        manager.load(checkpoint_owner, controls=full)
        assert manager.restored_controls == old
        assert manager.restored_arrays == {}
        reference = np.arange(6.0).reshape(2, 3)
        manager.save(
            checkpoint_owner,
            step=1,
            time=0.1,
            dt=0.1,
            controls=full,
            arrays={"stable_courant_displacement": reference},
        )
        manager.load(checkpoint_owner, controls=full)
        assert manager.restored_controls == full
        np.testing.assert_array_equal(
            manager.restored_arrays["stable_courant_displacement"], reference
        )
    with pytest.raises(ValueError, match="Unknown checkpoint arrays"):
        manager.save(checkpoint_owner, step=1, time=0.1, dt=0.1, arrays={"other": reference})


def test_reaction_tangents_are_optional_in_a_checkpoint_unless_one_was_lost(
    tmp_path, checkpoint_owner
):
    """The strategy measures those that an earlier version did not write."""
    manager, _ = _production_checkpoint(tmp_path, checkpoint_owner)
    old = {"_dt_base": 1e-6}
    full = {**old, "_reaction_k2_spall": 0.0, "_reaction_k2_shear": 2.5e9}
    required = {**old, "_reaction_k2_spall": None, "_reaction_k2_shear": None}
    for saved in (old, full):
        path = manager.save(checkpoint_owner, step=1, time=0.1, dt=0.1, controls=saved)
        manager.load(checkpoint_owner, controls=required)
        assert manager.restored_controls == saved
    metadata = json.loads((path / "metadata.json").read_text())
    del metadata["controls"]["_reaction_k2_shear"]
    (path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="_reaction_k2_shear was written and is missing now"):
        manager.load(checkpoint_owner, controls=required)


def test_a_checkpoint_that_lost_a_recorded_control_is_refused(tmp_path, checkpoint_owner):
    """Without the record of the written controls the same archive reads as one of a run
    without cut-back and loads."""
    manager, _ = _production_checkpoint(tmp_path, checkpoint_owner)
    controls = {"_cutback_dt": 0.05, "_cutback_successes": 1}
    path = manager.save(checkpoint_owner, step=1, time=0.1, dt=0.1, controls=controls)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["control_names"] == sorted(controls)
    metadata["controls"] = {}
    metadata_path.write_text(json.dumps(metadata))
    checkpoint_owner.a.data[:] = 0
    lost = "_cutback_dt, _cutback_successes was written and is missing now"
    with pytest.raises(ValueError, match=lost):
        manager.load(checkpoint_owner, controls=controls)
    np.testing.assert_array_equal(checkpoint_owner.a.data, [0, 0])

    del metadata["control_names"]
    metadata_path.write_text(json.dumps(metadata))
    manager.load(checkpoint_owner, controls=controls)
    assert manager.restored_controls == {}
    np.testing.assert_array_equal(checkpoint_owner.a.data, [1, 2])


def test_retired_damage_dt_scale_in_a_checkpoint_is_dropped(tmp_path, checkpoint_owner):
    # Checkpoints written while the forward-Euler damage limits carried a deformed-mesh scale
    # hold it in their controls. The phase-field operator is reference-mesh assembled, so the
    # key is ignored: the load succeeds and no scale below 1 is restored onto the strategy.
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout, CheckpointManager

    layout = CheckpointLayout({"storage": "global-original"}, True, "")
    directory = tmp_path / "checkpoints"
    restart = RestartConfig(checkpoint_directory=directory, restart_from=directory)
    manager = CheckpointManager(restart, frozenset({"a", "b"}), layout=layout)
    old_metadata = {"controls": {"_dt_base": 1e-6, "_damage_dt_scale": 0.25}}
    restored = CheckpointManager._validate_controls(old_metadata, 2, {"_dt_base": 2e-6})
    assert restored == {"_dt_base": 1e-6}
    # A save never writes the key, and the round trip restores the base step only.
    manager.save(
        checkpoint_owner,
        step=1,
        time=0.1,
        dt=0.1,
        controls={"_dt_base": 1e-6, "_damage_dt_scale": 0.25},
    )
    manager.load(checkpoint_owner, controls={"_dt_base": 2e-6})
    assert manager.restored_controls == {"_dt_base": 1e-6}


def test_failed_checkpoint_save_leaves_no_published_step(tmp_path, checkpoint_owner, monkeypatch):
    manager, path = _production_checkpoint(tmp_path, checkpoint_owner)

    def fail_save(*args, **kwargs):
        raise OSError("simulated archive write failure")

    monkeypatch.setattr(np, "savez_compressed", fail_save)
    with pytest.raises(OSError, match="simulated archive write failure"):
        manager.save(checkpoint_owner, step=2, time=0.2, dt=0.1)
    assert list(path.parent.iterdir()) == [path]


def test_save_replaces_an_existing_step_checkpoint(tmp_path, checkpoint_owner):
    manager, path = _production_checkpoint(tmp_path, checkpoint_owner)
    checkpoint_owner.a.data[:] = [7.0, 8.0]
    assert manager.save(checkpoint_owner, step=1, time=0.1, dt=0.1) == path
    assert list(path.parent.iterdir()) == [path]
    checkpoint_owner.a.data[:] = 0
    manager.load(checkpoint_owner)
    np.testing.assert_array_equal(checkpoint_owner.a.data, [7.0, 8.0])


def test_failed_replacement_keeps_the_previous_checkpoint(tmp_path, checkpoint_owner, monkeypatch):
    manager, path = _production_checkpoint(tmp_path, checkpoint_owner)
    before = {name: (path / name).read_bytes() for name in ("fields.npz", "metadata.json")}

    def fail_save(*args, **kwargs):
        raise OSError("simulated archive write failure")

    monkeypatch.setattr(np, "savez_compressed", fail_save)
    with pytest.raises(OSError, match="simulated archive write failure"):
        manager.save(checkpoint_owner, step=1, time=0.1, dt=0.1)
    assert list(path.parent.iterdir()) == [path]
    assert {name: (path / name).read_bytes() for name in before} == before


def _legacy_checkpoint(tmp_path, owner, config_hash):
    from tifem.Sim_managers.strategies.checkpoint import CheckpointManager

    directory = tmp_path / "legacy"
    restart = RestartConfig(checkpoint_directory=directory, restart_from=directory)
    owner.ICON = _ArrayField([[0, 1]])
    owner.position = _ArrayField([[0.0], [1.0]])
    names = frozenset({"a", "b", "ICON", "position"})
    CheckpointManager(restart, names, config_hash=config_hash).save(owner, step=1, time=0.1, dt=0.1)
    return restart, names


@pytest.mark.parametrize("config_hash", ["legacy-config", ""])
def test_homogeneous_legacy_checkpoint_restores(tmp_path, checkpoint_owner, config_hash, caplog):
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout, CheckpointManager

    restart, names = _legacy_checkpoint(tmp_path, checkpoint_owner, config_hash)
    layout = CheckpointLayout({"storage": "global-original"}, True, "legacy-config")
    manager = CheckpointManager(restart, names, layout=layout)
    checkpoint_owner.a.data[:] = 0
    with caplog.at_level(logging.WARNING):
        assert manager.load(checkpoint_owner, controls={"_cutback_dt": None}) == (1, 0.1, 0.1)
    np.testing.assert_array_equal(checkpoint_owner.a.data, [1, 2])
    assert checkpoint_owner.ICON.uploads == checkpoint_owner.position.uploads == 0
    assert manager.restored_controls == {}
    messages = " ".join(record.getMessage() for record in caplog.records)
    assert "controller state" in messages
    assert ("without layout identity" in messages) == (config_hash == "")

    checkpoint_owner.ICON.data[:] = [[1, 0]]
    with pytest.raises(ValueError, match="cannot verify original-order ICON"):
        manager.load(checkpoint_owner)
    assert checkpoint_owner.a.uploads == 1


def test_legacy_checkpoint_is_refused_on_a_multi_layout_run(tmp_path, checkpoint_owner):
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout, CheckpointManager

    restart, names = _legacy_checkpoint(tmp_path, checkpoint_owner, "")
    layout = CheckpointLayout({"storage": "global-original"}, False, "legacy-config")
    with pytest.raises(ValueError, match="one material, one element type"):
        CheckpointManager(restart, names, layout=layout).load(checkpoint_owner)
    assert checkpoint_owner.a.uploads == checkpoint_owner.b.uploads == 0


def test_uncaptured_state_warns_on_write_and_refuses_restart(tmp_path, checkpoint_owner, caplog):
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout, CheckpointManager

    layout = CheckpointLayout(
        {"storage": "global-original"}, True, "", ("rigid-wall contact state",)
    )
    directory = tmp_path / "checkpoints"
    with caplog.at_level(logging.WARNING):
        writer = CheckpointManager(
            RestartConfig(checkpoint_frequency=1, checkpoint_directory=directory),
            frozenset({"a", "b"}),
            layout=layout,
        )
        writer.save(checkpoint_owner, step=1, time=0.1, dt=0.1)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "rigid-wall contact state" in warnings[0]
    assert (directory / "step_00000001" / "fields.npz").exists()

    with pytest.raises(ValueError, match=r"Cannot restart.*rigid-wall contact state"):
        CheckpointManager(
            RestartConfig(restart_from=directory), frozenset({"a", "b"}), layout=layout
        )


def _explicit_config(**changes):
    raw = {
        "name": "explicit",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"}
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000, "nu": 0.3, "rho": 7850},
            }
        ],
        "boundary_conditions": {"dirichlet": [], "loads": []},
        "solver": {
            "time": {"total": 1e-6, "dt": 1e-9, "integrator": {"type": "central_difference"}},
            "mechanical": {"type": "explicit_central_diff"},
        },
    }
    for key, value in changes.items():
        raw[key] = value
    return SimConfig.model_validate(raw)


_RAMP = {"type": "ramp", "start": 0.0, "end": 1.0, "t_start": 0.0, "t_end": 1e-7}


@pytest.mark.parametrize(
    ("after_ramp", "expected"), [("hold", ()), ("contact", ("rigid-wall contact state",))]
)
def test_uncaptured_state_names_contact_and_not_a_ramp(after_ramp, expected):
    """The prescribed values are a function of time, which a restart evaluates again."""
    from types import SimpleNamespace

    from tifem.Sim_managers.strategies.checkpoint import uncaptured_checkpoint_state

    stop = {**_RAMP, "start": 1.0, "end": 0.0}
    push = {"region": "top", "field": "velocity", "components": ["z"], "value": stop}
    dirichlet = [{**push, "after_ramp": after_ramp}]
    config = _explicit_config(boundary_conditions={"dirichlet": dirichlet, "loads": []})
    op = SimpleNamespace(explicit_failure_flags=())
    assert uncaptured_checkpoint_state(config, op, grouped_erosion=False) == expected


_LAW_CARD = {
    "id": 0,
    "regions": [1],
    "type": "Law",
    "Physical": {"rho": 7850},
    "Elastic": {"E": 210000, "nu": 0.3},
    "Law": {
        "name": "Chaboche",
        "params": {
            "sigma0": 200.0,
            "Q": 100.0,
            "b": 10.0,
            "backstress": [{"C": 60000.0, "gamma": 600.0}],
        },
    },
}


def test_a_law_card_rebuilds_time_varying_prescribed_motion():
    """The explicit route of a Law card evaluates the prescribed values again at the
    checkpoint's time, so a ramp does not refuse its checkpoints."""
    from types import SimpleNamespace

    from tifem.Sim_managers.strategies.checkpoint import uncaptured_checkpoint_state

    dirichlet = [{"region": "top", "field": "velocity", "components": ["z"], "value": _RAMP}]
    config = _explicit_config(
        allow_experimental=True,
        physics={
            "mechanics": {
                "analysis_type": "explicit_dynamic",
                "formulation": "small_strain",
                "geometric_stiffness": False,
            }
        },
        materials=[_LAW_CARD],
        boundary_conditions={"dirichlet": dirichlet, "loads": []},
        optimization={"ti_type": "f64"},
    )
    op = SimpleNamespace(explicit_failure_flags=())
    assert uncaptured_checkpoint_state(config, op, grouped_erosion=False) == ()


def _law_identity(**changes):
    identity = {
        "contract": "UserLaw_v1",
        "name": "Chaboche",
        "version": "1",
        "dtype": "f64",
        "state_layout": [
            {"name": "p", "kind": "scalar", "shape": [], "frame": "invariant", "transport": "none"}
        ],
    }
    identity.update(changes)
    return identity


@pytest.mark.parametrize(
    ("saved", "current", "message"),
    [
        (_law_identity(), None, "the checkpoint holds the state of a Law card and this run has"),
        (None, _law_identity(), "needs the law's state, and the checkpoint holds none"),
        (_law_identity(), _law_identity(name="Other"), "'Chaboche' version '1' in the checkpoint"),
        (_law_identity(), _law_identity(version="2"), "version '1' in the checkpoint, '2' now"),
        (
            _law_identity(),
            _law_identity(state_layout=[]),
            "the state layout is [p (scalar, shape (), invariant, none)] in the checkpoint",
        ),
        (
            _law_identity(package={"distribution": "a", "files": {"law.py": "1"}}),
            _law_identity(package={"distribution": "a", "files": {"law.py": "2"}}),
            "package file 'law.py' has changed (sha256 1 in the checkpoint, 2 now)",
        ),
    ],
)
def test_a_law_identity_mismatch_is_named(saved, current, message):
    from tifem.Sim_managers.strategies.checkpoint import user_law_mismatch

    assert user_law_mismatch(saved, saved) is None
    assert message in user_law_mismatch(saved, current)


def test_a_run_without_a_law_card_keeps_its_identity(tmp_path, checkpoint_owner):
    """A run without a Law card writes no law entry, so its checkpoints, old and new, restore as
    before (its hashes are pinned above); a checkpoint of a Law card is refused before upload."""
    identity = {"storage": "global-original", "boundary_hash": "bc", "solver_hash": "solver"}
    manager, path = _identity_checkpoint(tmp_path, checkpoint_owner, identity)
    metadata_path = path / "metadata.json"
    meta = json.loads(metadata_path.read_text())
    assert "user_law" not in meta["identity"]
    checkpoint_owner.a.data[:] = 0
    manager.load(checkpoint_owner)
    np.testing.assert_array_equal(checkpoint_owner.a.data, [1, 2])

    law = dict(identity, user_law=_law_identity())
    metadata_path.write_text(json.dumps(dict(meta, identity=law)))
    checkpoint_owner.a.data[:] = 0
    with pytest.raises(ValueError, match="holds the state of a Law card and this run has none"):
        manager.load(checkpoint_owner)
    np.testing.assert_array_equal(checkpoint_owner.a.data, [0, 0])


def test_a_production_identity_records_the_nodes_and_gains_user_law_only_with_a_law_card(
    tmp_path, minimal_config_dict, monkeypatch
):
    """Built by the production code from the same mesh and boundary conditions: the identity
    of a Law card has the entries of the elastic card's, with the same values outside the
    material, and adds ``user_law`` only. Both record the nodes of the condition."""
    from _helpers.tiny_hex8_mesh import hex8_box

    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    monkeypatch.setattr(
        MeshFactory,
        "create",
        staticmethod(lambda _: hex8_box((2, 1, 1), (2, 1, 1), {"bottom": "x-"})),
    )
    raw = minimal_config_dict
    raw["allow_experimental"] = True
    raw["physics"]["mechanics"]["formulation"] = "small_strain"
    raw["solver"]["mechanical"] = {
        "type": "newton_krylov",
        "linear_solver": "gmres",
        "preconditioner": "diagonal",
    }
    raw["optimization"] = {"ti_type": "f64"}
    raw["output"]["fields"] = []
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": tmp_path / "ck"}

    def identity(card):
        config = SimConfig.model_validate(dict(raw, materials=[card]))
        manager = UnifiedSimManager(config=config)
        return manager, manager.strategy._checkpoint_mgr._layout.identity

    # the box is material region 0
    _, elastic = identity(dict(raw["materials"][0], regions=[0]))
    manager, law = identity(dict(_LAW_CARD, regions=[0]))
    assert "user_law" not in elastic
    assert law.keys() == elastic.keys() | {"user_law"}
    for key in elastic.keys() - {"constitutive_hash"}:
        assert law[key] == elastic[key], key
    assert law["user_law"]["name"] == "Chaboche"
    bottom = manager.components.mesh.get_nodes_by_region("bottom")
    assert law["boundary_bindings"] == [
        {
            "condition": "dirichlet[0]",
            "field": "displacement",
            "region": "bottom",
            "components": [0, 1, 2],
            "original_node_ids": identity_array_digest(bottom),
        }
    ]


def test_step_snapshot_copies_in_place_archive_only_once(checkpoint_owner):
    from tifem.Sim_managers.strategies.base import _StateSnapshot

    snapshot = _StateSnapshot(checkpoint_owner, ["a", "a_old", "b"])
    assert snapshot.names == ("a", "b")
    snapshot.take()
    checkpoint_owner.a_old.data[:] = -10
    checkpoint_owner.b.data[:] = -20
    snapshot.restore()
    np.testing.assert_array_equal(checkpoint_owner.a.data, [1, 2])
    np.testing.assert_array_equal(checkpoint_owner.b.data, [3, 4])
    assert checkpoint_owner.a.uploads == checkpoint_owner.b.uploads == 1


def test_state_acceptance_skips_in_place_archive_copy(checkpoint_owner):
    from tifem.Sim_managers.strategies.base import swap_state_fields

    swap_state_fields(checkpoint_owner, [("a", "a_old"), ("a", "b")])

    assert checkpoint_owner.a.uploads == 0
    assert checkpoint_owner.b.uploads == 1
    np.testing.assert_array_equal(checkpoint_owner.b.data, [1, 2])


def test_snapshot_restores_supplemental_fields_and_aliases(checkpoint_owner):
    from tifem.Sim_managers.strategies.base import _StateSnapshot

    extra = _ArrayField([5.0, 6.0])
    snapshot = _StateSnapshot(
        checkpoint_owner,
        ["a", "a_old", "b"],
        extra_fields={"extra": extra, "extra_alias": extra, "b_alias": checkpoint_owner.b},
    )
    assert snapshot.names == ("a", "b", "extra")
    snapshot.take()
    extra.data[:] = -1.0
    checkpoint_owner.b.data[:] = -2.0
    snapshot.restore()

    np.testing.assert_array_equal(extra.data, [5.0, 6.0])
    np.testing.assert_array_equal(checkpoint_owner.b.data, [3.0, 4.0])
    assert extra.uploads == checkpoint_owner.b.uploads == 1


def test_warmed_supplemental_device_snapshot_has_no_host_transfers(monkeypatch):
    from types import SimpleNamespace

    import taichi as ti
    from taichi.lang import impl

    from tifem.Sim_managers.strategies.base import _StateSnapshot

    live = ti.Vector.field(3, ti.f64, shape=2)
    flag = ti.field(ti.i32, shape=())
    live.fill(2.5)
    flag.fill(17)
    snapshot = _StateSnapshot(
        SimpleNamespace(live=live, archived=live),
        ["live", "archived"],
        extra_fields={"flag": flag, "flag_alias": flag},
    )
    assert snapshot.names == ("live", "flag")
    runtime = impl.get_runtime()
    trees_before = runtime.prog.get_snode_tree_size()
    snapshot.take()
    assert runtime.prog.get_snode_tree_size() == trees_before + 1
    snapshot.restore()

    def forbid_transfer(*args, **kwargs):
        pytest.fail("Warmed device snapshot accessed host data or synchronized")

    with monkeypatch.context() as patch:
        for field in (live, flag):
            patch.setattr(field, "to_numpy", forbid_transfer)
            patch.setattr(field, "from_numpy", forbid_transfer)
        patch.setattr(type(impl.get_runtime()), "sync", forbid_transfer)
        snapshot.take()
        live.fill(-4.0)
        flag.fill(1)
        snapshot.restore()

    assert runtime.prog.get_snode_tree_size() == trees_before + 1
    np.testing.assert_array_equal(live.to_numpy(), 2.5)
    assert flag[None] == 17


def test_grouped_erosion_restart_preserves_activation_seed_tolerance():
    from types import SimpleNamespace

    from tifem.bc_loads.contact import RigidWallContact
    from tifem.Sim_managers.strategies._erosion_checkpoint import GroupedErosionCheckpoint

    reference = np.array([[0, 0, 0], [1e-4, 0, 0], [0, 1e-4, 0], [1e-4, 1e-4, 0]])
    seed = np.arange(4)
    displacement = np.zeros_like(reference)
    displacement[0, 2] = 1e-19
    wall = RigidWallContact(seed, 2, 1, xyz=reference)
    plane, tolerance = wall._planar_seed_plane(reference, displacement)
    assert plane == 0.0 and tolerance > 1e-19
    trial = SimpleNamespace(updater=SimpleNamespace(release_at=0.0), wall=wall)
    checkpoint = GroupedErosionCheckpoint.__new__(GroupedErosionCheckpoint)
    checkpoint.driver = SimpleNamespace(_wall_trial=trial, conn=[seed])
    checkpoint.reference = reference
    checkpoint.seed = {"nodes": seed.tolist()}
    state = {
        "released": True,
        "armed": True,
        "nodes": seed.tolist(),
        "wall": displacement[:, 2].tolist(),
        "touching": [True] * 4,
        "wall_plane": plane,
        "seed_tolerance": tolerance,
        "topology_version": 0,
        "max_active_nodes": 0,
    }
    live = np.ones(4, dtype=bool)
    prepared = checkpoint._prepare_wall(state, live, added=0, time=1e-9)
    np.testing.assert_array_equal(prepared["wall"], displacement[:, 2])
    displacement[0, 2] = 2 * tolerance
    state["wall"] = displacement[:, 2].tolist()
    with pytest.raises(ValueError, match="wall state"):
        checkpoint._prepare_wall(state, live, added=0, time=1e-9)

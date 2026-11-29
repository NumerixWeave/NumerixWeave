"""Exercise the normal compact restart and inspect state at the I/O boundary."""

import hashlib
import json

import numpy as np
import pytest

_OWNERS = [7, 101, 7]
_HISTORY = {"PEEQ", "PEEQ0", "EPrate", "EPrate0", "El_Temp", "El_Temp0"}


def _registered_state(manager):
    strategy = manager.strategy
    registry = strategy._checkpoint_mgr._state_registry(manager.fields)
    return (
        {name: manager.fields.to_original_numpy(name) for name in registry.fields},
        registry.aliases,
    )


def _assert_exact(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        baseline = expected[name]
        assert value.shape == baseline.shape, name
        assert value.dtype == baseline.dtype, name
        assert value.tobytes() == baseline.tobytes(), name


def _capture_advances(manager, patch, read_state):
    history = []
    advance = manager.strategy._advance_execution_step

    def capture(step):
        result = advance(step)
        assert result.converged and not result.solver_failed
        assert result.metadata["cutback"]["cuts"] == 0
        history.append((step, result.time, result.dt, read_state(manager)))
        return result

    patch.setattr(manager.strategy, "_advance_execution_step", capture)
    return history


def _same_physics(writer, reader):
    effective = []
    for manager, order, permutation in (
        (writer, [7, 101], [0, 2, 1]),
        (reader, [101, 7], [0, 1, 2]),
    ):
        config = manager.config
        assert manager.fields.metadata.mode == "compact"
        assert [card.id for card in config.materials] == order
        assert {card.id: card.Plastic.m for card in config.materials} == {7: 0.06, 101: 0.10}
        assert [config.materials[i].id for i in manager.domain_manager.mat_id_orig] == _OWNERS
        assert manager.domain_manager.perm2orig.tolist() == permutation
        physical = config.model_dump(
            mode="json",
            exclude={
                "output": {"directory"},
                "restart": True,
                "optimization": {"enable_permutation"},
            },
        )
        physical["materials"].sort(key=lambda card: card["id"])
        effective.append(physical)
    assert effective[0] == effective[1]


def exercise_active_rate_restart(
    writer,
    reader,
    make_global_reader,
    tmp_path,
    monkeypatch,
    read_state,
    seed_writer,
):
    """Return the seed and the uninterrupted and resumed accepted states."""
    _same_physics(writer, reader)
    archive_root = writer.config.restart.checkpoint_directory
    directory = archive_root / "step_00000001"
    saved = {}
    initialize = writer.strategy.initialize
    save = writer.strategy._checkpoint_save

    def initialize_and_seed():
        initialize()
        saved["seed"] = seed_writer(writer)

    def capture_save(step):
        if step == 1:
            saved["arrays"], saved["aliases"] = _registered_state(writer)
            saved["controls"] = writer.strategy._checkpoint_controls()
        save(step)

    with monkeypatch.context() as patch:
        patch.setattr(writer.strategy, "initialize", initialize_and_seed)
        patch.setattr(writer.strategy, "_checkpoint_save", capture_save)
        uninterrupted = _capture_advances(writer, patch, read_state)
        writer.run()

    assert [record[0] for record in uninterrupted] == [0, 1, 2]
    assert not (archive_root / "step_00000000").exists()
    assert (archive_root / "step_00000002" / "fields.npz").is_file()
    metadata_path = directory / "metadata.json"
    arrays_path = directory / "fields.npz"
    metadata = json.loads(metadata_path.read_bytes())
    assert metadata["layout_version"] == 2
    assert metadata["identity"]["storage"] == "compact-gp"
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    assert metadata["identity"]["material_ids"] == identity_array_digest(_OWNERS)
    _, saved_time, dt, _ = uninterrupted[1]
    assert (metadata["step"], metadata["time"], metadata["dt"]) == (1, saved_time, dt)
    assert metadata["aliases"] == saved["aliases"]
    assert metadata["controls"] == saved["controls"]
    with np.load(arrays_path, allow_pickle=False) as archive:
        assert set(archive.files) >= _HISTORY
        original = {name: archive[name] for name in archive.files}
    _assert_exact(original, saved["arrays"])

    load = reader.strategy._checkpoint_load
    restored = []

    def inspect_load():
        result = load()
        assert result == (1, saved_time, dt)
        arrays, aliases = _registered_state(reader)
        assert aliases == saved["aliases"]
        _assert_exact(arrays, original)
        assert reader.strategy._checkpoint_controls() == saved["controls"]
        restored.append(result)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(reader.strategy, "_checkpoint_load", inspect_load)
        continued = _capture_advances(reader, patch, read_state)
        reader.run()

    assert restored == [(1, saved_time, dt)]
    (resumed,) = continued
    assert resumed[:3] == uninterrupted[2][:3]

    damaged = tmp_path / "missing_archive" / directory.name
    damaged.mkdir(parents=True)
    np.savez_compressed(
        damaged / arrays_path.name,
        **{name: value for name, value in original.items() if name != "PEEQ0"},
    )
    metadata["field_names"].remove("PEEQ0")
    metadata["n_fields"] -= 1
    del metadata["field_schema"]["PEEQ0"]
    (damaged / metadata_path.name).write_text(json.dumps(metadata) + "\n")
    before, _ = _registered_state(reader)
    controls = reader.strategy._checkpoint_controls()

    def unexpected_upload(*args):
        pytest.fail("A rejected checkpoint reached the state upload")

    with monkeypatch.context() as patch:
        patch.setattr(reader.config.restart, "restart_from", damaged.parent)
        patch.setattr(reader.strategy._checkpoint_mgr, "_upload_state", unexpected_upload)
        with pytest.raises(ValueError, match="Checkpoint field schema"):
            reader.strategy._checkpoint_load()
    _assert_exact(_registered_state(reader)[0], before)
    assert reader.strategy._checkpoint_controls() == controls

    incompatible = make_global_reader()
    assert incompatible.fields.metadata.mode == "global"
    with monkeypatch.context() as patch:
        patch.setattr(incompatible.strategy._checkpoint_mgr, "_upload_state", unexpected_upload)
        with pytest.raises(ValueError, match="Checkpoint layout mismatch for storage"):
            incompatible.strategy._checkpoint_load()

    evidence = {
        "original_owner_ids": _OWNERS,
        "registered_fields": sorted(original),
        "aliases": saved["aliases"],
        "restored_step_time_dt": restored[0],
        "restored_controls": saved["controls"],
        "archive_sha256": hashlib.sha256(arrays_path.read_bytes()).hexdigest(),
        "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "rejections": ["missing PEEQ0 before upload", "cross-storage layout before upload"],
    }
    return saved["seed"], uninterrupted, resumed, evidence

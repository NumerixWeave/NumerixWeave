"""Implicit Newmark history through global and compact HEX8 storage."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from _helpers.active_rate_restart import exercise_active_rate_restart
from _helpers.powerlaw_reference import (
    advance_powerlaw,
    compare_history,
    hex8_gradients,
    initial_state,
    rate_factor,
    small_strain,
)
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.strategies.sub_solvers import SubSolveResult
from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_DT = 0.125
_BETA, _GAMMA = 0.25, 0.5
_E = 2.0e5
_DENSITIES = (7800.0, 8300.0, 7800.0)
_RTOL, _ATOL = 1e-10, 1e-12
_SCALES = {
    "Displacement": 1.0,
    "Velocity": 1.0 / _DT,
    "Acceleration": 1.0 / _DT**2,
    "Stress": _E,
    "Strain": 1.0,
    "PEEQ": 1.0,
    "EPrate": 1.0 / _DT,
    "El_Temp": 300.0,
}
_ARCHIVED = ("Displacement", "Velocity", "Stress", "Strain", "PEEQ", "EPrate", "El_Temp")
_STATE_NAMES = (*_SCALES, *(f"{name}0" for name in _ARCHIVED))
_ATTEMPTS = (
    (0.125, 0.125),
    (0.25, 0.125),
    (0.1875, 0.0625),
    (0.25, 0.0625),
    (0.3125, 0.0625),
    (0.375, 0.0625),
)


def _compare(actual, expected, scale, name):
    assert np.isfinite(actual).all(), name
    np.testing.assert_allclose(
        np.asarray(actual) / scale,
        np.asarray(expected) / scale,
        rtol=_RTOL,
        atol=_ATOL,
        err_msg=name,
    )


@pytest.fixture
def shared_hex8_mesh(tmp_path):
    mesh = hex8_box((3, 1, 1), (3.0, 1.0, 1.0), {"bottom": "z-", "top": "z+"})
    (free,) = np.flatnonzero(np.all(mesh.XYZnp == [1.0, 0.0, 1.0], axis=1))
    conn = mesh.get_connectivity_per_type()[0]
    assert np.count_nonzero(conn == free) == 2
    lines = ["*HEADING", "interleaved implicit HEX8 box", "*NODE"]
    lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for element, nodes in enumerate(conn, 1):
        lines.append(", ".join(map(str, (element, *(nodes + 1)))))
    lines.extend(("*ELSET, ELSET=7", "1, 3", "*ELSET, ELSET=101", "2"))
    point_sets = {
        "bottom": mesh.point_sets["bottom"],
        "top": mesh.point_sets["top"][mesh.point_sets["top"] != free],
        "all": np.arange(mesh.Nnodes),
    }
    for name, nodes in point_sets.items():
        lines.extend((f"*NSET, NSET={name}", ", ".join(map(str, nodes + 1))))
    path = tmp_path / "shared.inp"
    path.write_text("\n".join(lines) + "\n")
    mass = np.zeros(mesh.Nnodes)
    np.add.at(mass, conn.ravel(), np.repeat(np.asarray(_DENSITIES) / 8.0, 8))
    return path, free, mass, mesh.XYZnp, conn


def _config(mesh, out, mode, *, reverse=False, permute=True, restart=None, rate_exponents=None):
    def card(material_id, yield_strength, density):
        return {
            "id": material_id,
            "regions": [material_id],
            "type": "PowerLawModel",
            "Elastic": {"E": _E, "nu": 0.3, "rho": density},
            "Plastic": {
                "sigma0": yield_strength,
                "eps0": 1e-3,
                "n": 0.3,
                "edot0": 1.0,
                "m": 0.02,
                "k": 1.0,
                "T_ref": 293.0,
                "T_melt": 1793.0,
            },
            "Thermal": {"specific_heat": 0.5, "QT_factor": 0.9},
        }

    materials = [card(7, 300.0, _DENSITIES[0]), card(101, 800.0, _DENSITIES[1])]
    if rate_exponents is not None:
        for material, exponent in zip(materials, rate_exponents, strict=True):
            material["Plastic"].update(sigma0=300.0, m=exponent, edot0=1e-4)
    if reverse:
        materials.reverse()
    raw = {
        "name": "implicit_compact_history",
        "mesh": {"file": mesh, "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "implicit_dynamic", "formulation": "small_strain"}
        },
        "materials": materials,
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
                {
                    "field": "displacement",
                    "region": "top",
                    "components": ["z"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": 0.018,
                        "t_start": 0,
                        "t_end": 0.375,
                    },
                },
            ]
        },
        "solver": {
            "time": {"total": 0.375, "dt": _DT, "cutback": {"enabled": True, "grow_after": 3}},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1e-10,
                "atol": 1e-9,
                "maxiter": 50,
            },
            "newmark": {"beta": _BETA, "gamma": _GAMMA},
        },
        "optimization": {
            "field_allocation": mode,
            "enable_permutation": permute,
            "enable_morton_sort": False,
        },
        "output": {
            "directory": out,
            "fields": ["displacement", "velocity", "acceleration"],
            "format": "npz",
        },
    }
    if restart is not None:
        raw["restart"] = restart
    return SimConfig.model_validate(raw)


def _state(manager):
    return {name: manager.fields.to_original_numpy(name) for name in _STATE_NAMES}


def _seed(manager):
    gp = np.arange(24, dtype=np.float64).reshape(3, 8)
    data = {"PEEQ": 1e-5 * (1 + gp), "EPrate": 0.01 * gp, "El_Temp": 300.0 + 0.5 * gp}
    for name, original in data.items():
        for field in (name, f"{name}0"):
            view = manager.fields.gp_view(field)
            manager.fields.get(field).from_numpy(
                original if view is None else view.from_original(original)
            )
    return data


def _check_newmark_kinematics(before, after, dt):
    u_pred = (
        before["Displacement"]
        + dt * before["Velocity"]
        + (0.5 - _BETA) * dt**2 * before["Acceleration"]
    )
    acceleration = (after["Displacement"] - u_pred) / (_BETA * dt**2)
    velocity = before["Velocity"] + dt * (
        (1.0 - _GAMMA) * before["Acceleration"] + _GAMMA * acceleration
    )
    _compare(after["Acceleration"], acceleration, _SCALES["Acceleration"], "Newmark acceleration")
    _compare(after["Velocity"], velocity, _SCALES["Velocity"], "Newmark velocity")
    return acceleration


def _run(manager, free, mass, monkeypatch, *, failure=None):
    op = manager.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    traces = []
    accepted = []
    checked_free_accel = []
    restored = []
    step = MechanicalSubSolver.step
    archive = MechanicalSubSolver.swap_state
    checkpoint_load = manager.strategy._checkpoint_load

    def observe_load():
        result = checkpoint_load()
        if result is not None:
            restored.append(
                (
                    result,
                    manager.strategy._cutback_dt,
                    manager.strategy._cutback_successes,
                    _state(manager),
                )
            )
        return result

    def check_step(subsolver, t, dt):
        traces.append((t, dt))
        reject = failure is not None and (t, dt) == (0.25, 0.125)
        if reject and failure == "clean":
            return SubSolveResult(converged=False, iterations=1, residual_norm=1.0)
        before = _state(manager)
        result = step(subsolver, t, dt)
        assert result.converged, (t, dt, result.residual_norm)
        after = _state(manager)
        if reject:
            assert np.any(after["PEEQ"] > before["PEEQ"])
            assert np.any(after["El_Temp"] > before["El_Temp"])
            return replace(result, converged=False, residual_norm=1.0, metadata={})

        a_new = _check_newmark_kinematics(before, after, dt)
        checked_free_accel.append(abs(a_new[free, 2]))
        return result

    def check_archive(subsolver):
        archive(subsolver)
        state = _state(manager)
        for name in _ARCHIVED:
            np.testing.assert_array_equal(state[f"{name}0"], state[name], err_msg=name)
        energy = 0.5 * np.dot(mass, np.sum(state["Velocity"] ** 2, axis=1))
        accepted.append((*traces[-1], state, energy))

    with monkeypatch.context() as patch:
        patch.setattr(MechanicalSubSolver, "step", check_step)
        patch.setattr(MechanicalSubSolver, "swap_state", check_archive)
        patch.setattr(manager.strategy, "_checkpoint_load", observe_load)
        manager.run()

    assert manager.strategy.time == 0.375
    assert len(checked_free_accel) == len(accepted)
    assert max(checked_free_accel) > 1e-5
    _compare(manager.Mass.to_numpy(), mass, max(_DENSITIES), "analytic nodal mass")
    _compare(
        manager.strategy._mech_sub._lumped_mass, np.repeat(mass, 3), max(_DENSITIES), "Newmark mass"
    )
    return traces, accepted, restored


def _compare_histories(actual, reference):
    assert len(actual) == len(reference)
    for (t, dt, fields, energy), (t_ref, dt_ref, reference_fields, reference_energy) in zip(
        actual, reference, strict=True
    ):
        assert (t, dt) == (t_ref, dt_ref)
        for name, values in fields.items():
            _compare(values, reference_fields[name], _SCALES[name.removesuffix("0")], name)
        _compare(energy, reference_energy, max(_DENSITIES) / _DT**2, "kinetic energy")


def _check_constitutive_path(config, accepted, initial, previous, connectivity, gradients):
    cards = {card.id: card for card in config.materials}
    expected = []
    errors = []
    for t, dt, actual, _energy in accepted:
        strain = small_strain(actual["Displacement"], connectivity, gradients)
        previous = advance_powerlaw(previous, strain, dt, cards, (7, 101, 7))
        errors.append(
            {
                "accepted_time": t,
                "cpp_dt": dt,
                "max_abs_error": compare_history(actual, previous, initial, _E, dt),
            }
        )
        expected.append(previous)
    return expected, errors


def test_implicit_layout_cutback_and_permuted_restart(tmp_path, shared_hex8_mesh, monkeypatch):
    mesh, free, mass, position, connectivity = shared_hex8_mesh
    gradients = hex8_gradients(position, connectivity)
    initial = None
    records = {}
    oracle = {}
    evidence = {
        "owners": [7, 101, 7],
        "source_content_sha256": json.loads(Path("source_manifest.json").read_bytes())[
            "content_sha256"
        ]
        if Path("source_manifest.json").is_file()
        else None,
        "reference": "Independent material recurrence conditioned on accepted nodal displacement and actual accepted step length.",
        "mesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(),
        "layouts": {},
    }
    directory = tmp_path / "checkpoints"
    for mode in ("global", "adaptive", "compact"):
        restart = (
            {"checkpoint_frequency": 1, "checkpoint_directory": directory}
            if mode == "compact"
            else None
        )
        manager = UnifiedSimManager(
            config=_config(mesh, tmp_path / mode, mode, reverse=mode != "global", restart=restart)
        )
        assert manager.fields.metadata.mode == ("compact" if mode == "compact" else "global")
        initial = _seed(manager)
        if mode == "compact":
            np.testing.assert_array_equal(manager.domain_manager.mat_id_orig, [1, 0, 1])
            np.testing.assert_array_equal(manager.domain_manager.perm2orig, [0, 2, 1])
            np.testing.assert_array_equal(manager.PEEQ.to_numpy(), initial["PEEQ"][[0, 2, 1]])

        traces, accepted, restored = _run(
            manager, free, mass, monkeypatch, failure="corrupt" if mode == "compact" else "clean"
        )
        assert tuple(traces) == _ATTEMPTS
        assert not restored
        records[mode] = accepted
        seeded = initial_state(initial["PEEQ"], initial["El_Temp"])
        oracle[mode], errors = _check_constitutive_path(
            manager.config, accepted, seeded, seeded, connectivity, gradients
        )
        normalized = tmp_path / f"{mode}_constitutive_input.json"
        normalized.write_text(manager.config.model_dump_json(indent=2) + "\n")
        evidence["layouts"][mode] = {
            "attempts": traces,
            "accepted": errors,
            "normalized_config": str(normalized),
            "config_sha256": hashlib.sha256(normalized.read_bytes()).hexdigest(),
        }

    reference = records["global"]
    _compare_histories(records["adaptive"], reference)
    _compare_histories(records["compact"], reference)
    final = reference[-1][2]
    increment = final["PEEQ"] - initial["PEEQ"]
    assert np.mean(increment[[0, 2]]) - np.mean(increment[1]) > 1e-3
    assert np.mean(final["El_Temp"] - initial["El_Temp"]) > 0.0

    target = UnifiedSimManager(
        config=_config(
            mesh,
            tmp_path / "restart",
            "compact",
            permute=False,
            restart={"restart_from": directory, "restart_step": 1},
        )
    )
    np.testing.assert_array_equal(target.domain_manager.perm2orig, [0, 1, 2])
    traces, accepted, restored = _run(target, free, mass, monkeypatch)
    assert tuple(traces) == _ATTEMPTS[-2:]
    [(checkpoint, cutback_dt, successes, restored_state)] = restored
    assert checkpoint == (1, 0.25, 0.125)
    assert (cutback_dt, successes) == (0.0625, 2)
    _, _, compact_saved, _ = records["compact"][-3]
    for name, values in restored_state.items():
        np.testing.assert_array_equal(values, compact_saved[name], err_msg=name)
    _compare_histories(accepted, records["compact"][-2:])
    _compare_histories(accepted, reference[-2:])
    _, errors = _check_constitutive_path(
        target.config, accepted, seeded, oracle["compact"][-3], connectivity, gradients
    )
    normalized = tmp_path / "restart_constitutive_input.json"
    normalized.write_text(target.config.model_dump_json(indent=2) + "\n")
    evidence["layouts"]["restart"] = {
        "attempts": traces,
        "accepted": errors,
        "normalized_config": str(normalized),
        "config_sha256": hashlib.sha256(normalized.read_bytes()).hexdigest(),
    }
    (tmp_path / "constitutive_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


def test_implicit_rate_sensitive_powerlaw_follows_owners(tmp_path, shared_hex8_mesh, monkeypatch):
    mesh, free, mass, position, connectivity = shared_hex8_mesh
    gradients = hex8_gradients(position, connectivity)
    owners = (7, 101, 7)
    evidence = {}
    responses = []
    for mode, exponents in (("global", (0.06, 0.10)), ("compact", (0.10, 0.06))):
        config = _config(
            mesh, tmp_path / mode, mode, reverse=mode == "compact", rate_exponents=exponents
        )
        manager = UnifiedSimManager(config=config)
        assert manager.fields.metadata.mode == mode
        np.testing.assert_array_equal(
            [config.materials[index].id for index in manager.domain_manager.mat_id_orig], owners
        )
        initial = _seed(manager)
        seed = initial_state(initial["PEEQ"], initial["El_Temp"])
        attempts, accepted, restored = _run(manager, free, mass, monkeypatch, failure="corrupt")
        assert tuple(attempts) == _ATTEMPTS
        assert not restored
        references, steps = _check_constitutive_path(
            config, accepted, seed, seed, connectivity, gradients
        )
        cards = {card.id: card for card in config.materials}
        for reference, step in zip(references, steps, strict=True):
            ranges = {}
            for owner in cards:
                owned = reference["EPrate"][np.asarray(owners) == owner]
                factor = rate_factor(owned, cards[owner].Plastic)
                assert np.any(factor > 1.1) and np.all(factor < 10.0)
                ranges[str(owner)] = [float(factor.min()), float(factor.max())]
            step["rate_factor_ranges"] = ranges
        responses.append(accepted[-1][2]["PEEQ"])
        evidence[mode] = {"attempts": attempts, "accepted": steps}

    assert np.max(np.abs(responses[0] - responses[1])) > 1e-5
    (tmp_path / "active_rate_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


@pytest.mark.slow
def test_implicit_active_rate_history_matches_storage_layouts(tmp_path, shared_hex8_mesh):
    mesh, free, mass, position, connectivity = shared_hex8_mesh
    gradients = hex8_gradients(position, connectivity)
    owners = (7, 101, 7)
    evidence = {}
    histories = {}
    physical_inputs = {}
    for mode in ("global", "compact"):
        config = _config(
            mesh, tmp_path / mode, mode, reverse=mode == "compact", rate_exponents=(0.06, 0.10)
        )
        manager = UnifiedSimManager(config=config)
        assert manager.fields.metadata.mode == mode
        cards = {card.id: card for card in config.materials}
        assert list(cards) == ([7, 101] if mode == "global" else [101, 7])
        assert [cards[owner].Plastic.m for owner in (7, 101)] == [0.06, 0.10]
        assert (manager.fields.gp_view("PEEQ") is not None) == (mode == "compact")
        np.testing.assert_array_equal(
            [config.materials[index].id for index in manager.domain_manager.mat_id_orig], owners
        )
        physical = config.model_dump(
            mode="json", exclude={"output": {"directory"}, "optimization": {"field_allocation"}}
        )
        physical["materials"].sort(key=lambda card: card["id"])
        physical_inputs[mode] = physical
        initial = _seed(manager)
        seed = initial_state(initial["PEEQ"], initial["El_Temp"])
        strategy = manager.strategy
        strategy.initialize()
        history = []
        previous = _state(manager)
        for step in range(2):
            result = strategy._advance_execution_step(step)
            assert result.converged and result.time == (step + 1) * _DT and result.dt == _DT
            assert result.metadata["cutback"]["cuts"] == 0
            state = _state(manager)
            _check_newmark_kinematics(previous, state, result.dt)
            for name in _ARCHIVED:
                np.testing.assert_array_equal(state[f"{name}0"], state[name], err_msg=name)
            energy = 0.5 * np.dot(mass, np.sum(state["Velocity"] ** 2, axis=1))
            history.append((result.time, result.dt, state, energy))
            previous = state

        assert max(abs(state["Acceleration"][free, 2]) for _, _, state, _ in history) > 1e-5
        _compare(manager.Mass.to_numpy(), mass, max(_DENSITIES), "analytic nodal mass")
        _compare(
            strategy._mech_sub._lumped_mass, np.repeat(mass, 3), max(_DENSITIES), "Newmark mass"
        )
        references, accepted = _check_constitutive_path(
            config, history, seed, seed, connectivity, gradients
        )
        for expected, step in zip(references, accepted, strict=True):
            rate_max = {
                owner: float(
                    rate_factor(expected["EPrate"][np.asarray(owners) == owner], card.Plastic).max()
                )
                for owner, card in cards.items()
            }
            assert min(rate_max.values()) > 1.1
            step["max_rate_factor"] = rate_max
        histories[mode] = history
        assert not list(config.output.directory.rglob("*"))
        evidence[mode] = {"accepted": accepted}
    assert physical_inputs["compact"] == physical_inputs["global"]
    _compare_histories(histories["compact"], histories["global"])
    (tmp_path / "same_input_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


@pytest.mark.slow
def test_implicit_active_rate_restart_restores_compact_history(
    tmp_path, shared_hex8_mesh, monkeypatch
):
    mesh, free, mass, position, connectivity = shared_hex8_mesh
    gradients = hex8_gradients(position, connectivity)
    archive = tmp_path / "checkpoints"

    def make(role, mode):
        writer = role == "writer"
        restart = (
            {"checkpoint_frequency": 1, "checkpoint_directory": archive}
            if writer
            else {"restart_from": archive, "restart_step": 1}
        )
        config = _config(
            mesh,
            tmp_path / role,
            mode,
            reverse=not writer,
            permute=writer,
            restart=restart,
            rate_exponents=(0.06, 0.10),
        )
        return UnifiedSimManager(config=config)

    def seed_writer(manager):
        return _seed(manager), _state(manager)

    writer = make("writer", "compact")
    reader = make("reader", "compact")
    (initial, previous), uninterrupted, resumed, evidence = exercise_active_rate_restart(
        writer,
        reader,
        lambda: make("cross_storage", "global"),
        tmp_path,
        monkeypatch,
        _state,
        seed_writer,
    )

    seed = initial_state(initial["PEEQ"], initial["El_Temp"])
    history = []
    for index, time, dt, state in uninterrupted:
        assert time == (index + 1) * _DT and dt == _DT
        _check_newmark_kinematics(previous, state, dt)
        for name in _ARCHIVED:
            np.testing.assert_array_equal(state[f"{name}0"], state[name], err_msg=name)
        energy = 0.5 * np.dot(mass, np.sum(state["Velocity"] ** 2, axis=1))
        history.append((time, dt, state, energy))
        previous = state
    assert max(abs(state["Acceleration"][free, 2]) for _, _, state, _ in history) > 1e-5
    for manager in (writer, reader):
        _compare(manager.Mass.to_numpy(), mass, max(_DENSITIES), "analytic nodal mass")
        _compare(
            manager.strategy._mech_sub._lumped_mass,
            np.repeat(mass, 3),
            max(_DENSITIES),
            "Newmark mass",
        )

    references, accepted = _check_constitutive_path(
        writer.config, history, seed, seed, connectivity, gradients
    )
    owners = np.array([7, 101, 7])
    for expected, step in zip(references, accepted, strict=True):
        rate_max = {
            card.id: float(rate_factor(expected["EPrate"][owners == card.id], card.Plastic).max())
            for card in writer.config.materials
        }
        assert min(rate_max.values()) > 1.1
        step["max_rate_factor"] = rate_max

    _, time, dt, state = resumed
    _check_newmark_kinematics(uninterrupted[1][3], state, dt)
    energy = 0.5 * np.dot(mass, np.sum(state["Velocity"] ** 2, axis=1))
    continued = [(time, dt, state, energy)]
    _compare_histories(continued, history[-1:])
    _, errors = _check_constitutive_path(
        reader.config, continued, seed, references[1], connectivity, gradients
    )
    evidence["uninterrupted_reference"] = accepted
    evidence["resumed_reference"] = errors
    (tmp_path / "active_rate_restart_reference.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )

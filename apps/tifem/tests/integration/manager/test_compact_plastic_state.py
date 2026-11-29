"""Mapped plastic history through the full-HEX8 quasi-static manager."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.active_rate_restart import exercise_active_rate_restart
from _helpers.powerlaw_reference import (
    advance_powerlaw,
    compare_history,
    initial_state,
    rate_factor,
)
from _helpers.tiny_hex8_mesh import hex8_box

from ticonstit.EVP_Uni import constitutive_model
from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.strategies.base import _StateSnapshot
from tifem.Sim_managers.strategies.checkpoint import identity_array_digest
from tifem.Sim_managers.unified_manager import UnifiedSimManager

# Every test builds one or more managers; sharing one program across the module
# crosses Taichi's 512 SNode-tree limit.
pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_HISTORIES = ("PEEQ", "EPrate", "El_Temp", "PEEQ0", "EPrate0", "El_Temp0")
_STATE = ("Displacement", "Stress", "Strain", *_HISTORIES)
_RTOL, _ATOL = 1e-10, 1e-12


def _raw_config(tmp_path, mode, *, permute=True, continue_loading=False):
    soft = {
        "id": 7,
        "regions": [7],
        "type": "PowerLawModel",
        "Elastic": {"E": 2.0e5, "nu": 0.3, "rho": 7800.0},
        "Plastic": {
            "sigma0": 300.0,
            "eps0": 1.0e-3,
            "n": 0.3,
            "edot0": 1.0,
            "m": 0.02,
            "k": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        "Thermal": {"specific_heat": 0.5, "QT_factor": 0.9},
    }
    hard = deepcopy(soft)
    hard.update(id=101, regions=[101])
    hard["Plastic"]["sigma0"] = 800.0
    return {
        "name": "compact_rate_form",
        "mesh": {"file": tmp_path / "box.inp", "element_type": "hex8", "integration": "full"},
        "physics": {"mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"}},
        "materials": [soft, hard],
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
                        "end": 0.04 if continue_loading else 0.02,
                        "t_start": 0,
                        "t_end": 0.2 if continue_loading else 0.1,
                    },
                },
            ]
        },
        "solver": {"time": {"total": 0.2, "dt": 0.1, "cutback": {"enabled": True}}},
        "optimization": {
            "field_allocation": mode,
            "enable_permutation": permute,
            "enable_morton_sort": False,
        },
        "output": {"directory": tmp_path / mode, "fields": ["peeq"], "format": "npz"},
    }


@pytest.fixture(autouse=True)
def interleaved_mesh(tmp_path):
    mesh = hex8_box((3, 1, 1), (3.0, 1.0, 1.0), {"bottom": "z-", "top": "z+"})
    lines = ["*HEADING", "interleaved HEX8 box", "*NODE"]
    lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for element, nodes in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (element, *(nodes + 1)))))
    lines.extend(("*ELSET, ELSET=7", "1, 3", "*ELSET, ELSET=101", "2"))
    point_sets = {**mesh.point_sets, "all": np.arange(mesh.Nnodes, dtype=np.int32)}
    for name, nodes in point_sets.items():
        lines.extend((f"*NSET, NSET={name}", ", ".join(map(str, nodes + 1))))
    (tmp_path / "box.inp").write_text("\n".join(lines) + "\n")


def _build(raw):
    return UnifiedSimManager(config=SimConfig.model_validate(raw))


def _original_state(manager):
    return {name: manager.fields.to_original_numpy(name) for name in _STATE}


def _seed_plastic_fields(manager):
    fields = manager.fields
    np.testing.assert_array_equal(fields.to_original_numpy("El_Temp"), 293.15)
    np.testing.assert_array_equal(fields.to_original_numpy("El_Temp0"), 293.15)
    gp = np.arange(24, dtype=np.float64).reshape(3, 8)
    initial = {"PEEQ": 0.001 * (1 + gp), "EPrate": 0.01 * gp, "El_Temp": 300.0 + gp}
    for name, original in initial.items():
        for field_name in (name, f"{name}0"):
            view = fields.gp_view(field_name)
            native = original if view is None else view.from_original(original)
            fields.get(field_name).from_numpy(native)
            np.testing.assert_array_equal(fields.to_original_numpy(field_name), original)
            if view is not None:
                np.testing.assert_array_equal(
                    fields.get(field_name).to_numpy(), original[[0, 2, 1]]
                )

    return initial


def _seed_plastic_history(manager):
    manager.strategy.initialize()
    return _seed_plastic_fields(manager)


def _advance_with_seed(manager):
    initial = _seed_plastic_history(manager)
    strategy = manager.strategy
    result = strategy._advance()
    assert result.converged
    assert result.time == 0.1
    strategy._time = result.time
    assert manager.components.fe_operators["mechanical"].stats()["n_residual_evals"] > 0
    accepted = _original_state(manager)
    assert np.all(accepted["PEEQ"] > initial["PEEQ"])
    assert np.all(accepted["El_Temp"] > initial["El_Temp"])
    for name in initial:
        np.testing.assert_array_equal(accepted[name], accepted[f"{name}0"])
    np.testing.assert_array_equal(strategy._get_output_fields()["peeq"], accepted["PEEQ"])
    cards = {card.id: card for card in manager.config.materials}
    seeded = initial_state(initial["PEEQ"], initial["El_Temp"])
    strain = np.zeros_like(seeded["Strain"])
    strain[..., 2] = 0.02
    # The fully prescribed QS path uses unit pseudo-time for CPP.
    expected = advance_powerlaw(seeded, strain, 1.0, cards, (7, 101, 7))
    errors = compare_history(accepted, expected, seeded, cards[7].Elastic.E, 1.0)
    return accepted, seeded, expected, errors


def test_compact_rate_form_acceptance_rollback_and_restart(tmp_path, monkeypatch):
    global_manager = _build(_raw_config(tmp_path, "global", continue_loading=True))
    reference, _, _, global_errors = _advance_with_seed(global_manager)
    adaptive = _build(_raw_config(tmp_path, "adaptive", continue_loading=True))
    assert adaptive.fields.metadata.mode == "global"
    adaptive_state, _, _, adaptive_errors = _advance_with_seed(adaptive)

    directory = tmp_path / "checkpoints"
    raw = _raw_config(tmp_path, "compact", continue_loading=True)
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": directory}
    compact = _build(raw)
    assert compact.fields.metadata.mode == "compact"
    assert compact.domain_manager.perm2orig.tolist() == [0, 2, 1]
    view = compact.fields.gp_view("PEEQ")
    np.testing.assert_array_equal(view.original_to_storage.to_numpy(), [0, 2, 1])
    assert all(compact.fields.gp_view(name) is view for name in _HISTORIES)
    assert compact.Displacement.shape == global_manager.Displacement.shape
    accepted, seeded, oracle, compact_errors = _advance_with_seed(compact)
    for name in _STATE:
        assert np.isfinite(reference[name]).all()
        scale = max(1.0, float(np.max(np.abs(reference[name]))))
        np.testing.assert_allclose(
            adaptive_state[name] / scale,
            reference[name] / scale,
            rtol=_RTOL,
            atol=_ATOL,
            err_msg=name,
        )
        np.testing.assert_allclose(
            accepted[name] / scale, reference[name] / scale, rtol=_RTOL, atol=_ATOL, err_msg=name
        )

    op = compact.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    first, second = op.group_operators
    assert all(
        group.integrator._plastic_gp_indices is view.original_to_storage
        for group in op.group_operators
    )
    snapshot = compact.strategy._cutback_snapshot
    snapshot_copies = dict(snapshot._copies)
    assert set(_HISTORIES) <= snapshot_copies.keys()
    assemble_first = first.assemble_residual
    assemble_second = second.assemble_residual
    calls = []

    def record_first(*args, **kwargs):
        assemble_first(*args, **kwargs)
        calls.append(7)

    def fail_second(*args, **kwargs):
        assemble_second(*args, **kwargs)
        calls.append(101)
        for name in _HISTORIES:
            compact.fields.get(name).fill(-1.0)
        raise RuntimeError("second group failed after updating trial state")

    monkeypatch.setattr(first, "assemble_residual", record_first)
    monkeypatch.setattr(second, "assemble_residual", fail_second)
    with pytest.raises(RuntimeError, match="second group failed"):
        compact.strategy._advance()
    assert calls == [7, 101]
    assert compact.strategy._time == 0.1
    assert snapshot._copies.keys() == snapshot_copies.keys()
    assert all(snapshot._copies[name] is copy for name, copy in snapshot_copies.items())
    for name, expected in accepted.items():
        np.testing.assert_array_equal(
            compact.fields.to_original_numpy(name), expected, err_msg=name
        )

    compact.strategy._checkpoint_save(1)
    checkpoint = directory / "step_00000001"
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    assert metadata["identity"]["storage"] == "compact-gp"
    blocks = metadata["identity"]["state_blocks"]
    assert blocks["plasticity"]["original_element_ids"] == identity_array_digest([0, 1, 2])
    with np.load(checkpoint / "fields.npz", allow_pickle=False) as arrays:
        for name in _HISTORIES:
            np.testing.assert_array_equal(arrays[name], accepted[name], err_msg=name)

    restart = _raw_config(tmp_path, "compact", permute=False, continue_loading=True)
    restart["materials"].reverse()
    restart["restart"] = {"restart_from": directory}
    target = _build(restart)
    target.strategy.initialize()
    assert target.domain_manager.perm2orig.tolist() == [0, 1, 2]
    # Compact rows follow the card IDs, so neither the traversal nor the card order moves them.
    np.testing.assert_array_equal(target.fields.gp_view("PEEQ").row_original_ids, [0, 2, 1])
    assert target.strategy._checkpoint_load() == (1, 0.1, 0.1)
    for name, expected in accepted.items():
        np.testing.assert_array_equal(target.fields.to_original_numpy(name), expected, err_msg=name)

    target.strategy._time = 0.1
    continuation = target.strategy._advance()
    assert continuation.converged and continuation.time == 0.2
    cards = {card.id: card for card in target.config.materials}
    continued_strain = oracle["Strain"].copy()
    continued_strain[..., 2] = 0.04
    continued = advance_powerlaw(oracle, continued_strain, 1.0, cards, (7, 101, 7))
    continued_errors = compare_history(
        _original_state(target), continued, seeded, cards[7].Elastic.E, 1.0
    )
    evidence = {
        "owners": [7, 101, 7],
        "source_content_sha256": json.loads(Path("source_manifest.json").read_bytes())[
            "content_sha256"
        ]
        if Path("source_manifest.json").is_file()
        else None,
        "reference": "Stress-free authored GP seeds. Fully prescribed axial strain 0.02 at t=0.1 and 0.04 at t=0.2 with unit CPP pseudo-time.",
        "steps": {},
    }
    for label, manager, time, errors in (
        ("global", global_manager, 0.1, global_errors),
        ("adaptive", adaptive, 0.1, adaptive_errors),
        ("compact", compact, 0.1, compact_errors),
        ("restart", target, 0.2, continued_errors),
    ):
        normalized = tmp_path / f"{label}_constitutive_input.json"
        normalized.write_text(manager.config.model_dump_json(indent=2) + "\n")
        evidence["steps"][label] = {
            "accepted_time": time,
            "cpp_dt": 1.0,
            "max_abs_error": errors,
            "normalized_config": str(normalized),
            "config_sha256": hashlib.sha256(normalized.read_bytes()).hexdigest(),
        }
    evidence["mesh_sha256"] = hashlib.sha256((tmp_path / "box.inp").read_bytes()).hexdigest()
    (tmp_path / "constitutive_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")

    incompatible = _raw_config(tmp_path, "global", continue_loading=True)
    incompatible["restart"] = {"restart_from": directory}
    global_target = _build(incompatible)
    global_target.strategy.initialize()
    with pytest.raises(ValueError, match="Checkpoint layout mismatch for storage"):
        global_target.strategy._checkpoint_load()
    np.testing.assert_array_equal(global_target.fields.to_original_numpy("PEEQ"), 0.0)


def test_quasi_static_rate_sensitive_powerlaw_follows_owners(tmp_path):
    owners = (7, 101, 7)
    responses = []
    evidence = {}
    for mode, exponents in (("global", (0.06, 0.10)), ("compact", (0.10, 0.06))):
        raw = _raw_config(tmp_path, mode, continue_loading=True)
        for material, exponent in zip(raw["materials"], exponents, strict=True):
            material["Plastic"].update(sigma0=300.0, m=exponent, edot0=1e-4)
        if mode == "compact":
            raw["materials"].reverse()
        manager = _build(raw)
        assert manager.fields.metadata.mode == mode
        np.testing.assert_array_equal(
            [manager.config.materials[index].id for index in manager.domain_manager.mat_id_orig],
            owners,
        )
        accepted, seed, first_reference, first_errors = _advance_with_seed(manager)
        cards = {card.id: card for card in manager.config.materials}

        result = manager.strategy._advance()
        assert result.converged and result.time == 0.2
        strain = first_reference["Strain"].copy()
        strain[..., 2] = 0.04
        second_reference = advance_powerlaw(first_reference, strain, 1.0, cards, owners)
        final = _original_state(manager)
        second_errors = compare_history(final, second_reference, seed, cards[7].Elastic.E, 1.0)
        steps = []
        for time, expected, error in (
            (0.1, first_reference, first_errors),
            (0.2, second_reference, second_errors),
        ):
            ranges = {}
            for owner in cards:
                owned_rates = expected["EPrate"][np.asarray(owners) == owner]
                factor = rate_factor(owned_rates, cards[owner].Plastic)
                assert np.all((factor > 1.1) & (factor < 10.0))
                ranges[str(owner)] = [float(factor.min()), float(factor.max())]
            steps.append(
                {"time": time, "cpp_dt": 1.0, "rate_factor_ranges": ranges, "max_abs_error": error}
            )
        responses.append((accepted["PEEQ"], final["PEEQ"]))
        evidence[mode] = {"accepted": steps}

    for original, swapped in zip(*responses, strict=True):
        assert np.min(original[0] - swapped[0]) > 1e-5
        assert np.min(swapped[1] - original[1]) > 1e-5
    (tmp_path / "active_rate_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


@pytest.mark.slow
def test_quasi_static_active_rate_history_matches_storage_layouts(tmp_path):
    owners = (7, 101, 7)
    evidence = {}
    histories = {}
    physical_inputs = {}
    for mode in ("global", "compact"):
        raw = _raw_config(tmp_path, mode, continue_loading=True)
        for material, exponent in zip(raw["materials"], (0.06, 0.10), strict=True):
            material["Plastic"].update(sigma0=300.0, m=exponent, edot0=1e-4)
        if mode == "compact":
            raw["materials"].reverse()
        manager = _build(raw)
        assert manager.fields.metadata.mode == mode
        config = manager.config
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
        initial = _seed_plastic_history(manager)
        seed = initial_state(initial["PEEQ"], initial["El_Temp"])
        expected = seed
        strategy = manager.strategy
        history = []
        accepted = []
        for step, (time, strain_z) in enumerate(((0.1, 0.02), (0.2, 0.04))):
            result = strategy._advance_execution_step(step)
            assert result.converged and result.time == time and result.dt == 0.1
            assert result.metadata["cutback"]["cuts"] == 0
            state = _original_state(manager)
            strain = np.zeros_like(seed["Strain"])
            strain[..., 2] = strain_z
            expected = advance_powerlaw(expected, strain, 1.0, cards, owners)
            errors = compare_history(state, expected, seed, cards[7].Elastic.E, 1.0)
            rate_min = {
                owner: float(
                    rate_factor(expected["EPrate"][np.asarray(owners) == owner], card.Plastic).min()
                )
                for owner, card in cards.items()
            }
            assert min(rate_min.values()) > 1.1
            for name in _HISTORIES:
                if not name.endswith("0"):
                    np.testing.assert_array_equal(state[name], state[f"{name}0"])
            history.append(state)
            accepted.append(
                {"time": time, "cpp_dt": 1.0, "min_rate_factor": rate_min, "errors": errors}
            )

        histories[mode] = history
        assert not list(config.output.directory.rglob("*"))
        evidence[mode] = {"accepted": accepted}
    assert physical_inputs["compact"] == physical_inputs["global"]
    for compact, original in zip(histories["compact"], histories["global"], strict=True):
        for name, values in original.items():
            assert np.isfinite(values).all(), name
            scale = max(1.0, float(np.max(np.abs(values))))
            np.testing.assert_allclose(
                compact[name] / scale, values / scale, rtol=_RTOL, atol=_ATOL, err_msg=name
            )
    (tmp_path / "same_input_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


@pytest.mark.parametrize(
    "defect", ["total_lagrangian", "f32", "different_moduli", "disabled_cutback", "identical_cards"]
)
def test_compact_state_refuses_unmapped_route(tmp_path, defect):
    raw = _raw_config(tmp_path, "compact")
    if defect == "identical_cards":
        raw["materials"][1]["Plastic"] = deepcopy(raw["materials"][0]["Plastic"])
        with pytest.raises(RuntimeError, match=r"Compact.*grouped.*7.*101"):
            _build(raw)
        return
    if defect == "total_lagrangian":
        raw["physics"]["mechanics"]["formulation"] = "total_lagrangian"
    elif defect == "f32":
        raw["optimization"]["ti_type"] = "f32"
    elif defect == "different_moduli":
        raw["materials"][1]["Elastic"]["E"] *= 2
    else:
        raw["solver"]["time"]["cutback"]["enabled"] = False
    with pytest.raises(NotImplementedError, match=r"material IDs \[7, 101\].*global state"):
        _build(raw)


_CPP_IMPL = constitutive_model._Closest_Point_Projection_impl


@ti.func
def _limit_cpp_for_large_increment(self, inp: ti.template()):
    if ti.static(self._test_limit_cpp):
        if inp.D.norm() * inp.dt > 0.012:
            inp.max_iter = -1
    return self._test_original_cpp(inp)


def _cpp_trial_config(path, analysis, *, cutback=True, layout="global"):
    raw = _raw_config(path, layout)
    raw["physics"]["mechanics"]["analysis_type"] = analysis
    raw["solver"]["time"].update(
        total=0.1,
        cutback={"enabled": cutback, "factor": 0.5, "max_cuts": 1},
    )
    raw["output"]["fields"] = []
    return raw


def _limit_cpp(monkeypatch, *managers):
    monkeypatch.setattr(constitutive_model, "_test_original_cpp", _CPP_IMPL, raising=False)
    monkeypatch.setattr(
        constitutive_model, "_Closest_Point_Projection_impl", _limit_cpp_for_large_increment
    )
    for manager in managers:
        for material_id, block in manager._materials.items():
            monkeypatch.setattr(block, "_test_limit_cpp", material_id == 101, raising=False)


def _tracked_state(manager):
    fields = manager.fields
    names = (
        "Displacement",
        "Velocity",
        "Acceleration",
        "Force",
        "Stress",
        "Strain",
        "PEEQ",
        "EPrate",
        "El_Temp",
        "Stress0",
        "Strain0",
        "PEEQ0",
        "EPrate0",
        "El_Temp0",
    )
    return {name: fields.to_original_numpy(name) for name in names if fields.has_field(name)}


@pytest.mark.parametrize(
    ("analysis", "solver_options"),
    [
        ("quasi_static", {"load_predictor": "none"}),
        ("quasi_static", {"load_predictor": "tangent"}),
        ("implicit_dynamic", {}),
    ],
    ids=["quasi_static", "load_predictor", "implicit_dynamic"],
)
def test_finite_cpp_failure_is_retried_with_all_dofs_prescribed(
    tmp_path, monkeypatch, analysis, solver_options
):
    raw = _cpp_trial_config(tmp_path, analysis, layout="compact")
    raw["solver"]["mechanical"] = solver_options
    manager = _build(raw)
    raw_reference = _cpp_trial_config(tmp_path, analysis, layout="global")
    raw_reference["solver"]["mechanical"] = solver_options
    reference = _build(raw_reference)
    _limit_cpp(monkeypatch, manager, reference)
    strategy = manager.strategy
    strategy.initialize()
    reference.strategy.initialize()
    initial = _tracked_state(manager)
    accepted = []
    restore = _StateSnapshot.restore

    def inspect_rollback(snapshot):
        # The material really ran and returned finite state before the transaction rejects it.
        assert manager._materials[101].simulation_failed_flag[None] == 1
        assert manager._materials[7].simulation_failed_flag[None] == 0
        assert np.isfinite(manager.Stress.to_numpy()).all()
        assert np.isfinite(manager.PEEQ.to_numpy()).all()
        restore(snapshot)
        for name, values in _tracked_state(manager).items():
            np.testing.assert_array_equal(values, initial[name], err_msg=name)
        accepted.append(strategy._time)

    with monkeypatch.context() as probe:
        probe.setattr(_StateSnapshot, "restore", inspect_rollback)
        result = strategy._advance()
    assert result.converged and result.time == pytest.approx(0.1)
    assert result.metadata["cutback"]["cuts"] == 1
    assert result.metadata["cutback"]["substeps"] == 2
    assert accepted == [0.0]
    reference.strategy.dt = 0.05
    for _ in range(2):
        substep = reference.strategy._advance()
        assert substep.converged and substep.metadata["cutback"]["cuts"] == 0
        reference.strategy._time = substep.time
    expected = _tracked_state(reference)
    for name, values in _tracked_state(manager).items():
        np.testing.assert_allclose(values, expected[name], rtol=1e-10, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("solve_static", [False, True])
def test_grouped_cpp_failure_restores_and_raises_without_cutback(
    tmp_path, monkeypatch, solve_static
):
    manager = _build(_cpp_trial_config(tmp_path, "quasi_static", cutback=False))
    _limit_cpp(monkeypatch, manager)
    strategy = manager.strategy
    strategy.initialize()
    initial = _tracked_state(manager)
    method = (lambda: strategy.solve_static(t=0.1)) if solve_static else strategy._advance
    with pytest.raises(RuntimeError, match="return map failed in material group"):
        method()
    assert strategy._time == 0.0
    for name, values in _tracked_state(manager).items():
        np.testing.assert_array_equal(values, initial[name], err_msg=name)


def test_grouped_generic_failure_does_not_commit_without_cutback(tmp_path, monkeypatch):
    manager = _build(_cpp_trial_config(tmp_path, "quasi_static", cutback=False))
    strategy = manager.strategy
    strategy.initialize()
    initial = _tracked_state(manager)

    def unconverged(r_ref=None):
        manager.Displacement.fill(0.1)
        strategy._last_newton_diagnostics = {"status": "max_iters"}
        return False, 1, 1.0

    monkeypatch.setattr(strategy, "_newton_solve", unconverged)
    with pytest.raises(RuntimeError, match="Grouped mechanical solve did not converge"):
        strategy._advance()
    for name, values in _tracked_state(manager).items():
        np.testing.assert_array_equal(values, initial[name], err_msg=name)


@pytest.mark.slow
def test_quasi_static_active_rate_restart_restores_compact_history(tmp_path, monkeypatch):
    archive = tmp_path / "checkpoints"
    dt, strain_increment = 0.1, 0.02

    def make(role, mode):
        writer = role == "writer"
        raw = _raw_config(tmp_path, mode, permute=writer, continue_loading=True)
        for card, exponent in zip(raw["materials"], (0.06, 0.10), strict=True):
            card["Plastic"].update(sigma0=300.0, m=exponent, edot0=1e-4)
        if not writer:
            raw["materials"].reverse()
        raw["solver"]["time"].update(total=3 * dt, n_steps=3)
        raw["boundary_conditions"]["dirichlet"][-1]["value"].update(
            end=3 * strain_increment, t_end=3 * dt
        )
        raw["output"]["directory"] = tmp_path / role
        raw["restart"] = (
            {"checkpoint_frequency": 1, "checkpoint_directory": archive}
            if writer
            else {"restart_from": archive, "restart_step": 1}
        )
        return _build(raw)

    writer = make("writer", "compact")
    reader = make("reader", "compact")
    initial, uninterrupted, resumed, evidence = exercise_active_rate_restart(
        writer,
        reader,
        lambda: make("cross_storage", "global"),
        tmp_path,
        monkeypatch,
        _original_state,
        _seed_plastic_fields,
    )

    owners = (7, 101, 7)
    seed = initial_state(initial["PEEQ"], initial["El_Temp"])
    expected = seed
    cards = {card.id: card for card in writer.config.materials}
    reference = []
    time_config = writer.config.solver.time
    nominal_dt = time_config.total / time_config.n_steps
    nominal_time = 0.0
    for index, time, step_dt, state in uninterrupted:
        nominal_time += nominal_dt
        assert time == nominal_time and step_dt == nominal_dt
        strain = np.zeros_like(seed["Strain"])
        strain[..., 2] = (index + 1) * strain_increment
        expected = advance_powerlaw(expected, strain, 1.0, cards, owners)
        errors = compare_history(state, expected, seed, cards[7].Elastic.E, 1.0)
        minimum = min(
            rate_factor(expected["EPrate"][np.asarray(owners) == owner], card.Plastic).min()
            for owner, card in cards.items()
        )
        assert minimum > 1.1
        reference.append(
            (expected, {"time": time, "min_rate_factor": float(minimum), "errors": errors})
        )

    index, time, _, continued = resumed
    cards = {card.id: card for card in reader.config.materials}
    strain = np.zeros_like(seed["Strain"])
    strain[..., 2] = (index + 1) * strain_increment
    expected = advance_powerlaw(reference[1][0], strain, 1.0, cards, owners)
    errors = compare_history(continued, expected, seed, cards[7].Elastic.E, 1.0)
    for name, value in uninterrupted[-1][3].items():
        assert np.isfinite(value).all(), name
        scale = max(1.0, float(np.max(np.abs(value))))
        np.testing.assert_allclose(
            continued[name] / scale, value / scale, rtol=_RTOL, atol=_ATOL, err_msg=name
        )
    evidence["uninterrupted_reference"] = [record for _, record in reference]
    evidence["resumed_reference"] = {"time": time, "errors": errors}
    (tmp_path / "active_rate_restart_reference.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )

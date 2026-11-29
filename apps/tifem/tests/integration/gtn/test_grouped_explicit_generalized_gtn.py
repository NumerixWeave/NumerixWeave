"""Ordinary manager checks for independently oriented, owned porous history."""

import gc
import json
import os
from itertools import pairwise

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.explicit_start import armed_after_start
from _helpers.generalized_gtn_reference import advance_reference, load_reference, seed_reference
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.unified_manager import UnifiedSimManager

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_OWNERS = (7, 101, 7)
_DT = 0.01
_FRAMES = (
    np.eye(3),
    np.array([[1.004, 0.001, 0.0], [0.0, 0.999, 0.0003], [0.0, 0.0, 1.001]]),
    np.array([[1.006, 0.0014, 0.0002], [0.0, 0.9985, 0.0004], [0.0, 0.0, 1.0015]]),
)
_TRACTION = 40.0
_ANGLES = {7: 0.37, 101: -0.25}


@pytest.fixture(autouse=True)
def cpu_runtime():
    # Keep independent fixtures in fresh runtimes. See lesson L20261111-xcsy.
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)


def _card(owner, rho, angle, f0, q1, q2):
    return {
        "id": owner,
        "regions": [owner],
        "type": "VoceHardening",
        "Elastic": {"E": 2e5, "nu": 0.3, "rho": rho},
        # Adiabatic heating on: rho cp ~ 0.8 MPa/K, a kelvin or two per step.
        "Thermal": {"specific_heat": 1.0e-4, "QT_factor": 0.9},
        "Plastic": {
            "sigma0": 300.0,
            "Q_inf": 0.0,
            "b": 6.0,
            "edot0": 0.001,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        },
        "GTN": {
            "q1": q1,
            "q2": q2,
            "fc": 0.15,
            "ff": 0.25,
            "f_N": 0.0,
            "initial_void_fraction": f0,
        },
        "Criterion": {
            "model": "hill48",
            "params": dict(zip("FGHLMN", (0.4, 0.55, 0.5, 1.4, 1.6, 1.5), strict=True)),
        },
        "Behaviour": {
            "model": "GeneralizedAnisotropicGTN",
            "options": {"mode": "explicit", "max_iter": 60, "rel_tol": 1e-12},
        },
        "orientation": {
            "palette": [
                {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.0},
                {"input_form": "axis_angle", "axis": [0, 0, 1], "angle": angle},
            ],
            "assignments": [{"regions": [owner], "orient_id": 1}],
        },
    }


def _input(tmp_path, reverse=False, *, frames=_FRAMES, f0=0.02, single=False, overrides=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {"bottom": "z-", "top": "z+"})
    xyz, conn = mesh.XYZnp, mesh.get_connectivity_per_type()[0]
    mesh_path = tmp_path / "column.inp"
    lines = ["*NODE", *(f"{n}, {x}, {y}, {z}" for n, (x, y, z) in enumerate(xyz, 1))]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e, nodes in enumerate(conn, 1):
        lines.append(", ".join(map(str, (e, *(nodes + 1)))))
    if single:
        lines.extend(("*ELSET, ELSET=7", "1, 2, 3"))
    else:
        lines.extend(("*ELSET, ELSET=7", "1, 3", "*ELSET, ELSET=101", "2"))
    lines.extend(("*NSET, NSET=top", ", ".join(map(str, np.flatnonzero(xyz[:, 2] == 3) + 1))))
    constraints = []
    for n, point in enumerate(xyz, 1):
        region = f"n{n}"
        lines.extend((f"*NSET, NSET={region}", str(n)))
        for i, axis in enumerate("xyz"):
            table = [[j * _DT, float(((F - np.eye(3)) @ point)[i])] for j, F in enumerate(frames)]
            constraints.append(
                {
                    "field": "displacement",
                    "region": region,
                    "components": [axis],
                    "value": {"type": "tabular", "table": table},
                }
            )
    mesh_path.write_text("\n".join(lines) + "\n")
    cards = [
        _card(7, 7800.0, _ANGLES[7], 0.04, 1.5, 1.0),
        _card(101, 8300.0, _ANGLES[101], f0, 1.25, 1.2),
    ]
    if single:
        cards.pop()
    if reverse:
        cards.reverse()
    raw = {
        "name": "generalized_gtn_owned",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"},
            "damage": {"enabled": True, "model": "gtn", "ramp_window": 3},
        },
        "materials": cards,
        "boundary_conditions": {
            "dirichlet": constraints,
            "loads": [{"type": "traction", "region": "top", "value": [0.0, 0.0, _TRACTION]}],
        },
        "solver": {
            "time": {"total": (len(frames) - 1) * _DT, "dt": _DT},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {
            "field_allocation": "adaptive" if reverse else "global",
            "enable_permutation": reverse,
            "enable_morton_sort": False,
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "format": "npz",
            "fields": ["stress", "peeq", "triaxiality"],
        },
    }
    if overrides is not None:
        overrides(raw)
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    normalized = SimConfig.model_validate(raw).model_dump_json(indent=2)
    assert SimConfig.model_validate_json(normalized).model_dump_json(indent=2) == normalized
    (tmp_path / "normalized_config.json").write_text(normalized + "\n")
    return path, xyz, conn


def _advance(manager):
    strategy = manager.strategy
    result = strategy._advance()
    assert result.converged
    strategy._time, strategy._step_count = result.time, result.step
    return result


def _check(actual, expected, errors, key, *, stress=False):
    expect = np.broadcast_to(expected, actual.shape)
    np.testing.assert_allclose(
        actual, expect, rtol=2e-9, atol=1e-8 if stress else 1e-10, err_msg=key
    )
    errors[key] = float(np.max(np.abs(actual - expect)))


def _authored_rotation(owner):
    angle = _ANGLES[owner]
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def _force(xyz, conn, stress, deformation, oracle):
    internal = np.zeros_like(xyz)
    for nodes, raw in zip(conn, stress, strict=True):
        P = np.linalg.det(deformation) * oracle.to_tensor(raw) @ np.linalg.inv(deformation).T
        signs = np.sign(xyz[nodes] - xyz[nodes].mean(axis=0))
        internal[nodes] += signs @ P.T / 4
    internal[xyz[:, 2] == 3, 2] -= _TRACTION
    return internal


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_grouped_generalized_gtn_matches_independent_rotated_return(tmp_path, reverse):
    path, xyz, conn = _input(tmp_path, reverse)
    manager = UnifiedSimManager(config_path=path)
    fields = manager.fields
    assert fields.metadata.mode == "global"
    operator = manager.components.fe_operators["mechanical"]
    assert operator.grouped_generalized_gtn
    dm = manager.domain_manager
    cards = {card.id: card for card in manager.config.materials}
    owner_ids = [manager.config.materials[index].id for index in dm.mat_id_orig]
    assert owner_ids == list(_OWNERS)
    view = fields.compact_gp_views["generalized_gtn"]
    np.testing.assert_array_equal(view.original_rows, dm.orig2perm)
    assert bool(np.any(view.original_rows != np.arange(len(conn)))) == reverse
    assert len(view.field_names) == 10
    for name in view.field_names:
        assert fields.get(name).shape == (len(conn), 8)
    for suboperator in operator.group_operators:
        integrator = suboperator.integrator
        local_owners = {owner_ids[e] for e in integrator._group_elem_host}
        assert len(local_owners) == 1
        assert integrator._constit is manager._materials[local_owners.pop()]
        assert integrator._state_index is view.original_to_storage
        assert tuple(integrator._native.values()) == tuple(
            fields.get(name) for name in view.field_names
        )
    manager.strategy.initialize()
    oracle = load_reference()
    history = [seed_reference(oracle, cards[owner], 293.15) for owner in _OWNERS]
    frame = [np.eye(3) for _ in _OWNERS]
    rotation = [_authored_rotation(owner) for owner in _OWNERS]
    errors = {}
    mass = np.zeros(len(xyz))
    np.add.at(mass, conn.ravel(), np.repeat([cards[owner].Elastic.rho / 8 for owner in _OWNERS], 8))
    _check(manager.Mass.to_numpy(), mass, errors, "Mass")
    elastic, rho = cards[7].Elastic, min(card.Elastic.rho for card in cards.values())
    wavespeed = np.sqrt(
        elastic.E * (1 - elastic.nu) / ((1 + elastic.nu) * (1 - 2 * elastic.nu) * rho)
    )
    cfl = manager.strategy._compute_cfl_dt()
    expected_cfl = manager.config.solver.time.cfl_factor / wavespeed
    assert cfl == pytest.approx(expected_cfl, rel=1e-10)
    initial_errors = {**errors, "CFL": abs(cfl - expected_cfl)}
    accepted = []
    for j, (F0, F) in enumerate(pairwise(_FRAMES), 1):
        result = _advance(manager)
        assert result.time == pytest.approx(j * _DT) and result.dt == pytest.approx(_DT)
        reference = [
            advance_reference(oracle, cards[owner], state, F0, F, Q, R, _DT)
            for owner, state, Q, R in zip(_OWNERS, history, frame, rotation, strict=True)
        ]
        history, frame, status = zip(*reference, strict=True)
        assert status == ("plastic",) * 3
        stress = [state["sig"] for state in history]
        errors = {}
        for name in ("alpha", "f", "alphadot", "T", "W", "chi_max", "isnuc", "material_failed"):
            _check(
                fields.to_original_numpy(f"gtn_{name}"),
                np.asarray([state[name] for state in history])[:, None],
                errors,
                name,
            )
        _check(fields.to_original_numpy("gtn_Q"), np.asarray(frame)[:, None], errors, "Q")
        _check(
            fields.to_original_numpy("gtn_sigma_pre"),
            np.asarray(stress)[:, None],
            errors,
            "sigma_pre",
            stress=True,
        )
        _check(
            manager.Stress.to_numpy(), np.asarray(stress)[:, None], errors, "Stress", stress=True
        )
        _check(
            manager.Force.to_numpy(),
            _force(xyz, conn, stress, F, oracle),
            errors,
            "Force",
            stress=True,
        )
        for mirror, native in zip(
            ("PEEQ", "VolFrc", "EPrate", "El_Temp", "SNUMX", "IsNuc"),
            ("alpha", "f", "alphadot", "T", "chi_max", "isnuc"),
            strict=True,
        ):
            np.testing.assert_array_equal(
                fields.get(mirror).to_numpy(), fields.to_original_numpy(f"gtn_{native}")
            )
        _check(
            manager.Hydro.to_numpy(),
            np.mean(np.asarray(stress)[:, :3], axis=1)[:, None],
            errors,
            "Hydro",
            stress=True,
        )
        _check(manager.Displacement.to_numpy(), xyz @ (F - np.eye(3)).T, errors, "Displacement")
        outputs = manager.strategy._get_output_fields()
        np.testing.assert_array_equal(outputs["stress"], manager.Stress.to_numpy())
        np.testing.assert_array_equal(outputs["peeq"], fields.to_original_numpy("gtn_alpha"))
        np.testing.assert_array_equal(outputs["volfrc"], fields.to_original_numpy("gtn_f"))
        accepted.append({"time": result.time, "dt": result.dt, "max_abs_error": errors})
    assert abs(history[0]["alpha"] - history[1]["alpha"]) > 1e-5
    assert max(np.max(np.abs(Q - np.eye(3))) for Q in frame) > 1e-4
    (tmp_path / "reference.json").write_text(
        json.dumps({"initial_errors": initial_errors, "accepted": accepted}, indent=2) + "\n"
    )


def _state(manager, *, original=False):
    fields = manager.fields
    registry = manager.strategy._grouped_step_snapshot._registry
    return {
        name: fields.to_original_numpy(name)
        if original and fields.gp_view(name) is not None
        else field.to_numpy()
        for name, field in registry.fields.items()
    }


def _assert_exact_state(a, b, *, exclude=()):
    assert set(a) == set(b)
    for name in a.keys() - set(exclude):
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


def test_grouped_generalized_gtn_physical_latch_and_reordered_restart(tmp_path):
    transition = np.array([[1.002, 0.001, 0.0], [0.0, 1.002, 0.0], [0.0, 0.0, 1.002]])
    after = transition + np.array(
        [[0.0005, 0.0003, 0.0], [0.0, 0.0005, 0.0002], [0.0, 0.0, 0.0005]]
    )
    frames = (np.eye(3), transition, after)
    checkpoint = tmp_path / "checkpoint"

    def checkpoint_write(raw):
        raw["solver"]["time"]["cutback"] = {"enabled": False}
        raw["restart"] = {
            "checkpoint_frequency": 1,
            "checkpoint_directory": str(checkpoint),
        }

    path, xyz, conn = _input(
        tmp_path / "source", frames=frames, f0=0.2365, overrides=checkpoint_write
    )
    manager = UnifiedSimManager(config_path=path)
    manager.strategy.initialize()
    oracle = load_reference()
    cards = {card.id: card for card in manager.config.materials}
    seeds = [seed_reference(oracle, cards[owner], 293.15) for owner in _OWNERS]
    refs = [
        advance_reference(
            oracle,
            cards[owner],
            seed,
            frames[0],
            transition,
            np.eye(3),
            _authored_rotation(owner),
            _DT,
            failure=owner == 101,
        )
        for owner, seed in zip(_OWNERS, seeds, strict=True)
    ]
    reference, rotation, statuses = zip(*refs, strict=True)
    assert statuses == ("plastic", "physical_failure", "plastic")
    assert _advance(manager).time == _DT
    errors = {}
    transition_stress = np.asarray([state["sig"] for state in reference])
    _check(
        manager.Stress.to_numpy(),
        transition_stress[:, None],
        errors,
        "transition stress",
        stress=True,
    )
    ramped_stress = transition_stress.copy()
    ramped_stress[1] *= 2 / 3
    _check(
        manager.Force.to_numpy(),
        _force(xyz, conn, ramped_stress, transition, oracle),
        errors,
        "transition force",
        stress=True,
    )
    _check(
        manager.fields.to_original_numpy("gtn_W"),
        np.asarray([s["W"] for s in reference])[:, None],
        errors,
        "transition W",
    )
    _check(
        manager.fields.to_original_numpy("gtn_Q"),
        np.asarray(rotation)[:, None],
        errors,
        "transition Q",
    )
    np.testing.assert_array_equal(manager.Frac.to_numpy(), [0, 8, 0])
    np.testing.assert_array_equal(
        manager.fields.to_original_numpy("gtn_material_failed")[:, 0], [0, 1, 0]
    )
    np.testing.assert_array_equal(manager.is_vanished.to_numpy()[:, 0], [0, 2, 0])
    np.testing.assert_array_equal(manager.ramp_counter.to_numpy()[:, 0], [0, 2, 0])
    cold_mass = manager.Mass.to_numpy()
    saved_state = _state(manager, original=True)
    manager.strategy._checkpoint_save(1)
    archive_path = checkpoint / "step_00000001/fields.npz"
    metadata_path = archive_path.with_name("metadata.json")
    metadata = json.loads(metadata_path.read_bytes())
    derived = {"PEEQ", "EPrate", "VolFrc", "El_Temp", "IsNuc", "SNUMX", "Hydro"}
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    identity = metadata["identity"]
    assert identity["storage"] == "global-original-with-owned-porous-gp"
    assert set(identity["derived_fields"]) == derived
    assert identity["state_blocks"] == {
        "generalized_gtn": {
            "field_names": list(manager.fields.gp_view("gtn_W").field_names),
            "original_element_ids": identity_array_digest([0, 1, 2]),
            "element_type": "hex8",
        }
    }
    with np.load(archive_path, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    assert not (derived & payload.keys())
    for name in manager.fields.compact_gp_views["generalized_gtn"].field_names:
        np.testing.assert_array_equal(payload[name], saved_state[name])
    for name in ("Stress", "Stress0", "Strain", "Strain0", "Fstar"):
        np.testing.assert_array_equal(payload[name], manager.fields.to_original_numpy(name))

    def checkpoint_read(raw):
        raw["solver"]["time"]["cutback"] = {"enabled": False}
        raw["restart"] = {"restart_from": str(checkpoint)}

    path, _, _ = _input(
        tmp_path / "target", reverse=True, frames=frames, f0=0.2365, overrides=checkpoint_read
    )
    target = UnifiedSimManager(config_path=path)
    target.strategy.initialize()
    assert np.any(target.fields.gp_view("gtn_Q").original_rows != np.arange(len(conn)))
    assert target.strategy._checkpoint_load() == (1, _DT, _DT)
    restored = _state(target, original=True)
    _assert_exact_state(restored, saved_state)
    for name, accepted in saved_state.items():
        assert restored[name].dtype == accepted.dtype, name
        assert restored[name].tobytes() == accepted.tobytes(), name
    for name in ("Stress0", "Strain0", "Fstar"):
        np.testing.assert_array_equal(target.fields.to_original_numpy(name), payload[name])
    target.strategy._time, target.strategy._step_count = _DT, 1
    assert _advance(manager).time == _advance(target).time == 2 * _DT
    continued = _state(manager, original=True)
    restarted = _state(target, original=True)
    # The nonlinear return recomputes the plastic increment and its work, rate and heating.
    # See lesson L20261112-4kdw.
    plastic_history = ("gtn_alpha", "gtn_alphadot", "gtn_W", "gtn_T")
    mirrors = {"PEEQ": "gtn_alpha", "EPrate": "gtn_alphadot", "El_Temp": "gtn_T"}
    _assert_exact_state(restarted, continued, exclude=(*plastic_history, *mirrors))
    for name in plastic_history:
        np.testing.assert_array_equal(restarted[name] == 0, continued[name] == 0, err_msg=name)
        _check(restarted[name], continued[name], errors, f"restart agreement {name}")
    latched = saved_state["gtn_material_failed"] != 0
    for state in (continued, restarted):
        for name in plastic_history:
            np.testing.assert_array_equal(state[name][latched], saved_state[name][latched])
        for mirror, native in mirrors.items():
            np.testing.assert_array_equal(state[mirror], state[native], err_msg=mirror)

    next_ref = [
        advance_reference(
            oracle,
            cards[owner],
            previous,
            transition,
            after,
            frame,
            _authored_rotation(owner),
            _DT,
        )
        for owner, previous, frame in zip(_OWNERS, reference, rotation, strict=True)
    ]
    next_state, next_frame, next_status = zip(*next_ref, strict=True)
    assert next_status[1] == "already_failed"
    next_stress = np.asarray([state["sig"] for state in next_state])
    reference_fields = (
        ("gtn_Q", "Q", np.asarray(next_frame)[:, None]),
        ("gtn_W", "W", np.asarray([s["W"] for s in next_state])[:, None]),
        ("gtn_alpha", "alpha", np.asarray([s["alpha"] for s in next_state])[:, None]),
        ("gtn_alphadot", "alphadot", np.asarray([s["alphadot"] for s in next_state])[:, None]),
        ("gtn_sigma_pre", "sigma_pre", next_stress[:, None]),
        ("Hydro", "Hydro", np.mean(next_stress[:, :3], axis=1)[:, None]),
    )
    for prefix, state in (("continued", continued), ("restarted", restarted)):
        for name, label, expected in reference_fields:
            _check(
                state[name],
                expected,
                errors,
                f"{prefix} {label}",
                stress=name in {"gtn_sigma_pre", "Hydro"},
            )

    outputs = target.strategy._get_output_fields()
    source_outputs = manager.strategy._get_output_fields()
    for name in ("stress", "volfrc", "hydro", "triaxiality"):
        np.testing.assert_array_equal(outputs[name], source_outputs[name], err_msg=name)
    np.testing.assert_array_equal(source_outputs["peeq"], continued["gtn_alpha"])
    np.testing.assert_array_equal(outputs["peeq"], restarted["gtn_alpha"])
    np.testing.assert_array_equal(outputs["triaxiality"][1], 0.0)
    assert np.all(manager.Hydro.to_numpy()[1] > 1.0)
    np.testing.assert_array_equal(manager.Stress.to_numpy()[1], 0.0)
    np.testing.assert_array_equal(manager.ramp_counter.to_numpy()[:, 0], [0, 1, 0])
    np.testing.assert_array_equal(manager.Mass.to_numpy(), cold_mass)
    _check(
        manager.Force_snapshot.to_numpy()[1],
        saved_state["Force_snapshot"][1] / 2,
        errors,
        "force ramp",
        stress=True,
    )

    del payload["gtn_W"]
    metadata["field_names"] = sorted(payload)
    metadata["n_fields"] = len(payload)
    np.savez(archive_path, **payload)
    metadata_path.write_text(json.dumps(metadata))
    before = _state(target)
    with pytest.raises(ValueError, match=r"required fields.*gtn_W"):
        target.strategy._checkpoint_load()
    _assert_exact_state(_state(target), before)
    # Controlled partial flags check bookkeeping independently of affine failure.
    fields = target.fields
    law = target._materials[7]
    integrator = next(
        sub.integrator
        for sub in target.components.fe_operators["mechanical"].group_operators
        if sub.integrator._constit is law
    )
    failed = fields.gtn_material_failed
    flags = failed.to_numpy()
    row = fields.gp_view("gtn_material_failed").original_rows[0]
    for count, expected in ((2, [1, 1, 0, 0, 0, 0, 0, 0]), (4, [1] * 8)):
        flags[row, :count] = 1
        failed.from_numpy(flags)
        integrator._launch_ranges(integrator._check_group_failure)
        np.testing.assert_array_equal(target.Frac.to_numpy(), [count, 8, 0])
        np.testing.assert_array_equal(target.is_vanished.to_numpy()[0], expected)
    integrator._launch_ranges(integrator._update_group)
    np.testing.assert_array_equal(fields.to_original_numpy("gtn_material_failed")[0], 1)
    integrator._launch_ranges(integrator._check_group_failure)
    np.testing.assert_array_equal(target.Frac.to_numpy(), [8, 8, 0])
    (tmp_path / "physical_reference.json").write_text(json.dumps(errors, indent=2) + "\n")


def test_grouped_generalized_gtn_second_owner_terminal_failure_retries(tmp_path, monkeypatch):
    def cutback(raw):
        raw["solver"]["time"]["cutback"] = {"enabled": True, "factor": 0.5, "max_cuts": 1}

    path, _, _ = _input(tmp_path, overrides=cutback)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    law = manager._materials[101]
    actual_update = law.update_p
    armed = armed_after_start(strategy)

    @ti.func
    def limit_iterations(
        sigma, deps, state, dt, ds, damage_t, scale, payload, row, max_iter, tol, R
    ):
        budget = ti.select((dt > 0.75 * _DT) & (armed[None] == 1), 0, max_iter)
        return actual_update(
            sigma, deps, state, dt, ds, damage_t, scale, payload, row, budget, tol, R
        )

    monkeypatch.setattr(law, "update_p", limit_iterations)
    strategy.initialize()
    before = _state(manager)
    run = strategy._advance_explicit_trial
    observe = strategy._observe_explicit_status
    attempts, outcomes = [], []

    def attempted():
        attempts.append(strategy.dt)
        _assert_exact_state(_state(manager), before, exclude=("dt_field",))
        return run()

    def observed():
        outcome = observe()
        outcomes.append(outcome)
        if len(outcomes) == 1:
            # The first owner has actually mutated history by the failed observation.
            alpha = manager.fields.to_original_numpy("gtn_alpha")
            assert np.all(alpha[[0, 2]] > 0.0)
            np.testing.assert_array_equal(alpha[1], 0.0)
        return outcome

    monkeypatch.setattr(strategy, "_advance_explicit_trial", attempted)
    monkeypatch.setattr(strategy, "_observe_explicit_status", observed)
    result = _advance(manager)
    assert attempts == [_DT, _DT / 2]
    assert outcomes == ["GTN trial failed for material ID 101", None]
    assert result.time == result.dt == _DT / 2
    oracle = load_reference()
    cards = {card.id: card for card in manager.config.materials}
    expected = [
        advance_reference(
            oracle,
            cards[owner],
            seed_reference(oracle, cards[owner], 293.15),
            _FRAMES[0],
            (_FRAMES[0] + _FRAMES[1]) / 2,
            np.eye(3),
            _authored_rotation(owner),
            _DT / 2,
        )[0]
        for owner in _OWNERS
    ]
    np.testing.assert_allclose(
        manager.fields.to_original_numpy("gtn_W")[:, 0],
        [state["W"] for state in expected],
        rtol=2e-9,
        atol=1e-10,
    )


def test_grouped_generalized_gtn_inversion_rejects_without_changing_state(tmp_path):
    def fixed_attempt(raw):
        raw["solver"]["time"]["cutback"] = {"enabled": False}

    frames = (np.eye(3), np.diag([1.0, 1.0, -1.0]))
    path, _, _ = _input(tmp_path, frames=frames, overrides=fixed_attempt)
    manager = UnifiedSimManager(config_path=path)
    manager.strategy.initialize()
    before = _state(manager)
    with pytest.raises(RuntimeError, match="GTN trial failed for material ID 7"):
        _advance(manager)
    _assert_exact_state(_state(manager), before)
    assert manager.strategy._step_count == 0 and manager.strategy._time == 0.0


def test_grouped_generalized_gtn_refuses_foreign_orientation_owner(tmp_path):
    def foreign_owner(raw):
        raw["materials"][1]["orientation"]["assignments"][0]["regions"] = [7]

    path, _, _ = _input(tmp_path, overrides=foreign_owner)
    with pytest.raises(RuntimeError, match=r"Material ID 101 orientation assigns region 7"):
        UnifiedSimManager(config_path=path)


def _stress_nucleation(raw):
    raw["materials"][1]["GTN"]["stress_nucleation"] = {"f_N": 0.01, "s_N": 80.0, "sig_N": 600.0}


def _thermal_expansion(raw):
    raw["materials"][1]["Thermal"]["thermal_expansion"] = 1.2e-5


def _untested_criterion(raw):
    raw["materials"][1]["Criterion"] = {"model": "j2"}


def _parameter_override(raw):
    raw["materials"][1]["Behaviour"]["options"]["gtn_parameters"] = {"f_N_strain": 0.01}


def _generated_law(raw):
    card = raw["materials"][1]
    card["type"] = "SwiftVoce"
    card["Plastic"] = {"sigma0": 300.0, "Q_inf": 150.0, "b": 12.0, "K": 400.0, "n": 0.4}


_REQUIRES = "Grouped generalized GTN requires two or more"


@pytest.mark.parametrize(
    "override, message",
    [
        # The heated card is refused by ticonstit before the route is chosen.
        (_stress_nucleation, "stress nucleation cannot be combined with adiabatic heating"),
        (_thermal_expansion, _REQUIRES),
        (_untested_criterion, _REQUIRES),
        (_parameter_override, "would override values set in the GTN card"),
        # Generated (MechDSL) laws run on the J2 return map only; the config schema refuses
        # one beside a GTN block before any route is chosen.
        (_generated_law, r"cannot carry \['GTN'"),
    ],
    ids=[
        "stress_nucleation",
        "thermal_expansion",
        "j2_criterion",
        "gtn_parameters",
        "generated_law",
    ],
)
def test_grouped_generalized_gtn_refuses_what_stays_unsupported(tmp_path, override, message):
    # Schema refusals surface as pydantic's ValidationError (a ValueError) when the fixture
    # validates the config; the others when the manager builds the route.
    with pytest.raises((RuntimeError, ValueError), match=message):
        path, _, _ = _input(tmp_path, overrides=override)
        UnifiedSimManager(config_path=path)


def test_single_generalized_card_runs_heated_staged_route_and_restarts(tmp_path):
    checkpoint = tmp_path / "checkpoint"

    def checkpoint_write(raw):
        raw["solver"]["time"]["cutback"] = {"enabled": False}
        raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint)}

    def target_write(raw):
        raw["solver"]["time"]["cutback"] = {"enabled": False}
        raw["restart"] = {
            "checkpoint_frequency": 1,
            "checkpoint_directory": str(tmp_path / "target_checkpoints"),
        }

    path, _, _ = _input(tmp_path / "source", single=True, overrides=checkpoint_write)
    manager = UnifiedSimManager(config_path=path)
    operator = manager.components.fe_operators["mechanical"]
    integrator = operator.integrator
    assert not getattr(operator, "grouped_generalized_gtn", False)
    assert type(integrator).__module__.endswith("FE_integrator_Disp_Generalized_GTN")
    assert integrator._porous.heat_factor > 0.0
    manager.strategy.initialize()
    card = manager.config.materials[0]
    oracle = load_reference()
    state, frame = seed_reference(oracle, card, 293.15), np.eye(3)
    rotation = _authored_rotation(7)

    def check(target, expected, label):
        history = target.components.fe_operators["mechanical"].integrator
        values = history._history.to_numpy()
        for name in ("alpha", "f", "alphadot", "T", "W", "chi_max", "isnuc", "material_failed"):
            np.testing.assert_allclose(
                values[name],
                np.full(values[name].shape, expected[name], dtype=float),
                rtol=2e-9,
                atol=1e-10,
                err_msg=f"{label} {name}",
            )
        np.testing.assert_allclose(
            history._sigma_pre.to_numpy(),
            np.broadcast_to(expected["sig"], (3, 8, 6)),
            rtol=2e-9,
            atol=1e-8,
            err_msg=f"{label} sigma_pre",
        )
        np.testing.assert_array_equal(target.El_Temp.to_numpy(), values["T"])

    _advance(manager)
    state, frame, status = advance_reference(
        oracle, card, state, _FRAMES[0], _FRAMES[1], frame, rotation, _DT
    )
    assert status == "plastic" and state["T"] > 293.15 + 0.1
    check(manager, state, "step 1")
    manager.strategy._checkpoint_save(1)
    saved = integrator._history.to_numpy()
    saved_frame = integrator._frame.to_numpy()

    # The ungrouped explicit route refuses restart_from for tabular prescribed motion (its BC
    # rate history is not checkpointed), so the target loads the checkpoint through its own
    # manager after seeding, as a restart does; the stress update reads only u and u0.
    path, _, _ = _input(tmp_path / "target", single=True, overrides=target_write)
    target = UnifiedSimManager(config_path=path)
    target.strategy.initialize()
    restored = target.components.fe_operators["mechanical"].integrator
    assert restored._initialized
    loader = target.strategy._checkpoint_mgr
    loader._config = loader._config.model_copy(update={"restart_from": str(checkpoint)})
    assert target.strategy._checkpoint_load() == (1, _DT, _DT)
    for name, values in restored._history.to_numpy().items():
        assert values.tobytes() == saved[name].tobytes(), name
    assert restored._frame.to_numpy().tobytes() == saved_frame.tobytes()
    target.strategy._time, target.strategy._step_count = _DT, 1
    _advance(manager)
    _advance(target)
    state, frame, status = advance_reference(
        oracle, card, state, _FRAMES[1], _FRAMES[2], frame, rotation, _DT
    )
    assert status == "plastic"
    check(manager, state, "continued")
    check(target, state, "restarted")

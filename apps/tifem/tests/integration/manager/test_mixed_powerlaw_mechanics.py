"""Normal-manager checks for type-local HEX8/TET4 PowerLaw histories."""

import json

import meshio
import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.powerlaw_reference import (
    CONSTITUTIVE_RTOL,
    CPP_RELATIVE_RESIDUAL,
    SCALED_ATOL,
    advance_powerlaw,
    compare_history,
    hex8_gradients,
    initial_state,
    rate_factor,
    small_strain,
)

from ticonstit.EVP_Uni import constitutive_model
from tifem.Sim_managers.config.predicates import ROOM_TEMPERATURE_K
from tifem.Sim_managers.strategies.base import _StateSnapshot
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_TYPES = {"hex8": ("hexahedron", 8), "tet4": ("tetra", 1)}
_LIVE = ("Stress", "Strain", "PEEQ", "EPrate", "El_Temp")
_YOUNG = 2.0e5
_RTOL, _ATOL = 1e-10, 1e-12
_CPP_IMPL = constitutive_model._Closest_Point_Projection_impl


def _geometry():
    h = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in range(4)], dtype=float)
    hc = np.array([0, 1, 5, 4, 8, 9, 13, 12]) + np.arange(2, -1, -1)[:, None]
    t = np.array([[5, 0, 0], [5, 1, 0], [5, 0, 1], [6, 0, 0], [6, 1, 0], [6, 0, 1]], dtype=float)
    tc = np.array([[0, 1, 2, 5], [0, 4, 1, 5], [0, 3, 4, 5]]) + len(h)
    return np.vstack((h, t)), {"hex8": hc, "tet4": tc}


def _free_x_nodes(points):
    locations = np.array([[1, 0, 0], [6, 1, 0]])
    return np.flatnonzero(np.all(points[:, None, :] == locations, axis=2).any(axis=1))


def _symmetric_lateral_conditions(points, blocks, node_sets):
    conditions = []
    for kind, conn in blocks.items():
        nodes = np.unique(conn)
        for axis, component in enumerate(("x", "y")):
            name = f"{kind}_{component}_min"
            coords = points[nodes, axis]
            node_sets[name] = nodes[coords == coords.min()]
            conditions.append(
                {"field": "displacement", "region": name, "components": [component], "value": 0.0}
            )
    return conditions


def _write_fixture(
    path, owners, *, reversed_permuted=False, active=False, constraint_layout="prescribed"
):
    points, blocks = _geometry()
    cards = {owner: [] for owner in dict.fromkeys(owners)}
    cell_sets = {}
    for type_index in range(len(blocks)):
        for row, (owner, regions) in enumerate(cards.items()):
            region = 10 * (type_index + 1) + row
            regions.append(region)
            cell_sets[str(region)] = [
                np.flatnonzero(np.asarray(owners) == owner)
                if index == type_index
                else np.empty(0, dtype=int)
                for index in range(len(blocks))
            ]
    node_sets = {name: np.flatnonzero(points[:, 2] == z) for name, z in (("bottom", 0), ("top", 1))}
    if constraint_layout == "symmetric":
        lateral = _symmetric_lateral_conditions(points, blocks, node_sets)
    elif constraint_layout == "conditioned":
        node_sets["fixed_x"] = np.setdiff1d(np.arange(len(points)), _free_x_nodes(points))
        lateral = [
            {"field": "displacement", "region": "fixed_x", "components": ["x"], "value": 0.0},
            {"field": "displacement", "region": "all", "components": ["y"], "value": 0.0},
        ]
    else:
        lateral = [
            {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}
        ]
    mesh = path.with_suffix(".inp")
    meshio.write(
        mesh,
        meshio.Mesh(
            points,
            [(_TYPES[name][0], conn) for name, conn in blocks.items()],
            point_sets=node_sets,
            cell_sets=cell_sets,
        ),
    )
    order = list(cards)
    if reversed_permuted:
        order.reverse()
    return {
        "name": path.stem,
        "mesh": {"file": str(mesh), "element_type": "mesh", "integration": "full"},
        "physics": {"mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"}},
        "materials": [
            {
                "id": owner,
                "regions": cards[owner],
                "type": "PowerLawModel",
                "Elastic": {"E": _YOUNG, "nu": 0.3, "rho": 7800.0},
                "Plastic": {
                    "sigma0": 300.0 if active or owner == 7 else 4000.0,
                    "eps0": 1.0e-3,
                    "n": 0.3,
                    "edot0": 1.0e-4 if active else 1.0,
                    "m": 0.06 if owner == 7 else 0.10,
                    "k": 1.0,
                    "T_ref": 293.0,
                    "T_melt": 1793.0,
                },
                "Thermal": {"specific_heat": 0.5, "QT_factor": 0.9},
            }
            for owner in order
        ],
        "boundary_conditions": {
            "dirichlet": [
                *lateral,
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0.0},
                {
                    "field": "displacement",
                    "region": "top",
                    "components": ["z"],
                    "value": {"type": "ramp", "start": 0.0, "end": 0.04, "t_end": 0.2},
                },
            ]
        },
        "solver": {
            "time": {"total": 0.2, "dt": 0.1, "n_steps": 2, "cutback": {"enabled": True}},
            "mechanical": {"load_predictor": "none"},
        },
        "optimization": {"field_allocation": "global", "enable_permutation": reversed_permuted},
        "output": {
            "directory": str(path.with_suffix("")),
            "format": "npz",
            "fields": ["displacement", "stress", "strain", "peeq"],
        },
    }


def _manager(path, data):
    path.write_text(yaml.safe_dump(data))
    return UnifiedSimManager(path)


def _assert_bindings(sim, owners):
    op = sim.components.fe_operators["mechanical"]
    flags = op.trial_state_fields()
    material_ids = sorted(set(owners))
    assert tuple(flags) == tuple(f"material_failure_id_{owner}" for owner in material_ids)
    assert all(
        flags[f"material_failure_id_{owner}"]
        is sim.components.materials[owner].simulation_failed_flag
        for owner in material_ids
    )
    assert [
        sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig
    ] == owners * 2
    assert len(op.group_operators) == len(material_ids) * 2
    assert sim._execution_storage._tl_scratch is None
    for block in sim.element_blocks.values():
        nGP = _TYPES[block.name][1]
        assert block.element.nGP == nGP
        assert set(block.state_fields) == {
            f"{block.name}.{name}{suffix}" for name in _LIVE for suffix in ("", "0")
        }
        assert all(tuple(field.shape) == (3, nGP) for field in block.state_fields.values())
        for name in ("Displacement", "Force", "GlobalDiag", "dt_field"):
            assert getattr(block, name) is getattr(sim, name)
        groups = [sub.integrator for sub in op.group_operators if sub.integrator.Sim is block]
        visit = np.zeros(3, dtype=int)
        for group in groups:
            ids = group._group_elem.to_numpy()
            owner = owners[ids[0]]
            assert group._constit is sim.components.materials[owner]
            assert not hasattr(group, "_tl_Cmat") and not hasattr(group, "_tl_Spk2")
            np.testing.assert_array_equal(np.sort(ids), np.flatnonzero(np.asarray(owners) == owner))
            np.add.at(visit, ids, 1)
        np.testing.assert_array_equal(visit, 1)
        for name in ("El_Temp", "El_Temp0"):
            np.testing.assert_array_equal(getattr(block, name).to_numpy(), ROOM_TEMPERATURE_K)


def _typed_live(block):
    return {name: getattr(block, name).to_numpy() for name in _LIVE}


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
@pytest.mark.parametrize(
    ("owners", "reversed_permuted", "active"),
    [
        pytest.param([7, 7, 7], False, False, id="one_card"),
        pytest.param([7, 101, 7], False, False, id="clamped_original"),
        pytest.param([7, 101, 7], True, True, id="active_reversed"),
    ],
)
def test_mixed_powerlaw_prescribed_history(
    tmp_path, monkeypatch, owners, reversed_permuted, active
):
    path = tmp_path / "history.yaml"
    sim = _manager(
        path,
        _write_fixture(path, owners, reversed_permuted=reversed_permuted, active=active),
    )
    _assert_bindings(sim, owners)
    cards = {card.id: card for card in sim.config.materials}
    expected = {}
    seed = {}
    observations = []
    for block in sim.element_blocks.values():
        shape = (3, block.element.nGP)
        expected[block.name] = seed[block.name] = initial_state(
            np.zeros(shape), np.full(shape, ROOM_TEMPERATURE_K)
        )
    real_advance = sim.strategy._advance

    def check_advance():
        result = real_advance()
        assert result.converged
        assert sim.dt == 1.0
        assert result.metadata["cutback"]["cuts"] == 0
        axial = 0.04 * result.time / 0.2
        for block in sim.element_blocks.values():
            key = block.name
            strain = np.zeros_like(expected[key]["Strain"])
            strain[..., 2] = axial
            expected[key] = advance_powerlaw(expected[key], strain, 1.0, cards, owners)
            live = _typed_live(block)
            errors = compare_history(live, expected[key], seed[key], _YOUNG, 1.0)
            for name in _LIVE:
                np.testing.assert_array_equal(getattr(block, name + "0").to_numpy(), live[name])
            assert np.all(live["PEEQ"][0] > 0.0)
            if active:
                for index, owner in enumerate(owners):
                    factors = rate_factor(expected[key]["EPrate"][index], cards[owner].Plastic)
                    assert np.all((factors > 1.1) & (factors < 10.0))
                assert np.min(live["PEEQ"][0] - live["PEEQ"][1]) > 1.0e-5
            elif len(cards) == 2 and result.time == pytest.approx(0.1):
                np.testing.assert_array_equal(live["PEEQ"][1], 0.0)
            observations.append({"time": result.time, "type": key, "absolute_errors": errors})
        return result

    monkeypatch.setattr(sim.strategy, "_advance", check_advance)
    sim.run()
    assert len(observations) == 4
    path.with_suffix(".reference.json").write_text(json.dumps(observations, indent=2) + "\n")
    for block in sim.element_blocks.values():
        output = path.with_suffix("") / "step_00000001"
        np.testing.assert_array_equal(
            np.load(output / f"element_ids_{block.name}.npy"), block.original_ids
        )
        np.testing.assert_array_equal(
            np.load(output / f"peeq_{block.name}.npy"), block.PEEQ.to_numpy()
        )


@pytest.mark.parametrize(
    "defect",
    ["different_moduli", "regional_temperature", "elastic_plastic", "quadratic", "compact"],
)
def test_mixed_powerlaw_rejects_other_cards_before_allocation(tmp_path, monkeypatch, defect):
    path = tmp_path / "invalid.yaml"
    raw = _write_fixture(path, [7, 101, 7])
    card = raw["materials"][1]
    if defect == "different_moduli":
        card["Elastic"]["E"] *= 2.0
    elif defect == "regional_temperature":
        card["Thermal"]["initial_temperature"] = 310.0
    elif defect == "elastic_plastic":
        card["type"] = "Elastic"
        del card["Plastic"]
        del card["Thermal"]
    elif defect == "quadratic":
        from _helpers.higher_order_mixed_reference import write_mesh

        write_mesh(path.with_suffix(".inp"), [7, 101, 7])
    else:
        raw["optimization"]["field_allocation"] = "compact"
    monkeypatch.setattr(
        "tifem.Sim_managers.allocation.field_allocator.FieldAllocator.allocate",
        lambda **kwargs: pytest.fail("Unsupported PowerLaw route reached field allocation"),
    )
    with pytest.raises(
        NotImplementedError, match="global f64" if defect == "compact" else "PowerLawModel"
    ):
        _manager(path, raw)


@ti.func
def _limit_cpp_for_large_increment(self, inp: ti.template()):
    if ti.static(self._test_limit_cpp):
        if inp.D.norm() * inp.dt > 0.012:
            inp.max_iter = -1
    return self._test_original_cpp(inp)


def _archive_rows(sim):
    fields = {name: getattr(sim, name) for name in ("Displacement", "Displacement0", "Force")}
    for block in sim.element_blocks.values():
        fields.update(block.state_fields)
    return {name: field.to_numpy() for name, field in fields.items()}


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
@pytest.mark.parametrize(
    "reversed_permuted", [False, True], ids=["original_order", "reversed_permuted"]
)
def test_mixed_powerlaw_cutback_and_reordered_restart(tmp_path, monkeypatch, reversed_permuted):
    owners = [7, 101, 7]
    path = tmp_path / "writer.yaml"
    raw = _write_fixture(path, owners, reversed_permuted=reversed_permuted)
    directory = tmp_path / "checkpoints"
    raw["restart"] = {"checkpoint_frequency": 1, "checkpoint_directory": str(directory)}
    raw["solver"]["time"].update(total=0.3, n_steps=3)
    raw["boundary_conditions"]["dirichlet"][-1]["value"].update(end=0.06, t_end=0.3)
    next(card for card in raw["materials"] if card["id"] == 101)["Plastic"]["sigma0"] = 800.0
    writer = _manager(path, raw)
    _assert_bindings(writer, owners)
    order = [101, 7] if reversed_permuted else [7, 101]
    assert [card.id for card in writer.config.materials] == order

    monkeypatch.setattr(constitutive_model, "_test_original_cpp", _CPP_IMPL, raising=False)
    monkeypatch.setattr(
        constitutive_model, "_Closest_Point_Projection_impl", _limit_cpp_for_large_increment
    )

    def limit_owner(sim):
        for owner, model in sim.components.materials.items():
            monkeypatch.setattr(model, "_test_limit_cpp", owner == 101, raising=False)

    limit_owner(writer)
    strategy = writer.strategy
    initial = _archive_rows(writer)
    take = _StateSnapshot.take
    restore = _StateSnapshot.restore
    backups = {}
    cuts = []

    def capture(snapshot):
        take(snapshot)
        backups[id(snapshot)] = _archive_rows(writer)

    def check_restore(snapshot):
        assert writer.components.materials[101].simulation_failed_flag[None] == 1
        assert writer.components.materials[7].simulation_failed_flag[None] == 0
        assert all(np.isfinite(values).all() for values in _archive_rows(writer).values())
        restore(snapshot)
        for name, actual in _archive_rows(writer).items():
            np.testing.assert_array_equal(actual, backups[id(snapshot)][name])
        cuts.append(strategy._time)

    save = strategy._checkpoint_save
    writer_rows = {}

    def capture_first_checkpoint(step):
        if step == 1:
            writer_rows.update(_archive_rows(writer))
        return save(step)

    archive = strategy._archive_state
    cards = {card.id: card for card in writer.config.materials}
    expected = {}
    seeds = {}
    accepted_times = []
    for block in writer.element_blocks.values():
        seeds[block.name] = initial_state(
            np.zeros(block.PEEQ.shape), np.full(block.El_Temp.shape, ROOM_TEMPERATURE_K)
        )
        expected[block.name] = seeds[block.name]

    def check_accepted():
        end = strategy._step_end_time()
        accepted_times.append(end)
        archive()
        for block in writer.element_blocks.values():
            key = block.name
            strain = np.zeros_like(expected[key]["Strain"])
            strain[..., 2] = 0.04 * end / 0.2
            expected[key] = advance_powerlaw(expected[key], strain, 1.0, cards, owners)
            compare_history(_typed_live(block), expected[key], seeds[key], _YOUNG, 1.0)

    monkeypatch.setattr(strategy, "_checkpoint_save", capture_first_checkpoint)
    monkeypatch.setattr(strategy, "_archive_state", check_accepted)
    with monkeypatch.context() as probe:
        probe.setattr(_StateSnapshot, "take", capture)
        probe.setattr(_StateSnapshot, "restore", check_restore)
        writer.run()
    assert cuts[0] == 0.0
    assert accepted_times[:2] == pytest.approx([0.05, 0.1])
    assert accepted_times[-1] == pytest.approx(0.3)
    assert initial.keys() == writer_rows.keys()

    checkpoint = directory / "step_00000001"
    with np.load(checkpoint / "fields.npz") as data:
        stored = {name: data[name] for name in data.files}
    for name, rows in writer_rows.items():
        if name != "Force":
            np.testing.assert_array_equal(stored[name], rows)
    metadata = json.loads((checkpoint / "metadata.json").read_bytes())
    assert metadata["layout_version"] == 2
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    blocks = metadata["identity"]["state_blocks"]
    assert metadata["identity"]["material_ids"] == identity_array_digest(owners * 2)
    assert blocks["hex8"]["original_element_ids"] == identity_array_digest([0, 1, 2])
    assert blocks["tet4"]["original_element_ids"] == identity_array_digest([3, 4, 5])

    raw["name"] = "reader"
    raw["materials"].reverse()
    raw["optimization"]["enable_permutation"] = not reversed_permuted
    raw["restart"] = {"restart_from": str(directory), "restart_step": 1}
    raw["output"]["directory"] = str(tmp_path / "reader")
    reader = _manager(tmp_path / "reader.yaml", raw)
    _assert_bindings(reader, owners)
    assert [card.id for card in reader.config.materials] == order[::-1]
    assert not np.array_equal(reader.domain_manager.perm2orig, writer.domain_manager.perm2orig)
    limit_owner(reader)

    bad_root = tmp_path / "incomplete"
    bad = bad_root / checkpoint.name
    bad.mkdir(parents=True)
    missing = "tet4.PEEQ0"
    metadata["field_names"].remove(missing)
    metadata["n_fields"] -= 1
    (bad / "metadata.json").write_text(json.dumps(metadata))
    np.savez(
        bad / "fields.npz", **{name: value for name, value in stored.items() if name != missing}
    )
    reader.config.restart.restart_from = bad_root
    before = _archive_rows(reader)
    with pytest.raises(ValueError, match="missing"):
        reader.strategy._checkpoint_load()
    for name, rows in _archive_rows(reader).items():
        np.testing.assert_array_equal(rows, before[name])
    reader.config.restart.restart_from = directory

    real_step = reader.strategy._step
    loaded = False

    def check_loaded():
        nonlocal loaded
        if not loaded:
            assert reader.strategy._time == pytest.approx(0.2)
            for name, rows in _archive_rows(reader).items():
                if name != "Force":
                    np.testing.assert_array_equal(rows, stored[name])
            loaded = True
        return real_step()

    monkeypatch.setattr(reader.strategy, "_step", check_loaded)
    reader.run()
    assert loaded
    for block in reader.element_blocks.values():
        key = block.name
        compare_history(_typed_live(block), expected[key], seeds[key], _YOUNG, 1.0)
        filename = f"peeq_{key}.npy"
        np.testing.assert_allclose(
            np.load(tmp_path / "reader" / "step_00000002" / filename),
            np.load(tmp_path / "writer" / "step_00000002" / filename),
            rtol=_RTOL,
            atol=_ATOL,
        )


def _linear_gradients(points, blocks):
    tet = points[blocks["tet4"]]
    jacobian = (tet[:, 1:] - tet[:, :1]).transpose(0, 2, 1)
    natural = np.vstack((-np.ones(3), np.eye(3)))
    return {
        "hex8": hex8_gradients(points, blocks["hex8"]),
        "tet4": (natural @ np.linalg.inv(jacobian))[:, None],
    }, {
        "hex8": np.ptp(points[blocks["hex8"]], axis=1).prod(axis=1) / 8,
        "tet4": np.linalg.det(jacobian) / 6,
    }


def _force_rows(stress, gradients, weight):
    sigma = stress[..., [0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(*stress.shape[:2], 3, 3)
    return np.einsum("egij,egnj,e->eni", sigma, gradients, weight)


def _cpp_stress_bound(live, seed, strain, expected, cards, owners):
    """Bound cancellation error from the independently evaluated return residual."""
    identity = np.array([1, 1, 1, 0, 0, 0])
    metric = np.array([1, 1, 1, 2, 2, 2])
    bound = np.zeros_like(strain)
    evidence = []
    for row, owner in enumerate(owners):
        card = cards[owner]
        elastic, plastic = card.Elastic, card.Plastic
        mu = elastic.E / (2 * (1 + elastic.nu))
        lame = elastic.E * elastic.nu / ((1 + elastic.nu) * (1 - 2 * elastic.nu))
        delta = strain[row] - seed["Strain"][row]
        trial = (
            seed["Stress"][row]
            + 2 * mu * delta
            + lame * delta[:, :3].sum(axis=1, keepdims=True) * identity
        )
        hydro = trial[:, :3].mean(axis=1, keepdims=True) * identity
        deviator = trial - hydro
        q = np.sqrt(1.5 * np.sum(metric * deviator**2, axis=1))
        increment = live["PEEQ"][row] - seed["PEEQ"][row]
        yielded = expected["PEEQ"][row] > seed["PEEQ"][row]
        np.testing.assert_array_equal(increment > 0.0, yielded)
        assert np.all(increment >= 0.0) and mu > 0.0
        assert plastic.n >= 0.0 and plastic.m >= 0.0 and plastic.edot0 > 0.0
        temperature = seed["El_Temp"][row]
        thermal = 1 - np.clip(temperature / plastic.T_melt, 0.0, 1.0) ** plastic.k
        flow = (
            plastic.sigma0
            * (1 + live["PEEQ"][row] / plastic.eps0) ** plastic.n
            * thermal
            * rate_factor(increment, plastic)
        )
        assert np.all(flow > 0.0) and np.all(q[yielded] > 0.0)
        residual = np.abs(q - 3 * mu * increment - flow)
        assert np.all(residual[yielded] <= CPP_RELATIVE_RESIDUAL * flow[yielded])
        ratio = np.divide(3 * mu * increment, q, out=np.zeros_like(q), where=yielded)
        returned_deviator = (1 - ratio[:, None]) * deviator
        reconstructed = hydro + returned_deviator
        np.testing.assert_allclose(
            live["Stress"][row] / _YOUNG, reconstructed / _YOUNG, rtol=_RTOL, atol=_ATOL
        )
        # Monotone flow makes the consistency slope at least 3 mu in magnitude.
        stress_bound = (
            np.abs(deviator) * np.divide(residual, q, out=np.zeros_like(q), where=yielded)[:, None]
        )
        bound[row] = np.where(hydro * returned_deviator < 0.0, stress_bound, 0.0)
        error = np.abs(live["Stress"][row] - expected["Stress"][row])
        standard = CONSTITUTIVE_RTOL * np.abs(expected["Stress"][row]) + SCALED_ATOL * _YOUNG
        for gp, component in np.argwhere(error > standard):
            evidence.append(
                {
                    "original_element_row": row,
                    "material_id": owner,
                    "gauss_point": int(gp),
                    "stress_component": int(component),
                    "trial_q": float(q[gp]),
                    "trial_deviator": float(deviator[gp, component]),
                    "absolute_consistency_residual": float(residual[gp]),
                    "relative_consistency_residual": float(residual[gp] / flow[gp]),
                    "absolute_stress_error": float(error[gp, component]),
                    "standard_stress_budget": float(standard[gp, component]),
                    "derived_stress_budget": float(bound[row, gp, component]),
                }
            )
    return bound, evidence


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_mixed_powerlaw_partial_constraints_run_diagonal_cg(tmp_path, monkeypatch):
    _check_partial_cg(tmp_path, monkeypatch, "conditioned")


@pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
def test_mixed_powerlaw_symmetric_constraints_bound_cpp_cancellation(tmp_path, monkeypatch):
    _check_partial_cg(tmp_path, monkeypatch, "symmetric")


def _check_partial_cg(tmp_path, monkeypatch, constraint_layout):
    owners = [7, 101, 7]
    path = tmp_path / "cg.yaml"
    data = _write_fixture(path, owners, constraint_layout=constraint_layout)
    data["materials"][1]["Plastic"]["sigma0"] = 800.0
    time = data["solver"]["time"]
    time.update(total=0.1, n_steps=1)
    amplitude = 0.006
    data["boundary_conditions"]["dirichlet"][-1]["value"].update(end=amplitude, t_end=0.1)
    sim = _manager(path, data)
    points, blocks = _geometry()
    gradients, weights = _linear_gradients(points, blocks)
    prescribed = np.zeros_like(points)
    prescribed[points[:, 2] == 1, 2] = amplitude
    if constraint_layout == "symmetric":
        fixed = np.zeros(points.shape, dtype=bool)
        fixed[:, 2] = True
        for conn in blocks.values():
            nodes = np.unique(conn)
            for axis in range(2):
                coordinates = points[nodes, axis]
                fixed[nodes[coordinates == coordinates.min()], axis] = True
    else:
        fixed = np.ones(points.shape, dtype=bool)
        fixed[_free_x_nodes(points), 0] = False
        assert np.count_nonzero(~fixed) == 2

    op = sim.components.fe_operators["mechanical"]
    cards = {card.id: card for card in sim.config.materials}
    seeds = {}
    initial_force = np.zeros_like(points)
    for block in sim.element_blocks.values():
        key = block.name
        seeds[key] = initial_state(
            np.zeros(block.PEEQ.shape), np.full(block.El_Temp.shape, ROOM_TEMPERATURE_K)
        )
        strain = small_strain(prescribed, blocks[key], gradients[key])
        initial = advance_powerlaw(seeds[key], strain, 1.0, cards, owners)
        np.add.at(
            initial_force, blocks[key], _force_rows(initial["Stress"], gradients[key], weights[key])
        )

    probe = np.cos(points + np.arange(3))
    vector = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)
    action = ti.Vector.field(3, ti.f64, shape=sim.Nnodes)
    vector.from_numpy(probe)
    archive = sim.strategy._archive_state
    checked = []

    def check_assembly():
        assert op.stats()["n_matvec_evals"] > 0
        u = sim.Displacement.to_numpy()
        np.testing.assert_array_equal(u[fixed], prescribed[fixed])
        assert np.any(u[~fixed])
        op.assemble_residual(sim.Displacement, sim, sim.Force)
        raw_force = sim.Force.to_numpy()
        op.update_operator(sim)
        op.apply_A(vector, sim, action)

        force = np.zeros_like(points)
        tangent_action = np.zeros_like(points)
        diag = np.zeros_like(points)
        cancellation_evidence = {}
        for block in sim.element_blocks.values():
            key = block.name
            rows = blocks[key]
            strain = small_strain(u, rows, gradients[key])
            live = _typed_live(block)
            expected = advance_powerlaw(seeds[key], strain, 1.0, cards, owners)
            if constraint_layout == "symmetric":
                for name in ("Stress", "Strain", "PEEQ", "El_Temp"):
                    np.testing.assert_array_equal(
                        getattr(block, f"{name}0").to_numpy(), seeds[key][name]
                    )
                bound, cancellation_evidence[key] = _cpp_stress_bound(
                    live, seeds[key], strain, expected, cards, owners
                )
                compare_history(
                    live, expected, seeds[key], _YOUNG, 1.0, stress_component_bound=bound
                )
            else:
                assert np.min(np.abs(expected["Stress"][..., :3])) > 100.0
                compare_history(live, expected, seeds[key], _YOUNG, 1.0)
            local_force = _force_rows(live["Stress"], gradients[key], weights[key])
            np.add.at(force, rows, local_force)
            tangent = block.Ktangent.to_numpy()
            local_probe = probe[rows].reshape(len(rows), -1)
            local_action = np.einsum("eij,ej->ei", tangent, local_probe).reshape(len(rows), -1, 3)
            np.add.at(tangent_action, rows, local_action)
            local_diag = np.diagonal(tangent, axis1=1, axis2=2).reshape(len(rows), -1, 3)
            np.add.at(diag, rows, local_diag)
            assert np.any(live["PEEQ"] > 0.0)

        for actual, expected in (
            (raw_force, force),
            (action.to_numpy(), tangent_action),
            (sim.GlobalDiag.to_numpy(), diag),
        ):
            np.testing.assert_allclose(actual / _YOUNG, expected / _YOUNG, rtol=_RTOL, atol=_ATOL)
        threshold = max(
            sim.config.solver.mechanical.atol,
            sim.config.solver.mechanical.rtol * np.linalg.norm(initial_force[~fixed]),
        )
        residual = np.linalg.norm(force[~fixed])
        assert residual <= threshold
        if constraint_layout == "symmetric":
            # The return takes one Newton update past its stop, so its error is second order in
            # tol_res and every component stays inside the standard budget; the derived bound
            # above only has to cover a return that stops at tol_res.
            assert not any(cancellation_evidence.values())
            (tmp_path / "cpp_cancellation_reference.json").write_text(
                json.dumps(
                    {
                        "cpp_relative_residual_tolerance": CPP_RELATIVE_RESIDUAL,
                        "components_outside_standard_budget": cancellation_evidence,
                        "free_residual_norm": float(residual),
                        "free_residual_budget": float(threshold),
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
        captured = {block.name: _typed_live(block) for block in sim.element_blocks.values()}
        op.assemble_residual(sim.Displacement, sim, sim.Force)
        for block in sim.element_blocks.values():
            for name, value in _typed_live(block).items():
                np.testing.assert_array_equal(value, captured[block.name][name])
        archive()
        checked.append(True)

    monkeypatch.setattr(sim.strategy, "_archive_state", check_assembly)
    sim.run()
    assert checked == [True]

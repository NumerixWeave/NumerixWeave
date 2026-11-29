"""Grouped rate-form mechanics launches each pass once per material group."""

from __future__ import annotations

from copy import deepcopy
from inspect import signature

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.tiny_hex8_mesh import hex8_box
from pydantic import ValidationError
from taichi.lang import impl
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_MESH_ELEMENTS = 129
_HARD_ELEMENT = 64
_NODAL_TRACTION = 0.015
_STATE = ("Displacement", "PEEQ", "EPrate", "El_Temp", "Stress", "Strain")
_RTOL, _ATOL = 1e-10, 1e-12
_PASS_KERNELS = (
    "_calc_inner_force_range_kernel",
    "_calc_element_stiffness_range_kernel",
    "_mat_vec_ku_range_kernel",
    "_lumped_mass_range_kernel",
)


def _config(tmp_path, *, layout="compact", permute=True):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = hex8_box(
        (1, 1, _MESH_ELEMENTS), (1.0, 1.0, _MESH_ELEMENTS), {"bottom": "z-", "top": "z+"}
    )
    mesh_path = tmp_path / "column.inp"
    lines = ["*HEADING", "two-material column", "*NODE"]
    lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for eid, nodes in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (eid, *(nodes + 1)))))
    soft_ids = [eid + 1 for eid in range(_MESH_ELEMENTS) if eid != _HARD_ELEMENT]
    lines.append("*ELSET, ELSET=7")
    for start in range(0, len(soft_ids), 16):
        lines.append(", ".join(map(str, soft_ids[start : start + 16])))
    lines.extend(("*ELSET, ELSET=101", str(_HARD_ELEMENT + 1)))
    for name, nodes in {**mesh.point_sets, "all": np.arange(mesh.Nnodes)}.items():
        lines.append(f"*NSET, NSET={name}")
        for start in range(0, len(nodes), 16):
            lines.append(", ".join(map(str, nodes[start : start + 16] + 1)))
    mesh_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    soft = {
        "id": 7,
        "regions": [7],
        "type": "PowerLawModel",
        "Elastic": {"E": 2.0e5, "nu": 0.3, "rho": 7800.0},
        "Plastic": {
            "sigma0": 300.0,
            "eps0": 1e-3,
            "n": 0.3,
            "edot0": 1.0,
            "m": 0.02,
            "k": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        "Thermal": {"specific_heat": 0.5, "QT_factor": 0.0},
    }
    hard = deepcopy(soft)
    hard.update(id=101, regions=[101])
    hard["Plastic"]["sigma0"] = 800.0
    materials = [soft, hard]
    raw = {
        "name": "rate_form_column",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {"mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"}},
        "materials": materials,
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "all",
                    "components": ["x", "y"],
                    "value": 0,
                },
                {"field": "displacement", "region": "bottom", "components": ["z"], "value": 0},
            ],
            "loads": [{"type": "traction", "region": "top", "value": [0, 0, _NODAL_TRACTION]}],
        },
        "solver": {
            "time": {"total": 0.1, "dt": 0.1, "cutback": {"enabled": True}},
            "mechanical": {
                "type": "newton_krylov",
                "rtol": 1e-8,
                "atol": 1e-10,
                "nk_krylov_maxiter": 512,
            },
        },
        "optimization": {
            "field_allocation": layout,
            "enable_permutation": permute,
            "enable_morton_sort": permute,
        },
        "output": {"directory": str(tmp_path / "out"), "fields": ["peeq"], "format": "npz"},
    }
    return raw


def _model(tmp_path, **options):
    config_path = tmp_path / "column.yaml"
    config_path.write_text(yaml.safe_dump(_config(tmp_path, **options)), encoding="utf-8")
    return UnifiedSimManager(config_path=config_path)


def test_execution_chunks_is_not_a_configuration_key(tmp_path):
    raw = _config(tmp_path)
    raw["optimization"]["execution_chunks"] = 1
    with pytest.raises(ValidationError, match="execution_chunks"):
        SimConfig.model_validate(raw)


@pytest.mark.slow
def test_global_and_compact_layouts_match_the_uniaxial_solution(tmp_path):
    states = []
    for layout in ("global", "compact"):
        sim = _model(tmp_path / layout, layout=layout)
        op = sim.components.fe_operators["mechanical"]
        assert isinstance(op, GroupedMechanicalOperator)
        assert sim.fields.metadata.mode == layout
        top = sim.components.mesh.get_nodes_by_region("top")
        sim.strategy.initialize()
        result = sim.strategy._advance()
        assert result.converged
        assert result.time == pytest.approx(0.1)
        state = _state(sim)
        uni_modulus = 2.0e5 * (1.0 - 0.3) / ((1.0 + 0.3) * (1.0 - 2.0 * 0.3))
        stress = 4.0 * _NODAL_TRACTION
        np.testing.assert_allclose(state["Stress"][..., 2], stress, rtol=1e-7)
        np.testing.assert_allclose(
            state["Displacement"][top, 2], stress * _MESH_ELEMENTS / uni_modulus, rtol=1e-7
        )
        np.testing.assert_array_equal(state["PEEQ"], 0.0)
        states.append(state)
    for name in _STATE:
        scale = max(1.0, np.max(np.abs(states[0][name])))
        np.testing.assert_allclose(
            states[0][name] / scale, states[1][name] / scale, rtol=_RTOL, atol=_ATOL
        )


def _state(sim):
    return {name: sim.fields.to_original_numpy(name) for name in _STATE}


def _record_launches(monkeypatch, op):
    launches = []

    def record(kernel, group, name):
        def call(stop, *args):
            launches.append((group, name, stop))
            return kernel(stop, *args)

        return call

    for group, sub in enumerate(op.group_operators):
        integrator = sub.integrator
        for name in _PASS_KERNELS:
            kernel = getattr(integrator, name)
            params = signature(getattr(type(integrator), name)).parameters
            assert "start" not in params
            assert params["stop"].annotation == ti.i32
            assert "return" not in getattr(type(integrator), name).__annotations__
            monkeypatch.setattr(integrator, name, record(kernel, group, name))
    return launches


def test_interleaved_owners_launch_once_per_group(tmp_path, monkeypatch):
    # Without permutation the soft material owns two domains on either side of the hard element.
    sim = _model(tmp_path, layout="global", permute=False)
    op = sim.components.fe_operators["mechanical"]
    assert len(sim.domain_bindings) == 3
    assert len(op.group_operators) == 2
    sim.strategy.initialize()
    sim.dt = 0.1
    u = sim.Displacement.to_numpy()
    u[:, 2] = 0.004 * sim.position.to_numpy()[:, 2]
    sim.Displacement.from_numpy(u)
    # Quasi-static allocation omits mass; this field exercises the grouped mass pass.
    sim.Mass = ti.field(ti.f64, shape=sim.Nnodes)
    matvec = ti.Vector.field(3, dtype=ti.f64, shape=sim.Force.shape)
    launches = _record_launches(monkeypatch, op)
    op.assemble_residual(sim.Displacement, sim, None)
    op.update_operator(sim)
    op.apply_A(sim.Displacement, sim, matvec)
    sim.Mass.fill(0.0)
    for sub in op.group_operators:
        sub.accumulate_lumped_mass()
    assert len(launches) == len(_PASS_KERNELS) * len(op.group_operators)
    for name in _PASS_KERNELS:
        visited = np.zeros(sim.NELM, dtype=int)
        for group, kernel_name, stop in launches:
            if kernel_name == name:
                ids = op.group_operators[group].integrator._group_elem_host
                assert stop == len(ids)
                np.add.at(visited, ids, 1)
        np.testing.assert_array_equal(visited, 1)
    np.testing.assert_allclose(sim.Mass.to_numpy().sum(), _MESH_ELEMENTS * 7800.0, rtol=_RTOL)
    peeq = sim.fields.to_original_numpy("PEEQ")
    np.testing.assert_array_equal(peeq[_HARD_ELEMENT], 0.0)
    assert np.delete(peeq, _HARD_ELEMENT, axis=0).min() > 0.0


def _evaluate(sim, op, matvec):
    op.assemble_residual(sim.Displacement, sim, None)
    op.update_operator(sim)
    op.apply_A(sim.Displacement, sim, matvec)


def _observe(sim, matvec):
    return {
        **_state(sim),
        "residual": sim.Force.to_numpy(),
        "tangent_action": matvec.to_numpy(),
        "diagonal": sim.GlobalDiag.to_numpy(),
    }


def _trial_state(sim):
    sim.strategy.initialize()
    sim.dt = 0.1
    u = sim.Displacement.to_numpy()
    u[:, 2] = 0.004 * sim.position.to_numpy()[:, 2]
    sim.Displacement.from_numpy(u)
    return ti.Vector.field(3, dtype=ti.f64, shape=sim.Force.shape)


@pytest.mark.slow
def test_tangent_action_and_diagonal_match_across_layouts(tmp_path, monkeypatch):
    observed = {}
    for layout in ("global", "compact"):
        sim = _model(tmp_path / layout, layout=layout)
        op = sim.components.fe_operators["mechanical"]
        matvec = _trial_state(sim)
        _evaluate(sim, op, matvec)
        observed[layout] = _observe(sim, matvec)
        assert np.any(np.abs(observed[layout]["tangent_action"]) > 0.0)
        assert np.any(observed[layout]["diagonal"] > 0.0)
        if layout == "compact":
            # A second pass on warmed kernels does no host field access or synchronization.
            def unexpected_transfer(*args, **kwargs):
                pytest.fail("A warmed grouped pass performed a host field access or sync")

            with monkeypatch.context() as traffic:
                for field_type in (ScalarField, MatrixField):
                    for name in ("__getitem__", "__setitem__", "to_numpy", "from_numpy"):
                        traffic.setattr(field_type, name, unexpected_transfer)
                traffic.setattr(type(impl.get_runtime()), "sync", unexpected_transfer)
                _evaluate(sim, op, matvec)
            for name, value in _observe(sim, matvec).items():
                scale = max(1.0, np.max(np.abs(observed[layout][name])))
                np.testing.assert_allclose(
                    value / scale, observed[layout][name] / scale, rtol=_RTOL, atol=_ATOL
                )
    for name, value in observed["global"].items():
        scale = max(1.0, np.max(np.abs(value)))
        np.testing.assert_allclose(
            observed["compact"][name] / scale, value / scale, rtol=_RTOL, atol=_ATOL
        )


@pytest.mark.slow
def test_failure_in_second_group_restores_accepted_state(tmp_path, monkeypatch):
    sim = _model(tmp_path)
    strategy = sim.strategy
    op = sim.components.fe_operators["mechanical"]
    _trial_state(sim)
    accepted = _state(sim)
    trial_u = accepted["Displacement"].copy()
    trial_u[:, 2] = 0.004 * sim.position.to_numpy()[:, 2]
    assert len(op.group_operators) == 2
    second = op.group_operators[1].integrator
    attempts = []

    def fail(stop, base):
        attempts.append((stop, base))
        raise RuntimeError("second group failed")

    def trial():
        sim.Displacement.from_numpy(trial_u)
        op.assemble_residual(sim.Displacement, sim, None)

    with monkeypatch.context() as fault:
        fault.setattr(second, "_calc_inner_force_range_kernel", fail)
        fault.setattr(strategy, "_step", trial)
        with pytest.raises(RuntimeError, match="second group failed"):
            strategy._advance()
    # One launch over the group's elements, starting at its first compact plastic row: the
    # rows of the other card's 128 elements come first.
    assert attempts == [(len(second._group_elem_host), _MESH_ELEMENTS - 1)]
    for name, value in _state(sim).items():
        np.testing.assert_array_equal(value, accepted[name])

    completed = strategy._advance()
    assert completed.converged
    assert completed.time == pytest.approx(0.1)
    uni_modulus = 2.0e5 * (1.0 - 0.3) / ((1.0 + 0.3) * (1.0 - 2.0 * 0.3))
    stress = 4.0 * _NODAL_TRACTION
    top = sim.components.mesh.get_nodes_by_region("top")
    np.testing.assert_allclose(sim.Stress.to_numpy()[..., 2], stress, rtol=1e-7)
    np.testing.assert_allclose(
        sim.Displacement.to_numpy()[top, 2], stress * _MESH_ELEMENTS / uni_modulus, rtol=1e-7
    )

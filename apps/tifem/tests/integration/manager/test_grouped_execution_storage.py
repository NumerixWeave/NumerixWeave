"""Check shared TL storage through the grouped mechanical factory."""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator
from tifem.Sim_managers.allocation.execution_storage import ExecutionStorageRegistry
from tifem.Sim_managers.factories.operator_factory import build_grouped_mechanical_operator


def _sim(dtype):
    return SimpleNamespace(
        dim=3,
        default_fp=dtype,
        NELM=8,
        Nnodes=12,
        nverts=8,
        element=SimpleNamespace(nGP=2, nverts=8, IS_ENG=0.5),
    )


def _group(ids):
    return SimpleNamespace(constitutive=None, element_ids=ids)


@pytest.mark.parametrize(("dtype", "scalar_bytes"), [(ti.f32, 4), (ti.f64, 8)])
def test_grouped_factory_reuses_full_mesh_scratch_across_setups(dtype, scalar_bytes):
    sim = _sim(dtype)
    scratch = None

    for count in (1, 2, 8, 2):
        groups = [_group(ids) for ids in np.array_split(np.arange(sim.NELM), count)]
        operator = build_grouped_mechanical_operator(
            sim, groups, formulation="total_lagrangian", geometric_stiffness=True
        )
        current = ExecutionStorageRegistry.for_simulation(sim).tl_scratch(
            (sim.NELM, sim.element.nGP), dtype
        )
        if scratch is None:
            scratch = current
        assert current is scratch
        assert current.payload_bytes == sim.NELM * sim.element.nGP * 45 * scalar_bytes
        assert len(operator.group_operators) == count
        for op, group in zip(operator.group_operators, groups, strict=True):
            assert op.integrator._tl_Cmat is current.cmat
            assert op.integrator._tl_Spk2 is current.spk2
            np.testing.assert_array_equal(op.integrator._group_elem.to_numpy(), group.element_ids)

    private = MechanicalIntegrator(sim)
    assert private._tl_Cmat is not scratch.cmat
    assert private._tl_Spk2 is not scratch.spk2


@pytest.mark.parametrize("ids", [([0, 1], [1, 2]), ([0, 0], [1, 2])])
def test_grouped_factory_rejects_overlapping_ownership_before_allocating(ids):
    sim = _sim(ti.f64)
    with pytest.raises(ValueError, match="disjoint original element IDs"):
        build_grouped_mechanical_operator(sim, [_group(group) for group in ids])
    assert not hasattr(sim, "_execution_storage")


def test_grouped_factory_rejects_uncovered_elements_before_allocating():
    """Element 3 has no group, so its tangent rows would keep an earlier assembly."""
    sim = _sim(ti.f64)
    with pytest.raises(ValueError, match="does not cover every original element"):
        build_grouped_mechanical_operator(sim, [_group([0, 1, 2]), _group([4, 5, 6, 7])])
    assert not hasattr(sim, "_execution_storage")


def test_shared_scratch_rejects_a_different_gp_layout():
    sim = _sim(ti.f64)
    storage = ExecutionStorageRegistry.for_simulation(sim)
    storage.tl_scratch((sim.NELM, sim.element.nGP), sim.default_fp)
    with pytest.raises(ValueError, match="GP layout or dtype"):
        storage.tl_scratch((sim.NELM, sim.element.nGP + 1), sim.default_fp)


def test_thermal_trial_scratch_reuses_only_compatible_fields():
    sim = _sim(ti.f64)
    storage = ExecutionStorageRegistry.for_simulation(sim)
    with pytest.raises(ValueError, match="positive DOFs"):
        storage.thermal_trial_scratch(0, ti.f64)
    scratch = storage.thermal_trial_scratch(sim.Nnodes, ti.f64)
    assert scratch.increment.shape == (sim.Nnodes,)
    assert scratch.increment.dtype == ti.f64
    assert scratch.source_status.shape == ()
    assert scratch.source_status.dtype == ti.i32
    assert scratch.payload_bytes == 8 * sim.Nnodes + 4
    with pytest.raises(ValueError, match="nodal layout or dtype"):
        storage.thermal_trial_scratch(sim.Nnodes, ti.f32)
    assert storage.thermal_trial_scratch(sim.Nnodes, ti.f64) is scratch

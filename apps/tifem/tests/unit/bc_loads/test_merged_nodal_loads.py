"""All traction and body_force entries of a config share one ``NodalLoadVector``.

Every Taichi field is an SNode tree and a program allows 512, so the load fields must not
grow with the number of entries: a config with one entry per node (consistent nodal forces)
has hundreds of them. The merged load must give the same nodal force, bit for bit, as
adding the entries one after another, including on a node that several entries name.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from taichi.lang import impl

from tifem.bc_loads import NodalLoadVector
from tifem.Sim_managers.config.schema import LoadBC
from tifem.Sim_managers.factories.bc_factory import BCContextFactory

_N_NODES = 340


def _mesh(point_sets):
    """A bare node cloud: the nodal-load builder reads only the named node sets."""
    return SimpleNamespace(
        Nnodes=_N_NODES,
        XYZnp=np.zeros((_N_NODES, 3)),
        El_dict={},
        point_sets=point_sets,
        get_nodes_by_region=point_sets.get,
        get_region_names=lambda: sorted(point_sets),
    )


def _config(loads):
    return SimpleNamespace(
        boundary_conditions=SimpleNamespace(dirichlet=[], initial_velocity=[], loads=list(loads))
    )


def _tree_count() -> int:
    return impl.get_runtime().prog.get_snode_tree_size()


def _per_entry_reference(entries, point_sets, ti_type, np_dtype):
    """One ``NodalLoadVector`` per entry, assembled in config order into a zeroed f_ext."""
    fext = ti.Vector.field(3, ti_type, shape=_N_NODES)
    fext.fill(0.0)
    for load in entries:
        nodes = np.asarray(point_sets[load.region], dtype=np.int32)
        value = load.value
        vector = [float(value), 0.0, 0.0] if isinstance(value, (int, float)) else value
        idx = ti.Vector.field(1, ti.i32, shape=len(nodes))
        vals = ti.Vector.field(3, ti_type, shape=len(nodes))
        idx.from_numpy(nodes.reshape(-1, 1))
        vals.from_numpy(np.tile(np.asarray(vector, dtype=np.float64), (len(nodes), 1)))
        NodalLoadVector(idx, vals).assemble_fext(None, fext, add=True)
    return fext.to_numpy().astype(np_dtype)


@pytest.mark.parametrize(
    ("ti_type", "np_dtype"), [(ti.f64, np.float64), (ti.f32, np.float32)], ids=["f64", "f32"]
)
def test_merged_load_matches_per_entry_loads(ti_type, np_dtype):
    # Node 2 is named by three entries and node 5 by two, with values whose sums round.
    point_sets = {
        "a": np.array([1, 2, 5]),
        "b": np.array([2]),
        "c": np.array([2, 5, 7]),
        "d": np.array([9]),
    }
    entries = [
        LoadBC(type="traction", region="a", value=[0.1, -0.7, 1.0e-17]),
        LoadBC(type="body_force", region="b", value=[0.2, 1.0e16, 3.0]),
        LoadBC(type="traction", region="c", value=[0.3, -1.0e16, 1.0 / 3.0]),
        LoadBC(type="traction", region="d", value=2.5),
    ]
    context, time_bcs = BCContextFactory.create(
        _config(entries), _mesh(point_sets), nnodes=_N_NODES, dim=3, ti_type=ti_type
    )
    assert time_bcs == []
    assert len(context.loads) == 1
    fext = ti.Vector.field(3, ti_type, shape=_N_NODES)
    context.assemble_fext(None, fext)
    merged = fext.to_numpy()

    np.testing.assert_array_equal(
        merged, _per_entry_reference(entries, point_sets, ti_type, np_dtype)
    )
    # Both contributions reach the shared nodes.
    np.testing.assert_allclose(merged[5], [0.4, -1.0e16 - 0.7, 1.0 / 3.0], rtol=1e-6)
    np.testing.assert_array_equal(merged[9], [2.5, 0.0, 0.0])
    np.testing.assert_array_equal(merged[0], [0.0, 0.0, 0.0])


def test_merged_load_keeps_repeated_nodes_of_one_entry():
    point_sets = {"twice": np.array([4, 4, 6])}
    entries = [LoadBC(type="traction", region="twice", value=[1.5, 0.0, -2.0])]
    context, _ = BCContextFactory.create(
        _config(entries), _mesh(point_sets), nnodes=_N_NODES, dim=3, ti_type=ti.f64
    )
    fext = ti.Vector.field(3, ti.f64, shape=_N_NODES)
    context.assemble_fext(None, fext)
    np.testing.assert_array_equal(fext.to_numpy()[[4, 6]], [[3.0, 0.0, -4.0], [1.5, 0.0, -2.0]])


def test_load_fields_do_not_grow_with_the_entry_count():
    one = {"n0": np.array([0])}
    many = {f"n{i}": np.array([i]) for i in range(_N_NODES)}
    trees = []
    for point_sets in (one, many):
        before = _tree_count()
        entries = [
            LoadBC(type="traction", region=name, value=[1.0, 0.0, 0.0]) for name in point_sets
        ]
        BCContextFactory.create(
            _config(entries), _mesh(point_sets), nnodes=_N_NODES, dim=3, ti_type=ti.f64
        )
        trees.append(_tree_count() - before)
    assert trees[0] == trees[1] == 1


def test_hundreds_of_one_node_entries_build_and_apply():
    """One traction entry per node, each with its own vector, as consistent nodal forces are."""
    point_sets = {f"n{i}": np.array([i]) for i in range(_N_NODES)}
    rng = np.random.default_rng(1416)
    vectors = rng.standard_normal((_N_NODES, 3))
    entries = [
        LoadBC(type="traction", region=f"n{i}", value=vectors[i].tolist()) for i in range(_N_NODES)
    ]
    context, _ = BCContextFactory.create(
        _config(entries), _mesh(point_sets), nnodes=_N_NODES, dim=3, ti_type=ti.f64
    )
    fext = ti.Vector.field(3, ti.f64, shape=_N_NODES)
    context.assemble_fext(None, fext)
    np.testing.assert_array_equal(fext.to_numpy(), vectors)

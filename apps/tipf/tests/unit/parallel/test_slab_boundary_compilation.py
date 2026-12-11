"""One rank's slab compiles the global boundary policy into its own storage indices.

Every rank of a partition is built in this one process (a slab needs no transport), and its
neighbor map and Dirichlet state are compared with the serial ones over the owned planes:

- an x link resolves to the serial neighbor, read through a ghost plane when that neighbor
  lies across a cut or a periodic edge;
- a Neumann link on an x face keeps the centre index itself (centre/neighbor equality);
- a Dirichlet link reflects inward, through a ghost plane on a one-plane slab;
- transverse links equal the serial ones;
- the prescribed values and free mask on the owned planes equal the serial ones, ghost
  planes carry no constraint, and writeback touches only owned constrained cells.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from snode_reclaim import reclaim_snode_trees

from tidist.partition import SlabPartition
from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import SlabGrid, grid_2D, grid_3D
from tipf.Models.registry import BoundaryFieldSpec


@pytest.fixture(scope="module", autouse=True)
def _reclaim_snode_trees(taichi_initialized):
    """Return this module's SNode trees (see lesson L078)."""
    with reclaim_snode_trees():
        yield


def _dictionary(shape):
    return {
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": tuple(float(n - 1) for n in shape),
        "stencil": 3,
    }


def _policy(dims, x, rest):
    faces = {}
    for axis, kinds in zip("xyz"[:dims], (x, *rest), strict=True):
        for side, kind in zip(("min", "max"), kinds, strict=True):
            faces[f"{axis}_{side}"] = (
                {"kind": kind[0], "value": [kind[1]]} if isinstance(kind, tuple) else {"kind": kind}
            )
    return FieldBCConfig.model_validate(faces)


CASES = [
    # (global shape, x faces, transverse faces, rank counts)
    ((9, 5), ("periodic", "periodic"), (("periodic", "periodic"),), (1, 2, 3, 4)),
    ((4, 5), (("dirichlet", 1.0), ("dirichlet", 0.0)), (("neumann", "neumann"),), (1, 2, 3, 4)),
    ((7, 4), ("neumann", "neumann"), (("periodic", "periodic"),), (1, 3)),
    (
        (7, 4, 3),
        (("dirichlet", 1.0), ("dirichlet", 0.0)),
        (("neumann", "neumann"), (("dirichlet", 0.2), "neumann")),
        (1, 2, 3, 7),
    ),
    (
        (5, 3, 4),
        ("periodic", "periodic"),
        (("neumann", "neumann"), ("periodic", "periodic")),
        (2, 3),
    ),
]


DIRICHLET_CASES = [case for case in CASES if "dirichlet" in repr(case)]


def _serial(shape, policy):
    grid = (grid_2D if len(shape) == 2 else grid_3D)(_dictionary(shape))
    plan = BoundaryPlan.compile(
        BCConfig(fields={"phis": policy}), (BoundaryFieldSpec("phis", 1),), grid, ti.f64
    )
    field = ti.Vector.field(1, ti.f64, shape=grid.d_size)
    return plan, plan.bind({"phis": field}), field


def _slab(shape, policy, size, rank):
    periodic = policy.x_min.kind == "periodic"
    grid = SlabGrid(_dictionary(shape), SlabPartition(shape, size, periodic=periodic), rank)
    plan = BoundaryPlan.compile(
        BCConfig(fields={"phis": policy}), (BoundaryFieldSpec("phis", 1),), grid, ti.f64
    )
    field = ti.Vector.field(1, ti.f64, shape=grid.d_size)
    return grid, plan, plan.bind({"phis": field}), field


def _storage_to_global(grid, xs):
    """Global plane a storage index holds (ghosts: the neighbour's plane, wrapped)."""
    lo, hi = grid.owned_storage
    n = grid.global_size[0]
    if lo <= xs < hi:
        return xs - lo + grid.owned_start
    if xs == lo - 1:
        return (grid.owned_start - 1) % n
    assert xs == hi, xs
    return grid.owned_stop % n


@pytest.mark.parametrize(("shape", "x_faces", "rest", "sizes"), CASES)
def test_slab_maps_resolve_to_the_serial_neighbors(shape, x_faces, rest, sizes) -> None:
    policy = _policy(len(shape), x_faces, rest)
    serial_plan, _, _ = _serial(shape, policy)
    serial = serial_plan.neighbor_map("phis").field.to_numpy()
    axes = "xyz"[: len(shape)]
    for size in sizes:
        for rank in range(size):
            grid, plan, _, _ = _slab(shape, policy, size, rank)
            assert grid.d_size == (-(-shape[0] // size) + 2, *shape[1:])
            nmap = plan.neighbor_map("phis").field.to_numpy()
            lo, hi = grid.owned_storage
            for s in range(lo, hi):
                gx = s - lo + grid.owned_start
                for k in range(3):
                    xs = nmap["x"][s, ..., k]
                    assert np.all(xs == xs.flat[0])
                    want = serial["x"][gx, ..., k].flat[0]
                    got = _storage_to_global(grid, int(xs.flat[0]))
                    assert got == want, (size, rank, gx, k)
                    if want == gx:  # Neumann clamp or the centre: the very same index
                        assert xs.flat[0] == s
                for axis in axes[1:]:
                    np.testing.assert_array_equal(nmap[axis][s], serial[axis][gx])


@pytest.mark.parametrize(("shape", "x_faces", "rest", "sizes"), DIRICHLET_CASES)
def test_slab_dirichlet_state_is_the_serial_one_on_owned_planes(shape, x_faces, rest, sizes):
    policy = _policy(len(shape), x_faces, rest)
    _, serial_bound, serial_field = _serial(shape, policy)
    serial_g = serial_bound.prescribed_field("phis").to_numpy()
    serial_free = serial_bound.free_mask("phis").to_numpy()
    serial_field.fill(-7.0)
    serial_bound.writeback()
    serial_after = serial_field.to_numpy()
    for size in sizes:
        for rank in range(size):
            grid, _, bound, field = _slab(shape, policy, size, rank)
            lo, hi = grid.owned_storage
            owned = slice(grid.owned_start, grid.owned_stop)
            free = bound.free_mask("phis").to_numpy()
            np.testing.assert_array_equal(
                bound.prescribed_field("phis").to_numpy()[lo:hi], serial_g[owned]
            )
            np.testing.assert_array_equal(free[lo:hi], serial_free[owned])
            assert np.all(free[:lo] == 1) and np.all(free[hi:] == 1)
            field.fill(-7.0)
            bound.writeback()
            after = field.to_numpy()
            np.testing.assert_array_equal(after[lo:hi], serial_after[owned])
            assert np.all(after[:lo] == -7.0) and np.all(after[hi:] == -7.0)


def test_slab_grid_rejects_a_mismatched_partition() -> None:
    with pytest.raises(ValueError, match="does not match"):
        SlabGrid(_dictionary((6, 4)), SlabPartition((7, 4), 2), 0)
    with pytest.raises(ValueError, match="cut along x"):
        SlabGrid(_dictionary((6, 4)), SlabPartition((6, 4), 2, axis=1), 0)


def test_slab_grid_index_spaces() -> None:
    grid = SlabGrid(_dictionary((10, 3)), SlabPartition((10, 3), 3), 1)
    assert grid.global_size == (10, 3)
    assert (grid.owned_start, grid.owned_stop) == (4, 7)
    assert grid.owned_storage == (1, 4)
    assert grid.d_size == (6, 3)
    assert grid.storage_x(4) == 1 and grid.storage_x(6) == 3
    with pytest.raises(ValueError, match="not owned"):
        grid.storage_x(7)

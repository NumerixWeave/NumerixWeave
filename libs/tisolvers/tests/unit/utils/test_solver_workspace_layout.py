"""Solver work vectors are laid out as a structure of arrays, in one SNode tree per solver.

Every grid-shaped field a solver allocates through ``place_fields`` sits alone under its own
dense node, so the node's cell holds that field's components and nothing else. The nodes
stay siblings in the solver's one builder tree: a solver adds one tree, not one per vector.
"""

import numpy as np
import pytest
from taichi.lang.field import Field
from taichi.lang.util import to_numpy_type

from tisolvers.damage import DamageLayout, FISTASolver, PDASCGSolver, PDASVISolver
from tisolvers.linear import (
    BiCGSTABSolver,
    CGPCGSolver,
    FGMRESSolver,
    GMRESSolver,
    GMRESSolverFused,
    GMRESSolverFusedV2,
    LayoutSpec,
    MINRESSolver,
)
from tisolvers.nonlinear import FRNCGOptimizer, LBFGSAdapter, NewtonKrylov, NonlinLayout
from tisolvers.utils.snode_trees import snode_trees_in_use

DIMS = (12, 10)
MINRES_WORK = ("r", "t", "v", "v_old", "w", "w_old", "w_oold", "Av", "y", "z", "Mz", "tmp", "tmp2")


def _grid_fields(solver, dims):
    """Every Taichi field attribute of ``solver`` with the grid's shape, by attribute name."""
    return {
        name: value
        for name, value in vars(solver).items()
        if isinstance(value, Field) and tuple(value.shape) == tuple(dims)
    }


def _assert_alone_in_its_dense_node(name, field):
    parent = field.snode.parent()
    member_ids = {m.ptr.snode().id for m in field._get_field_members()}
    assert {child._id for child in parent._get_children()} == member_ids, (
        f"{name} shares its dense node"
    )
    # The cell is the field's own element: one entry per component, nothing interleaved.
    element_bytes = len(member_ids) * np.dtype(to_numpy_type(field.dtype)).itemsize
    assert parent._cell_size_bytes == element_bytes, name


def _linear(cls, kind="scalar", **kwargs):
    if kind == "vector":
        layout = LayoutSpec(ndim=2, dims=DIMS, kind="vector", vec_dim=3)
    else:
        layout = LayoutSpec(ndim=2, dims=DIMS, kind="scalar")
    return cls(layout, **kwargs)


SOLVERS = {
    "minres": lambda: _linear(MINRESSolver),
    "minres-vector": lambda: _linear(MINRESSolver, kind="vector"),
    "cg": lambda: _linear(CGPCGSolver, use_precond=True),
    "bicgstab": lambda: _linear(BiCGSTABSolver),
    "gmres": lambda: _linear(GMRESSolver, restart=5),
    "gmres_fused": lambda: _linear(GMRESSolverFused, restart=5),
    "gmres_fused_v2": lambda: _linear(GMRESSolverFusedV2, restart=5),
    "fgmres": lambda: _linear(FGMRESSolver, restart=5),
    "newton_krylov": lambda: NewtonKrylov(NonlinLayout(ndim=2, dims=DIMS, kind="scalar")),
    "lbfgs": lambda: LBFGSAdapter(NonlinLayout(ndim=2, dims=DIMS, kind="scalar")),
    "fr_ncg": lambda: FRNCGOptimizer(NonlinLayout(ndim=2, dims=DIMS, kind="scalar")),
    "fista": lambda: FISTASolver(DamageLayout(ndim=2, dims=DIMS, kind="scalar")),
    "pdas_cg": lambda: PDASCGSolver(DamageLayout(ndim=2, dims=DIMS, kind="scalar")),
    "pdas_vi": lambda: PDASVISolver(DamageLayout(ndim=2, dims=DIMS, kind="scalar")),
}


@pytest.mark.parametrize("solver_name", sorted(SOLVERS))
def test_every_work_vector_has_its_own_dense_node(solver_name):
    solver = SOLVERS[solver_name]()
    solver.finalize()
    fields = _grid_fields(solver, DIMS)
    assert {"tmp", "tmp2"} <= set(fields)
    for name, field in fields.items():
        _assert_alone_in_its_dense_node(name, field)
    inner = getattr(solver, "linear_solver", None)
    if inner is not None:
        for name, field in _grid_fields(inner, DIMS).items():
            _assert_alone_in_its_dense_node(f"linear_solver.{name}", field)


def test_minres_workspace_is_one_tree_of_sibling_dense_nodes():
    before = snode_trees_in_use()
    solver = _linear(MINRESSolver)
    solver.finalize()
    assert snode_trees_in_use() == before + 1

    fields = _grid_fields(solver, DIMS)
    assert set(MINRES_WORK) <= set(fields)
    trees = {fields[name].snode._snode_tree_id for name in MINRES_WORK}
    parents = {fields[name].snode.parent()._id for name in MINRES_WORK}
    assert len(trees) == 1
    assert len(parents) == len(MINRES_WORK)


def test_fields_placed_together_by_a_caller_are_split_too():
    solver = _linear(BiCGSTABSolver)
    b, x = (solver.build_field(n) for n in ("b", "x"))
    solver.place_fields(b, x)
    solver.finalize()
    _assert_alone_in_its_dense_node("b", b)
    _assert_alone_in_its_dense_node("x", x)
    assert b.snode.parent()._id != x.snode.parent()._id
    # Taichi's own reads and writes are unaffected by the layout.
    x.fill(2.0)
    b.fill(-1.0)
    assert float(x[3, 4]) == 2.0 and float(b[3, 4]) == -1.0

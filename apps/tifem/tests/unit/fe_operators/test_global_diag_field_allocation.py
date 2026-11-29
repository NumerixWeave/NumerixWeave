"""FieldAllocator allocates ``GlobalDiag`` as a zeroed nodal 3-vector field with the
same dtype as ``Force``."""

from __future__ import annotations

import numpy as np

from tifem.Sim_managers.allocation.field_allocator import FieldAllocator
from tifem.Sim_managers.config.schema import (
    BCConfig,
    ElasticParams,
    MaterialConfig,
    MechanicsConfig,
    MeshConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)

NELM = 4
NNODES = 16
NGP = 8
NVERTS = 8
DIM = 3


def _base_material() -> MaterialConfig:
    return MaterialConfig(
        id=0,
        regions=[1],
        type="Elastic",
        Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
    )


def _make_config() -> SimConfig:
    return SimConfig(
        name="test",
        mesh=MeshConfig(file="test.inp", element_type="hex8"),
        physics=PhysicsConfig(mechanics=MechanicsConfig(analysis_type="quasi_static")),
        materials=[_base_material()],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01)),
    )


def test_global_diag_is_zeroed_nodal_vector_matching_force_dtype() -> None:
    fs = FieldAllocator.allocate(_make_config(), NELM, NNODES, NGP, NVERTS, DIM)
    gdiag = fs.GlobalDiag
    assert gdiag.shape == (NNODES,)
    assert gdiag.n == 3
    assert gdiag.dtype == fs.Force.dtype
    np.testing.assert_array_equal(gdiag.to_numpy(), np.zeros((NNODES, 3)))

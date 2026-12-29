"""``implicit_fd`` with an inner FGMRES solves the same backward-Euler step as with GMRES.

Both states satisfy a NumPy residual of the step written from the model equation, with
Dirichlet, Neumann and periodic faces.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from binary_ac_reference import BackwardEulerReference
from snode_reclaim import reclaim_snode_trees

from tipf.bcs.runtime import BoundaryPlan
from tipf.bcs.schema import BCConfig, FieldBCConfig
from tipf.grid import grid_2D
from tipf.Models.binary_ac import BinaryAllenCahn
from tipf.Models.registry import BoundaryFieldSpec
from tipf.Sim_managers.strategies import ImplicitFDStrategy

FACES = {
    "x_min": ("dirichlet", [0.9]),
    "x_max": ("neumann", None),
    "y_min": ("periodic", None),
    "y_max": ("periodic", None),
}


@pytest.fixture(autouse=True)
def _reclaim(taichi_initialized):
    with reclaim_snode_trees():
        yield


def test_fgmres_and_gmres_solve_the_same_step(tmp_path) -> None:
    config = {
        "dimensions": 2,
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": (9.0, 5.0),
        "stencil": 3,
        "number_of_cells_in_the_interface": 4,
        "interface_energy_01": 1.0,
        "mobility_01": 1.0,
        "time_step": 1.0,  # above the model's limit, which clamps it
    }
    policy = FieldBCConfig.model_validate(
        {
            face: ({"kind": kind} if value is None else {"kind": kind, "value": value})
            for face, (kind, value) in FACES.items()
        }
    )
    start = np.random.default_rng(5).uniform(0.05, 0.95, (10, 6))
    states = {}
    for krylov in ("gmres", "fgmres"):
        grid = grid_2D(config)
        plan = BoundaryPlan.compile(
            BCConfig(fields={"phis": policy}), (BoundaryFieldSpec("phis", 1),), grid, ti.f64
        )
        model = BinaryAllenCahn(
            config, grid, str(tmp_path / krylov), dtype=ti.f64, boundary_plan=plan
        )
        model.phis.from_numpy(start[..., None])
        model.boundary.final_writeback()
        phi_n = model.phis.to_numpy()[..., 0]
        result = ImplicitFDStrategy(model, krylov=krylov, newton_tol=1.0e-11).step(0)
        assert result.linear_converged and result.linear_iters > 0
        phi = states[krylov] = model.phis.to_numpy()[..., 0]
        reference = BackwardEulerReference(
            phi.shape,
            FACES,
            phi_n,
            dt=float(model.dt[None]),
            dx=float(model.dx),
            mobility=float(model.L),
            kappa=float(model.kappa),
            well=float(model.W),
        )
        assert np.linalg.norm(reference.residual(reference.free * phi)) < 1.0e-9
        assert np.abs(phi - phi_n).max() > 1.0e-2
    np.testing.assert_allclose(states["fgmres"], states["gmres"], rtol=0, atol=1.0e-10)

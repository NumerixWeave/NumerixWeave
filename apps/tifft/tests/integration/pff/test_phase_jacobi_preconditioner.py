"""``PhaseFieldJacobi``: the assembled diagonal is the phase operator's diagonal.

The reference is independent of the assembly code: each diagonal entry is probed by applying the
operator to a unit vector on a 4^3 grid. History, damage and viscosity are set to heterogeneous
values so the mass term varies per voxel (8x to 12x across the grid). The phase-field family
is quadratic AT2, the only family the unbounded cg phase solve is exact for. PCG with the
diagonal then reaches plain CG's solution in fewer iterations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager
from tifft.Sim_managers.wiring.phase_diagonal import PhaseFieldJacobi
from tisolvers.linear.cg_pcg import CGPCGSolver
from tisolvers.utils.layout import Layout

_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
DIMS = (4, 4, 4)


def _manager(tmp_path: Path, *, heterogeneous: bool) -> UnifiedSimManager:
    # Quadratic AT2: the only family the unbounded cg phase solve is exact for.
    second = {"Gc": 3.0, "ell": 0.3} if heterogeneous else {"Gc": 1.0, "ell": 0.5}
    pf = [{"model": "at2_miehe", "Gc": 1.0, "ell": 0.5}, {"model": "at2_miehe", **second}]
    deck = {
        "name": "phase_jacobi",
        "grid": {"dims": DIMS, "spacing": [0.25, 0.3, 0.2]},
        "physics": {"damage": {"enabled": True, "model": "phase_field"}},
        "materials": [
            {
                "id": i,
                "type": "Elastic",
                "Elastic": {"K": 17.3e3 + 3e3 * i, "G": 8.0e3 + 2e3 * i},
                "PF_model": {"pf_type": "spall", "params": pf[i]},
            }
            for i in (0, 1)
        ],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.3,
                "r_min": 1.0,
                "r_max": 1.5,
                "seed": 11,
            },
        },
        "loading": {
            "control": "strain",
            "components": [{"field": f, "value": 0.0} for f in _VOIGT],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "damage": {"phi_solver": {"type": "cg", "preconditioner": "diagonal"}},
        },
        "output": {"directory": str(tmp_path / "out"), "format": "npz", "fields": ["stress"]},
    }
    return UnifiedSimManager(config=SimConfig.model_validate(deck))


def _heterogeneous_state(manager: UnifiedSimManager, *, viscosity: float) -> None:
    sd = manager._bridge.sim_data
    rng = np.random.default_rng(3)
    n = sd.History.shape[0]
    # Wide enough that the AT2 diagonal spans about 5x across the grid.
    sd.History.from_numpy(rng.uniform(0.0, 200.0, n))
    sd.damage.from_numpy(rng.uniform(0.0, 0.6, n))
    if viscosity:
        sd.set_pf_viscosity(True, viscosity)


def _operator(manager: UnifiedSimManager):
    bridge = manager._bridge
    state = bridge.pff_state_provider(0)
    return bridge.pff_operator_builder(state["stress"], state["strain"], state["phi"])


def _probed_diagonal(apply_A, dtype) -> np.ndarray:
    x = ti.field(dtype, shape=DIMS)
    y = ti.field(dtype, shape=DIMS)
    diag = np.zeros(DIMS)
    for idx in np.ndindex(*DIMS):
        x.fill(0.0)
        x[idx] = 1.0
        apply_A(y, x)
        diag[idx] = y[idx]
    return diag


@pytest.mark.parametrize(
    ("heterogeneous", "viscosity"),
    [(True, 0.0), (True, 7.5), (False, 0.0)],
    ids=["het", "het_viscous", "hom"],
)
def test_assembled_diagonal_equals_the_probed_operator_diagonal(
    tmp_path: Path, heterogeneous: bool, viscosity: float
) -> None:
    manager = _manager(tmp_path, heterogeneous=heterogeneous)
    assert manager._bridge.pf_assembly_tag() == ("het" if heterogeneous else "hom")
    assert isinstance(manager.phase_preconditioner, PhaseFieldJacobi)
    _heterogeneous_state(manager, viscosity=viscosity)
    apply_A = _operator(manager)
    jacobi = manager.phase_preconditioner
    jacobi.prepare(apply_A)
    assembled = jacobi.diag_field.to_numpy()
    probed = _probed_diagonal(apply_A, jacobi.diag_field.dtype)
    scale = float(np.max(np.abs(probed)))
    np.testing.assert_allclose(assembled, probed, rtol=0, atol=1e-11 * scale)
    assert np.ptp(probed) > 0.1 * scale  # the diagonal really varies


def test_jacobi_pcg_matches_cg_in_fewer_iterations(tmp_path: Path) -> None:
    manager = _manager(tmp_path, heterogeneous=True)
    _heterogeneous_state(manager, viscosity=0.0)
    apply_A = _operator(manager)
    jacobi = manager.phase_preconditioner
    jacobi.prepare(apply_A)
    diag = jacobi.diag_field.to_numpy()
    assert diag.max() / diag.min() > 4.0, diag.max() / diag.min()
    dtype = jacobi.diag_field.dtype
    layout = Layout(ndim=3, dims=DIMS, kind="scalar")
    rng = np.random.default_rng(5)
    b = ti.field(dtype, shape=DIMS)
    b.from_numpy(rng.uniform(-1.0, 1.0, DIMS))
    solutions, iterations = [], []
    for precond in (None, jacobi):
        solver = CGPCGSolver(layout=layout, dtype=dtype, use_precond=precond is not None)
        solver.set_operator(apply_A)
        x = ti.field(dtype, shape=DIMS)
        info, its, _ = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=2000, precond=precond)
        assert info == 0
        solutions.append(x.to_numpy())
        iterations.append(int(its))
    np.testing.assert_allclose(
        solutions[1], solutions[0], rtol=0, atol=1e-9 * np.abs(solutions[0]).max()
    )
    assert iterations[1] < iterations[0], iterations

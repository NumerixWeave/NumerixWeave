"""``SimManager`` stepper on a 4³ elastic SimData.

Macro-strain increments accumulate on every voxel, ``run`` returns one flag per
step, a solver correction updates the strain, and a non-trivial step without
an inner tisolvers solver fails loudly.
"""

import numpy as np
import pytest
import taichi as ti

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    MaterialConfig,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.SimManager.SimData import SimData
from tifft.SimManager.SimManager import SimManager

_DIMS = (4, 4, 4)
_NDIM = 3
_NPHASES = 1
_DX = 1.0 / _DIMS[0]
_STEPS = 1


def _make_gops():
    return GOps(_DIMS, _NPHASES, _DX, freq="Standard", ndim=_NDIM, default_fp=ti.f64)


def _build_manager_and_materials() -> tuple[MaterialDomainManager, dict]:
    cfgs = [
        MaterialConfig(
            id=0,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=10.0, G=4.0),
        )
    ]
    phases = np.zeros(_DIMS, dtype=np.int32)
    mgr = MaterialDomainManager(phases=phases, materials=cfgs)
    mgr.build_domains()
    mgr.build_pff_dof_map()
    mgr.build_plastic_dof_map()
    materials = MaterialFactory.create(cfgs, ti_type=ti.f64)
    return mgr, materials


def _make_simdata(solver: str = "Basic") -> SimData:
    gops = _make_gops()
    mgr, materials = _build_manager_and_materials()
    return SimData(
        steps=_STEPS,
        dx=_DX,
        ndim=_NDIM,
        dims=_DIMS,
        Solver=solver,
        domain_manager=mgr,
        materials=materials,
        GOps=gops,
        default_fp=ti.f64,
    )


_NVOX = _DIMS[0] * _DIMS[1] * _DIMS[2]


def test_macro_strain_increments_accumulate_on_every_voxel():
    sm = SimManager(_make_simdata())
    eps1 = np.diag([0.001, 0.0, 0.0])
    eps2 = np.diag([0.0, 0.002, 0.0])
    sm._apply_macro_strain(eps1)
    sm._apply_macro_strain(eps2)
    ti.sync()
    strain_np = sm.sim_data.strain.to_numpy()
    np.testing.assert_allclose(
        strain_np, np.broadcast_to(eps1 + eps2, strain_np.shape), atol=1e-14, rtol=0.0
    )
    expected_norm = np.sqrt(_NVOX * np.sum((eps1 + eps2) ** 2))
    assert sm._field_norm(sm.sim_data.strain) == pytest.approx(expected_norm, abs=1e-12)


def test_run_returns_one_convergence_flag_per_step():
    sm = SimManager(_make_simdata(), max_newton=10)
    convergence = sm.run(3, lambda i: np.zeros((3, 3)), 1.0)
    assert convergence == [True, True, True]
    assert all(isinstance(c, bool) for c in convergence)
    np.testing.assert_allclose(sm.sim_data.strain.to_numpy(), 0.0, atol=1e-15)


def test_step_rejects_wrong_shape():
    sm = SimManager(_make_simdata())
    with pytest.raises(ValueError, match="applied_strain must be"):
        sm.step(np.zeros((2, 2)), 1.0)
    with pytest.raises(ValueError, match="applied_strain must be"):
        sm.step(np.zeros((3,)), 1.0)


def test_solver_correction_updates_the_full_grid_strain():
    """The correction lands in the full-grid ``_correction`` field, not the 1-element stub."""

    class _IdentitySolver:
        def set_operator(self, op):
            self._op = op

        def solve(self, rhs, out):
            @ti.kernel
            def _copy(src: ti.template(), dst: ti.template()):
                for I in ti.grouped(src):
                    dst[I] = src[I]

            _copy(rhs, out)

    sd = _make_simdata()
    sm = SimManager(sd, solver=_IdentitySolver())
    assert sm._correction.shape == _DIMS

    @ti.kernel
    def fill_b_mech(b: ti.template()):
        for I in ti.grouped(b):
            b[I][0, 1] = 1.0

    sd.b_mech.fill(0.0)
    fill_b_mech(sd.b_mech)
    sm._correction.fill(0.0)
    sm.solver.set_operator(sd.Mech_LHS)
    sm.solver.solve(sd.b_mech, sm._correction)
    ti.sync()

    delta_norm = sm._update_strain_from_correction()

    np.testing.assert_allclose(sd.strain.to_numpy()[:, :, :, 0, 1], 1.0, atol=1e-14)
    assert delta_norm == pytest.approx(np.sqrt(_NVOX), abs=1e-12)


def test_step_requires_an_inner_linear_solver():
    sm = SimManager(_make_simdata(), max_newton=1, tol_newton=1e-6)  # solver=None
    # A zero increment short-circuits before the solver is needed.
    assert sm.step(np.zeros((3, 3)), 1.0) is True
    with pytest.raises(ValueError, match="requires an inner linear solver"):
        sm.step(np.eye(3) * 0.001, 1.0)

"""``SimManager`` outer Newton: the ``NewtonKrylov`` it builds from the nk_* knobs,
and the translation of the solver result into ``step()``'s return value,
diagnostics and non-convergence warning.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

import tisolvers.nonlinear.newton_krylov as nk_mod
from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import BulkShearElasticParams, MaterialConfig
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tifft.SimManager.SimData import SimData
from tifft.SimManager.SimManager import SimManager

_DIMS = (4, 4, 4)
_DX = 1.0 / _DIMS[0]

# Inner linear solver placeholder: step() only requires it to be set.
_SOLVER_SENTINEL = object()

_GMRES_WORK = {
    "arnoldi_operator_applications": 3,
    "true_residual_verification_applications": 2,
    "estimated_pass_true_fail_events": 1,
    "residual_replacement_restarts": 1,
    "singular_pivot_rejections": 0,
    "final_true_residual": 2.0e-9,
    "acceptance_threshold": 3.0e-9,
}


def _make_simdata() -> SimData:
    cfgs = [MaterialConfig(id=0, type="Elastic", Elastic=BulkShearElasticParams(K=10.0, G=4.0))]
    mgr = MaterialDomainManager(phases=np.zeros(_DIMS, dtype=np.int32), materials=cfgs)
    mgr.build_domains()
    mgr.build_pff_dof_map()
    mgr.build_plastic_dof_map()
    return SimData(
        steps=1,
        dx=_DX,
        ndim=3,
        dims=_DIMS,
        Solver="Basic",
        domain_manager=mgr,
        materials=MaterialFactory.create(cfgs, ti_type=ti.f64),
        GOps=GOps(_DIMS, 1, _DX, ndim=3, freq="Standard"),
        output_folder="/tmp/tifft_test_output_sim_manager_newton",
        sim_name="sim_manager_newton",
        delete_files=False,
    )


class _FakeNewtonKrylov:
    """``NewtonKrylov.solve`` stand-in returning a fixed result dict."""

    def __init__(self, result: dict):
        self._result = result

    def solve(self, x, F, max_iters, tol):
        return dict(self._result)


def _armed_manager(*, status: str, iters: int, f_norm: float, **kwargs) -> SimManager:
    """A SimManager whose pre-seeded ``_nk`` short-circuits ``_ensure_nk``."""
    sm = SimManager(_make_simdata(), solver=_SOLVER_SENTINEL, **kwargs)
    sm._nk = _FakeNewtonKrylov(
        {
            "status": status,
            "iters": iters,
            "F_norm": f_norm,
            "total_krylov_iters": 0,
            "linear_work": dict(_GMRES_WORK),
        }
    )
    sm._nk_F = None
    return sm


def _did_not_converge(records) -> list:
    return [
        x
        for x in records
        if issubclass(x.category, RuntimeWarning) and "did not converge" in str(x.message)
    ]


def test_nonconvergence_returns_false_warns_and_records_diagnostics():
    sm = _armed_manager(status="max_iters", iters=3, f_norm=2.4e3, max_newton=3, tol_newton=1e-12)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = sm.step(np.eye(3) * 0.01, 1.0)
    assert result is False
    assert _did_not_converge(w)
    assert sm._last_newton_iters == 3
    assert sm._last_residual == pytest.approx(2.4e3)


def test_zero_increment_converges_without_warning():
    sm = SimManager(_make_simdata(), max_newton=10)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = sm.step(np.zeros((3, 3)), 1.0)
    assert result is True
    assert not _did_not_converge(w)


def test_gmres_work_is_retained_and_exposed_by_bridge():
    sm = _armed_manager(status="converged", iters=1, f_norm=1.0e-13, max_newton=1, tol_newton=1e-12)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert sm.step(np.eye(3) * 0.01, 1.0) is True
    assert sm._last_gmres_work == _GMRES_WORK

    bridge = object.__new__(SimDataBridge)
    bridge._sim_manager = SimpleNamespace(
        _converged=True,
        mechanical_mode="newton",
        _last_mechanical_mode="newton",
        _last_operator_applications=5,
        _last_krylov_iters=3,
        _last_newton_iters=1,
        _last_initial_true_residual=1.0,
        _last_final_true_residual=1.0e-13,
        _last_relative_true_residual=1.0e-13,
        _last_residual_threshold=1.0e-12,
        _last_residual_reference_scale=1.0,
        _last_residual_reference_source="stress_l2",
        _last_krylov_info=0,
        _last_gmres_work=_GMRES_WORK,
    )
    assert bridge._mechanical_diagnostics(np.eye(3) * 0.01)["gmres_work"] == _GMRES_WORK


# --------------------------------------------------------------------------
# _ensure_nk: NewtonKrylov constructor arguments
# --------------------------------------------------------------------------
class _CapturingNewtonKrylov:
    """``NewtonKrylov`` stand-in recording its constructor kwargs."""

    last_kwargs: dict | None = None

    def __init__(self, layout, **kwargs):
        type(self).last_kwargs = dict(kwargs)

    def build_field(self, name):
        return None

    def place_fields(self, *fields):
        pass

    def finalize(self):
        pass

    def set_residual(self, fn):
        pass


def _ensure_nk_kwargs(monkeypatch, **sim_manager_kwargs) -> dict:
    monkeypatch.setattr(nk_mod, "NewtonKrylov", _CapturingNewtonKrylov)
    _CapturingNewtonKrylov.last_kwargs = None
    sm = SimManager(_make_simdata(), solver=_SOLVER_SENTINEL, **sim_manager_kwargs)
    sm._ensure_nk()
    assert _CapturingNewtonKrylov.last_kwargs is not None
    return _CapturingNewtonKrylov.last_kwargs


def test_ensure_nk_defaults(monkeypatch):
    kwargs = _ensure_nk_kwargs(monkeypatch)
    assert kwargs["line_search"] is True
    assert kwargs["eta_choice"] == "constant"
    assert kwargs["eta_constant"] == 1e-8
    assert kwargs["krylov_maxiter"] == 500  # SimManager default max_cg
    assert kwargs["armijo_c1"] == 1e-4
    assert kwargs["armijo_rho"] == 0.5
    assert kwargs["armijo_c1_adapt"] is False
    assert "reevaluate_before_retry" not in kwargs  # on x slabs only
    assert (
        _ensure_nk_kwargs(monkeypatch, max_cg=321, nk_krylov_maxiter=None)["krylov_maxiter"] == 321
    )


def test_ensure_nk_forwards_every_knob(monkeypatch):
    kwargs = _ensure_nk_kwargs(
        monkeypatch,
        max_cg=500,
        nk_line_search=False,
        nk_armijo_c1=1e-3,
        nk_armijo_rho=0.6,
        nk_armijo_c1_adapt=True,
        nk_eta_choice="eisenstat_walker",
        nk_eta_constant=1e-2,
        nk_krylov_maxiter=25,
    )
    assert kwargs["line_search"] is False
    assert kwargs["armijo_c1"] == 1e-3
    assert kwargs["armijo_rho"] == 0.6
    assert kwargs["armijo_c1_adapt"] is True
    assert kwargs["eta_choice"] == "eisenstat_walker"
    assert kwargs["eta_constant"] == 1e-2
    assert kwargs["krylov_maxiter"] == 25


def test_a_serial_run_takes_no_description_of_an_inner_solver():
    with pytest.raises(ValueError, match="nk_inner on x slabs only"):
        SimManager(_make_simdata(), solver=_SOLVER_SENTINEL, nk_inner={"method": "gmres"})


class _CappedSolver:
    """Linear-solver stand-in reporting a fixed ``info``; ``fill`` > 0 writes a random correction."""

    def __init__(self, info: int, fill: float = 0.0):
        self.info = info
        self.fill = fill

    def set_operator(self, _op):
        pass

    def zero_fields(self, field):
        field.fill(0.0)

    def solve(self, b, x, rtol, atol, maxiter, **_kwargs):
        if self.fill:
            # a non-uniform correction breaks equilibrium
            noise = np.random.default_rng(0).standard_normal((*x.shape, 3, 3))
            x.from_numpy(self.fill * noise)
        return self.info, maxiter, 1.0


def _linear_manager(solver) -> SimManager:
    return SimManager(
        _make_simdata(),
        solver=solver,
        mechanical_mode="linear",
        linear_solve_kwargs={"rtol": 1e-6, "atol": 1e-7, "maxiter": 5},
    )


def test_linear_step_at_the_krylov_cap_is_accepted_when_the_true_residual_passes():
    # one homogeneous phase: the macro strain alone is in equilibrium, so the true residual is
    # below the threshold although the Krylov solver stopped at its cap
    sm = _linear_manager(_CappedSolver(info=1))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert sm.step(np.eye(3) * 0.01, 1.0) is True
    assert not _did_not_converge(w)
    assert sm._last_krylov_info == 1
    assert sm._last_final_true_residual <= sm._last_residual_threshold


@pytest.mark.parametrize(
    ("info", "fill"),
    [(2, 0.0), (-1, 0.0), (1, 1.0e-3)],
    ids=["breakdown", "invalid", "cap-above-threshold"],
)
def test_linear_step_is_rejected_on_breakdown_or_a_residual_above_the_threshold(info, fill):
    sm = _linear_manager(_CappedSolver(info=info, fill=fill))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert sm.step(np.eye(3) * 0.01, 1.0) is False
    assert _did_not_converge(w)

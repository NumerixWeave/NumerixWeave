"""A NaN from the phase operator never ends a phase solve as converged.

The solves here are the real ones: ``PFFSubSolver.solve`` over a ``tisolvers`` FISTA on
Taichi fields, with the KKT certificate on. The operator is ``A = 2 I`` with ``b = 0``, so
the start ``phi = lb = 0`` is the solution and the entry certificate accepts it. A NaN or an
infinity written into the operator result at one node on its lower bound must fail the
solve: the clip of the natural map would otherwise return exactly the bound there.

``import tifft`` needs torch, so this file does too. ``TI_ARCH=cuda`` runs it on the GPU.
"""

# No ``from __future__ import annotations``: Taichi kernels below.

import math
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig
from tifft.Sim_managers.factories.solver_factory import SolverBundle
from tifft.Sim_managers.strategies.macro_strain import MacroStrainStrategy
from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver
from tifft.Sim_managers.wiring.composite_bulk_pf_coupled import CoupledBulkNewton
from tifft.Sim_managers.wiring.damage_channels import FiberDamageChannel
from tifft.Sim_managers.wiring.pf_czm_coupling import bulk_natural_map
from tisolvers.damage import DamageLayout, FISTASolver

N = 8
BAD = 3
VALUES = [math.nan, math.inf, -math.inf]
VALUE_IDS = ["nan", "inf", "-inf"]


@ti.kernel
def _apply(y: ti.template(), x: ti.template(), bad: ti.i32, value: ti.f64):
    for i in x:
        y[i] = 2.0 * x[i]
    if bad >= 0:
        y[bad] = value


class _NumpyField:
    """Host stand-in for a damage field: takes the NumPy path of the sub-solver."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64).copy()
        self.shape = self.values.shape

    def to_numpy(self):
        return self.values.copy()


def _sub_solver(value=None, *, ub_field=None, anchor=None):
    solver = FISTASolver(
        DamageLayout(ndim=1, dims=(N,), kind="scalar"), dtype=ti.f64, name="nonfinite_solve"
    )
    solver.finalize()
    cfg = DamageSolverConfig(
        phi_solver=PhiSolverConfig(
            type="fista",
            rtol=1e-8,
            maxiter=20,
            stop_units="gradient",
            lipschitz_mode="fixed",
            lipschitz_value=2.0,
        ),
        kkt_tol=1e-6,
    )
    bundle = SolverBundle(
        solver=solver,
        solver_kind="fista",
        preconditioner_choice="none",
        solve_kwargs={"rtol": 1e-8, "maxiter": 20},
    )
    sub = PFFSubSolver(bundle, cfg)
    rhs = ti.field(ti.f64, shape=N)
    bad = -1 if value is None else BAD

    def apply_A(y, x):
        _apply(y, x, bad, 0.0 if value is None else value)

    sub.set_operator_builder(lambda stress, strain, phi: apply_A)
    sub.set_rhs_builder(lambda stress, strain, phi: rhs)
    sub.set_residual_scale_provider(lambda stress, strain, phi: 1.0)
    if ub_field is not None:
        sub.set_effective_upper_bound(ub_field)
    if anchor is not None:
        sub.set_proximal_term_provider(lambda: (0.5, anchor))
    return sub


def _solve(sub):
    phi, lb = ti.field(ti.f64, shape=N), ti.field(ti.f64, shape=N)
    return sub.solve(stress=None, strain=None, phi=phi, phi_prev=lb), phi, lb


def _variant(name):
    if name == "field_ub":
        ub = ti.field(ti.f64, shape=N)
        ub.fill(1.0)
        return {"ub_field": ub}
    if name == "proximal":
        return {"anchor": ti.field(ti.f64, shape=N)}
    return {}


@pytest.mark.parametrize("variant", ["scalar_ub", "field_ub", "proximal"])
def test_the_clean_problem_is_certified_at_entry(variant):
    result, _, _ = _solve(_sub_solver(**_variant(variant)))
    assert result["converged"] is True
    assert result["stop_reason"] == "kkt_converged"
    assert result["iterations"] == 0
    assert result["phase_solve_failure"] is None


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize("variant", ["scalar_ub", "field_ub", "proximal"])
def test_a_nonfinite_operator_result_at_the_lower_bound_fails_the_solve(variant, value):
    sub = _sub_solver(value, **_variant(variant))
    result, _, lb = _solve(sub)
    assert result["converged"] is False
    assert result["kkt_converged"] is False
    assert result["stop_reason"] == "nonfinite"
    assert result["phase_solve_converged"] is False
    assert result["phase_solve_failure"]["stop_reason"] == "nonfinite"
    assert math.isnan(result["kkt_start_over_a0"])

    probe = sub.evaluate_kkt(stress=None, strain=None, phi=lb, phi_prev=lb)
    assert probe["kkt_converged_at_start"] is False
    assert math.isnan(probe["kkt_over_a0"]) and math.isnan(probe["kkt_rms_over_a0"])


def test_the_load_step_is_refused_with_the_reason():
    """What a run reports: the default policy raises, and the step is not committed."""
    result, _, _ = _solve(_sub_solver(math.nan))
    step = SimpleNamespace(
        _step_macro_level=np.diag([1e-3, 0.0, 0.0]),
        _resolve_on_stagger_failure=lambda: "raise",
    )
    with pytest.raises(RuntimeError, match=r"did not converge at step 4 .*nonfinite") as err:
        MacroStrainStrategy._check_phase_solves(step, 4, 1, result, None)
    assert "not committed" in str(err.value)


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
@pytest.mark.parametrize("capped", [False, True], ids=["scalar_ub", "field_ub"])
def test_the_host_path_gives_the_same_answer(capped, value):
    kwargs = {"ub_field": np.ones(N)} if capped else {"anchor": np.zeros(N)}
    sub = _sub_solver(value, **kwargs)
    Ad = np.zeros(N)
    Ad[BAD] = value
    zero = _NumpyField(np.zeros(N))
    out = sub._natural_map(zero, zero, Ad, np.zeros(N), 1.0, False)
    assert out and all(math.isnan(v) for v in out.values())
    clean = sub._natural_map(zero, zero, np.zeros(N), np.zeros(N), 1.0, False)
    assert all(v == 0.0 for v in clean.values())


# --------------------------------------------------------------------------
# Readers of the composite and fiber natural maps
# --------------------------------------------------------------------------


@pytest.mark.parametrize("value", VALUES, ids=VALUE_IDS)
def test_the_host_bulk_map_reports_a_nonfinite_residual_at_a_bound(value):
    residual = np.zeros(N)
    residual[BAD] = value
    nm = bulk_natural_map(np.zeros(N), residual, 1.0, np.zeros(N), np.ones(N))
    assert nm["finite"] is False
    assert all(math.isnan(nm[k]) for k in ("max", "rms", "l2"))


@pytest.mark.parametrize("where", ["bulk", "fiber", "mechanical"])
def test_the_coupled_merit_of_a_nonfinite_state_is_infinite(where):
    """``max()`` returns the finite value when a NaN is not its first argument."""
    route = SimpleNamespace(
        config=SimpleNamespace(natural_map_max=1e-3, natural_map_rms=1e-4), mechanical_rtol=1e-6
    )
    owner = SimpleNamespace(route=route)
    good, bad = {"max": 1e-4, "rms": 1e-5}, {"max": 1e-4, "rms": math.nan}
    certificate = {
        "interface": {"passed": True},
        "mechanical": {"normalized_residual": math.nan if where == "mechanical" else 1e-7},
    }
    fiber = {"warp": bad if where == "fiber" else good}
    eta = CoupledBulkNewton.eta(owner, bad if where == "bulk" else good, certificate, fiber)
    assert eta == math.inf


# --------------------------------------------------------------------------
# Fiber channel and outer stagger
# --------------------------------------------------------------------------


@pytest.mark.parametrize("delta_sq", [math.nan, 0.0])
def test_a_fiber_channel_refuses_a_nan_damage_field(delta_sq):
    """The device maxima (slots 0 and 4) drop a NaN entry; the sums (1 to 3) keep it."""
    metrics = np.array([0.0, delta_sq, delta_sq, 0.0, 0.0])
    channel = SimpleNamespace(
        name="warp",
        ndof=N,
        record=SimpleNamespace(damage=None, damage_prev=None, coverage={"n_active": N}),
        viscosity_enabled=False,
        _damage_cfg=SimpleNamespace(
            phi_solver=SimpleNamespace(type="fista", lipschitz_mode="analytic")
        ),
        _snapshot_before=lambda: None,
        _maybe_frozen_probe=lambda step_idx: None,
        _subsolver=SimpleNamespace(solve=lambda **kwargs: {"converged": True, "iterations": 1}),
        _reduce_metrics=lambda: None,
        _metrics=SimpleNamespace(to_numpy=lambda: metrics),
        _over_ranks=lambda op, *values: values,  # the whole grid in one process
    )
    if math.isnan(delta_sq):
        with pytest.raises(RuntimeError, match="warp: non-finite damage"):
            FiberDamageChannel.solve(channel, 0)
    else:
        assert FiberDamageChannel.solve(channel, 0)["max_abs"] == 0.0


def _strategy():
    strategy = MacroStrainStrategy.__new__(MacroStrainStrategy)
    strategy._phi_snapshot_shape = None
    strategy._phi_snapshot_field = None
    strategy._phi_metrics = None
    strategy._slab = None  # the whole grid in one process
    return strategy


def test_the_stagger_change_of_a_nan_field_is_not_zero():
    now, before = ti.field(ti.f64, shape=N), ti.field(ti.f64, shape=N)
    assert _strategy()._phi_stagger_metrics(now, before)[1] == 0.0
    now[BAD] = 0.25
    assert _strategy()._phi_stagger_metrics(now, before)[1] == 0.25
    now[BAD] = math.nan
    relative, largest = _strategy()._phi_stagger_metrics(now, before)
    assert math.isnan(relative) and math.isnan(largest)

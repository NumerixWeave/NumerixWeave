"""Channel 0 (spectral primary field) minimisers through the production bridge
builders: the Newton/KKT inner loop and the ``lbfgs_b`` bound-constrained
minimiser.

* the closures are the physical energy/residual pair: the directional derivative
  of ``pff_local_energy_provider(phi) + 1/2 <phi, A phi>`` (and of the minimiser
  energy closure) along any feasible ``s`` equals ``<R, s>`` of the freshly
  built system (central differences on the full lattice), and
  ``pff_apply_gradient_operator`` is the symmetric ``K_grad`` action;
* both minimisers reach a certified fixed point of the AT2 channel from a
  seeded state, the natural map recomputed in NumPy agrees, the compact view
  follows (sync hook), and the next solve is skipped;
* ``lbfgs_b`` bypasses the QP operator builder, so it refreshes the anisotropic
  ``ell`` ratio itself at the subproblem's entry and holds it for the solve.
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver
from tisolvers.utils.layout import Layout

DIMS = (4, 4, 4)
# not tighter than the inner ``atol_state`` (1e-7 a0) of the Newton subsolver:
# the schema refuses a certificate the bounded solve cannot reach
KKT_TOL = 1e-6


@pytest.fixture(scope="module", autouse=True)
def _taichi_module_init() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


def _seed(bridge, seed: int = 7):
    sd = bridge.sim_data
    n = sd.damage.shape[0]
    rng = np.random.default_rng(seed)
    d_prev = rng.uniform(0.0, 0.3, n)
    d = d_prev + rng.uniform(0.0, 0.3, n)
    sd.History.from_numpy(rng.uniform(0.1, 2.0, n))
    sd.damage.from_numpy(d_prev)
    bridge.snapshot_damage_prev_for_load_step()
    sd.damage.from_numpy(d)
    state = bridge.pff_state_provider(0)
    return rng, state


def _apply(bridge, phi, x_np: np.ndarray) -> np.ndarray:
    x = ti.field(ti.f64, shape=DIMS)
    y = ti.field(ti.f64, shape=DIMS)
    x.from_numpy(x_np)
    bridge.pff_operator_builder(None, None, phi)(y, x)
    return y.to_numpy().copy()


def _compact_view(bridge, p: np.ndarray) -> np.ndarray:
    """The full-lattice ``p`` read back in compact-DOF order."""
    v2d = bridge.domain_manager.pff_dof_map.voxel_to_dof.to_numpy()
    return p[v2d >= 0][np.argsort(v2d[v2d >= 0])]


def _natural_map_numpy(bridge, phi, phi_prev) -> float:
    p = phi.to_numpy()
    r = _apply(bridge, phi, p) - bridge.pff_rhs_builder(None, None, phi).to_numpy()
    a0 = bridge.pff_residual_scale_provider(None, None, phi)
    n = p - np.clip(p - r / a0, phi_prev.to_numpy(), 1.0)
    return float(np.max(np.abs(n)))


# ---------------------------------------------------------------------------
# Newton / KKT inner loop (``pff_lhs_mode='newton'``)
# ---------------------------------------------------------------------------
_SLOT: list[Any] = []


def _energy(bridge, phi) -> float:
    """``E_loc - 1/2 K_mass phi^2 + 1/2 <phi, A phi>`` with the operator frozen at the compact state."""
    if not _SLOT:
        _SLOT.append(ti.field(ti.f64, shape=3))
    out = _SLOT[0]
    out.fill(0.0)
    bridge.pff_local_energy_provider(None, None, phi, out, 0)
    p = phi.to_numpy()
    return float(out[0] + 0.5 * np.sum(p * _apply(bridge, phi, p)))


def _newton_subsolver(bridge, **over) -> PFFSubSolver:
    cfg = DamageSolverConfig(
        phi_solver=PhiSolverConfig(
            type="fista",
            lipschitz_mode="analytic",
            maxiter=2000,
            rtol=1e-12,
            stop_units="gradient",
            atol_state=1e-7,
            atol_state_units="a0",
        ),
        irreversibility="bounds",
        stagger_phi_tol=1e-12,
        **over,
    )
    bundle = SolverFactory.build_damage(
        cfg.phi_solver, Layout(ndim=3, dims=DIMS, kind="scalar"), dtype=ti.f64
    )
    solver_obj = bundle.solver if hasattr(bundle, "solver") else bundle
    if hasattr(solver_obj, "finalize"):
        solver_obj.finalize()
    sub = PFFSubSolver(bundle, cfg)
    sub.set_operator_builder(bridge.pff_operator_builder)
    sub.set_rhs_builder(bridge.pff_rhs_builder)
    sub.set_lipschitz_provider(bridge.pff_lipschitz_provider)
    sub.set_residual_scale_provider(bridge.pff_residual_scale_provider)
    sub.set_local_energy_provider(bridge.pff_local_energy_provider)
    sub.set_proximal_term_provider(bridge.pff_proximal_term_provider)
    sub.set_sync_fn(bridge.gather_damage_from_full)
    return sub


def test_energy_directional_derivative_is_the_fresh_residual(make_single_pff_bridge):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS)
    rng, state = _seed(bridge)
    phi = state["phi"]
    p0 = phi.to_numpy().copy()
    # fresh system at p0 (the operator's mass is frozen at the compact state = p0)
    r = _apply(bridge, phi, p0) - bridge.pff_rhs_builder(None, None, phi).to_numpy()
    s = rng.uniform(-1.0, 1.0, DIMS)
    s[bridge.domain_manager.pff_dof_map.voxel_to_dof.to_numpy() < 0] = 0.0
    h = 1e-5
    phi.from_numpy(p0 + h * s)
    e_plus = _energy(bridge, phi)
    phi.from_numpy(p0 - h * s)
    e_minus = _energy(bridge, phi)
    phi.from_numpy(p0)
    fd = (e_plus - e_minus) / (2.0 * h)
    assert fd == pytest.approx(float(np.sum(r * s)), rel=1e-6, abs=1e-10)


@pytest.mark.parametrize("line_search", ["none", "armijo"])
def test_inner_loop_reaches_a_certified_fixed_point_and_the_next_solve_is_skipped(
    make_single_pff_bridge, line_search
):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS)
    _rng, state = _seed(bridge)
    phi, phi_prev = state["phi"], state["phi_prev"]
    sub = _newton_subsolver(
        bridge,
        pff_lhs_mode="newton",
        newton_inner_maxiter=40,
        kkt_tol=KKT_TOL,
        line_search=line_search,
    )
    start = _natural_map_numpy(bridge, phi, phi_prev)
    out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)
    assert out["kkt_start_over_a0"] == pytest.approx(start, rel=1e-10)
    assert start > 1e-3 and out["kkt_converged_at_start"] is False
    assert out["kkt_converged"] is True and out["kkt_end_over_a0"] < KKT_TOL
    assert out["bounded_solves"] >= 1 and out["relinearisations"] == out["bounded_solves"] + 1
    p = phi.to_numpy()
    # the compact source of truth followed the full-lattice iterate (sync hook)
    np.testing.assert_array_equal(bridge.sim_data.damage.to_numpy(), _compact_view(bridge, p))
    assert _natural_map_numpy(bridge, phi, phi_prev) == pytest.approx(
        out["kkt_end_over_a0"], abs=1e-13
    )
    if line_search == "armijo":
        assert out["line_search_failures"] == 0
    assert np.all(p >= phi_prev.to_numpy() - 1e-15) and np.all(p <= 1.0)
    skipped = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)
    assert skipped["iterations"] == 0 and skipped["stop_reason"] == "kkt_converged"
    np.testing.assert_array_equal(phi.to_numpy(), p)


# ---------------------------------------------------------------------------
# ``phi_solver.type='lbfgs_b'``
# ---------------------------------------------------------------------------
def _lbfgs_subsolver(bridge, **over):
    cfg = DamageSolverConfig(
        phi_solver=PhiSolverConfig(type="lbfgs_b", maxiter=400, dtol=1e-12),
        irreversibility="bounds",
        **{"kkt_tol": KKT_TOL, **over},
    )
    bundle = SolverFactory.build_damage(
        cfg.phi_solver, Layout(ndim=3, dims=DIMS, kind="scalar"), dtype=ti.f64
    )
    sub = PFFSubSolver(bundle, cfg)
    bridge.bind_energy_minimiser(sub, bundle.solver)
    return sub


def test_lbfgs_closures_are_the_physical_energy_residual_pair(make_single_pff_bridge):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS)
    rng, state = _seed(bridge)
    phi = state["phi"]
    _lbfgs_subsolver(bridge)
    # K_grad x through the mass-scaled dispatch equals A x - K_mass x of the QP operator
    x = ti.field(ti.f64, shape=DIMS)
    y = ti.field(ti.f64, shape=DIMS)
    x_np = rng.uniform(-1.0, 1.0, DIMS)
    x_np[bridge.domain_manager.pff_dof_map.voxel_to_dof.to_numpy() < 0] = 0.0
    x.from_numpy(x_np)
    bridge.pff_apply_gradient_operator(y, x)
    kgrad = y.to_numpy()
    bridge.pff_operator_builder(None, None, phi)(y, x)
    a_x = y.to_numpy()
    # A x - K_grad x is the (floored, positive) tangent mass times x, pointwise
    inside = np.abs(x_np) > 1e-12
    assert np.all((a_x - kgrad)[inside] / x_np[inside] > 0.0)
    # K_grad is symmetric: <y, K_grad x> == <x, K_grad y>
    y2 = ti.field(ti.f64, shape=DIMS)
    z = ti.field(ti.f64, shape=DIMS)
    z_np = rng.uniform(-1.0, 1.0, DIMS)
    z.from_numpy(z_np)
    bridge.pff_apply_gradient_operator(y2, z)
    assert float(np.sum(z_np * kgrad)) == pytest.approx(
        float(np.sum(x_np * y2.to_numpy())), rel=1e-10
    )
    # directional derivative of the energy closure equals <R, s>
    p0 = phi.to_numpy().copy()
    s = rng.uniform(-1.0, 1.0, DIMS) * 1e-2
    s[bridge.domain_manager.pff_dof_map.voxel_to_dof.to_numpy() < 0] = 0.0

    def energy(p):
        phi.from_numpy(p)
        bridge._min_loss[None] = 0.0
        bridge.pff_minimiser_energy()
        return float(bridge._min_loss[None])

    h = 1e-5
    fd = (energy(p0 + h * s) - energy(p0 - h * s)) / (2.0 * h)
    phi.from_numpy(p0)
    bridge.pff_minimiser_gradient()
    r = bridge._min_g.to_numpy()
    assert fd == pytest.approx(float(np.sum(r * s)), rel=1e-6, abs=1e-10)
    outside = r[bridge.domain_manager.pff_dof_map.voxel_to_dof.to_numpy() < 0]
    assert outside.size == 0 or np.max(np.abs(outside)) == 0.0


def test_lbfgs_minimiser_reaches_a_certified_fixed_point_and_skips_next(make_single_pff_bridge):
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS)
    _rng, state = _seed(bridge)
    phi, phi_prev = state["phi"], state["phi_prev"]
    sub = _lbfgs_subsolver(bridge)
    out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)
    assert out["converged"] and out["stop_reason"] == "converged"
    assert out["kkt_converged_at_start"] is False and out["kkt_start_over_a0"] > 1e-3
    assert out["kkt_end_over_a0"] < KKT_TOL and out["bounded_solves"] == 1
    # independent certificate from the gradient closure
    bridge.pff_minimiser_gradient()
    p = phi.to_numpy()
    r = bridge._min_g.to_numpy()
    a0 = bridge.pff_residual_scale_provider(None, None, phi)
    nm = np.max(np.abs(p - np.clip(p - r / a0, phi_prev.to_numpy(), 1.0)))
    assert nm == pytest.approx(out["kkt_end_over_a0"], abs=1e-13) and nm < KKT_TOL
    assert np.all(p >= phi_prev.to_numpy() - 1e-15) and np.all(p <= 1.0)
    # the compact source of truth followed the full-lattice iterate
    np.testing.assert_array_equal(bridge.sim_data.damage.to_numpy(), _compact_view(bridge, p))
    skipped = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)
    assert skipped["iterations"] == 0 and skipped["stop_reason"] == "kkt_converged"


def test_lbfgs_minimiser_stops_on_the_rms_gate_too(make_single_pff_bridge):
    """With a maximum that every state passes, the RMS over the grid decides."""
    bridge = make_single_pff_bridge(damage_enabled=True, dims=DIMS)
    _rng, state = _seed(bridge)
    phi, phi_prev = state["phi"], state["phi_prev"]
    gates = {"kkt_tol": 1e3, "kkt_rms_tol": 1e-5}
    sub = _lbfgs_subsolver(bridge, **gates)
    out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)
    assert out["kkt_start_over_a0"] < 1e3 and out["kkt_converged_at_start"] is False
    assert out["converged"] and out["iterations"] > 0
    assert out["decision_tolerances"]["channel_rms"] == 1e-5
    bridge.pff_minimiser_gradient()
    p, r = phi.to_numpy(), bridge._min_g.to_numpy()
    a0 = bridge.pff_residual_scale_provider(None, None, phi)
    residual = p - np.clip(p - r / a0, phi_prev.to_numpy(), 1.0)
    rms = np.sqrt(np.mean(residual**2))
    assert rms == pytest.approx(out["kkt_history"][-1]["kkt_rms_over_a0"], abs=1e-13)
    assert rms < 1e-5


def test_lbfgs_refreshes_the_anisotropic_ell_ratio_once_per_frozen_subproblem(
    make_two_pff_material_bridge,
):
    """The minimiser bypasses the QP operator builder, the sole caller of
    ``refresh_pf_ell_ratio``; the ratio must be refreshed at the subproblem's entry
    and held for the solve, not left at its initial 1 (issue #868).
    """
    ELL_A, ELL_Z = 0.5, 1.2
    bridge = make_two_pff_material_bridge(dims=DIMS, ell_a=ELL_A, ell_b=0.25, Gc_b=2.0)
    sd = bridge.sim_data
    sd.enable_anisotropic_pf_ell(ell_axes=(ELL_A, ELL_A, ELL_Z), ell_ref=ELL_A)
    _rng, state = _seed(bridge, seed=11)
    phi, phi_prev = state["phi"], state["phi_prev"]
    np.testing.assert_array_equal(sd.pf_ell_ratio.to_numpy(), 1.0)  # untouched so far
    sub = _lbfgs_subsolver(bridge)
    # the ratio the QP path would freeze for this build, from the ENTRY iterate
    expected = bridge.refresh_pf_ell_ratio(phi)
    entry_ratio = sd.pf_ell_ratio.to_numpy().copy()
    assert entry_ratio.max() > 1.0 + 1e-6 and expected
    sd.pf_ell_ratio.fill(1.0)  # back to the initial state; the minimiser must refresh it itself
    out = sub.solve(stress=None, strain=None, phi=phi, phi_prev=phi_prev)
    assert out["converged"]
    np.testing.assert_array_equal(sd.pf_ell_ratio.to_numpy(), entry_ratio)

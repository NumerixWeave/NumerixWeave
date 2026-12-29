"""Viscous cohesive DCB: the response tends to the rate-independent one as ``eta_visc -> 0``
and converges as the load increments are refined at a fixed ``eta_visc``.

A mode-I DCB (``_helpers.cohesive_dcb``) is opened to 2e-5 m at the crack mouth over a load
time of 1, through ``QuasiStaticStrategy``'s Newton solve and ``MechanicalOperatorPartial``:
each step attempt (``time_increment``, as the strategy's ``_step``) gives the operator its
time increment, solves, and commits the cohesive history. The observable is the crack-mouth
reaction at the end, read outside any attempt, where no time passes and the committed damage
is what is measured.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.cohesive_dcb import (
    build_dcb,
    cohesive_params,
    make_constraints,
    make_dcb_body,
    make_quasistatic_strategy,
    set_dirichlet,
)

from tifem.Sim_managers.strategies.base import time_increment

_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

OPENING = 2.0e-5  # m, on the ascending branch with a softening process zone
LOAD_TIME = 1.0


@pytest.fixture(autouse=True)
def ti_scope():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)


def _reaction(eta_visc: float, n_steps: int) -> tuple[float, float]:
    """Crack-mouth reaction and largest committed damage after ``n_steps`` equal steps."""
    geom = build_dcb(nx=1, nz=2, na=10, nb=10, L=0.06, width=0.02, h=0.0025, a0=0.03)
    body = make_dcb_body(geom, params=dict(cohesive_params(), eta_visc=eta_visc))
    sim = body["sim"]
    constraints = make_constraints(sim)
    strat = make_quasistatic_strategy(body, constraints)
    op = body["op"]

    x = geom["X"][:, 0]
    root = np.isclose(x, geom["L"])
    tip_top = np.isclose(x, 0.0) & geom["top_arm"]
    tip_bot = np.isclose(x, 0.0) & geom["bottom_arm"]

    for k in range(1, n_steps + 1):
        d = OPENING * k / n_steps
        U_bc = np.full((sim.Nnodes, 3), np.nan)
        U_bc[root, :] = 0.0
        U_bc[tip_top | tip_bot, 0:2] = 0.0
        U_bc[tip_top, 2] = 0.5 * d
        U_bc[tip_bot, 2] = -0.5 * d
        set_dirichlet(constraints, U_bc)
        constraints.apply_state(sim.Displacement, sim)
        with time_increment(op, LOAD_TIME / n_steps):
            converged, iters, r_norm = strat._newton_solve()
            assert converged, f"eta={eta_visc}, step {k}: {iters} iterations, ||R|| = {r_norm:.3e}"
            op.commit_step(sim)

    out = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
    op.assemble_residual(sim.Displacement, sim, out)
    reaction = float(out.to_numpy()[tip_top, 2].sum())
    return reaction, float(body["cohesive"].damage.to_numpy().max())


def test_reaction_tends_to_rate_independent_as_viscosity_vanishes():
    p_ri, d_ri = _reaction(0.0, 4)
    assert p_ri > 0.0 and d_ri > 0.5
    errors = []
    for eta in (1.0e-1, 1.0e-2, 1.0e-3):
        p, d = _reaction(eta * LOAD_TIME, 4)
        # Less damage than the rate-independent law at the same opening, so a stiffer response.
        assert d < d_ri
        assert p > p_ri
        errors.append((p - p_ri) / p_ri)
    print(f"\n[viscous DCB] P_ri = {p_ri:.6e} N, relative excess for eta 1e-1..1e-3: {errors}")
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.1 * errors[0]


def test_reaction_converges_with_the_load_increment_at_fixed_viscosity():
    # Increments below eta, where backward Euler is in its first-order regime.
    eta = 0.5 * LOAD_TIME
    p = [_reaction(eta, n)[0] for n in (4, 8, 16)]
    change = [abs(p[1] - p[0]), abs(p[2] - p[1])]
    print(f"\n[viscous DCB] eta = {eta}: P(4, 8, 16 steps) = {p}, changes {change}")
    # First order: each halving of the increment about halves the change.
    assert 0.3 * change[0] < change[1] < 0.75 * change[0]

"""QuasiStaticStrategy converges on a zero-residual problem."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy


def _make_qs_config() -> SimpleNamespace:
    """Build a minimal QS config namespace mimicking SimConfig."""
    return SimpleNamespace(
        solver=SimpleNamespace(
            time=SimpleNamespace(
                total=1.0,
                dt=0.1,
                n_steps=10,
                adaptive=False,
            ),
            mechanical=SimpleNamespace(
                type="newton_krylov",
                maxiter=50,
                rtol=1e-8,
                atol=1e-10,
            ),
            damage=None,
        ),
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(
                enabled=True,
                analysis_type="quasi_static",
            ),
            damage=None,
            thermal=None,
        ),
        output=SimpleNamespace(
            directory="/tmp/quasi_static_strategy_routing",
            frequency=100,
            fields=["displacement"],
            format="npy",
        ),
    )


def _make_sim(n_nodes: int = 8, dim: int = 3) -> MagicMock:
    """Create a mock sim with zero-residual (converges immediately)."""
    sim = MagicMock()
    for name in (
        "Force",
        "dU",
        "Displacement",
        "Displacement0",
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
    ):
        field = MagicMock()
        field.to_numpy.return_value = np.zeros((n_nodes, dim))
        setattr(sim, name, field)
    sim.update_displacement = MagicMock()
    return sim


def _make_components(sim: MagicMock, *, has_pf: bool = False) -> SimpleNamespace:
    """Build mock components namespace for QuasiStaticStrategy."""
    mech_op = MagicMock()
    mech_op.sim = sim

    fe_ops: dict = {"mechanical": mech_op}
    if has_pf:
        fe_ops["phase_field"] = MagicMock()

    return SimpleNamespace(
        fe_operators=fe_ops,
        bc_context=SimpleNamespace(),
        time_bcs=[MagicMock()],
        solvers=SimpleNamespace(
            linear=MagicMock(),
            nonlinear=MagicMock(),
            damage=MagicMock() if has_pf else None,
        ),
        materials={0: SimpleNamespace(E=210000.0, nu=0.3, rho=7850.0)},
    )


class TestQuasiStaticNewtonPath:
    def test_quasi_static_newton_converges_on_zero_residual(self):
        config = _make_qs_config()
        sim = _make_sim()
        comp = _make_components(sim)
        strategy = QuasiStaticStrategy(config, comp)
        strategy.initialize()

        converged, iters, r_norm = strategy._newton_solve()
        assert converged is True
        assert iters == 0  # converged at the start, no Newton update
        assert r_norm == pytest.approx(0.0, abs=1e-8)

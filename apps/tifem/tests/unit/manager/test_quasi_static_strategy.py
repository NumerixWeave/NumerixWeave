"""QuasiStaticStrategy and the MechanicalSubSolver quasi-static step both converge on a
zero-residual problem."""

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
        assert iters >= 1
        assert r_norm == pytest.approx(0.0, abs=1e-8)


class TestQuasiStaticPathParity:
    def _make_sub_solver_field(self, shape, fill=0.0):
        """Real Taichi field, so the sub-solver's Taichi Newton fallback runs."""
        import taichi as ti

        if len(shape) == 2:
            nnodes, dim = shape
            f = ti.Vector.field(dim, dtype=ti.f64, shape=(nnodes,))
        elif len(shape) == 1:
            (nnodes,) = shape
            f = ti.field(dtype=ti.f64, shape=(nnodes,))
        else:
            raise ValueError(f"_make_sub_solver_field: unsupported shape {shape!r}")
        if fill != 0.0:
            f.fill(fill)
        return f

    def _make_sub_solver_sim(self, n_nodes=8, dim=3):
        """Create a SimpleNamespace sim for MechanicalSubSolver (no MagicMock)."""
        return SimpleNamespace(
            Displacement=self._make_sub_solver_field((n_nodes, dim)),
            Displacement0=self._make_sub_solver_field((n_nodes, dim)),
            Velocity=self._make_sub_solver_field((n_nodes, dim)),
            Velocity0=self._make_sub_solver_field((n_nodes, dim)),
            Acceleration=self._make_sub_solver_field((n_nodes, dim)),
            Force=self._make_sub_solver_field((n_nodes, dim)),
            Stress=self._make_sub_solver_field((n_nodes, dim)),
            Stress0=self._make_sub_solver_field((n_nodes, dim)),
            Strain=self._make_sub_solver_field((n_nodes, dim)),
            Strain0=self._make_sub_solver_field((n_nodes, dim)),
        )

    def test_strategy_and_sub_solver_paths_agree(self):
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import (
            MechanicalSubSolver,
        )

        # Path 1: QuasiStaticStrategy
        config1 = _make_qs_config()
        sim1 = _make_sim()
        comp1 = _make_components(sim1)
        strategy = QuasiStaticStrategy(config1, comp1)
        strategy.initialize()
        converged1, _iters1, r_norm1 = strategy._newton_solve()

        # Path 2: MechanicalSubSolver._quasi_static_step
        # Use SimConfig-like object compatible with MechanicalSubSolver
        from tifem.Sim_managers.config.schema import (
            BCConfig,
            ElasticParams,
            MaterialConfig,
            MechanicalSolverConfig,
            MechanicsConfig,
            MeshConfig,
            PhysicsConfig,
            SimConfig,
            SolverConfig,
            TimeConfig,
        )

        config2 = SimConfig(
            name="test_qs_sub",
            mesh=MeshConfig(file="mesh.inp", element_type="hex8"),
            physics=PhysicsConfig(
                mechanics=MechanicsConfig(
                    enabled=True,
                    analysis_type="quasi_static",
                ),
            ),
            materials=[
                MaterialConfig(
                    id=0,
                    regions=[1],
                    type="Elastic",
                    Elastic=ElasticParams(E=210000.0, nu=0.3, rho=7850.0),
                )
            ],
            boundary_conditions=BCConfig(),
            solver=SolverConfig(
                time=TimeConfig(total=1.0, dt=0.1),
                mechanical=MechanicalSolverConfig(type="newton_krylov"),
            ),
        )

        sim2 = self._make_sub_solver_sim()
        mock_op = SimpleNamespace(
            assemble_residual=lambda x, state, out_r: None,
            apply_A=lambda v, state, out: None,
            apply_bcs=lambda t, dt: None,
            update_operator=lambda state=None, policy=None: None,
        )

        # Canonical Taichi solver contract: set_operator(matvec) + positional
        # solve(b, x, rtol, atol, maxiter) + norm2(x) for the Newton fallback
        # residual / field-change reductions. Mock leaves the output field
        # at its incoming value (identity increment) since the synthetic
        # problem is zero-residual and no Newton step is needed.
        def _set_operator(_fn):
            pass

        def _solve(*_args, **_kwargs):
            return {"converged": True, "iterations": 0, "residual_norm": 0.0}

        def _norm2(x):
            arr = x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)
            return float(np.linalg.norm(arr))

        mock_solver_set = SimpleNamespace(
            linear=SimpleNamespace(set_operator=_set_operator, solve=_solve, norm2=_norm2),
            nonlinear=None,
            damage=None,
        )

        sub = MechanicalSubSolver(mock_op, mock_solver_set, config2, sim2)
        result2 = sub.step(0.0, 0.1)

        # Both should converge
        assert converged1 is True
        assert result2.converged is True

        # Both should have near-zero residual
        assert r_norm1 == pytest.approx(0.0, abs=1e-8)
        assert result2.residual_norm == pytest.approx(0.0, abs=1e-8)

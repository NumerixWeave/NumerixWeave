"""The tangent load predictor linearises at u_n with the stress state of u_n.

The corotational TL plastic tangents with ``geometric_stiffness=True`` (K_geo and the PK2
pull-back modulus) and the phase-field tension/compression split read ``Sim.Stress``, the
stress left by the last residual evaluation, not a stress recomputed at the assembly
displacement. The predictor must therefore evaluate the residual at ``u_n`` before it
assembles the tangent there. Linear stubs stand in for the operator and the solver, so
the test records only the order of the callbacks.
"""

from __future__ import annotations

import numpy as np
import taichi as ti

N_NODES = 4
BOUNDARY = np.array([1.0e-3, 0.0, -2.0e-3])  # new Dirichlet value of node 0 [m]


class _Sim:
    def __init__(self):
        self.Displacement = ti.Vector.field(3, ti.f64, shape=N_NODES)
        self.Force = ti.Vector.field(3, ti.f64, shape=N_NODES)


class _Constraints:
    """Node 0 is fully constrained; every other DOF is free."""

    def apply_state(self, u, _rates):
        a = u.to_numpy()
        a[0] = BOUNDARY
        u.from_numpy(a)

    def project_free(self, src, dst):
        a = src.to_numpy()
        a[0] = 0.0
        dst.from_numpy(a)


class _Operator:
    """K = 2 I, matching the stub residual R(u) = P (2 u)."""

    def apply_A(self, v, _sim, out):
        out.from_numpy(2.0 * v.to_numpy())


class _Nonlinear:
    def set_residual(self, _f):
        pass

    def set_jacobian_vector_product(self, _f):
        pass

    def set_tangent_assembler(self, _f):
        pass

    def solve_linearized(self, _u, _force, rhs, out, **_kwargs):
        out.from_numpy(0.5 * rhs.to_numpy())
        return {"krylov_info": 0, "krylov_iters": 1, "krylov_res": 0.0}


def test_predictor_tangent_sees_the_residual_state_of_its_own_displacement():
    from tifem.Sim_managers.strategies._load_predictor import TangentLoadPredictor

    sim, constraints = _Sim(), _Constraints()
    rng = np.random.default_rng(0)
    u_n = 1.0e-4 * rng.standard_normal((N_NODES, 3))
    u_n[0] = 0.0
    sim.Displacement.from_numpy(u_n)

    last_residual_at = {"u": None}
    assembled_with = []

    def eval_residual():
        u = sim.Displacement.to_numpy()
        last_residual_at["u"] = u.copy()
        sim.Force.from_numpy(2.0 * u)
        constraints.project_free(sim.Force, sim.Force)

    def assemble_tangent():
        assembled_with.append((sim.Displacement.to_numpy().copy(), last_residual_at["u"]))

    predictor = TangentLoadPredictor(
        sim, _Operator(), constraints, _Nonlinear(), rtol=1.0e-10, maxiter=10
    )
    result = predictor.predict(
        assemble_tangent=assemble_tangent,
        eval_residual=eval_residual,
        projected_jvp=lambda out, v: None,
    )

    assert result.applied
    assert assembled_with, "the predictor assembled no tangent"
    for u_assembly, u_residual in assembled_with:
        np.testing.assert_array_equal(u_residual, u_assembly)

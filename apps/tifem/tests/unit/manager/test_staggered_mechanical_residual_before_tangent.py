"""The quasi-static thermo-mechanical stagger assembles its tangent with the stress of its iterate.

``StaggeredMultiPhysicsStrategy._solve_mechanical`` takes one projected linear solve per
stagger pass. The TL plastic tangents with ``geometric_stiffness=True`` read ``Sim.Stress``,
the stress left by the last residual, so the residual at the current displacement (with the
new boundary values) must be evaluated before the tangent is assembled. Stubs stand in for
the operator and the solver; the test records only the order of the calls.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import taichi as ti

N_NODES = 4
BOUNDARY = np.array([1.0e-3, 0.0, -2.0e-3])  # new Dirichlet value of node 0 [m]


class _Constraints:
    """Node 0 is fully constrained; every other DOF is free."""

    def apply_state(self, u, _sim):
        a = u.to_numpy()
        a[0] = BOUNDARY
        u.from_numpy(a)

    def project_free(self, src, dst):
        a = src.to_numpy()
        a[0] = 0.0
        dst.from_numpy(a)


def test_stagger_pass_assembles_the_tangent_after_the_residual_at_its_iterate():
    from tifem.Sim_managers.strategies.staggered import StaggeredMultiPhysicsStrategy

    sim = SimpleNamespace(
        Displacement=ti.Vector.field(3, ti.f64, shape=N_NODES),
        Force=ti.Vector.field(3, ti.f64, shape=N_NODES),
        dU=ti.Vector.field(3, ti.f64, shape=N_NODES),
        dt=0.0,
    )
    u_start = 1.0e-4 * np.random.default_rng(0).standard_normal((N_NODES, 3))
    sim.Displacement.from_numpy(u_start)

    last_residual_at = {"u": None}
    assembled_with = []

    class _Operator:
        def assemble_residual(self, x, state, out_r):
            u = sim.Displacement.to_numpy()
            last_residual_at["u"] = u.copy()
            sim.Force.from_numpy(2.0 * u)

        def update_operator(self, state, policy=None):
            assembled_with.append((sim.Displacement.to_numpy().copy(), last_residual_at["u"]))

        def apply_A(self, v, state, out):
            out.from_numpy(2.0 * v.to_numpy())

    class _Linear:
        def set_operator(self, _op):
            pass

        def solve(self, rhs, out):
            out.from_numpy(0.5 * rhs.to_numpy())

    constraints = _Constraints()
    strategy = SimpleNamespace(
        _mech_op=_Operator(),
        _sim=sim,
        _mech_sub=None,
        _pf_op=None,
        _dt=1.0,
        _tangent_policy=None,
        components=SimpleNamespace(solvers=SimpleNamespace(linear=_Linear())),
        _get_constraints=lambda: constraints,
    )

    StaggeredMultiPhysicsStrategy._solve_mechanical(strategy)

    assert assembled_with, "the stagger pass assembled no tangent"
    for u_assembly, u_residual in assembled_with:
        np.testing.assert_array_equal(u_residual, u_assembly)


def test_converged_stagger_commits_the_stress_of_the_committed_displacement():
    """The last residual before the archive swap is evaluated at the final displacement.

    Each pass evaluates the residual before its correction, so without a closing residual the
    archived stress would belong to the displacement before the last correction.
    """
    from tifem.Sim_managers.strategies.staggered import StaggeredMultiPhysicsStrategy

    sim = SimpleNamespace(
        Displacement=ti.Vector.field(3, ti.f64, shape=N_NODES),
        Force=ti.Vector.field(3, ti.f64, shape=N_NODES),
        dU=ti.Vector.field(3, ti.f64, shape=N_NODES),
        dt=0.0,
    )
    sim.Displacement.from_numpy(1.0e-4 * np.random.default_rng(1).standard_normal((N_NODES, 3)))

    last_residual_at = {"u": None}
    archived = []

    class _Operator:
        def assemble_residual(self, x, state, out_r):
            u = sim.Displacement.to_numpy()
            last_residual_at["u"] = u.copy()
            # Nonlinear in u, so every pass moves the displacement.
            sim.Force.from_numpy(2.0 * u + 1.0e3 * u**2)

        def update_operator(self, state, policy=None):
            pass

        def apply_A(self, v, state, out):
            out.from_numpy(2.0 * v.to_numpy())

    class _Linear:
        def set_operator(self, _op):
            pass

        def solve(self, rhs, out):
            out.from_numpy(0.5 * rhs.to_numpy())

    passes = {"n": 0}

    def converged_on_second_pass(_new, _old):
        passes["n"] += 1
        return passes["n"] >= 2

    constraints = _Constraints()
    strategy = SimpleNamespace(
        _step_count=1,
        _mech_op=_Operator(),
        _sim=sim,
        _mech_sub=None,
        _pf_op=None,
        _thermal_op=None,
        _n_T_skip=1,
        _max_stagger=5,
        _single_pass_transient_coupling=False,
        _dt=1.0,
        _tangent_policy=None,
        components=SimpleNamespace(solvers=SimpleNamespace(linear=_Linear())),
        _get_constraints=lambda: constraints,
        _explicit_mechanics=lambda: False,
        _reset_material_flags=lambda: (),
        _read_material_failure=lambda _flags: None,
        _step_end_time=lambda: 1.0,
        _update_bcs=lambda _t: None,
        _get_field_snapshots=lambda: {"displacement": sim.Displacement.to_numpy()},
        _check_stagger_convergence=converged_on_second_pass,
        _failed_linear_solves=lambda: "",
        _nonfinite_change=lambda: False,
        _refuse_failed_returns=lambda *, step, t: None,
        _archive_state=lambda: archived.append(
            (sim.Displacement.to_numpy().copy(), last_residual_at["u"])
        ),
    )
    strategy._solve_mechanical = lambda time=None: StaggeredMultiPhysicsStrategy._solve_mechanical(
        strategy, time
    )
    strategy._settle_mechanical_state = lambda: (
        StaggeredMultiPhysicsStrategy._settle_mechanical_state(strategy)
    )

    result = StaggeredMultiPhysicsStrategy._step(strategy)

    assert result.converged and result.iterations == 2
    assert len(archived) == 1
    u_committed, u_last_residual = archived[0]
    np.testing.assert_array_equal(u_last_residual, u_committed)

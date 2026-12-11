"""Newton convergence with ``tl_tangent='consistent'`` on a sheared, compressed plastic cube.

A clamped 3x3x3 HEX8 cube is sheared by 12 % and stretched by 3.6 % in three quasi-static
steps (maximum PEEQ about 0.09), so every step carries stress through a finite rotation.
With the same GMRES settings the consistent tangent converges quadratically, the ``exact``
variant linearly with a contraction near 1e-3 per iteration.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SHEAR = 0.12
_N_STEPS = 3


@pytest.fixture(scope="module", autouse=True)
def _release_taichi():
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _ramp(end):
    return {"type": "ramp", "start": 0.0, "end": end, "t_start": 0.0, "t_end": float(_N_STEPS)}


def _run(tmp_path, monkeypatch, tl_tangent):
    """Run the ramp; return per-step residual-norm histories, statuses and the final PEEQ field."""
    from tisolvers.nonlinear.newton_krylov import NewtonKrylov

    out = tmp_path / tl_tangent
    out.mkdir()
    mesh = hw.write_hex8_cube(out / "cube.inp", 3)
    dirichlet = [
        {"field": "displacement", "region": "bottom", "components": ["x", "y", "z"], "value": 0.0},
        {
            "field": "displacement",
            "region": "top",
            "components": ["x"],
            "value": _ramp(_SHEAR * hw.SIDE),
        },
        {"field": "displacement", "region": "top", "components": ["y"], "value": 0.0},
        {
            "field": "displacement",
            "region": "top",
            "components": ["z"],
            "value": _ramp(0.3 * _SHEAR * hw.SIDE),
        },
    ]
    raw = hw.raw_config(
        mesh,
        out,
        tl_tangent=tl_tangent,
        dirichlet=dirichlet,
        time={"total": float(_N_STEPS), "n_steps": _N_STEPS, "dt": 1.0},
        mechanical={"rtol": 1.0e-11, "atol": 1.0e-9, "maxiter": 40},
    )
    solves = []
    solve = NewtonKrylov.solve

    def recording_solve(self, *args, **kwargs):
        kwargs["collect_history"] = True
        result = solve(self, *args, **kwargs)
        solves.append((result["status"], [entry["F_norm"] for entry in result["history"]]))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(NewtonKrylov, "solve", recording_solve)
        step = hw.build(raw)
        step.manager.run()
        peeq = step.sim.PEEQ.to_numpy().copy()
        del step
    return solves, peeq


def test_consistent_tangent_converges_quadratically_where_exact_is_linear(tmp_path, monkeypatch):
    """The convergence order is read from the residual histories, not from iteration counts.

    Residual norms per step on the CPU (CUDA agrees to two digits above 1e-9):

    consistent: [2.3e3, 8.0, 1.2e-4, 3.7e-10], [2.4e2, 6.5e-2, 1.4e-8], [4.2e1, 3.9e-3, 5.7e-10]
    exact: [2.3e3, 8.4, 5.6e-3, 7.8e-6], [2.3e2, 7.4e-2, 5.1e-5, 7.9e-8], [4.0e1, 1.4e-2, 6.9e-6]

    The Newton tolerance is rtol times the plain-start norm, about 8e-6 here. The exact
    variant's last residual lands within a few percent of it, so whether it needs one more
    iteration than the consistent tangent turns on small shifts of its history (a change in the
    load predictor's start is enough) and says nothing about the tangent.

    Quadratic: over the iterations that start from ||F_k|| >= 1e-2 (clear of the round-off
    floor), the consistent tangent's ||F_{k+1}|| / ||F_k||^2 stays within 1.1e-6 to 3.3e-6, a
    spread of 2.9 (bound 10); the exact variant's spreads over 1.4e-6 to 3.5e-2 (bound 100 from
    below). Linear: after the first iteration each exact reduction ||F_{k+1}|| / ||F_k|| lies in
    4.9e-4 to 1.6e-3 (bounds 1e-4 and 1e-2), while the consistent tangent's last reduction in each
    step is at most 3.1e-6 (bound 1e-4).
    """
    consistent, peeq_consistent = _run(tmp_path, monkeypatch, "consistent")
    exact, peeq_exact = _run(tmp_path, monkeypatch, "exact")

    for name, solves in (("consistent", consistent), ("exact", exact)):
        for status, norms in solves:
            print(f"{name}: {status}, residual norms " + ", ".join(f"{n:.1e}" for n in norms))
    assert len(consistent) == len(exact) == _N_STEPS
    assert all(status == "converged" for status, _norms in consistent + exact)
    assert peeq_consistent.max() > 0.05
    np.testing.assert_allclose(peeq_consistent, peeq_exact, rtol=1e-6, atol=1e-9)

    iterations_consistent = [len(norms) for _status, norms in consistent]
    assert sum(iterations_consistent) <= 12

    def quadratic_constants(solves):
        return [
            norms[k + 1] / norms[k] ** 2
            for _status, norms in solves
            for k in range(len(norms) - 1)
            if norms[k] >= 1.0e-2
        ]

    constants = quadratic_constants(consistent)
    assert len(constants) >= 5, consistent
    assert max(constants) < 10.0 * min(constants), consistent
    constants = quadratic_constants(exact)
    assert max(constants) > 100.0 * min(constants), exact

    for _status, norms in consistent:
        assert norms[-1] / norms[-2] < 1.0e-4, norms
    for _status, norms in exact:
        reductions = [norms[k + 1] / norms[k] for k in range(len(norms) - 1)]
        assert all(1.0e-4 < r < 1.0e-2 for r in reductions[1:]), norms
        assert reductions[-1] > 0.1 * reductions[0], norms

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
    """Measured 2026-11-14 (midpoint rate passed unrotated), residual norms per step.

    consistent: [2.3e3, 8.0, 1.2e-4, 2.5e-10], [2.4e2, 6.6e-2, 1.4e-8], [4.2e1, 3.9e-3, 2.3e-9]
    exact: [2.3e3, 8.6, 6.4e-3, 9.4e-6, 1.6e-8], [1.7e2, 5.0e-2, 3.5e-5, 5.1e-8],
    [2.5e1, 9.1e-3, 1.1e-5, 2.0e-8]; after the first iteration each one reduces the residual
    by a factor of 400 to 1500.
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
    iterations_exact = [len(norms) for _status, norms in exact]
    assert all(c < e for c, e in zip(iterations_consistent, iterations_exact, strict=True))
    assert sum(iterations_consistent) <= 12

    # Quadratic: ||F_{k+1}|| / ||F_k||^2 stays the same over the first step's first two iterations.
    norms = consistent[0][1]
    constants = [norms[k + 1] / norms[k] ** 2 for k in range(2)]
    assert max(constants) < 3.0 * min(constants), norms
    # Linear: the exact variant's last reduction is no better than its first by a factor of 10.
    for _status, norms in exact:
        reductions = [norms[k + 1] / norms[k] for k in range(len(norms) - 1)]
        assert reductions[-1] > 0.1 * reductions[0], norms

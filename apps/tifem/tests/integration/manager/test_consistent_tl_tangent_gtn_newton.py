"""Newton convergence with ``tl_tangent='consistent'`` on the implicit classical GTN route.

A clamped 3x3x3 HEX8 cube of a porous (GTN) material with a rate-independent matrix is
sheared by 6 % and stretched by 1.8 % in three quasi-static steps (maximum matrix PEEQ about
0.06). The porosity starts from a non-uniform field between 0.01 and 0.06 and grows by void
growth and strain nucleation. With the same GMRES settings the consistent tangent converges
quadratically and the default tangent of this integrator linearly, with a contraction of
0.1 to 0.4 per iteration.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SHEAR = 0.06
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
    """Run the ramp; return the residual-norm history of every mechanical solve and the end state."""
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
        mechanical={"rtol": 1.0e-11, "atol": 1.0e-9, "maxiter": 60},
        # The return converges to round-off, so the tangent is exact to the last iterate.
        materials=[hw.gtn_card(0, rate_exponent=0.0, local_tol_res=1e-13, local_tol_inc=1e-16)],
        gtn=True,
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
        sim = step.sim
        seed = 0.01 + 0.05 * np.random.default_rng(3).random(sim.VolFrc.shape)
        sim.VolFrc.from_numpy(seed)
        sim.VolFrc0.from_numpy(seed)
        step.manager.run()
        state = {
            "seed": seed,
            "porosity": sim.VolFrc.to_numpy().copy(),
            "peeq": sim.PEEQ.to_numpy().copy(),
        }
        del step
    return solves, state


def test_consistent_tangent_converges_quadratically_on_a_porous_body(tmp_path, monkeypatch):
    """Measured 2026-11-15, residual norms of the three mechanical solves.

    consistent: [3.9e4, 1.0e4, 3.8e2, 4.4, 9.9e-4, 9.7e-11], [8.2e3, 6.1e2, 2.8e1, 1.9e-2,
    4.7e-8], [1.4e4, 9.6e2, 8.5, 6.8e-4, 1.4e-10]. default: 11, 17 and 11 iterates, each
    reducing the residual by a factor of 3 to 10. With the return left at its default
    tolerance (1e-6 on the yield function) the consistent histories are the same down to
    the last iterate, which ends at 2.4e-9, 1.7e-7 and 2.1e-9.
    """
    consistent, state = _run(tmp_path, monkeypatch, "consistent")
    default, state_default = _run(tmp_path, monkeypatch, "symmetric")

    for name, solves in (("consistent", consistent), ("default", default)):
        for status, norms in solves:
            print(f"{name}: {status}, residual norms " + ", ".join(f"{n:.1e}" for n in norms))
    assert all(status == "converged" for status, _norms in consistent + default)
    assert len(consistent) == len(default) == _N_STEPS
    assert state["peeq"].max() > 0.03
    # The porosity stays heterogeneous and grows everywhere the matrix flows.
    growth = state["porosity"] - state["seed"]
    assert growth.min() > -1e-12 and growth.max() > 0.02
    assert np.ptp(state["porosity"]) > 0.04
    # Both tangents solve the same residual.
    np.testing.assert_allclose(state["porosity"], state_default["porosity"], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(state["peeq"], state_default["peeq"], rtol=1e-6, atol=1e-9)

    iterations_consistent = [len(norms) for _status, norms in consistent]
    iterations_default = [len(norms) for _status, norms in default]
    assert all(c < d for c, d in zip(iterations_consistent, iterations_default, strict=True))
    assert sum(iterations_consistent) <= 18

    # Quadratic tail: over the last two iterations of the first solve ||F_{k+1}|| / ||F_k||^2
    # stays within one decade (measured 5.1e-5 and 9.9e-5) while the reduction itself
    # improves a thousandfold (2.2e-4, then 9.8e-8).
    norms = consistent[0][1]
    constants = [norms[k + 1] / norms[k] ** 2 for k in (-3, -2)]
    assert max(constants) < 10.0 * min(constants), norms
    assert norms[-1] / norms[-2] < 0.01 * norms[-2] / norms[-3], norms
    # Linear: the default tangent's last reduction is no better than its first by a factor of 10.
    for _status, norms in default:
        reductions = [norms[k + 1] / norms[k] for k in range(len(norms) - 1)]
        assert reductions[-1] > 0.1 * reductions[0], norms

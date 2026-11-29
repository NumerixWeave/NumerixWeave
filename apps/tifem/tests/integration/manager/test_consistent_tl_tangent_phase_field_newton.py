"""Newton convergence with ``tl_tangent='consistent'`` on the staggered phase-field plastic route.

A clamped 3x3x3 HEX8 cube of a shear-band phase-field material is sheared by 12 % and
stretched by 3.6 % in three quasi-static steps (maximum PEEQ about 0.1). The nodal phase
field starts from a non-uniform seed between 0.1 and 0.5, so every mechanical solve runs on
a degraded, heterogeneous body; the staggered phase-field solve is on and moves the field
in the last step, which adds mechanical solves at the updated field. With the same GMRES
settings the consistent tangent converges quadratically and the default tangent of this
integrator linearly, with a contraction of 0.1 to 0.3 per iteration.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hw_tangent as hw

_SHEAR = 0.12
_N_STEPS = 3
_GC = 4.0e5  # [J/m^2] tough enough that the seeded field grows without localising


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
        mechanical={"rtol": 1.0e-11, "atol": 1.0e-9, "maxiter": 40},
        materials=[hw.phase_field_card(0, "asb", gc=_GC)],
        phase_field="asb",
        max_stagger=3,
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
        seed = 0.1 + 0.4 * np.random.default_rng(3).random(sim.Phi.shape)
        sim.Phi.from_numpy(seed)
        sim.Phi0.from_numpy(seed)
        step.manager.run()
        state = {
            "seed": seed,
            "phi": sim.Phi.to_numpy().copy(),
            "peeq": sim.PEEQ.to_numpy().copy(),
        }
        del step
    return solves, state


def test_consistent_tangent_converges_quadratically_at_a_heterogeneous_phase_field(
    tmp_path, monkeypatch
):
    """Measured 2026-11-15, residual norms of the five mechanical solves.

    consistent: [1.5e3, 4.1, 2.2e-4, 3.3e-10], [9.4e1, 1.9e-2, 2.4e-9], [2.0e1, 1.2e-3,
    7.4e-10], then two stagger passes of the last step, [1.2e-1, 6.2e-8, 6.1e-10] and
    [1.0e-5, 3.3e-10]. default: 10, 15, 18, 21 and 18 iterates, each reducing the residual
    by a factor of 3 to 10.
    """
    consistent, state = _run(tmp_path, monkeypatch, "consistent")
    default, state_default = _run(tmp_path, monkeypatch, "symmetric")

    for name, solves in (("consistent", consistent), ("default", default)):
        for status, norms in solves:
            print(f"{name}: {status}, residual norms " + ", ".join(f"{n:.1e}" for n in norms))
    assert all(status == "converged" for status, _norms in consistent + default)
    # One solve per step, plus at least one more where the phase field moved.
    assert len(consistent) == len(default) > _N_STEPS
    assert state["peeq"].max() > 0.05
    # The body stays damaged and heterogeneous, and the stagger moved the field.
    assert (state["phi"] >= state["seed"] - 1e-12).all()
    assert state["phi"].min() > 0.05 and np.ptp(state["phi"]) > 0.2
    assert np.abs(state["phi"] - state["seed"]).max() > 1e-3
    # Both tangents solve the same residual.
    np.testing.assert_allclose(state["phi"], state_default["phi"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(state["peeq"], state_default["peeq"], rtol=1e-6, atol=1e-9)

    iterations_consistent = [len(norms) for _status, norms in consistent]
    iterations_default = [len(norms) for _status, norms in default]
    assert all(c < d for c, d in zip(iterations_consistent, iterations_default, strict=True))
    assert sum(iterations_consistent[:_N_STEPS]) <= 12

    # Quadratic: over the first step's first two iterations ||F_{k+1}|| / ||F_k||^2 stays
    # within one decade (measured 1.8e-6 and 1.3e-5) while the reduction itself improves
    # fiftyfold (2.7e-3, then 5.4e-5).
    norms = consistent[0][1]
    constants = [norms[k + 1] / norms[k] ** 2 for k in range(2)]
    assert max(constants) < 10.0 * min(constants), norms
    assert norms[2] / norms[1] < 0.1 * norms[1] / norms[0], norms
    # Linear: the default tangent's last reduction is no better than its first by a factor of 10.
    for _status, norms in default[:_N_STEPS]:
        reductions = [norms[k + 1] / norms[k] for k in range(len(norms) - 1)]
        assert reductions[-1] > 0.1 * reductions[0], norms

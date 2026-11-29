"""The reference-medium fixed-point map ``F(x) = x - omega Gamma0 R_m(x)``.

Pins the contract the single-sweep Anderson route rests on
(``tifft.Sim_managers.wiring.mechanical_fixed_point``):

* sign and scaling: on a HOMOGENEOUS linear cell ``Gamma0`` is the exact
  inverse of the tangent on ``range(G)``, so one base step at ``omega = 1``
  lands on the root the production linear solve finds independently;
* on a heterogeneous cell the safeguarded Anderson solve reaches the SAME
  root as the production solve (constant tangent, independent assembly);
* mean strain and compatibility (zero-mean increments) are preserved;
* stopping is on the true residual, and ``finish`` records this solve's
  threshold for ``mechanical_certificate``.
"""

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.wiring.mechanical_fixed_point import MechanicalFixedPointMap
from tisolvers.nonlinear.safeguarded_anderson import (
    SafeguardedAndersonConfig,
    SafeguardedAndersonFixedPoint,
)

LOAD = np.diag([1.0e-3, -3.0e-4, -3.0e-4])
LOAD[0, 1] = LOAD[1, 0] = 2.0e-4


def _matrix_field(sd):
    builder = ti.FieldsBuilder()
    f = ti.Matrix.field(sd.ndim, sd.ndim, dtype=sd.default_fp)
    builder.dense(ti.axes(*range(sd.ndim)), sd.b_mech.shape).place(f)
    builder.finalize()
    return f


def _perturb_compatibly(bridge, fp, *, seed):
    """x += Gamma0(random): a compatible, zero-mean fluctuation."""
    sd = bridge.sim_data
    fp.evaluate()
    fp._assemble_reference()
    rnd = _matrix_field(sd)
    rng = np.random.default_rng(seed)
    rnd.from_numpy(rng.normal(scale=1.0, size=(*sd.b_mech.shape, 3, 3)))
    w = _matrix_field(sd)
    fp.gamma0.apply(w, rnd)
    wn = w.to_numpy()
    wn *= 1.0e-4 / float(np.max(np.abs(wn)))
    sd.strain.from_numpy(sd.strain.to_numpy() + wn)


def _reference_root(bridge):
    """The production solve's root (independent of the map under test)."""
    diag = bridge.mech_step(0, LOAD, 1.0)
    assert diag["converged"], diag
    return np.asarray(bridge.sim_data.strain.to_numpy(), dtype=np.float64)


@pytest.mark.parametrize("freq", ["Standard", "Rotated"])
def test_one_base_step_is_the_exact_root_on_a_homogeneous_cell(make_single_material_bridge, freq):
    dims = (6, 6, 4)
    ref = _reference_root(make_single_material_bridge(dims=dims, freq=freq, rtol=1e-12))

    b = make_single_material_bridge(dims=dims, freq=freq)
    fp = MechanicalFixedPointMap(b, tolerance=1e-10)
    fp.begin(LOAD, 1.0)
    # A homogeneous cell under a uniform strain is already in equilibrium, so
    # move the start off the root by a compatible zero-mean fluctuation.
    _perturb_compatibly(b, fp, seed=3)
    ev0 = fp.evaluate()
    assert ev0.residual_norm > 0.0 and not ev0.converged
    inc = _matrix_field(b.sim_data)
    fp.increment(inc, 1.0)
    x = b.sim_data.strain.to_numpy() + inc.to_numpy()
    # Correction direction = Newton direction: x + Gamma0 b_mech is the root.
    scale = float(np.max(np.abs(ref)))
    assert float(np.max(np.abs(x - ref))) / scale < 1e-10
    # The increment is a zero-mean fluctuation: the macro strain is untouched.
    assert float(np.max(np.abs(inc.to_numpy().mean(axis=(0, 1, 2))))) < 1e-14 * scale
    b.sim_data.strain.from_numpy(x)
    ev1 = fp.evaluate()
    assert ev1.converged, ev1.details


def test_omega_scales_the_increment_linearly(make_single_material_bridge):
    b = make_single_material_bridge(dims=(4, 4, 4))
    fp = MechanicalFixedPointMap(b, tolerance=1e-10)
    fp.begin(LOAD, 1.0)
    fp.evaluate()
    one, half = _matrix_field(b.sim_data), _matrix_field(b.sim_data)
    fp.increment(one, 1.0)
    fp.increment(half, 0.5)
    np.testing.assert_allclose(half.to_numpy(), 0.5 * one.to_numpy(), rtol=0, atol=1e-18)


def test_anderson_reaches_the_production_root_on_a_contrast_cell(make_two_material_bridge):
    dims = (8, 8, 4)
    kwargs = {
        "K_a": 10.0,
        "G_a": 4.0,
        "K_b": 100.0,
        "G_b": 40.0,
        "dims": dims,
        "split": "inclusion",
    }
    ref = _reference_root(make_two_material_bridge(rtol=1e-12, maxiter=4000, **kwargs))

    b = make_two_material_bridge(**kwargs)
    fp = MechanicalFixedPointMap(b, tolerance=1e-11)
    solver = SafeguardedAndersonFixedPoint(
        dims,
        3,
        config=SafeguardedAndersonConfig(depth=5, omega=1.0, max_iterations=400),
    )
    fp.begin(LOAD, 1.0)
    result = solver.solve(fp)
    diag = fp.finish(result.as_dict())
    assert result.converged, result.as_dict()
    assert diag["converged"]
    x = b.sim_data.strain.to_numpy()
    assert float(np.max(np.abs(x - ref))) / float(np.max(np.abs(ref))) < 1e-8
    np.testing.assert_allclose(x.mean(axis=(0, 1, 2)), LOAD, rtol=0, atol=1e-15)
    # Anderson must have done real work here -- a contrast cell is not solved
    # by the first reference step.
    assert result.iterations > 1
    # The certificate re-uses THIS solve's threshold, not a stale Newton one.
    cert = b.mechanical_certificate()
    assert cert["converged"], cert
    assert cert["residual_threshold"] == pytest.approx(diag["residual_threshold"])
    # No Krylov / Newton work was spent by the map.
    assert diag["krylov_iterations"] == 0 and diag["newton_iterations"] == 0


def test_failed_solve_restores_the_pre_step_iterate(make_two_material_bridge):
    dims = (8, 8, 4)
    b = make_two_material_bridge(
        K_a=10.0, G_a=4.0, K_b=1.0e4, G_b=4.0e3, dims=dims, split="inclusion"
    )
    x0 = b.sim_data.strain.to_numpy().copy()
    fp = MechanicalFixedPointMap(b, tolerance=1e-14)
    solver = SafeguardedAndersonFixedPoint(
        dims, 3, config=SafeguardedAndersonConfig(depth=5, max_iterations=2, max_evaluations=40)
    )
    fp.begin(LOAD, 1.0)
    result = solver.solve(fp)
    assert not result.converged
    assert result.status == "iteration_budget_exhausted"
    diag = fp.finish(result.as_dict())
    assert not diag["converged"]
    np.testing.assert_array_equal(b.sim_data.strain.to_numpy(), x0)

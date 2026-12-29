"""``native_lu9`` of the generalized GTN return: the switch on against off.

Both returns run the same knotted Hill fixture as ``test_generalized_exact_tangent.py`` on the
CPU. With the switch on the 9x9 LU of the local Newton and of the tangent's solves runs on the
NW_Engine (``solvers.lu_factor`` / ``solvers.lu_solve``). The two LU bodies round differently,
so stress, state and tangent are compared to an f64 tolerance, never bit for bit. The status
and the convergence flags must be equal. Skipped when the engine has no 9x9 LU on this backend.
"""

import gc
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.GTN import generalized_stress_return as gsr
from ticonstit.GTN.generalized_anisotropic import GeneralizedAnisotropicGTNPotential
from ticonstit.GTN.generalized_stress_return import (
    STATE_FIELDS,
    STATUS_ELASTIC,
    STATUS_PHYSICAL_FAILURE,
    STATUS_PLASTIC,
)
from ticonstit.GTN.generalized_tangent import GeneralizedGTNTangentReturn

_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

pytestmark = pytest.mark.slow

_PATH = Path(__file__).parents[2] / "unit/gtn/test_generalized_stress_return.py"
_SPEC = importlib.util.spec_from_file_location("_native_lu9_switch_support", _PATH)
support = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = support
_SPEC.loader.exec_module(support)
orc = support.orc

# The Newton stops at a residual of 1e-13; the converged iterates of the two LU bodies then
# differ by rounding amplified by the conditioning of the 9x9 system, well inside 1e-10 (f64).
_RTOL = 1.0e-10


def _engine_has_lu9() -> bool:
    nw = _nw_engine.engine()
    if nw is None or nw.CAPABILITIES_VERSION < gsr._LU_MIN_CAPABILITIES_VERSION:
        return False
    arch = _nw_engine.current_arch_name()
    return all(
        _nw_engine.supports(operation, dtype="f64", arch=arch)
        for operation in (gsr._LU_FACTOR_OPERATION, gsr._LU_SOLVE_OPERATION)
    )


@pytest.fixture(scope="module")
def returns():
    """``(off, on)`` returns over one fixture; skips without the engine's 9x9 LU."""
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    if not _engine_has_lu9():
        pytest.skip("this Taichi has no NW_Engine 9x9 LU for f64 on this backend")
    previous = _nw_engine.set_path_override(None)
    # Off means the reference here: with an empty qualified set only the opt-in selects the
    # native pair, so the comparison is native against reference.
    patch = pytest.MonkeyPatch()
    patch.setattr(gsr, "_LU_QUALIFIED", frozenset())
    mat = orc.base_material()
    crit = support.KnottedHillSDCriterion()
    crit.configure(mat["crit"])
    car = support.LinearRateCarrier()
    car.configure(mat)
    pot = GeneralizedAnisotropicGTNPotential(crit, support.card(mat), ti.f64)
    off = GeneralizedGTNTangentReturn(pot, car, orc.C_RAW, max_iter=60)
    on = GeneralizedGTNTangentReturn(pot, car, orc.C_RAW, max_iter=60, native_lu9=True)
    assert gsr._lu9_selected_path(ti.f64) == _nw_engine.REFERENCE
    assert gsr._lu9_selected_path(ti.f64, on.native_lu9) == _nw_engine.NATIVE
    yield {"off": off, "on": on, "crit": crit, "car": car}
    patch.undo()
    _nw_engine.set_path_override(previous)
    gc.collect()
    ti.reset()


def _run(objects, which, mat, hist, deps, *, knots=None):
    crit, car = objects["crit"], objects["car"]
    if knots is None:
        crit.configure(mat["crit"])
    else:
        crit.configure(mat["crit"], knots=knots[0], slopes=knots[1])
    car.configure(mat)
    return objects[which].integrate_step_host(
        hist["sig"],
        deps,
        support.state_of(hist),
        1.0,
        yield_scale=mat["ws"],
        params=support.card(mat),
        tol=1e-13,
    )


def _case(name):
    """``(mat, hist, deps, knots, expected status)`` of the named case."""
    if name in ("growth", "strain_nucleation", "coupled", "coupled_post_fc"):
        mat, hist, _, _ = orc.reference(name)
        return mat, hist, orc.DEPS_REF, None, STATUS_PLASTIC
    if name == "elastic":
        return orc.base_material(), orc.make_hist(), 0.05 * orc.DEPS_REF, None, STATUS_ELASTIC
    if name == "unloading":
        # The plastic start of the growth case, strained back along the reversed increment.
        mat, hist, _, _ = orc.reference("growth")
        return mat, hist, -0.2 * orc.DEPS_REF, None, None
    if name == "knot_landing":
        hist = orc.make_hist(alpha=0.258, isnuc=1)
        knots = ((orc.KNOT_ALPHA, 1e30), (*orc.KNOT_SLOPES, 0.0))
        return orc.base_material(), hist, orc.DEPS_REF, knots, STATUS_PLASTIC
    if name == "near_failure":
        mat = orc.base_material(**orc.FAIL_MAT_OVER)
        hist = orc.make_hist(**support.FAIL_HIST)
        return mat, hist, orc.FAIL_DEPS, None, STATUS_PHYSICAL_FAILURE
    raise KeyError(name)


def _close(actual, expected, name):
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    scale = max(1.0, float(np.max(np.abs(expected))))
    np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=_RTOL * scale, err_msg=name)


@pytest.mark.parametrize(
    "case",
    [
        "elastic",
        "growth",
        "strain_nucleation",
        "coupled",
        "coupled_post_fc",
        "unloading",
        "knot_landing",
        "near_failure",
    ],
)
def test_switch_on_matches_switch_off(returns, case):
    mat, hist, deps, knots, status = _case(case)
    off = _run(returns, "off", mat, hist, deps, knots=knots)
    on = _run(returns, "on", mat, hist, deps, knots=knots)
    if status is not None:
        assert off["status"] == status
    for key in ("status", "converged", "tangent_ok"):
        assert on[key] == off[key], key
    _close(on["sigma"], off["sigma"], "sigma")
    _close(on["Cep"], off["Cep"], "Cep")
    for name in STATE_FIELDS:
        if name in off:
            _close(on[name], off[name], name)

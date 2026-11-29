"""Stress nucleation of the classical ``GTN_Uni`` law against the generalized GTN return.

Both laws add ``B(u) max(u - chi, 0)`` with ``u = sigma_bar + p``, but they hold the history
differently. ``GTN_Uni`` carries the running maximum of ``u`` and nucleates in the step where
``u`` first exceeds it. The generalized return measures the increment from the start-of-step
``u`` and gates it with ``isnuc_n``, which is set one step after a new maximum is committed.
On a path that never leaves its maximum the two agree; after an unload the generalized law
resumes one step late and misses that step's increment above the old maximum.

The generalized law runs in its isotropic limit (isotropic elasticity, von Mises criterion,
no strength differential, no shear term, rate-independent linear hardening). ``q2 = 0``
removes void growth and the strain law is off, so ``f - f0`` is the stress-nucleated
fraction alone. Units are MPa. Bounded compile lane (``cfg_optimization=False``), see
lesson L126.
"""

import gc
import importlib.util
import math
import os
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import LinearHardening, StressModelStub

from ticonstit import GTN_Uni
from ticonstit.GTN.generalized_anisotropic import GeneralizedAnisotropicGTNPotential
from ticonstit.GTN.generalized_stress_return import (
    STATE_FIELDS,
    STATUS_ELASTIC,
    STATUS_PLASTIC,
    GeneralizedGTNReturn,
)
from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_PATH = Path(__file__).parents[2] / "unit/gtn/test_generalized_stress_return.py"
_SPEC = importlib.util.spec_from_file_location("_stress_nucleation_crosscheck_support", _PATH)
support = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = support
_SPEC.loader.exec_module(support)
orc = support.orc

_SIG_Y0, _H = 250.0, 1000.0
_SIG_N, _S_N, _F_N = 900.0, 80.0, 0.02
_F0, _DT = 0.002, 1.0e-3
_NMAX = 4000
_LOAD = (1.0, -0.3, -0.3)
# (direction, total strain, steps at the coarsest level) per segment.
_MONOTONIC = [((1.0, -0.49, -0.49), 0.3, 200)]
# The second segment keeps yielding while p, and with it the driver, falls.
_YIELDING_UNLOAD = [(_LOAD, 0.0085, 50), ((1.0, -0.7, -0.7), 0.004, 25), (_LOAD, 0.02, 100)]
# The second segment reverses the strain: elastic unloading, then elastic reloading.
_ELASTIC_UNLOAD = [(_LOAD, 0.0085, 50), ((-1.0, 0.3, 0.3), 0.002, 25), (_LOAD, 0.022, 110)]
OBJ = {}


def _rate(u):
    """Stress-law Gaussian ``B(u)``."""
    return _F_N / (_S_N * math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * ((u - _SIG_N) / _S_N) ** 2)


class _ClassicalPath:
    """Drive one ``GTN_Uni`` model along a strain path, threading ``chi``."""

    def __init__(self, model):
        self.d = ti.Vector.field(6, ti.f64, shape=(_NMAX,))
        self.out = ti.field(ti.f64, shape=(_NMAX, 3))
        m, d, out = model, self.d, self.out

        @ti.kernel
        def run(n: ti.i32):
            stress = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            peeq = 0.0
            f = _F0
            chi = GTN_Uni.CHI_UNSET
            ti.loop_config(serialize=True)
            for i in range(n):
                inp = m._make_input(d[i], stress, peeq, f, 293.0, _DT)
                inp.chi_n = chi
                inp.tol_res = 1e-12
                inp.tol_inc = 1e-15
                inp.max_iter = 100
                inp.line_iter_max = 30
                res = m.Stress_Update(inp)
                stress = res.stress
                peeq = res.peeq
                f = res.f
                chi = res.chi
                out[i, 0] = f
                out[i, 1] = res.sigbar + res.p
                out[i, 2] = ti.cast(res.converged, ti.f64)

        self._run = run

    def __call__(self, steps):
        buffer = np.zeros((_NMAX, 6))
        buffer[: len(steps)] = np.asarray(steps) / _DT
        self.d.from_numpy(buffer)
        self._run(len(steps))
        out = self.out.to_numpy()[: len(steps)]
        assert out[:, 2].all()
        return out[:, 0], out[:, 1]


def _generalized_path(steps):
    """The generalized return along the same path, from the spec's initial history."""
    sigma = np.zeros(6)
    state = {
        "alpha": 0.0,
        "f": _F0,
        "alphadot": 0.0,
        "T": 293.0,
        "W": 0.0,
        "chi_max": _SIG_Y0,
        "isnuc": 0,
        "material_failed": 0,
    }
    f, u = [], []
    for deps in steps:
        res = OBJ["generalized"].integrate_step_host(
            sigma, deps, state, _DT, params=OBJ["card"], yield_scale=1.0, tol=1e-13
        )
        assert res["status"] in (STATUS_ELASTIC, STATUS_PLASTIC)
        f.append(res["f"])
        u.append(res["chi"])
        sigma = res["sigma"]
        state = {name: res[name] for name in STATE_FIELDS}
    return np.array(f), np.array(u)


@pytest.fixture(scope="module", autouse=True)
def runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    mat = orc.base_material(
        C=support.C_ISO,
        crit=orc.CRIT_VM,
        S0=_SIG_Y0,
        h=_H,
        m=0.0,
        ws=1.0,
        q2=0.0,
        fNe=0.0,
        fNs=_F_N,
        sNs=_S_N,
        sigN=_SIG_N,
        kw=0.0,
    )
    criterion = support.KnottedHillSDCriterion(ti.f64)
    criterion.configure(orc.CRIT_VM)
    carrier = support.LinearRateCarrier(ti.f64)
    carrier.configure(mat)
    card = support.card(mat)
    potential = GeneralizedAnisotropicGTNPotential(criterion, card, ti.f64)
    OBJ.update(
        card=card,
        generalized=GeneralizedGTNReturn(potential, carrier, support.C_ISO, max_iter=60),
    )
    elastic = ElasticIsotropic({"E": 200.0e3, "nu": 0.3, "rho": 7800.0}, ti_type=ti.f64)
    for flag in ("Implicit", "Rate_Tangent"):
        model = GTN_Uni.constitutive_model(
            StressModelStub(elastic, LinearHardening(_SIG_Y0, _H)),
            is_eng=2,
            GTN_Update_Flag=flag,
            do_rate=0,
            ti_type=ti.f64,
            q1=1.5,
            q2=0.0,
            fc=0.15,
            ff=0.25,
            f_N=0.0,
            s_N=0.1,
            eps_N=0.3,
            sig_N=_SIG_N,
            f_N_stress=_F_N,
            s_N_stress=_S_N,
        )
        OBJ[flag] = _ClassicalPath(model)
    yield
    OBJ.clear()
    gc.collect()
    ti.reset()


def _steps(segments, level):
    steps, ends = [], []
    for direction, strain, n in segments:
        increment = np.array([*direction, 0.0, 0.0, 0.0]) * strain / (n * level)
        steps.extend([increment] * (n * level))
        ends.append(len(steps) - 1)
    return steps, ends


def _reload_history(f, u, ends):
    """Old maximum, the step whose end state first exceeds it and the first nucleating step."""
    increments = np.diff(np.r_[_F0, f])
    peak = float(np.max(u[: ends[1] + 1]))
    reload = np.arange(ends[1] + 1, len(f))
    crossing = int(reload[np.argmax(u[reload] > peak)])
    resumed = int(reload[np.argmax(increments[reload] > 0.0)])
    return increments, peak, crossing, resumed


@pytest.mark.parametrize("flag", ["Implicit", "Rate_Tangent"])
def test_monotonic_loading_nucleates_the_same_fraction(flag):
    """No unload, so the lagged gate costs nothing: both laws nucleate the whole fraction."""
    gaps = []
    for level in (1, 2, 4):
        steps, _ = _steps(_MONOTONIC, level)
        f_gen, _ = _generalized_path(steps)
        f_cls, _ = OBJ[flag](steps)
        for f in (f_gen, f_cls):
            assert np.all(np.diff(np.r_[_F0, f]) >= 0.0)
        assert f_gen[-1] - _F0 == pytest.approx(_F_N, abs=2e-6 / level)
        gaps.append(abs(f_cls[-1] - f_gen[-1]))
    if flag == "Implicit":
        # Same end-of-step Gaussian in both laws.
        assert max(gaps) < 1e-8, gaps
    else:
        # The rate-tangent map evaluates B at the trial state: first-order gap.
        assert gaps[0] < 1e-5 and gaps[2] < 0.3 * gaps[0], gaps


@pytest.mark.parametrize("flag", ["Implicit", "Rate_Tangent"])
def test_reload_after_a_yielding_unload_differs_by_the_one_step_lag(flag):
    bounds = []
    for level in (1, 2, 4, 8):
        steps, ends = _steps(_YIELDING_UNLOAD, level)
        f_gen, u_gen = _generalized_path(steps)
        f_cls, u_cls = OBJ[flag](steps)
        d_gen, _, cross_gen, resumed_gen = _reload_history(f_gen, u_gen, ends)
        d_cls, peak, cross_cls, resumed_cls = _reload_history(f_cls, u_cls, ends)

        for increments, crossing in ((d_gen, cross_gen), (d_cls, cross_cls)):
            # Neither law removes porosity or nucleates below the previous maximum.
            assert np.all(increments >= 0.0)
            assert np.all(increments[ends[0] + 1 : crossing] == 0.0)
        assert f_cls[ends[0]] - _F0 > 0.1 * _F_N
        assert cross_gen == cross_cls
        assert resumed_cls == cross_cls
        assert resumed_gen == cross_gen + 1

        # The generalized law misses the crossing step's increment above the old maximum
        # (the rate-tangent map adds its own first-order difference to the gap).
        gap = (f_cls[-1] - f_cls[ends[0]]) - (f_gen[-1] - f_gen[ends[0]])
        lag = _rate(u_cls[cross_cls]) * (u_cls[cross_cls] - peak)
        assert gap == pytest.approx(lag, rel=5e-3 if flag == "Implicit" else 0.1)
        bound = _rate(u_cls[cross_cls]) * (u_cls[cross_cls] - u_cls[cross_cls - 1])
        assert 0.0 < gap <= bound
        bounds.append(bound)
    # The missed increment is at most one step of the driver, so it vanishes with the step.
    assert bounds[3] < 0.15 * bounds[0], bounds
    assert all(later < earlier for earlier, later in pairwise(bounds))


def test_reload_after_an_elastic_unload_differs_by_at_most_one_step():
    """Elastic reloading returns to the old maximum at a step boundary, to round-off.

    If that elastic step lands a round-off above the old maximum the generalized gate opens
    in time and the laws agree; a round-off below, the generalized law misses the whole of
    the next (plastic) step. Both outcomes occur as the step is refined.
    """
    for level in (1, 2, 4, 8):
        steps, ends = _steps(_ELASTIC_UNLOAD, level)
        f_gen, u_gen = _generalized_path(steps)
        f_cls, u_cls = OBJ["Implicit"](steps)
        d_gen, _, cross_gen, _ = _reload_history(f_gen, u_gen, ends)
        d_cls, _, cross_cls, resumed_cls = _reload_history(f_cls, u_cls, ends)
        for increments, crossing in ((d_gen, cross_gen), (d_cls, cross_cls)):
            assert np.all(increments >= 0.0)
            assert np.all(increments[ends[0] + 1 : crossing] == 0.0)
        # The crossing step is the first plastic one, or the elastic step before it.
        assert resumed_cls in (cross_cls, cross_cls + 1)
        gap = (f_cls[-1] - f_cls[ends[0]]) - (f_gen[-1] - f_gen[ends[0]])
        plastic = resumed_cls
        bound = _rate(u_cls[plastic]) * (u_cls[plastic] - u_cls[plastic - 1])
        assert -1e-8 < gap <= 1.001 * bound
        assert abs(gap) < 1e-8 or gap == pytest.approx(bound, rel=1e-3)

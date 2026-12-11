"""The hand-written ``JohnsonCook`` is a key-renaming alias of the generated Johnson–Cook law.

The alias has no formula of its own: every getter, ``eval_components`` and
``eval_components_params`` give the owner's bits at virgin and flowed points, below, at and
above the reference rate, and across the thermal window (CPU, f64).
"""

import gc
import itertools
import warnings

import numpy as np
import pytest
import taichi as ti

from ticonstit import registry
from ticonstit.generated.plasticity.johnson_cook import JohnsonCook as Owner
from ticonstit.Stress_models.PlasticityModels import JohnsonCook as Alias

pytestmark = pytest.mark.taichi

_KEY_MAP = {"n": "n_JC", "C": "C_JC", "edot0": "edot_ref", "m": "m_JC"}
_ALIAS_SETS = (
    {
        "A": 90e6,
        "B": 292e6,
        "n": 0.31,
        "C": 0.025,
        "edot0": 1.0,
        "m": 1.09,
        "T_ref": 298.0,
        "T_melt": 1356.0,
    },
    {
        "A": 792e6,
        "B": 510e6,
        "n": 0.26,
        "C": 0.014,
        "edot0": 1e-3,
        "m": 1.03,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
    {
        "A": 400e6,
        "B": 0.0,
        "n": 0.0,
        "C": 0.0,
        "edot0": 5.0,
        "m": 0.5,
        "T_ref": 300.0,
        "T_melt": 900.0,
    },
)
_P = (-1e-9, 0.0, 1e-14, 1e-6, 1e-3, 0.05, 0.5)
_RATE_FACTORS = (-1e-3, 0.0, 1e-4, 0.5, 1.0, 2.0, 1e6)
_T_FRACTIONS = (-0.2, 0.0, 0.3, 0.999, 1.0, 1.4)
_SCALES = (1.0, 0.7)


def _owner_keys(alias_params):
    return {_KEY_MAP.get(k, k): v for k, v in alias_params.items()}


def _alias(params):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return Alias(params)


@pytest.fixture
def _ti_f64():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False)
    yield
    gc.collect()
    ti.reset()


def _evaluate(carrier, points):
    n = points.shape[0]
    pts = ti.Vector.field(4, ti.f64, shape=n)
    out = ti.Vector.field(24, ti.f64, shape=n)
    pts.from_numpy(points)
    row = carrier.default_params

    @ti.kernel
    def run():
        for i in range(n):
            p, rate, T, ys = pts[i][0], pts[i][1], pts[i][2], pts[i][3]
            a = carrier.eval_components(p, rate, T, ys)
            b = carrier.eval_components_params(p, rate, T, ys, row)
            g = (
                carrier.get_R(p, ys),
                carrier.get_H(rate),
                carrier.get_Q(T),
                carrier.get_dR(p, ys),
                carrier.get_dH(rate),
                carrier.get_dQ(T),
            )
            for k in ti.static(range(6)):
                out[i][k] = a[k]
                out[i][6 + k] = b[k]
                out[i][12 + k] = g[k]
            out[i][18] = a[0] * a[1] * a[2]

    run()
    return out.to_numpy()


def _grid(params):
    window = params["T_melt"] - params["T_ref"]
    rows = [
        (p, f * params["edot0"], params["T_ref"] + t * window, s)
        for p, f, t, s in itertools.product(_P, _RATE_FACTORS, _T_FRACTIONS, _SCALES)
    ]
    return np.array(rows, dtype=np.float64)


@pytest.mark.parametrize("params", _ALIAS_SETS)
def test_alias_gives_the_owner_bits(_ti_f64, params):
    alias = _alias(params)
    owner = Owner(_owner_keys(params))
    points = _grid(params)
    got = _evaluate(alias, points)
    want = _evaluate(owner, points)
    np.testing.assert_array_equal(got, want)
    # The palette path and the getters agree with eval_components.
    np.testing.assert_array_equal(want[:, 0:6], want[:, 6:12])


def test_rows_differ_only_in_key_names():
    params = _ALIAS_SETS[0]
    alias = _alias(params)
    owner = Owner(_owner_keys(params))
    assert tuple(_KEY_MAP.get(k, k) for k in Alias.PARAM_NAMES) == Owner.PARAM_NAMES
    assert alias.default_param_row.values == owner.default_param_row.values
    assert alias.default_param_row.as_dict() == params
    assert (alias.n, alias.C, alias.edot0, alias.m) == (
        params["n"],
        params["C"],
        params["edot0"],
        params["m"],
    )


def test_alias_warns_and_both_registry_names_resolve():
    with pytest.warns(DeprecationWarning, match="JohnsonCookGenerated"):
        Alias(_ALIAS_SETS[0])
    assert registry.get("plasticity", "JohnsonCook").cls is Alias
    assert registry.get("plasticity", "JohnsonCookGenerated").cls is Owner
    assert issubclass(Alias, Owner)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_owner_rejects_non_finite_parameters(bad):
    params = _owner_keys(_ALIAS_SETS[0])
    params["A"] = bad
    with pytest.raises((TypeError, ValueError)):
        Owner(params)


def test_errors_name_the_keys_of_the_class_used():
    params = dict(_ALIAS_SETS[0], edot0=0.0)
    with pytest.raises(ValueError, match=r"JohnsonCook requires edot0 > 0"):
        _alias(params)
    with pytest.raises(ValueError, match=r"JohnsonCookGenerated requires edot_ref > 0"):
        Owner(_owner_keys(params))

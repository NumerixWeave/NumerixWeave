"""Porosity stays in [0, ff] through the ``GTN_Uni`` return maps (issue #958).

A one-shot uniaxial-strain increment at high triaxiality used to converge onto an
inadmissible root: on the Implicit map the void shrank under tension and f went negative,
and the Rate_Tangent update overshot f below 0 under compression. Both maps now report
such an increment as not converged, and ``Stress_Update_substepped_elem`` integrates it
in sub-steps to a porosity in [0, ff].
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import LinearHardening, StressModelStub

_E, _NU = 2.0e11, 0.3
_SIG_Y0, _HARD = 2.5e8, 1.0e9
# Strain nucleation off, so f moves only by growth (1 - f) dEp.
_GTN = {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.0, "s_N": 0.1, "eps_N": 0.3}
_MAX_SUB, _CUT = 1024, 2


@pytest.fixture(scope="module")
def gtn_maps():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import GTN_Uni as gtn_module
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": _E, "nu": _NU, "rho": 7800.0}, ti_type=ti.f64)
    res = ti.field(ti.f64, shape=(2, 6))

    def _runner(flag):
        model = gtn_module.constitutive_model(
            StressModelStub(elastic, LinearHardening(_SIG_Y0, _HARD)),
            is_eng=2,
            GTN_Update_Flag=flag,
            Use_Is=False,
            do_rate=0,
            ti_type=ti.f64,
            **_GTN,
        )

        @ti.kernel
        def k(axial: ti.f64, f0: ti.f64):
            # Uniaxial strain from a stress-free state: dt = 1, so D is the strain increment.
            D = ti.Vector([axial, 0.0, 0.0, 0.0, 0.0, 0.0], dt=ti.f64)
            s0 = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dt=ti.f64)
            inp = model._make_input(D, s0, 0.0, f0, 300.0, 1.0)
            one = model.Stress_Update_elem(inp, 0)
            sub, n_used = model.Stress_Update_substepped_elem(inp, 0, _MAX_SUB, _CUT)
            for row, o in ti.static(enumerate((one, sub))):
                res[row, 0] = o.f
                res[row, 1] = o.dEp
                res[row, 2] = o.dEq
                res[row, 3] = o.peeq
                res[row, 4] = ti.cast(o.converged, ti.f64)
            res[1, 5] = ti.cast(n_used, ti.f64)

        def run(axial, f0):
            k(axial, f0)
            r = res.to_numpy()
            keys = ("f", "dEp", "dEq", "peeq", "converged")
            one = {key: float(r[0, i]) for i, key in enumerate(keys)}
            sub = {key: float(r[1, i]) for i, key in enumerate(keys)}
            sub["n_used"] = round(float(r[1, 5]))
            return one, sub

        return run

    return {"Implicit": _runner("Implicit"), "Rate_Tangent": _runner("Rate_Tangent")}


@pytest.mark.parametrize("axial", [5.0e-3, 1.0e-2, 2.0e-2, 4.0e-2])
def test_implicit_tension_accepts_only_the_admissible_root(gtn_maps, axial):
    """Tension at p/q ~ 2.5, where Newton can fall on a mirror root with f < 0 and dEp < 0.

    A step taken whole is on the admissible root or reported; the sub-steps reach that root.
    """
    f0 = 1.0e-4
    one, sub = gtn_maps["Implicit"](axial, f0)

    assert 0.0 <= one["f"] <= _GTN["ff"], one
    assert sub["converged"] == 1, sub
    assert sub["n_used"] == 1 or one["converged"] == 0, (one, sub)
    for state in (one, sub) if one["converged"] == 1 else (sub,):
        # Tension grows the void: dEp > 0, f > f0, and the matrix strain only increases.
        assert state["dEp"] > 0.0 and state["dEq"] > 0.0, state
        assert f0 < state["f"] < _GTN["ff"], state
        assert state["peeq"] > 0.0, state


def test_implicit_compression_compacts_to_non_negative_porosity(gtn_maps):
    """Strong compression closes the voids: f -> 0 from above, never below."""
    f0 = 2.0e-2
    one, sub = gtn_maps["Implicit"](-5.0e-2, f0)

    assert sub["converged"] == 1, sub
    for state in (one, sub) if one["converged"] == 1 else (sub,):
        assert 0.0 <= state["f"] < f0, state
        assert state["dEp"] < 0.0 and state["dEq"] > 0.0, state
        assert state["peeq"] > 0.0, state


def test_rate_tangent_compression_overshoot_is_rejected_and_substepped(gtn_maps):
    """One explicit compaction step of (1 - f0) dEp < -f0 used to return f = -4.4e-4."""
    f0 = 1.0e-4
    one, sub = gtn_maps["Rate_Tangent"](-1.0e-2, f0)

    assert one["converged"] == 0, one
    assert 0.0 <= one["f"] <= f0, one

    assert sub["converged"] == 1 and sub["n_used"] > 1, sub
    assert 0.0 <= sub["f"] < f0, sub


@pytest.mark.parametrize("flag", ["Implicit", "Rate_Tangent"])
@pytest.mark.parametrize(("axial", "f0"), [(1.0e-2, 2.0e-2), (-1.0e-2, 2.0e-2), (1.0e-2, 1.0e-3)])
def test_admissible_increment_is_accepted_whole(gtn_maps, flag, axial, f0):
    """An increment with an admissible root is not cut, and its porosity moves with sign(p)."""
    one, sub = gtn_maps[flag](axial, f0)

    assert one["converged"] == 1, one
    assert sub["n_used"] == 1, sub
    np.testing.assert_allclose(sub["f"], one["f"], rtol=1e-12, atol=0.0)
    if axial > 0.0:
        assert f0 < one["f"] < _GTN["ff"], one
    else:
        assert 0.0 <= one["f"] < f0, one

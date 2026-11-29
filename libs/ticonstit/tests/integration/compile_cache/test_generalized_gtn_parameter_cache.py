"""A material-card change on the generalized GTN route reuses the compiled kernel.

The behaviour built from a card runs its core in payload mode: the GTN row, the criterion
row, the hardening row and rate floor, the elastic matrix and the heating factor are read
from the fields of its palette. A new card is therefore a hit in Taichi's offline cache.
The probes are the residual/Jacobian block ``_eval_system`` (seconds to compile with
Hill48), the adiabatic heating step for ``QT``, and one full material-point update with
every value changed at once (minutes to compile). The negative control evaluates the same
block with the GTN row as a kernel constant and must compile a new kernel. Every case
compiles in a fresh ``tmp_path`` cache.
"""

from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.offline_cache import assert_offline_cache_hit

from ticonstit.Mat_Obj_builder import build_material

pytestmark = pytest.mark.slow

_GOLDENS = Path(__file__).resolve().parents[5] / "tests/oracles/data"
_DEFAULTS = {
    "sigma0": 300.0,
    "q1": 1.5,
    "hillF": 0.4,
    "E": 2.0e5,
    "QT": 0.9,
    "edot0": 1.0e-3,
    "A": 310.0,
    "coef_scale": 1.0,
    "exp_scale": 1.0,
}
_N = 8


def _yld_criterion(name, coef_scale, exp_scale):
    with np.load(_GOLDENS / f"{name.split('_')[0]}_goldens.npz", allow_pickle=False) as golden:
        exponent = float(golden["parameters"][0]) * exp_scale
        coefficients = tuple(coef_scale * float(v) for v in golden["source_coefficients"].flat)
    return {"model": name, "params": {"exponent": exponent, "coefficients": coefficients}}


def _card(values, *, criterion="hill48", law="voce", heating=True):
    """Explicit generalized GTN card; ``m > 0`` so ``edot0`` reaches the strength."""

    if criterion == "hill48":
        hill = (values["hillF"], 0.55, 0.5, 1.4, 1.6, 1.5)
        crit = {"model": "hill48", "params": dict(zip("FGHLMN", hill, strict=True))}
    else:
        crit = _yld_criterion(criterion, values["coef_scale"], values["exp_scale"])
    if law == "voce":
        kind = "VoceHardening"
        plastic = {
            "sigma0": values["sigma0"],
            "Q_inf": 150.0,
            "b": 8.0,
            "edot0": values["edot0"],
            "m": 0.02,
            "alpha": 1.0e-3,
            "T_ref": 293.0,
        }
    else:
        kind = "JohnsonCook"
        plastic = {
            "A": values["A"],
            "B": 240.0,
            "n": 0.35,
            "C": 0.025,
            "edot0": values["edot0"],
            "m": 1.05,
            "T_ref": 293.0,
            "T_melt": 1750.0,
        }
    card = {
        "id": 1,
        "type": kind,
        "Elastic": {"E": values["E"], "nu": 0.3, "rho": 7.8e-9},
        "Plastic": plastic,
        "GTN": {"q1": values["q1"], "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.0},
        "Criterion": crit,
        "Behaviour": {
            "model": "GeneralizedAnisotropicGTN",
            "options": {"mode": "explicit", "max_iter": 60, "rel_tol": 1e-12},
        },
    }
    if heating:
        card["Thermal"] = {"QT_factor": values["QT"], "specific_heat": 4.5e7}
    return card


def _values(change, value):
    values = dict(_DEFAULTS)
    if isinstance(change, tuple):
        values.update(dict(zip(change, value, strict=True)))
    else:
        values[change] = value
    return values


def _eval_system_kernel(change, *, criterion="hill48", law="voce", constant_row=False):
    """``_eval_system`` over 8 points with the gathered payload; ``change`` names the value."""

    def build_and_run(value):
        ft = ti.lang.impl.get_runtime().default_fp
        npdt = np.float32 if ft == ti.f32 else np.float64
        behaviour = build_material(
            _card(_values(change, value), criterion=criterion, law=law), ti_type=ft
        )
        core = behaviour.core
        z = ti.Vector.field(9, ft, shape=_N)
        trial = ti.Vector.field(6, ft, shape=_N)
        out = ti.field(ft, shape=_N)

        @ti.func
        def gtn_row(row):
            if ti.static(constant_row):
                return core.baked_row()
            else:
                return row

        @ti.kernel
        def evaluate():
            for i in range(_N):
                row, payload = behaviour.gather()
                ev = core._eval_system(
                    z[i],
                    trial[i],
                    0.01,
                    0.04,
                    300.0,
                    1.0e-3,
                    1,
                    1.0e30,
                    293.0,
                    1.0,
                    payload,
                    gtn_row(row),
                )
                out[i] = ev.R.sum() + ev.J.sum()

        rng = np.random.default_rng(0)
        zz = np.zeros((_N, 9))
        zz[:, :6] = rng.normal(0.0, 100.0, (_N, 6))
        zz[:, 6:] = (1.0e-4, 1.0e-3, 0.04)
        z.from_numpy(zz.astype(npdt))
        trial.from_numpy(rng.normal(0.0, 100.0, (_N, 6)).astype(npdt))
        evaluate()
        return out.to_numpy()

    return build_and_run


@pytest.mark.parametrize(
    ("change", "value_b", "law"),
    [
        ("sigma0", 320.0, "voce"),
        ("q1", 1.4, "voce"),
        ("hillF", 0.45, "voce"),
        ("edot0", 2.0e-3, "voce"),
        ("E", 2.1e5, "voce"),
        ("A", 330.0, "johnson_cook"),
    ],
)
def test_eval_system_card_change_reuses_the_kernel(tmp_path, change, value_b, law):
    a = _DEFAULTS[change]
    assert_offline_cache_hit(_eval_system_kernel(change, law=law), a, value_b, tmp_path)


@pytest.mark.parametrize(("change", "value_b"), [("sigma0", 320.0), ("E", 2.1e5), ("hillF", 0.45)])
def test_eval_system_card_change_reuses_the_kernel_in_f32(tmp_path, change, value_b):
    # f32: the narrowed field values must not fall back to rounded constants (lesson L441).
    a = _DEFAULTS[change]
    assert_offline_cache_hit(_eval_system_kernel(change), a, value_b, tmp_path, default_fp=ti.f32)


@pytest.mark.parametrize("criterion", ["yld2004_18p", "yld2011_27p"])
def test_eval_system_yld_coefficient_and_exponent_change_reuses_the_kernel(tmp_path, criterion):
    # One cold compile per criterion (the Yld Hessian is large): coefficients and exponent
    # change together, and the phase of each alone is pinned by the criterion-level tests.
    assert_offline_cache_hit(
        _eval_system_kernel(("coef_scale", "exp_scale"), criterion=criterion),
        (1.0, 1.0),
        (1.01, 0.9),
        tmp_path,
    )


def test_constant_gtn_row_recompiles_on_a_card_change(tmp_path):
    _a, _b, added = assert_offline_cache_hit(
        _eval_system_kernel("q1", constant_row=True), 1.5, 1.4, tmp_path, expect_hit=False
    )
    assert len(added) == 1, sorted(map(str, added))


def _heat_kernel():
    """The adiabatic temperature step of a converged plastic return, for ``QT``."""

    def build_and_run(qt):
        ft = ti.lang.impl.get_runtime().default_fp
        behaviour = build_material(_card(_values("QT", qt)), ti_type=ft)
        out = ti.field(ft, shape=())

        @ti.kernel
        def evaluate():
            _row, payload = behaviour.gather()
            state = behaviour.state_type(T=293.0, W=1.0, f=0.04)
            result = behaviour.result_type()
            result.mechanical.converged = 1
            result.mechanical.status = 1
            result.mechanical.W = 3.0
            result.mechanical.f = 0.05
            behaviour._heat(result, state, payload)
            out[None] = result.mechanical.T

        evaluate()
        return np.array([out[None]])

    return build_and_run


@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_heat_factor_change_reuses_the_kernel(tmp_path, dtype):
    out_a, out_b, _added = assert_offline_cache_hit(
        _heat_kernel(), 0.9, 0.8, tmp_path, default_fp=dtype
    )
    rtol = 1e-6 if dtype == ti.f32 else 1e-14
    # T = T_n + QT/(rho cp) (W - W_n)/(1 - f); rho cp = 7.8e-9 * 4.5e7.
    for qt, out in ((0.9, out_a), (0.8, out_b)):
        expected = 293.0 + qt / (7.8e-9 * 4.5e7) * 2.0 / 0.95
        np.testing.assert_allclose(out[0], expected, rtol=rtol)


def _update_kernel(change):
    """The full explicit material-point update of the behaviour, one plastic step."""

    def build_and_run(value):
        behaviour = build_material(_card(_values(change, value)), ti_type=ti.f64)
        out = ti.field(ti.f64, shape=8)

        @ti.kernel
        def evaluate():
            row, payload = behaviour.gather()
            state = behaviour.state_type(T=293.0, f=0.04)
            deps = ti.Vector([4.0e-3, -1.0e-3, 1.5e-3, 1.2e-3, 0.6e-3, -0.8e-3])
            result = behaviour.update(
                ti.Vector.zero(ti.f64, 6),
                deps,
                state,
                0.01,
                0.0,
                0.0,
                1.0,
                payload,
                row,
                ti.Matrix.identity(ti.f64, 3),
            )
            for k in ti.static(range(6)):
                out[k] = result.sigma_pre[k]
            out[6] = result.mechanical.T
            out[7] = ti.cast(result.mechanical.status, ti.f64)

        evaluate()
        return out.to_numpy()

    return build_and_run


def test_full_update_card_change_reuses_the_kernel(tmp_path):
    # Every value of the G2 list changes at once; a minutes-long cold compile, then a hit.
    keys = ("sigma0", "q1", "hillF", "E", "QT", "edot0")
    a = tuple(_DEFAULTS[k] for k in keys)
    b = (320.0, 1.4, 0.45, 2.1e5, 0.8, 2.0e-3)
    out_a, out_b, _added = assert_offline_cache_hit(_update_kernel(keys), a, b, tmp_path)
    assert out_a[7] == 1 and out_b[7] == 1  # both steps plastic
    assert out_a[6] > 293.0 and out_b[6] > 293.0  # both heated

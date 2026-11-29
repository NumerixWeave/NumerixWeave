"""A material-parameter change on the classical GTN palette path reuses the compiled kernel.

Taichi 1.7 keys its offline cache on a hash of the frontend IR, so a value compiled into a
kernel as a constant makes every new value a new kernel. A classical GTN built from a card
runs on the one-row palette path, where the GTN values, the isotropic elastic constants, the
heating values and the hardening row of a typed law are read from the row. Each test builds
the material twice in fresh Taichi runtimes sharing one cache directory, launches the same
element-level kernel with values A and then B, and checks that no cache file was added while
the output changed. A hardening law without a runtime row keeps its values in the kernel and
must add a file (the negative control).

Each run compiles the implicit or rate-tangent element tangent and the stress update; the
module uses its own cache directory, never the default one (lessons L404, L230).
"""

import gc
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

pytestmark = pytest.mark.slow

_N = 2  # points per launch; element e reads palette row group_ids[e]


def _cache_files(cache_dir):
    return {p.relative_to(cache_dir) for p in Path(cache_dir).rglob("*.tic")}


def _run_in_fresh_runtime(cache_dir, run):
    """``run()`` in a new CPU f64 runtime caching into ``cache_dir``; return its output and the
    cache files present after the runtime is torn down (Taichi writes the cache on reset)."""
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        offline_cache=True,
        offline_cache_file_path=str(cache_dir),
        log_level=ti.WARN,
    )
    try:
        out = run()
    finally:
        gc.collect()
        ti.reset()
    return out, _cache_files(cache_dir)


def assert_cache_reuse(cache_dir, run_a, run_b, *, expect_hit):
    """Launch ``run_a`` then ``run_b`` in fresh runtimes over one cache directory.

    ``expect_hit=True`` asserts that the second run added no ``*.tic`` file; ``False``
    asserts that it added at least one. Both cases assert that the outputs differ, so the
    changed value reached the kernel.
    """
    out_a, files_a = _run_in_fresh_runtime(cache_dir, run_a)
    assert files_a, "the first run wrote no cache file; the offline cache is not active"
    out_b, files_b = _run_in_fresh_runtime(cache_dir, run_b)
    added = files_b - files_a
    if expect_hit:
        assert not added, f"value change recompiled: {len(added)} new cache file(s)"
    else:
        assert added, "a value compiled into the kernel did not add a cache file"
    assert not np.array_equal(out_a, out_b), "the changed value did not reach the kernel"


def _card(flag, *, plastic=None, elastic=None, thermal=None, gtn=None):
    return {
        "id": "gtn",
        "type": "VoceHardening",
        "Elastic": {
            "E": 210.0e9,
            "nu": 0.3,
            "rho": 7800.0,
            "model": "isotropic",
            **(elastic or {}),
        },
        "Plastic": {
            "sigma0": 400.0e6,
            "Q_inf": 200.0e6,
            "b": 10.0,
            "m": 0.01,
            "edot0": 1.0,
            "alpha": 0.0,
            "T_ref": 293.0,
            **(plastic or {}),
        },
        "Thermal": {
            "thermal_expansion": 0.0,
            "specific_heat": 460.0,
            "QT_factor": 0.9,
            **(thermal or {}),
        },
        "GTN": {
            "q1": 1.5,
            "q2": 1.0,
            "fc": 0.15,
            "ff": 0.25,
            "f_N": 0.04,
            "update_flag": flag,
            **(gtn or {}),
        },
    }


def _launch(model, flag):
    """Element tangent and stress update of ``_N`` yielding points; returns them flattened.

    The start porosity 0.2 lies above ``fc``, so ``f*`` depends on ``fc``; the update heats
    by plastic work, so ``El_Temp`` depends on ``QT``.
    """
    model.set_param_group_index(_N)
    cep = ti.Matrix.field(6, 6, ti.f64, shape=_N)
    upd = ti.Vector.field(4, ti.f64, shape=_N)
    sig = ti.Vector.field(6, ti.f64, shape=_N)
    q_tr, p_tr = 4.2e8, 2.0e8
    s11 = q_tr / 1.5
    base = np.array([s11 + p_tr, -0.5 * s11 + p_tr, -0.5 * s11 + p_tr, 0.0, 0.0, 0.0])
    sig.from_numpy(np.stack([base, 1.01 * base]))
    D = ti.Vector([1.0, -0.5, -0.5, 0.0, 0.0, 0.0])

    @ti.kernel
    def run():
        for e in range(_N):
            if ti.static(flag == "implicit"):
                cep[e] = model.get_Cep_implicit_elem(D, sig[e], 0.01, 0.2, 300.0, 1.0e-3, e)
            else:
                cep[e] = model.get_Cep_rate_tangent_elem(D, sig[e], 0.01, 0.2, 300.0, 1.0e-3, e)
            inp = model._make_input(D, sig[e], 0.01, 0.2, 300.0, 1.0e-3)
            out = model.Stress_Update_elem(inp, e)
            upd[e] = ti.Vector([out.f, out.peeq, out.El_Temp, out.VM])

    run()
    return np.concatenate([cep.to_numpy().ravel(), upd.to_numpy().ravel()])


def _builder_run(flag, **card_overrides):
    def run():
        from ticonstit.Mat_Obj_builder import build_material_objects

        model = build_material_objects([_card(flag, **card_overrides)])["gtn"]
        return _launch(model, flag)

    return run


_FLAGS = ["implicit", "rate_tangent"]

# One value change per parameter kind: GTN (q1, fc), hardening (Voce sigma0), elastic (E),
# heating (QT_factor).
_CHANGES = {
    "q1": ({"gtn": {"q1": 1.5}}, {"gtn": {"q1": 1.3}}),
    "fc": ({"gtn": {"fc": 0.15}}, {"gtn": {"fc": 0.12}}),
    "sigma0": ({"plastic": {"sigma0": 400.0e6}}, {"plastic": {"sigma0": 380.0e6}}),
    "E": ({"elastic": {"E": 210.0e9}}, {"elastic": {"E": 200.0e9}}),
    "QT": ({"thermal": {"QT_factor": 0.9}}, {"thermal": {"QT_factor": 0.8}}),
}


@pytest.mark.parametrize("flag", _FLAGS)
@pytest.mark.parametrize("param", list(_CHANGES))
def test_value_change_is_a_cache_hit(tmp_path, param, flag):
    """A changed ``param`` reuses every compiled kernel of the material."""
    change_a, change_b = _CHANGES[param]
    assert_cache_reuse(
        tmp_path / "ticache",
        _builder_run(flag, **change_a),
        _builder_run(flag, **change_b),
        expect_hit=True,
    )


def _baked_hardening_run(flag, sig_y0):
    """A palette model whose hardening law has no runtime row (values stay in the kernel)."""

    def run():
        from _helpers.gtn_uni_material_point import LinearHardening, StressModelStub

        from ticonstit.GTN_Uni import GTNParamPalette, constitutive_model
        from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

        elastic = ElasticIsotropic({"E": 210.0e9, "nu": 0.3, "rho": 7800.0}, ti_type=ti.f64)
        model = constitutive_model(
            StressModelStub(elastic, LinearHardening(sig_y0, 1.0e9)),
            GTN_Update_Flag="Implicit" if flag == "implicit" else "Rate_Tangent",
            do_rate=0,
            param_palette=GTNParamPalette(
                [{"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25}], group_ids=[0]
            ),
        )
        assert not model._runtime_hardening
        return _launch(model, flag)

    return run


@pytest.mark.parametrize("flag", _FLAGS)
def test_baked_hardening_value_recompiles(tmp_path, flag):
    """Negative control: a hardening law without a runtime row adds a cache file per value."""
    assert_cache_reuse(
        tmp_path / "ticache",
        _baked_hardening_run(flag, 400.0e6),
        _baked_hardening_run(flag, 380.0e6),
        expect_hit=False,
    )

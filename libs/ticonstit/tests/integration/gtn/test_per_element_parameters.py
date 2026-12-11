"""Per-element parameter palettes and per-GP nucleation strengths in ``GTN_Uni``.

The update and the element-aware tangents (``get_Cep_*_elem``) must route the
element's / GP's parameters exactly as a scalar model built from them would,
in one compiled kernel, and leave the base path unchanged.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import LinearHardening, StressModelStub, stage

# Two GTN parameter groups (same law): q1/q2/fc/ff and nucleation all differ,
# so the groups integrate to different states.
_GROUP_A = {
    "q1": 1.5,
    "q2": 1.0,
    "fc": 0.15,
    "ff": 0.25,
    "f_N": 0.04,
    "s_N": 0.1,
    "eps_N": 0.3,
}
_GROUP_B = {
    "q1": 1.25,
    "q2": 0.9,
    "fc": 0.10,
    "ff": 0.30,
    "f_N": 0.08,
    "s_N": 0.12,
    "eps_N": 0.2,
}
_E, _NU = 2.0e11, 0.3
_SIG_Y0, _HARD = 2.5e8, 1.0e9
_OUT_KEYS = ("f", "p", "VM", "peeq", "dEp", "dEq")
# Palette route against a scalar construction of the same values: the row values are loaded at
# run time on one side and compiled in on the other, so results agree to round-off, not bitwise.
_PALETTE_ULP = 4


def _stress_model():
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": _E, "nu": _NU, "rho": 7800.0}, ti_type=ti.f64)
    return StressModelStub(elastic, LinearHardening(_SIG_Y0, _HARD))


def _scratch(n):
    """Two-point staging/output fields: stress, strain rate D, (peeq, f, T, dt), (fN_strain,
    fN_stress), outputs."""
    return {
        "inp_stress": ti.Vector.field(6, ti.f64, shape=(n,)),
        "inp_D": ti.Vector.field(6, ti.f64, shape=(n,)),
        "inp_scalars": ti.field(ti.f64, shape=(n, 4)),
        "inp_fn": ti.field(ti.f64, shape=(n, 2)),
        "out_fields": ti.field(ti.f64, shape=(n, 6)),
    }


def _build_update_kernel(model, scratch, *, elem=False, set_fn=False, n=2):
    """One compiled kernel integrating ``n`` points; ``elem`` uses the palette gather."""
    inp_stress = scratch["inp_stress"]
    inp_D = scratch["inp_D"]
    inp_scalars = scratch["inp_scalars"]
    inp_fn = scratch["inp_fn"]
    out_fields = scratch["out_fields"]

    @ti.func
    def _store(out, e):
        out_fields[e, 0] = out.f
        out_fields[e, 1] = out.p
        out_fields[e, 2] = out.VM
        out_fields[e, 3] = out.peeq
        out_fields[e, 4] = out.dEp
        out_fields[e, 5] = out.dEq

    @ti.kernel
    def run():
        for e in range(n):
            inp = model._make_input(
                inp_D[e],
                inp_stress[e],
                inp_scalars[e, 0],
                inp_scalars[e, 1],
                inp_scalars[e, 2],
                inp_scalars[e, 3],
            )
            if ti.static(set_fn):
                inp.f_N_strain = inp_fn[e, 0]
                inp.f_N_stress = inp_fn[e, 1]
            inp.tol_res = 1e-13
            inp.tol_inc = 1e-16
            inp.max_iter = 100
            inp.line_iter_max = 30
            if ti.static(elem):
                _store(model.Stress_Update_elem(inp, e), e)
            else:
                _store(model.Stress_Update(inp), e)

    return run


def _stage_trial(
    env, e, *, q_tr, p_tr, peeq0, f0, dt, fn_strain=0.0, fn_stress=0.0, T=300.0, start=None
):
    """Stage the trial stress ``stage(q_tr, p_tr)`` at D = 0, or with ``start`` reach it by a
    normal strain step from ``start`` times it (a start state inside the surface)."""
    trial = stage(q_tr, p_tr)
    D = np.zeros(6)
    if start is not None:
        lam = _E * _NU / ((1.0 + _NU) * (1.0 - 2.0 * _NU))
        mu = 0.5 * _E / (1.0 + _NU)
        C3 = lam * np.ones((3, 3)) + 2.0 * mu * np.eye(3)
        D[:3] = np.linalg.solve(C3, (1.0 - start) * trial[:3]) / dt
        trial = start * trial
    env["inp_stress"][e] = ti.Vector(trial.tolist())
    env["inp_D"][e] = ti.Vector(D.tolist())
    env["inp_scalars"][e, 0] = peeq0
    env["inp_scalars"][e, 1] = f0
    env["inp_scalars"][e, 2] = T
    env["inp_scalars"][e, 3] = dt
    env["inp_fn"][e, 0] = fn_strain
    env["inp_fn"][e, 1] = fn_stress


def _read_out(env, e):
    out = env["out_fields"].to_numpy()
    return dict(zip(_OUT_KEYS, out[e], strict=True))


# ===========================================================================
# Update: per-element parameter palette.
# ===========================================================================
@pytest.fixture(scope="module")
def palette_env(taichi_initialized, bit_identity_init_kwargs):
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu, **bit_identity_init_kwargs)

    from ticonstit import GTN_Uni as gtn_module

    sm = _stress_model()

    def _scalar_model(group):
        return gtn_module.constitutive_model(
            sm,
            is_eng=2,
            GTN_Update_Flag="Implicit",
            Use_Is=False,
            do_rate=0,
            ti_type=ti.f64,
            **group,
        )

    def _palette_model(groups, group_ids):
        return gtn_module.constitutive_model(
            sm,
            is_eng=2,
            GTN_Update_Flag="Implicit",
            Use_Is=False,
            do_rate=0,
            ti_type=ti.f64,
            param_palette=gtn_module.GTNParamPalette(groups, group_ids=group_ids),
        )

    scratch = _scratch(2)
    fillers = [dict(_GROUP_A) for _ in range(6)]
    kernels = {
        "scalar_A": _build_update_kernel(_scalar_model(_GROUP_A), scratch, n=1),
        "scalar_B": _build_update_kernel(_scalar_model(_GROUP_B), scratch, n=1),
        # element 0 -> group A, element 1 -> group B
        "palette2": _build_update_kernel(
            _palette_model([_GROUP_A, _GROUP_B], [0, 1]), scratch, elem=True
        ),
        "palette1_elem": _build_update_kernel(_palette_model([_GROUP_A], [0]), scratch, elem=True),
        # only A and B referenced; six filler groups
        "palette8": _build_update_kernel(
            _palette_model([_GROUP_A, _GROUP_B, *fillers], [0, 1]), scratch, elem=True
        ),
    }
    yield {"gtn_module": gtn_module, "kernels": kernels, "mu": sm.elastic.mu, **scratch}
    gc.collect()
    ti.reset()


class TestParameterPalette:
    def test_two_group_palette_integrates(self, palette_env):
        """One launch integrates element 0 with group A and element 1 with group B, as the scalar models do."""
        mu = palette_env["mu"]
        q_tr = 3.0 * mu * 4.0e-3
        trial = {"q_tr": q_tr, "p_tr": q_tr, "peeq0": 0.05, "f0": 0.18, "dt": 1.0}

        _stage_trial(palette_env, 0, **trial)
        _stage_trial(palette_env, 1, **trial)
        palette_env["kernels"]["palette2"]()
        pal0 = _read_out(palette_env, 0)
        pal1 = _read_out(palette_env, 1)

        _stage_trial(palette_env, 0, **trial)
        palette_env["kernels"]["scalar_A"]()
        ref_A = _read_out(palette_env, 0)
        _stage_trial(palette_env, 0, **trial)
        palette_env["kernels"]["scalar_B"]()
        ref_B = _read_out(palette_env, 0)

        assert pal0["f"] > trial["f0"] and pal1["f"] > trial["f0"], "elastic step"
        for k in _OUT_KEYS:
            assert pal0[k] == pytest.approx(ref_A[k], rel=1e-10, abs=1e-12), k
            assert pal1[k] == pytest.approx(ref_B[k], rel=1e-10, abs=1e-12), k
        assert abs(pal0["f"] - pal1["f"]) / max(abs(pal1["f"]), 1e-30) > 1e-3

    def test_single_group_palette_matches_scalar_to_round_off(self, palette_env):
        """A size-1 palette reproduces the scalar construction to round-off, elastic and plastic.

        The palette reads its values (elastic constants included) from the row, while the
        scalar model compiles them in as constants, so the compiler may fold and contract the
        two differently; the plastic cases differ by at most 1 ulp on arm64 CPU.
        """
        mu = palette_env["mu"]
        dq = 3.0 * mu * 4.0e-3
        cases = [
            {"q_tr": 3.0 * mu * 1.0e-4, "p_tr": 0.0, "peeq0": 0.0, "f0": 0.02, "dt": 1.0},
            {"q_tr": dq, "p_tr": dq, "peeq0": 0.05, "f0": 0.05, "dt": 1.0},
            {"q_tr": dq, "p_tr": 3.0 * dq, "peeq0": 0.05, "f0": 0.18, "dt": 1.0},
        ]
        for case in cases:
            _stage_trial(palette_env, 0, **case)
            palette_env["kernels"]["scalar_A"]()
            ref = _read_out(palette_env, 0)

            _stage_trial(palette_env, 0, **case)
            _stage_trial(palette_env, 1, **case)
            palette_env["kernels"]["palette1_elem"]()
            pal = _read_out(palette_env, 0)
            for k in _OUT_KEYS:
                ulps = np.testing.assert_array_max_ulp(
                    np.float64(pal[k]), np.float64(ref[k]), maxulp=_PALETTE_ULP
                )
                assert ulps <= _PALETTE_ULP, (case, k, ulps)

    def test_palette_gather_is_group_count_independent(self, palette_env):
        """An 8-group palette mapping elements to groups {A, B} matches the 2-group palette bitwise."""
        gtn_module = palette_env["gtn_module"]
        mu = palette_env["mu"]
        q_tr = 3.0 * mu * 4.0e-3
        trial = {"q_tr": q_tr, "p_tr": q_tr, "peeq0": 0.05, "f0": 0.18, "dt": 1.0}

        outs = {}
        for key in ("palette2", "palette8"):
            _stage_trial(palette_env, 0, **trial)
            _stage_trial(palette_env, 1, **trial)
            palette_env["kernels"][key]()
            outs[key] = (_read_out(palette_env, 0), _read_out(palette_env, 1))
        for e in (0, 1):
            for k in _OUT_KEYS:
                assert outs["palette8"][e][k] == outs["palette2"][e][k], (e, k)

        # Invalid palettes are rejected at construction.
        with pytest.raises(ValueError):
            gtn_module.GTNParamPalette([_GROUP_A, _GROUP_B], group_ids=[0, 2])
        with pytest.raises(ValueError):
            gtn_module.GTNParamPalette([{"q2": 1.0, "fc": 0.15, "ff": 0.25}], [0])
        with pytest.raises(ValueError):
            gtn_module.GTNParamPalette([_GROUP_A], group_ids=[0.5, 0.5])


# ===========================================================================
# Update: per-GP nucleation strength f_N (strain and stress mechanisms).
# ===========================================================================
_Q1, _Q2, _FC, _FF = 1.5, 1.0, 0.15, 0.25
_S_N, _EPS_N = 0.1, 0.3
_F_N_BAKED = 0.04
# Stress-mechanism Gaussian on the sigbar+p scale (Pa); the trial below reaches
# sigbar+p ~ 1.22e9, so B stays non-trivial.
_S_N_STRESS, _SIG_N_STRESS = 2.0e8, 1.2e9


@pytest.fixture(scope="module")
def pergp_env(taichi_initialized, bit_identity_init_kwargs):
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu, **bit_identity_init_kwargs)

    from ticonstit import GTN_Uni as gtn_module
    from ticonstit.GTN import NucleationBundle

    sm = _stress_model()

    def _model(
        *,
        nucleation=None,
        per_gp_strain=False,
        per_gp_stress=False,
        f_N=_F_N_BAKED,
        s_N=_S_N,
        sig_N=None,
        f_N_stress=None,
        s_N_stress=None,
        flag="Implicit",
    ):
        return gtn_module.constitutive_model(
            sm,
            is_eng=2,
            GTN_Update_Flag=flag,
            Use_Is=False,
            do_rate=0,
            ti_type=ti.f64,
            q1=_Q1,
            q2=_Q2,
            fc=_FC,
            ff=_FF,
            f_N=f_N,
            s_N=s_N,
            eps_N=_EPS_N,
            sig_N=sig_N,
            f_N_stress=f_N_stress,
            s_N_stress=s_N_stress,
            nucleation=nucleation,
            per_gp_f_N_strain=per_gp_strain,
            per_gp_f_N_stress=per_gp_stress,
        )

    def _stress_only(f_N):
        # Model and bundle share the stress law (f_N_stress, s_N_stress, sig_N): the
        # per-GP path reads its width and mean from the model scalars.
        return _model(
            nucleation=NucleationBundle.stress_only(
                f_N, _S_N_STRESS, _SIG_N_STRESS, ti_type=ti.f64
            ),
            sig_N=_SIG_N_STRESS,
            f_N_stress=f_N,
            s_N_stress=_S_N_STRESS,
        )

    pergp_stress = _model(
        nucleation=NucleationBundle.stress_only(
            _F_N_BAKED, _S_N_STRESS, _SIG_N_STRESS, ti_type=ti.f64
        ),
        per_gp_stress=True,
        sig_N=_SIG_N_STRESS,
        f_N_stress=_F_N_BAKED,
        s_N_stress=_S_N_STRESS,
    )
    baseline = _model()
    rt_baseline = _model(flag="Rate_Tangent")
    scratch = _scratch(2)

    def k(model, set_fn=False):
        return _build_update_kernel(model, scratch, set_fn=set_fn)

    kernels = {
        "baseline": k(baseline),
        "baseline_with_junk_fn": k(baseline, set_fn=True),
        "pergp_strain": k(_model(per_gp_strain=True), set_fn=True),
        "pergp_stress": k(pergp_stress, set_fn=True),
        "scalar_fn_high": k(_model(f_N=0.09)),
        "scalar_fn_low": k(_model(f_N=0.04)),
        "scalar_fn_zero": k(_model(f_N=0.0)),
        "scalar_stress_high": k(_stress_only(0.07)),
        "scalar_stress_zero": k(_stress_only(0.0)),
        "rt_baseline": k(rt_baseline),
        "rt_baseline_with_junk_fn": k(rt_baseline, set_fn=True),
        "rt_pergp_strain": k(_model(flag="Rate_Tangent", per_gp_strain=True), set_fn=True),
        "rt_scalar_fn_high": k(_model(flag="Rate_Tangent", f_N=0.09)),
        "rt_scalar_fn_low": k(_model(flag="Rate_Tangent", f_N=0.04)),
    }
    yield {"kernels": kernels, "mu": sm.elastic.mu, **scratch}
    gc.collect()
    ti.reset()


def _pergp_trial(mu):
    """Plastic trial in tension: strain growth and stress nucleation both active."""
    q_tr = 3.0 * mu * 4.0e-3
    return {"q_tr": q_tr, "p_tr": q_tr, "peeq0": 0.05, "f0": 0.10, "dt": 1.0}


def _run_pair(env, kernel, gp0, gp1):
    _stage_trial(env, 0, **gp0)
    _stage_trial(env, 1, **gp1)
    env["kernels"][kernel]()
    return _read_out(env, 0), _read_out(env, 1)


def _run_ref(env, kernel, trial):
    _stage_trial(env, 0, **trial)
    env["kernels"][kernel]()
    return _read_out(env, 0)


class TestPerGpNucleation:
    @pytest.mark.parametrize("prefix", ["", "rt_"], ids=["implicit", "rate_tangent"])
    def test_per_gp_fN_matches_baked_scalar(self, pergp_env, prefix):
        """Per-GP f_N_strain reproduces a model baked with that f_N bitwise, and scales nucleation."""
        tr = _pergp_trial(pergp_env["mu"])
        gp0, gp1 = _run_pair(
            pergp_env,
            prefix + "pergp_strain",
            {**tr, "fn_strain": 0.09},
            {**tr, "fn_strain": 0.04},
        )
        ref_high = _run_ref(pergp_env, prefix + "scalar_fn_high", tr)
        ref_low = _run_ref(pergp_env, prefix + "scalar_fn_low", tr)
        for k in _OUT_KEYS:
            assert gp0[k] == ref_high[k], k
            assert gp1[k] == ref_low[k], k
        assert gp0["f"] > gp1["f"] > tr["f0"]

    def test_per_gp_fN_zero_is_inert(self, pergp_env):
        """f_N_strain = 0 at a GP equals the strain-nucleation-off model bitwise."""
        tr = _pergp_trial(pergp_env["mu"])
        gp0, gp1 = _run_pair(
            pergp_env, "pergp_strain", {**tr, "fn_strain": 0.0}, {**tr, "fn_strain": 0.06}
        )
        ref_off = _run_ref(pergp_env, "scalar_fn_zero", tr)
        for k in _OUT_KEYS:
            assert gp0[k] == ref_off[k], k
        assert gp1["f"] > gp0["f"]

    def test_stress_mechanism_independent_of_strain(self, pergp_env):
        """Per-GP f_N_stress drives the stress channel; junk f_N_strain on a stress-only model is ignored.

        The trial is reached by a loading step so the driver sigma_bar + p rises above its
        start-of-step value and stress nucleation is not cut.
        """
        tr = {**_pergp_trial(pergp_env["mu"]), "start": 0.2}
        gp0, gp1 = _run_pair(
            pergp_env,
            "pergp_stress",
            {**tr, "fn_strain": 999.0, "fn_stress": 0.07},
            {**tr, "fn_strain": 999.0, "fn_stress": 0.0},
        )
        ref_high = _run_ref(pergp_env, "scalar_stress_high", tr)
        ref_zero = _run_ref(pergp_env, "scalar_stress_zero", tr)
        for k in _OUT_KEYS:
            assert gp0[k] == ref_high[k], k
            assert gp1[k] == ref_zero[k], k
        assert abs(gp0["f"] - gp1["f"]) / max(abs(gp1["f"]), 1e-30) > 1e-3

    @pytest.mark.parametrize("prefix", ["", "rt_"], ids=["implicit", "rate_tangent"])
    def test_base_path_ignores_per_gp_fields(self, pergp_env, prefix):
        """Without the opt-in, junk in inp.f_N_strain / inp.f_N_stress changes no output bit."""
        mu = pergp_env["mu"]
        dq = 3.0 * mu * 4.0e-3
        cases = [
            {"q_tr": 3.0 * mu * 1.0e-4, "p_tr": 0.0, "peeq0": 0.0, "f0": 0.02, "dt": 1.0},
            {"q_tr": dq, "p_tr": dq, "peeq0": 0.05, "f0": 0.10, "dt": 1.0},
            {"q_tr": dq, "p_tr": 3.0 * dq, "peeq0": 0.05, "f0": 0.18, "dt": 1.0},
        ]
        for case in cases:
            ref = _run_ref(pergp_env, prefix + "baseline", case)
            junk = _run_ref(
                pergp_env,
                prefix + "baseline_with_junk_fn",
                {**case, "fn_strain": 12345.6, "fn_stress": -987.0},
            )
            for k in _OUT_KEYS:
                assert junk[k] == ref[k], (case, k)


# ===========================================================================
# Element-aware tangents get_Cep_{implicit,rate_tangent,rate_tangent_continuum}_elem.
# ===========================================================================
_PEEQ0, _F0, _TEMP, _DT, _THETA = 0.0, 0.02, 300.0, 1.0e-3, 1.0
_TANGENT_GROUP_A = dict(_GROUP_A)
_TANGENT_GROUP_B = dict(_GROUP_B)

# Yielded trial states (q_tr, p_tr) for both groups, with hydrostatic content.
_STATES = {
    "uniaxialish": (3.2e8, 1.0e8),
    "tri": (3.0e8, 1.4e8),
}


def _fd_tangent(C, run_step, sigma_n, h=1.0e-7):
    """Central difference perturbing the trial by +-h C e_j (D = 0).

    This also moves the start-of-step p_n, so it is valid only while the stress
    nucleation driver B is zero, as on the strain-nucleation paths here.
    """
    FD = np.zeros((6, 6), dtype=np.float64)
    for j in range(6):
        ej = np.zeros(6)
        ej[j] = h
        dsig = C @ ej
        FD[:, j] = (run_step(sigma_n + dsig) - run_step(sigma_n - dsig)) / (2.0 * h)
    return FD


def _tangent_scratch():
    return {
        "sig": ti.Vector.field(6, ti.f64, shape=()),
        "cep": ti.Matrix.field(6, 6, ti.f64, shape=()),
        "cmat": ti.Matrix.field(6, 6, ti.f64, shape=()),
        "out_stress": ti.Vector.field(6, ti.f64, shape=()),
    }


def _tangent_helpers(scratch, model_for_C):
    sig, cep, cmat, out_stress = (scratch[k] for k in ("sig", "cep", "cmat", "out_stress"))

    @ti.kernel
    def k_cmat():
        cmat[None] = model_for_C.StressModel.elastic.get_Lmat(model_for_C.is_eng)

    k_cmat()

    def eval_cep(kern, sigma):
        sig[None] = ti.Vector(sigma.tolist())
        kern()
        return cep[None].to_numpy().astype(np.float64)

    def run_step(kern):
        def _run(sigma):
            sig[None] = ti.Vector(sigma.tolist())
            kern()
            return out_stress[None].to_numpy().astype(np.float64)

        return _run

    return cmat[None].to_numpy().astype(np.float64), eval_cep, run_step


@pytest.fixture(scope="module")
def palette_tangent_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import GTN_Uni as gtn_module

    sm = _stress_model()

    def _build(flag, group=None, palette=None):
        kw = {"param_palette": palette} if palette is not None else group
        return gtn_module.constitutive_model(
            sm,
            is_eng=2,
            GTN_Update_Flag=flag,
            Use_Is=False,
            do_rate=0,
            ti_type=ti.f64,
            **kw,
        )

    def _palette(flag):
        groups = [_TANGENT_GROUP_A, _TANGENT_GROUP_B]
        return _build(flag, palette=gtn_module.GTNParamPalette(groups, group_ids=[0, 1]))

    imp_A = _build("Implicit", _TANGENT_GROUP_A)
    imp_B = _build("Implicit", _TANGENT_GROUP_B)
    imp_pal = _palette("Implicit")
    rt_A = _build("Rate_Tangent", _TANGENT_GROUP_A)
    rt_B = _build("Rate_Tangent", _TANGENT_GROUP_B)
    rt_pal = _palette("Rate_Tangent")

    scratch = _tangent_scratch()
    sig, cep, out_stress = scratch["sig"], scratch["cep"], scratch["out_stress"]
    zeroD = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Exact (symmetrize=False) algorithmic tangents; the continuum operator is
    # not FD-matchable to the step and is compared symmetrized. Element 1 = group B.
    @ti.kernel
    def k_imp_elemB():
        cep[None] = imp_pal.get_Cep_implicit_elem(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 1, 0.0, 0.0, 0.0, 0.0, 1.0, False
        )

    @ti.kernel
    def k_imp_scalarB():
        cep[None] = imp_B.get_Cep_implicit(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0.0, 0.0, 1.0, False
        )

    @ti.kernel
    def k_imp_scalarA():
        cep[None] = imp_A.get_Cep_implicit(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0.0, 0.0, 1.0, False
        )

    @ti.kernel
    def k_rt_elemB():
        cep[None] = rt_pal.get_Cep_rate_tangent_elem(
            zeroD,
            sig[None],
            _PEEQ0,
            _F0,
            _TEMP,
            _DT,
            1,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            False,
            _THETA,
            1,
        )

    @ti.kernel
    def k_rt_scalarB():
        cep[None] = rt_B.get_Cep_rate_tangent(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0.0, 0.0, 1.0, False, _THETA, 1
        )

    @ti.kernel
    def k_rt_scalarA():
        cep[None] = rt_A.get_Cep_rate_tangent(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0.0, 0.0, 1.0, False, _THETA, 1
        )

    @ti.kernel
    def k_cont_elemB():
        cep[None] = rt_pal.get_Cep_rate_tangent_continuum_elem(
            zeroD,
            sig[None],
            _PEEQ0,
            _F0,
            _TEMP,
            _DT,
            1,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            True,
            _THETA,
            1,
        )

    @ti.kernel
    def k_cont_scalarB():
        cep[None] = rt_B.get_Cep_rate_tangent_continuum(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0.0, 0.0, 1.0, True, _THETA, 1
        )

    @ti.kernel
    def k_step_imp_elemB():
        inp = imp_pal._make_input(zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT)
        inp.tol_res = 1e-13
        inp.tol_inc = 1e-16
        inp.max_iter = 100
        inp.line_iter_max = 30
        out_stress[None] = imp_pal.Stress_Update_elem(inp, 1).stress

    @ti.kernel
    def k_step_rt_elemB():
        inp = rt_pal._make_input(zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT)
        inp.theta = _THETA
        inp.isnuc = 1
        inp.tol_res = 1e-13
        out_stress[None] = rt_pal.Stress_Update_elem(inp, 1).stress

    C_np, eval_cep, run_step = _tangent_helpers(scratch, imp_A)
    yield {
        "C": C_np,
        "kerns": {
            "imp_elemB": k_imp_elemB,
            "imp_scalarB": k_imp_scalarB,
            "imp_scalarA": k_imp_scalarA,
            "rt_elemB": k_rt_elemB,
            "rt_scalarB": k_rt_scalarB,
            "rt_scalarA": k_rt_scalarA,
            "cont_elemB": k_cont_elemB,
            "cont_scalarB": k_cont_scalarB,
        },
        "eval_cep": eval_cep,
        "step_imp_elemB": run_step(k_step_imp_elemB),
        "step_rt_elemB": run_step(k_step_rt_elemB),
    }
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("state", list(_STATES))
@pytest.mark.parametrize(
    "elem_k,scalar_k",
    [
        ("imp_elemB", "imp_scalarB"),
        ("rt_elemB", "rt_scalarB"),
        ("cont_elemB", "cont_scalarB"),
    ],
)
def test_elem_tangent_equals_scalar_group_b(palette_tangent_env, elem_k, scalar_k, state):
    """``get_Cep_*_elem(palette, elem=1)`` equals the tangent of a scalar group-B model."""
    env = palette_tangent_env
    sigma = stage(*_STATES[state])
    cep_elem = env["eval_cep"](env["kerns"][elem_k], sigma)
    cep_scalar = env["eval_cep"](env["kerns"][scalar_k], sigma)
    np.testing.assert_allclose(cep_elem, cep_scalar, rtol=1e-12, atol=1e-6)


@pytest.mark.parametrize("state", list(_STATES))
@pytest.mark.parametrize(
    "elemB_k,scalarA_k", [("imp_elemB", "imp_scalarA"), ("rt_elemB", "rt_scalarA")]
)
def test_elem_tangent_differs_from_group_a(palette_tangent_env, elemB_k, scalarA_k, state):
    """The group-B element tangent differs from the group-A one, so the routing is observable."""
    env = palette_tangent_env
    sigma = stage(*_STATES[state])
    cep_B = env["eval_cep"](env["kerns"][elemB_k], sigma)
    cep_A = env["eval_cep"](env["kerns"][scalarA_k], sigma)
    rel = np.linalg.norm(cep_B - cep_A) / np.linalg.norm(cep_A)
    assert rel > 1e-3, f"{state}: group-B tangent ~ group-A ({rel:.2e})"


@pytest.mark.parametrize("state", list(_STATES))
@pytest.mark.parametrize(
    "elem_k,step_key",
    [("imp_elemB", "step_imp_elemB"), ("rt_elemB", "step_rt_elemB")],
)
def test_elem_tangent_fd_matches_step(palette_tangent_env, elem_k, step_key, state):
    """The exact element tangent matches the FD of the executed per-element step."""
    env = palette_tangent_env
    sigma = stage(*_STATES[state])
    Cep = env["eval_cep"](env["kerns"][elem_k], sigma)
    C = env["C"]
    assert np.linalg.norm(Cep - C) / np.linalg.norm(C) > 1e-3, f"{state}: not plastic"
    FD = _fd_tangent(C, env[step_key], sigma)
    np.testing.assert_allclose(Cep, FD, rtol=1e-6, atol=1e-3 * np.abs(FD).max())


# The per-GP strain value; eps_N = 0.05 near peeq0 = 0 keeps the strain Gaussian active.
_FN_HI = 0.09


@pytest.fixture(scope="module")
def pergp_tangent_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import GTN_Uni as gtn_module

    sm = _stress_model()

    def _model(*, flag, per_gp_strain=False, f_N=0.04):
        return gtn_module.constitutive_model(
            sm,
            is_eng=2,
            GTN_Update_Flag=flag,
            Use_Is=False,
            do_rate=0,
            ti_type=ti.f64,
            q1=1.5,
            q2=1.0,
            fc=0.15,
            ff=0.25,
            f_N=f_N,
            s_N=0.1,
            eps_N=0.05,
            per_gp_f_N_strain=per_gp_strain,
        )

    imp_pergp = _model(flag="Implicit", per_gp_strain=True)
    imp_scalar_hi = _model(flag="Implicit", f_N=_FN_HI)
    imp_scalar_zero = _model(flag="Implicit", f_N=0.0)
    rt_pergp = _model(flag="Rate_Tangent", per_gp_strain=True)
    rt_scalar_hi = _model(flag="Rate_Tangent", f_N=_FN_HI)

    scratch = _tangent_scratch()
    sig, cep, out_stress = scratch["sig"], scratch["cep"], scratch["out_stress"]
    zeroD = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    @ti.kernel
    def k_imp_pergp_hi():
        cep[None] = imp_pergp.get_Cep_implicit_elem(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0, _FN_HI, 0.0, 0.0, 0.0, 1.0, False
        )

    @ti.kernel
    def k_imp_pergp_zero():
        cep[None] = imp_pergp.get_Cep_implicit_elem(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0, 0.0, 0.0, 0.0, 0.0, 1.0, False
        )

    @ti.kernel
    def k_imp_scalar_hi():
        cep[None] = imp_scalar_hi.get_Cep_implicit(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0.0, 0.0, 1.0, False
        )

    @ti.kernel
    def k_imp_scalar_zero():
        cep[None] = imp_scalar_zero.get_Cep_implicit(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0.0, 0.0, 1.0, False
        )

    @ti.kernel
    def k_rt_pergp_hi():
        cep[None] = rt_pergp.get_Cep_rate_tangent_elem(
            zeroD,
            sig[None],
            _PEEQ0,
            _F0,
            _TEMP,
            _DT,
            0,
            _FN_HI,
            0.0,
            0.0,
            0.0,
            1.0,
            False,
            _THETA,
            1,
        )

    @ti.kernel
    def k_rt_scalar_hi():
        cep[None] = rt_scalar_hi.get_Cep_rate_tangent(
            zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT, 0.0, 0.0, 1.0, False, _THETA, 1
        )

    @ti.kernel
    def k_step_imp_pergp_hi():
        inp = imp_pergp._make_input(zeroD, sig[None], _PEEQ0, _F0, _TEMP, _DT)
        inp.f_N_strain = _FN_HI
        inp.tol_res = 1e-13
        inp.tol_inc = 1e-16
        inp.max_iter = 100
        inp.line_iter_max = 30
        out_stress[None] = imp_pergp.Stress_Update(inp).stress

    C_np, eval_cep, run_step = _tangent_helpers(scratch, imp_pergp)
    yield {
        "C": C_np,
        "eval_cep": eval_cep,
        "kerns": {
            "imp_pergp_hi": k_imp_pergp_hi,
            "imp_pergp_zero": k_imp_pergp_zero,
            "imp_scalar_hi": k_imp_scalar_hi,
            "imp_scalar_zero": k_imp_scalar_zero,
            "rt_pergp_hi": k_rt_pergp_hi,
            "rt_scalar_hi": k_rt_scalar_hi,
        },
        "step_imp_pergp_hi": run_step(k_step_imp_pergp_hi),
    }
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("state", list(_STATES))
@pytest.mark.parametrize(
    "pergp_k,scalar_k",
    [("imp_pergp_hi", "imp_scalar_hi"), ("rt_pergp_hi", "rt_scalar_hi")],
)
def test_pergp_tangent_equals_baked_scalar(pergp_tangent_env, pergp_k, scalar_k, state):
    """The tangent at per-GP f_N_strain equals that of a model baked with the same f_N."""
    env = pergp_tangent_env
    sigma = stage(*_STATES[state])
    cep_pergp = env["eval_cep"](env["kerns"][pergp_k], sigma)
    cep_scalar = env["eval_cep"](env["kerns"][scalar_k], sigma)
    np.testing.assert_allclose(cep_pergp, cep_scalar, rtol=1e-12, atol=1e-6)


@pytest.mark.parametrize("state", list(_STATES))
def test_pergp_tangent_fd_matches_step(pergp_tangent_env, state):
    env = pergp_tangent_env
    sigma = stage(*_STATES[state])
    Cep = env["eval_cep"](env["kerns"]["imp_pergp_hi"], sigma)
    C = env["C"]
    assert np.linalg.norm(Cep - C) / np.linalg.norm(C) > 1e-3, f"{state}: not plastic"
    FD = _fd_tangent(C, env["step_imp_pergp_hi"], sigma)
    np.testing.assert_allclose(Cep, FD, rtol=1e-6, atol=1e-3 * np.abs(FD).max())


@pytest.mark.parametrize("state", list(_STATES))
def test_pergp_fn_drives_tangent(pergp_tangent_env, state):
    """f_N_strain = _FN_HI and 0 give different tangents; the 0 one equals the baked f_N = 0 tangent."""
    env = pergp_tangent_env
    sigma = stage(*_STATES[state])
    cep_hi = env["eval_cep"](env["kerns"]["imp_pergp_hi"], sigma)
    cep_zero = env["eval_cep"](env["kerns"]["imp_pergp_zero"], sigma)
    cep_scalar_zero = env["eval_cep"](env["kerns"]["imp_scalar_zero"], sigma)
    rel = np.linalg.norm(cep_hi - cep_zero) / np.linalg.norm(cep_zero)
    assert rel > 1e-4, f"{state}: per-GP f_N inert ({rel:.2e})"
    np.testing.assert_allclose(cep_zero, cep_scalar_zero, rtol=1e-12, atol=1e-6)

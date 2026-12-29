"""Local substepping of the ``GTN_Uni`` implicit return (``Stress_Update_substepped_elem``).

An increment can fail whole and converge when split; the
wrapper splits the time step (keeping the strain rate D), so a rate-dependent
matrix sees the correct edot, and its diagnostics stay valid on exhaustion. The tests make a
step hard by an iteration budget one short of what it needs whole (``hard_budget``), with a
potential of a type for which the return has no search that would finish the step instead.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_uni_material_point import LinearHardening, StressModelStub

_E, _NU = 2.0e11, 0.3
_SIG_Y0, _HARD = 2.5e8, 1.0e9
_F0, _DT = 0.02, 1.0e-3
_M, _E0 = 0.05, 1.0  # _RateHard viscous exponent / reference rate
_GTN = {
    "q1": 1.5,
    "q2": 1.0,
    "fc": 0.15,
    "ff": 0.25,
    "f_N": 0.04,
    "s_N": 0.1,
    "eps_N": 0.3,
}


def _R(peeq):
    """Rate-independent matrix surface R(ε̄_M) = σ_y0 + H·ε̄_M."""
    return _SIG_Y0 + _HARD * peeq


def _Hrate(edot):
    """Viscous factor H(ε̄̇_M) = (1 + ε̄̇_M/e0)^m ; H(0) = 1."""
    return (1.0 + max(edot, 0.0) / _E0) ** _M


def _vm(s):
    """von Mises of a Voigt-6 stress (xx,yy,zz,xy,xz,yz): √(3/2 · dev:dev)."""
    p = (s[0] + s[1] + s[2]) / 3.0
    d = np.array([s[0] - p, s[1] - p, s[2] - p, s[3], s[4], s[5]], float)
    return np.sqrt(
        1.5 * (d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + 2.0 * (d[3] ** 2 + d[4] ** 2 + d[5] ** 2))
    )


@ti.data_oriented
class _RateHard:
    """Rate-ACTIVE matrix: σ̄ = R(ε̄_M)·H(ε̄̇_M), H(edot) = (1 + edot/e0)^m (m > 0 ⇒
    a non-zero ``drate`` slot), so ``dt`` (via edot = Δλ/dt) enters the return."""

    def __init__(self, sy0, H, m=0.05, e0=1.0, ti_type=ti.f64):
        self.float_ti = ti_type
        self.sig_y0 = float(sy0)
        self.H = float(H)
        self.m = float(m)
        self.e0 = float(e0)

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale=1.0):
        sy0 = ti.cast(self.sig_y0, self.float_ti)
        h = ti.cast(self.H, self.float_ti)
        m = ti.cast(self.m, self.float_ti)
        e0 = ti.cast(self.e0, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        z = ti.cast(0.0, self.float_ti)
        R = sy0 + h * peeq
        base = one + ti.max(edot, z) / e0
        Hf = base**m
        dH = (m / e0) * base ** (m - one)
        # (R, rate, thermal, dR, drate, dthermal): sigma_bar = R rate thermal and
        # d sigma_bar/d edot = R drate thermal, the contract GTN_Uni reads.
        return yield_scale * R, Hf, one, yield_scale * h, dH, z


@pytest.fixture(scope="module")
def gtn_env(taichi_initialized, bit_identity_init_kwargs):
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu, **bit_identity_init_kwargs)

    from ticonstit import GTN_Uni as gtn_module
    from ticonstit.GTN import FStarTvergaard, GursonTvergaardNeedleman
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": _E, "nu": _NU, "rho": 7800.0}, ti_type=ti.f64)

    class _OwnPotential(GursonTvergaardNeedleman):
        """The same potential; the return searches for a state with the library's type only."""

    def _model(rate):
        plastic = _RateHard(_SIG_Y0, _HARD) if rate else LinearHardening(_SIG_Y0, _HARD)
        return gtn_module.constitutive_model(
            StressModelStub(elastic, plastic),
            is_eng=2,
            GTN_Update_Flag="Implicit",
            Use_Is=False,
            do_rate=1 if rate else 0,
            ti_type=ti.f64,
            porous_potential=_OwnPotential(
                FStarTvergaard(_GTN["q1"], _GTN["fc"], _GTN["ff"]), _GTN["q1"], _GTN["q2"]
            ),
            **_GTN,
        )

    m0 = _model(False)  # rate-independent matrix
    m1 = _model(True)  # rate-active matrix

    Df = ti.Vector.field(6, ti.f64, shape=())
    sigf = ti.Vector.field(6, ti.f64, shape=())
    st = ti.Vector.field(6, ti.f64, shape=())
    pq = ti.field(ti.f64, shape=())
    fld = ti.field(ti.f64, shape=())
    tp = ti.field(ti.f64, shape=())
    Ds = ti.Vector.field(6, ti.f64, shape=())
    out = ti.Vector.field(6, ti.f64, shape=())
    pq0 = ti.field(ti.f64, shape=())  # start-of-step peeq for the substep kernel
    sc = ti.field(ti.f64, shape=9)

    # Compile-once kernels (allocated up front, arm64 place-SNodes rule).
    def _make_kernels(model):
        @ti.kernel
        def k_whole(max_iter: ti.i32):
            inp = model._make_input(Df[None], sigf[None], 0.0, _F0, 300.0, _DT)
            inp.tol_res = 1e-9
            inp.tol_inc = 1e-11
            inp.max_iter = max_iter
            inp.line_iter_max = 50
            inp.isnuc = 1
            o = model.Stress_Update_elem(inp, 0)
            out[None] = o.stress
            sc[0] = ti.cast(o.converged, ti.f64)

        @ti.kernel
        def k_sub(ms: ti.i32, cut: ti.i32, max_iter: ti.i32):
            inp = model._make_input(Df[None], sigf[None], pq0[None], _F0, 300.0, _DT)
            inp.tol_res = 1e-9
            inp.tol_inc = 1e-11
            inp.max_iter = max_iter
            inp.line_iter_max = 50
            inp.isnuc = 1
            o, n = model.Stress_Update_substepped_elem(inp, 0, ms, cut)
            out[None] = o.stress
            sc[0] = ti.cast(o.converged, ti.f64)
            sc[1] = ti.cast(n, ti.f64)
            sc[2] = o.peeq
            sc[3] = o.f
            # output-contract diagnostics (always valid): SNUC uses σ̄ + p, the
            # element-deletion detector uses f*; edot is the whole-step rate.
            sc[4] = o.sigbar
            sc[5] = o.p
            sc[6] = o.VM
            sc[7] = o.fstar
            sc[8] = o.edot

        @ti.kernel
        def k_one(dt: ti.f64):  # one Stress_Update_elem from the threaded state
            inp = model._make_input(Ds[None], st[None], pq[None], fld[None], tp[None], dt)
            inp.tol_res = 1e-9
            inp.tol_inc = 1e-11
            inp.max_iter = 100
            inp.line_iter_max = 50
            inp.isnuc = 1
            o = model.Stress_Update_elem(inp, 0)
            st[None] = o.stress
            pq[None] = o.peeq
            fld[None] = o.f
            tp[None] = o.El_Temp
            sc[0] = ti.cast(o.converged, ti.f64)

        return k_whole, k_sub, k_one

    kern = {"m0": _make_kernels(m0), "m1": _make_kernels(m1)}

    def _axialD(axial):
        d = np.zeros(6)
        d[0] = axial / _DT  # increment applied is D·dt; here D=Δε/dt (== Δε at dt=1)
        return d

    def run_whole(which, axial, max_iter=100):
        k_whole = kern[which][0]
        Df.from_numpy(_axialD(axial))
        sigf.from_numpy(np.zeros(6))
        k_whole(max_iter)
        return bool(sc[0] > 0.5), out.to_numpy().copy()

    def run_sub(
        which, axial, max_substeps=32, cut=2, start_stress=None, start_peeq=0.0, max_iter=100
    ):
        k_sub = kern[which][1]
        Df.from_numpy(_axialD(axial))
        sigf.from_numpy(np.zeros(6) if start_stress is None else np.asarray(start_stress, float))
        pq0[None] = float(start_peeq)
        k_sub(int(max_substeps), int(cut), max_iter)
        return {
            "converged": bool(sc[0] > 0.5),
            "n_used": round(float(sc[1])),
            "stress": out.to_numpy().copy(),
            "peeq": float(sc[2]),
            "f": float(sc[3]),
            "sigbar": float(sc[4]),
            "p": float(sc[5]),
            "VM": float(sc[6]),
            "fstar": float(sc[7]),
            "edot": float(sc[8]),
        }

    def run_manual(which, axial, k, mode):
        """k sequential steps: 'rc' keeps D with dt/k, 'passthru' uses D/k with the full dt."""
        k_one = kern[which][2]
        st.from_numpy(np.zeros(6))
        pq[None] = 0.0
        fld[None] = _F0
        tp[None] = 300.0
        d_full = _axialD(axial)
        all_ok = True
        for _ in range(k):
            if mode == "rc":
                Ds.from_numpy(d_full)
                dtx = _DT / k
            else:
                Ds.from_numpy(d_full / k)
                dtx = _DT
            k_one(dtx)
            all_ok = all_ok and bool(sc[0] > 0.5)
        return all_ok, st.to_numpy().copy()

    def hard_budget(which, axial, **start):
        """Largest iteration budget, up to 100, with which the whole step does not converge."""
        for max_iter in range(100, 0, -1):
            if not run_sub(which, axial, max_substeps=1, max_iter=max_iter, **start)["converged"]:
                return max_iter
        raise AssertionError("the step converges with a single iteration")

    return {
        "run_whole": run_whole,
        "run_sub": run_sub,
        "run_manual": run_manual,
        "hard_budget": hard_budget,
    }


class TestGTNSubstepping:
    def test_easy_step_no_unnecessary_split(self, gtn_env):
        """A step that converges whole uses one substep."""
        r = gtn_env["run_sub"]("m0", 0.05)
        assert r["converged"] is True
        assert r["n_used"] == 1

    def test_hard_step_rescued_by_substepping(self, gtn_env):
        """A 12 % axial step that its iteration budget cannot return whole converges when split."""
        budget = gtn_env["hard_budget"]("m0", 0.12)
        whole_conv, _ = gtn_env["run_whole"]("m0", 0.12, budget)
        assert whole_conv is False
        r = gtn_env["run_sub"]("m0", 0.12, max_iter=budget)
        assert r["converged"] is True
        assert r["n_used"] > 1  # rescued by subdivision

    def test_rate_consistent_dt_split(self, gtn_env):
        """Rate-dependent matrix: equals the (D, dt/n) sequence and differs from (D/n, dt).

        Bitwise on arm64. The substepped return and the manual sequence are separate kernels,
        and CUDA contracts their multiply-adds differently (about 22 ulps of the largest
        entry measured), so elsewhere the match allows 64 ulps of max|reference|.
        """
        r = gtn_env["run_sub"]("m1", 0.15, max_iter=gtn_env["hard_budget"]("m1", 0.15))
        assert r["converged"] is True
        assert r["n_used"] > 1
        ok_rc, manual_rc = gtn_env["run_manual"]("m1", 0.15, r["n_used"], "rc")
        ok_pt, manual_pt = gtn_env["run_manual"]("m1", 0.15, r["n_used"], "passthru")
        assert ok_rc and ok_pt
        # rate-consistent reference: exact match on arm64, 64 ulps elsewhere.
        if ti.lang.impl.current_cfg().arch == ti.arm64:
            np.testing.assert_array_equal(r["stress"], manual_rc)
        else:
            tol = 64.0 * np.spacing(float(np.max(np.abs(manual_rc))))
            np.testing.assert_allclose(r["stress"], manual_rc, rtol=0.0, atol=tol)
        # dt-passthrough reference: materially different (would be the wrong stress).
        assert np.max(np.abs(r["stress"] - manual_pt)) > 1.0e6  # > 1 MPa off

    def test_do_rate0_dt_split_is_inert(self, gtn_env):
        """Rate-independent matrix: (D, dt/n) and (D/n, dt) sequences agree with the substepped result.

        The two manual sequences run the same kernel on increments that differ only by a
        power-of-two scaling of D against dt, so they agree bitwise. The substepped return is
        a different kernel: under fast math LLVM reassociates and
        contracts its inlined copy of the return map differently from the single-step kernel
        once Taichi's CFG pass no longer makes the two bodies alike (TI_CFG_OPTIMIZATION=0),
        and the elastic trial then rounds to a neighbouring value. Each sub-step is budgeted
        three ulps of its largest trial component, (lambda + 2 mu) * deps / n on top of the
        incoming stress, and the n sub-steps add up (L503).
        """
        r = gtn_env["run_sub"]("m0", 0.12, max_iter=gtn_env["hard_budget"]("m0", 0.12))
        n = r["n_used"]
        assert r["converged"] is True and n > 1
        assert n & (n - 1) == 0  # cut factor 2: dt / n and D / n are exact scalings
        ok_rc, manual_rc = gtn_env["run_manual"]("m0", 0.12, n, "rc")
        ok_pt, manual_pt = gtn_env["run_manual"]("m0", 0.12, n, "passthru")
        assert ok_rc and ok_pt
        np.testing.assert_array_equal(manual_pt, manual_rc)
        c11 = _E * (1.0 - _NU) / ((1.0 + _NU) * (1.0 - 2.0 * _NU))
        trial = float(np.max(np.abs(manual_rc))) + c11 * 0.12 / n
        tol = 3.0 * n * np.spacing(trial)
        np.testing.assert_allclose(r["stress"], manual_rc, rtol=0.0, atol=tol)

    def test_success_sigbar_consistent_with_whole_step_rate(self, gtn_env):
        """On success sigbar is the flow stress at the whole-step edot, not the last substep rate."""
        r = gtn_env["run_sub"]("m1", 0.15, max_iter=gtn_env["hard_budget"]("m1", 0.15))
        assert r["converged"] is True and r["n_used"] > 1
        expected = _R(r["peeq"]) * _Hrate(r["edot"])
        assert np.isclose(r["sigbar"], expected, rtol=1e-9), (
            f"sigbar {r['sigbar']:.6e} != R·H(whole edot) {expected:.6e} "
            "(stale last-sub-step rate?)"
        )
        # sanity: the whole-step edot is the total matrix strain over the full dt.
        assert np.isclose(r["edot"], r["peeq"] / _DT, rtol=1e-12)

    def test_exhaustion_diagnostics_from_reverted_state(self, gtn_env):
        """On exhaustion the state reverts and VM, p, sigbar, f*, edot describe the start-of-step state."""
        s0 = [100.0e6, 20.0e6, -10.0e6, 0.0, 0.0, 0.0]
        peeq0 = 0.05
        # One sub-step only, with a budget the whole step exceeds: exhaustion.
        start = {"start_stress": s0, "start_peeq": peeq0}
        budget = gtn_env["hard_budget"]("m0", 0.15, **start)
        r = gtn_env["run_sub"]("m0", 0.15, max_substeps=1, max_iter=budget, **start)
        assert r["converged"] is False
        np.testing.assert_array_equal(r["stress"], np.asarray(s0))  # clean revert
        assert np.isclose(r["peeq"], peeq0, rtol=1e-12)
        assert np.isclose(r["f"], _F0, rtol=1e-12)
        # reverted-state invariants (elastic branch: Trial ≡ σ_n, ε̄̇_M = 0):
        assert np.isclose(r["p"], (s0[0] + s0[1] + s0[2]) / 3.0, rtol=1e-10)
        assert np.isclose(r["VM"], _vm(s0), rtol=1e-9)
        assert np.isclose(r["sigbar"], _R(peeq0), rtol=1e-10)  # H(0)=1, edot=0
        assert np.isclose(r["fstar"], _F0, rtol=1e-12)  # f < fc ⇒ f* = f
        assert r["edot"] == 0.0
        # not the default-zero output sentinels:
        assert r["VM"] > 0.0 and r["sigbar"] > 0.0 and r["fstar"] > 0.0

    def test_policy_clamps_out_of_contract_scalars(self, gtn_env):
        """cut_factor < 2 is clamped to 2 and huge max_substeps / cut factors neither overflow nor hang."""
        ref = gtn_env["run_sub"]("m0", 0.1, max_substeps=32, cut=2)
        r = gtn_env["run_sub"]("m0", 0.1, max_substeps=32, cut=1)  # clamped to 2
        assert r["converged"] is ref["converged"]
        assert r["n_used"] == ref["n_used"]
        np.testing.assert_array_equal(r["stress"], ref["stress"])
        # extreme scalars must not overflow n_sub (2^31-1, cut 65536) or hang.
        big = gtn_env["run_sub"]("m0", 0.1, max_substeps=2**31 - 1, cut=65536)
        assert np.all(np.isfinite(big["stress"]))

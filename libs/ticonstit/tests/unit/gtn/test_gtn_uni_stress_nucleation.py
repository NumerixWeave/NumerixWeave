"""Stress-controlled nucleation of the classical ``GTN_Uni`` law (Chu-Needleman on ``sigma_bar + p``).

Over a step the nucleated porosity is ``B(u) max(u - chi_eff, 0)``: ``u = sigma_bar + p`` at
the end of the step (``p = sigma_kk/3``, tensile positive), ``B`` the stress-law Gaussian
(fraction ``f_N_stress``, mean ``sig_N``, width ``s_N_stress``) and ``chi_eff`` the running
maximum of ``u`` before the step. Checked here: the Implicit local Jacobian and both maps'
consistent tangents against central differences, the total nucleated fraction on monotonic
paths, irreversibility, agreement of the two maps, and the NumPy oracle. Units are Pa.
"""

import gc
import math

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_oracle import gtn_oracle as o
from _helpers.gtn_uni_material_point import (
    LinearHardening,
    RateLinearHardening,
    StressModelStub,
    oracle_elastic_constants,
    stage,
)

_DT = 1.0e-3
_T = 300.0
_Q = {"q1": 1.5, "fc": 0.15, "ff": 0.25}
_FN_S = 0.04
# FD states: the end-of-step driver is moved across the Gaussian by the start-of-step peeq.
_FD_SIGN, _FD_SN = 8.0e8, 6.0e7
_FD_SIGMA_N = stage(3.8e8, 6.0e7)
_FD_D = 1.5e-3 * np.array([1.0, -0.1, -0.1, 0.3, 0.0, 0.2]) / _DT
_FD_F = 0.02
_CHI_UNSET = -1.0e30


def _model(flag, plastic, *, q2=1.0, f_N=0.04, sig_N=_FD_SIGN, s_N_stress=_FD_SN, f_N_stress=_FN_S):
    from ticonstit import GTN_Uni
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": 2.1e11, "nu": 0.3, "rho": 7800.0}, ti_type=ti.f64)
    model = GTN_Uni.constitutive_model(
        StressModelStub(elastic, plastic),
        is_eng=2,
        GTN_Update_Flag=flag,
        do_rate=1 if isinstance(plastic, RateLinearHardening) else 0,
        ti_type=ti.f64,
        q2=q2,
        f_N=f_N,
        s_N=0.1,
        eps_N=0.3,
        sig_N=sig_N,
        f_N_stress=f_N_stress,
        s_N_stress=s_N_stress,
        **_Q,
    )
    # The tangents re-solve the step with the model defaults: tighten them before JIT so the
    # FD plateau shows the derivative, not the local residual.
    model._tol_res_default = 1e-13
    model._tol_inc_default = 1e-16
    return model


class _PointKernels:
    """Single-point step, tangent and Implicit local system of one model."""

    def __init__(self, model):
        self.model = model
        self.sig = ti.Vector.field(6, ti.f64, shape=())
        self.D = ti.Vector.field(6, ti.f64, shape=())
        self.sc = ti.field(ti.f64, shape=(4,))  # peeq_n, f_n, chi_n, theta
        self.x = ti.field(ti.f64, shape=(2,))  # dEp, dEq for the local system
        self.o_s = ti.Vector.field(6, ti.f64, shape=())
        self.o_sc = ti.field(ti.f64, shape=(8,))
        self.cep = ti.Matrix.field(6, 6, ti.f64, shape=())
        self.rj = ti.field(ti.f64, shape=(6,))
        implicit = model.GTN_Update_Flag == "Implicit"
        m, sig, D, sc, x = model, self.sig, self.D, self.sc, self.x
        o_s, o_sc, cep, rj = self.o_s, self.o_sc, self.cep, self.rj

        @ti.kernel
        def k_step():
            inp = m._make_input(D[None], sig[None], sc[0], sc[1], _T, _DT)
            inp.theta = sc[3]
            inp.chi_n = sc[2]
            inp.tol_res = 1e-13
            inp.tol_inc = 1e-16
            inp.max_iter = 200
            inp.line_iter_max = 40
            out = m.Stress_Update(inp)
            o_s[None] = out.stress
            o_sc[0] = out.dEp
            o_sc[1] = out.dEq
            o_sc[2] = out.edot
            o_sc[3] = out.f
            o_sc[4] = out.sigbar + out.p
            o_sc[5] = out.chi
            o_sc[6] = ti.cast(out.converged, ti.f64)

        @ti.kernel
        def k_cep():
            if ti.static(implicit):
                cep[None] = m.get_Cep_implicit(
                    D[None], sig[None], sc[0], sc[1], _T, _DT, symmetrize=False, chi_n=sc[2]
                )
            else:
                cep[None] = m.get_Cep_rate_tangent(
                    D[None],
                    sig[None],
                    sc[0],
                    sc[1],
                    _T,
                    _DT,
                    symmetrize=False,
                    theta=sc[3],
                    chi_n=sc[2],
                )

        @ti.kernel
        def k_local():
            if ti.static(implicit):
                gp = m._gtn_params_scalar()
                C = m.StressModel.elastic.get_Lmat(m.is_eng)
                trial, s_tr, q_tr, normal = m._elastic_predictor(C, sig[None], D[None], _DT)
                p_tr = (trial[0] + trial[1] + trial[2]) / 3.0
                s_n = sig[None]
                sb_n, _h = m._matrix_flow_stress(sc[0], 0.0, _T, 1.0, gp)
                chi_eff = m._stress_nuc_threshold(sc[2], sb_n, (s_n[0] + s_n[1] + s_n[2]) / 3.0)
                inp = m._make_input(D[None], s_n, sc[0], sc[1], _T, _DT)
                p, q, sb, deM, f, _ok = m._implicit_state(
                    x[0], x[1], p_tr, q_tr, s_tr, normal, chi_eff, inp, gp
                )
                dpdq, dpdp, _ds, _df = m._eval_dphi(q, p, sb, f, gp)
                J11, J12, J21, J22, _t1, _t2, _t3, _t4, _t5, _t6, _t7 = m._implicit_jacobian(
                    x[0],
                    x[1],
                    f,
                    deM / _DT,
                    p_tr,
                    q_tr,
                    (s_n[0] + s_n[1] + s_n[2]) / 3.0,
                    sb_n,
                    sc[0],
                    sc[1],
                    _T,
                    _DT,
                    1.0,
                    1,
                    sc[2],
                    gp,
                    0.0,
                    0.0,
                )
                rj[0] = x[0] * dpdq - x[1] * dpdp
                rj[1] = m._eval_phi(q, p, sb, f, gp)
                rj[2] = J11
                rj[3] = J12
                rj[4] = J21
                rj[5] = J22

        self._k_step, self._k_cep, self._k_local = k_step, k_cep, k_local

    def _set(self, sigma_n, D, peeq_n, f_n, chi_n, theta):
        self.sig[None] = ti.Vector(list(map(float, sigma_n)))
        self.D[None] = ti.Vector(list(map(float, D)))
        for i, v in enumerate((peeq_n, f_n, chi_n, theta)):
            self.sc[i] = v

    def step(self, sigma_n, D, peeq_n, f_n, chi_n=_CHI_UNSET, theta=1.0):
        self._set(sigma_n, D, peeq_n, f_n, chi_n, theta)
        self._k_step()
        return self.o_s[None].to_numpy(), self.o_sc.to_numpy().copy()

    def tangent(self, sigma_n, D, peeq_n, f_n, chi_n=_CHI_UNSET, theta=1.0):
        self._set(sigma_n, D, peeq_n, f_n, chi_n, theta)
        self._k_cep()
        return self.cep[None].to_numpy()

    def local(self, sigma_n, D, peeq_n, f_n, chi_n, dEp, dEq):
        self._set(sigma_n, D, peeq_n, f_n, chi_n, 1.0)
        self.x[0], self.x[1] = dEp, dEq
        self._k_local()
        r = self.rj.to_numpy()
        return r[:2].copy(), r[2:].reshape(2, 2).copy()


@pytest.fixture(scope="module")
def env():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    kernels = {
        ("Implicit", 0): _PointKernels(_model("Implicit", LinearHardening(4.0e8, 2.0e9))),
        ("Implicit", 1): _PointKernels(
            _model("Implicit", RateLinearHardening(4.0e8, 2.0e9, m=0.02))
        ),
        ("Rate_Tangent", 0): _PointKernels(_model("Rate_Tangent", LinearHardening(4.0e8, 2.0e9))),
    }
    yield kernels
    gc.collect()
    ti.reset()


def _fd_states(k, theta=1.0):
    """peeq_n placing the end-of-step driver at sig_N - 2 s, sig_N, sig_N + 2 s, plus a cut state."""

    def u_end(peeq):
        return k.step(_FD_SIGMA_N, _FD_D, peeq, _FD_F, theta=theta)[1][4]

    states = {}
    for label, target in (
        ("below", _FD_SIGN - 2.0 * _FD_SN),
        ("at", _FD_SIGN),
        ("above", _FD_SIGN + 2.0 * _FD_SN),
    ):
        lo, hi = 0.0, 0.4
        assert u_end(lo) < target < u_end(hi)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if u_end(mid) < target else (lo, mid)
        states[label] = (0.5 * (lo + hi), _CHI_UNSET)
    # A carried maximum above the end-of-step driver cuts the increment.
    states["cut"] = (states["at"][0], _FD_SIGN + 10.0 * _FD_SN)
    return states


_SWEEP = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)


def _tangent_plateau(k, peeq_n, chi_n, theta):
    Cep = k.tangent(_FD_SIGMA_N, _FD_D, peeq_n, _FD_F, chi_n, theta)
    errors = []
    for hrel in _SWEEP:
        h = hrel * 1.5e-3
        FD = np.zeros((6, 6))
        for j in range(6):
            e = np.zeros(6)
            e[j] = h / _DT
            sp, _ = k.step(_FD_SIGMA_N, _FD_D + e, peeq_n, _FD_F, chi_n, theta)
            sm, _ = k.step(_FD_SIGMA_N, _FD_D - e, peeq_n, _FD_F, chi_n, theta)
            FD[:, j] = (sp - sm) / (2.0 * h)
        errors.append(float(np.linalg.norm(Cep - FD) / np.linalg.norm(FD)))
    return min(errors), errors, Cep


@pytest.mark.parametrize("do_rate", [0, 1])
def test_implicit_local_jacobian_matches_fd(env, do_rate):
    """J = d(R1, R2)/d(dEp, dEq) of the Implicit map, stress nucleation on, below/at/above/cut.

    The flow stress follows the matrix strain and rate of each perturbed state.
    """
    k = env[("Implicit", do_rate)]
    for label, (peeq_n, chi_n) in _fd_states(k).items():
        _s, out = k.step(_FD_SIGMA_N, _FD_D, peeq_n, _FD_F, chi_n)
        assert out[6] == 1.0, label
        dEp, dEq = out[0], out[1]
        _R, J = k.local(_FD_SIGMA_N, _FD_D, peeq_n, _FD_F, chi_n, dEp, dEq)
        scale = max(abs(dEp), abs(dEq))
        errors = []
        for hrel in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
            JF = np.zeros((2, 2))
            for j in range(2):
                dx = [0.0, 0.0]
                dx[j] = hrel * scale
                Rp, _ = k.local(_FD_SIGMA_N, _FD_D, peeq_n, _FD_F, chi_n, dEp + dx[0], dEq + dx[1])
                Rm, _ = k.local(_FD_SIGMA_N, _FD_D, peeq_n, _FD_F, chi_n, dEp - dx[0], dEq - dx[1])
                JF[:, j] = (Rp - Rm) / (2.0 * hrel * scale)
            # R1 and R2 carry different units: compare row by row.
            errors.append(
                max(np.linalg.norm(J[i] - JF[i]) / np.linalg.norm(JF[i]) for i in range(2))
            )
        assert min(errors) < 1e-8, (label, errors)


@pytest.mark.parametrize(
    ("flag", "do_rate", "theta"),
    [
        ("Implicit", 0, 1.0),
        ("Implicit", 1, 1.0),
        ("Rate_Tangent", 0, 1.0),
        ("Rate_Tangent", 0, 0.0),
    ],
)
def test_consistent_tangent_matches_fd_of_the_step(env, flag, do_rate, theta):
    """Exact tangent vs central FD of the history-fixed step; the cut state has no nucleation term."""
    k = env[(flag, do_rate)]
    states = _fd_states(k, theta)
    ceps = {}
    for label, (peeq_n, chi_n) in states.items():
        best, errors, ceps[label] = _tangent_plateau(k, peeq_n, chi_n, theta)
        assert best < 1e-7, (label, errors)
    if flag == "Implicit":
        # The nucleation term is not negligible in this tangent: cutting it moves Cep by >10 %.
        rel = np.linalg.norm(ceps["at"] - ceps["cut"]) / np.linalg.norm(ceps["at"])
        assert rel > 0.1, rel


def test_output_running_maximum(env):
    """``out.chi = max(chi_eff, sigma_bar + p)`` at the end of the step."""
    k = env[("Implicit", 0)]
    _s, out = k.step(_FD_SIGMA_N, _FD_D, 0.05, _FD_F)
    assert out[5] == out[4]
    _s, out = k.step(_FD_SIGMA_N, _FD_D, 0.05, _FD_F, chi_n=5.0e9)
    assert out[5] == 5.0e9


# ---------------------------------------------------------------------------
# Path checks. q2 = 0 removes void growth (no volumetric flow) and f_N = 0 the strain law,
# so f - f0 is the stress-nucleated fraction alone.
# ---------------------------------------------------------------------------
_F0 = 0.002
_NMAX = 8000
_PATHS = {
    # p stays 0: the driver is the matrix flow stress alone.
    "isochoric": {
        "sig_y0": 2.5e8,
        "H": 2.0e9,
        "sig_N": 6.5e8,
        "s_N": 5.0e7,
        "dir": (1, -0.5, -0.5),
        "eps": 0.4,
    },
    # p and sigma_bar both rise.
    "mixed": {
        "sig_y0": 2.5e8,
        "H": 1.0e9,
        "sig_N": 9.0e8,
        "s_N": 8.0e7,
        "dir": (1, -0.49, -0.49),
        "eps": 0.3,
    },
}


class _PathDriver:
    def __init__(self, model):
        self.d = ti.Vector.field(6, ti.f64, shape=(_NMAX,))
        self.f = ti.field(ti.f64, shape=(_NMAX,))
        self.u = ti.field(ti.f64, shape=(_NMAX,))
        self.chi = ti.field(ti.f64, shape=(_NMAX,))
        self.ok = ti.field(ti.i32, shape=(_NMAX,))
        self.s = ti.Vector.field(6, ti.f64, shape=(_NMAX,))
        m, d, f_o, u_o, chi_o, ok_o, s_o = model, self.d, self.f, self.u, self.chi, self.ok, self.s

        @ti.kernel
        def run(n: ti.i32, theta: ti.f64):
            stress = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            peeq = 0.0
            f = _F0
            chi = _CHI_UNSET
            ti.loop_config(serialize=True)
            for i in range(n):
                inp = m._make_input(d[i], stress, peeq, f, _T, _DT)
                inp.theta = theta
                inp.chi_n = chi
                inp.tol_res = 1e-12
                inp.tol_inc = 1e-15
                inp.max_iter = 100
                inp.line_iter_max = 30
                out = m.Stress_Update(inp)
                stress = out.stress
                peeq = out.peeq
                f = out.f
                chi = out.chi
                f_o[i] = f
                u_o[i] = out.sigbar + out.p
                chi_o[i] = chi
                ok_o[i] = out.converged
                s_o[i] = stress

        self._run = run

    def drive(self, segments, theta=1.0):
        rows = []
        for direction, eps, n in segments:
            d = np.array([*direction, 0.0, 0.0, 0.0], dtype=float) * (eps / n) / _DT
            rows.extend([d] * n)
        n = len(rows)
        buf = np.zeros((_NMAX, 6))
        buf[:n] = rows
        self.d.from_numpy(buf)
        self._run(n, theta)
        out = {k: getattr(self, k).to_numpy()[:n] for k in ("f", "u", "chi", "ok", "s")}
        assert out["ok"].all()
        return out


@pytest.fixture(scope="module")
def path_env():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    drivers = {}
    for name, c in _PATHS.items():
        for flag in ("Implicit", "Rate_Tangent"):
            model = _model(
                flag,
                LinearHardening(c["sig_y0"], c["H"]),
                q2=0.0,
                f_N=0.0,
                sig_N=c["sig_N"],
                s_N_stress=c["s_N"],
                f_N_stress=0.02,
            )
            drivers[(name, flag)] = _PathDriver(model)
    yield drivers
    gc.collect()
    ti.reset()


def _ncdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@pytest.mark.parametrize("path", list(_PATHS))
@pytest.mark.parametrize(
    ("flag", "theta"), [("Implicit", 1.0), ("Rate_Tangent", 1.0), ("Rate_Tangent", 0.5)]
)
def test_monotonic_path_nucleates_the_stress_fraction(path_env, path, flag, theta):
    """From well below to well above sig_N the nucleated total converges to f_N_stress (first order)."""
    c = _PATHS[path]
    errors = []
    for n in (800, 1600, 3200):
        r = path_env[(path, flag)].drive([(c["dir"], c["eps"], n)], theta)
        assert np.all(np.diff(r["f"]) >= 0.0)
        # The threshold starts at sigma_bar(0) + p(0) = sig_y0.
        exact = 0.02 * (
            _ncdf((r["u"][-1] - c["sig_N"]) / c["s_N"])
            - _ncdf((c["sig_y0"] - c["sig_N"]) / c["s_N"])
        )
        assert exact == pytest.approx(0.02, abs=1e-12)
        errors.append(abs(r["f"][-1] - _F0 - exact))
    assert errors[-1] < 1e-6, errors
    # Halving the step roughly halves the error.
    assert errors[1] / errors[0] < 0.6 and errors[2] / errors[1] < 0.6, errors


@pytest.mark.parametrize(
    ("flag", "theta"), [("Implicit", 1.0), ("Rate_Tangent", 1.0), ("Rate_Tangent", 0.5)]
)
def test_nucleation_is_irreversible_and_resumes_above_the_previous_peak(path_env, flag, theta):
    """Load into the Gaussian, keep yielding while p falls (driver falls), reload past the peak."""
    up, down = (1.0, -0.3, -0.3), (1.0, -0.7, -0.7)
    n1, n2, n3 = 200, 100, 400
    r = path_env[("mixed", flag)].drive(
        [(up, 0.0085, n1), (down, 0.004, n2), (up, 0.02, n3)], theta
    )
    f, u, chi = r["f"], r["u"], r["chi"]
    assert np.all(np.diff(f) >= 0.0)
    peak = chi[n1 - 1]
    assert 0.003 < f[n1 - 1] - _F0 < 0.017  # part of the Gaussian nucleated on loading
    assert u[n1 + n2 - 1] < peak - 2.0e8  # the driver fell while yielding
    assert f[n1 + n2 - 1] == f[n1 - 1]
    reload = slice(n1 + n2, n1 + n2 + n3)
    first = int(np.nonzero(u[reload] > peak)[0][0])
    f_reload = f[reload]
    assert np.all(f_reload[:first] == f[n1 + n2 - 1])
    assert f_reload[first] > f[n1 + n2 - 1]
    assert np.all(np.diff(chi) >= 0.0)


def test_implicit_and_rate_tangent_agree_as_the_step_is_refined(path_env):
    c = _PATHS["mixed"]
    gaps = []
    for n in (400, 800, 1600):
        ri = path_env[("mixed", "Implicit")].drive([(c["dir"], c["eps"], n)], 1.0)
        rr = path_env[("mixed", "Rate_Tangent")].drive([(c["dir"], c["eps"], n)], 0.5)
        gaps.append(np.linalg.norm(ri["s"][-1] - rr["s"][-1]) / np.linalg.norm(ri["s"][-1]))
        assert abs(ri["f"][-1] - rr["f"][-1]) < 1e-6
    assert gaps[2] < 0.6 * gaps[1] < 0.36 * gaps[0], gaps


# ---------------------------------------------------------------------------
# Independent reference: the NumPy oracle with the same stress law and cut.
# ---------------------------------------------------------------------------
_ORC = o.GTNParams(stress_nuc=True, fN_stress=0.04, sN_stress=5.0e7, sigN=6.0e8)


@pytest.fixture(scope="module")
def oracle_env():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    from ticonstit import GTN_Uni
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    E, nu = oracle_elastic_constants(_ORC)
    elastic = ElasticIsotropic({"E": E, "nu": nu, "rho": 7800.0}, ti_type=ti.f64)
    model = GTN_Uni.constitutive_model(
        StressModelStub(elastic, LinearHardening(_ORC.sig_y0, _ORC.H)),
        is_eng=2,
        GTN_Update_Flag="Implicit",
        do_rate=0,
        ti_type=ti.f64,
        q1=_ORC.q1,
        q2=_ORC.q2,
        fc=_ORC.fc,
        ff=_ORC.ff,
        f_N=_ORC.fN,
        s_N=_ORC.sN,
        eps_N=_ORC.eN,
        sig_N=_ORC.sigN,
        f_N_stress=_ORC.fN_stress,
        s_N_stress=_ORC.sN_stress,
    )
    yield _PointKernels(model)
    gc.collect()
    ti.reset()


def _oracle_state(sigma_n, D, peeq_n, f_n, chi_n):
    deps = D * _DT  # normal components only, so Voigt shear conventions do not enter
    tr = deps[:3].sum()
    p_n = sigma_n[:3].mean()
    dev_n = sigma_n[:3] - p_n
    dev_tr = dev_n + 2.0 * _ORC.mu * (deps[:3] - tr / 3.0)
    q_tr = math.sqrt(1.5 * float(dev_tr @ dev_tr))
    p_tr = p_n + _ORC.K * tr
    return o.AravasState(
        p_tr=p_tr, q_tr=q_tr, eps_M0=peeq_n, f0=f_n, prm=_ORC, isnuc=1, p_n=p_n, chi_n=chi_n
    )


_ORACLE_CASES = {
    # (sigma_n, D, peeq_n, f_n, chi_n)
    "nucleating": (
        stage(2.6e8, 8.0e7),
        np.array([2.0e-3, 0.5e-3, 0.5e-3, 0, 0, 0]) / _DT,
        0.02,
        0.02,
        -math.inf,
    ),
    "cut": (
        stage(2.6e8, 8.0e7),
        np.array([2.0e-3, 0.5e-3, 0.5e-3, 0, 0, 0]) / _DT,
        0.02,
        0.02,
        9.0e8,
    ),
}


@pytest.mark.parametrize("case", list(_ORACLE_CASES))
def test_oracle_jacobian_matches_fd_with_stress_nucleation(case):
    st = _oracle_state(*_ORACLE_CASES[case])
    for dEp, dEq in ((2.0e-5, 6.0e-4), (5.0e-5, 1.2e-3)):
        J = o.jacobian(dEp, dEq, st)
        JF = o.jacobian_fd(dEp, dEq, st, h=1e-9)
        for i in range(2):
            assert np.linalg.norm(J[i] - JF[i]) / np.linalg.norm(JF[i]) < 1e-6


@pytest.mark.parametrize("case", list(_ORACLE_CASES))
def test_implicit_local_system_and_step_match_the_oracle(oracle_env, case):
    sigma_n, D, peeq_n, f_n, chi_n = _ORACLE_CASES[case]
    st = _oracle_state(sigma_n, D, peeq_n, f_n, chi_n)
    chi_k = chi_n if math.isfinite(chi_n) else _CHI_UNSET
    for dEp, dEq in ((2.0e-5, 6.0e-4), (5.0e-5, 1.2e-3)):
        R, J = oracle_env.local(sigma_n, D, peeq_n, f_n, chi_k, dEp, dEq)
        np.testing.assert_allclose(R, o.residual(dEp, dEq, st), rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(J, o.jacobian(dEp, dEq, st), rtol=1e-10)
    dEp, dEq, ok = o._newton_aravas(st, 1e-6, 1e-3, tol=1e-13)
    assert ok
    s_ref = o._state_from_increments(dEp, dEq, st)
    _s, out = oracle_env.step(sigma_n, D, peeq_n, f_n, chi_k)
    assert out[6] == 1.0
    np.testing.assert_allclose(out[:2], [dEp, dEq], rtol=1e-8)
    assert out[3] == pytest.approx(s_ref["f"], rel=1e-10)
    if case == "nucleating":
        assert s_ref["d_nuc"] > 5e-4
    else:
        assert s_ref["d_nuc"] == 0.0

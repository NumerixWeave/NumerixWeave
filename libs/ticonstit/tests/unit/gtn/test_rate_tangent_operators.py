"""GTN ``Rate_Tangent`` tangent operators: continuum moduli, metric symmetry of the
algorithmic tangent, and its finite-difference match with stress nucleation active."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_oracle import gtn_oracle as o
from _helpers.gtn_uni_material_point import (
    IV,
    LinearHardening,
    build_gtn_uni,
    metric_asymmetry,
    oracle_elastic,
)

_PRM = o.GTNParams()
_HOOKS = {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25}
_SIG_Y0, _HARD = 250.0e6, 200.0e6
# stress-nucleation Gaussian centred on the driving stress σ̄ + p of the FD states
_SIG_N, _SN_STRESS = 3.8e8, 1.2e8


@pytest.fixture(scope="module")
def env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.GTN.nucleation_models import NucleationBundle
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    def strain_only():
        return NucleationBundle.strain_only(0.04, 0.1, 0.3, ti_type=ti.f64)

    cont = build_gtn_uni(
        oracle_elastic(_PRM),
        LinearHardening(_PRM.sig_y0, _PRM.H),
        strain_only(),
        q1=_PRM.q1,
        q2=_PRM.q2,
        fc=_PRM.fc,
        ff=_PRM.ff,
    )
    steel = ElasticIsotropic({"E": 206.4e9, "nu": 0.29, "rho": 7800.0}, ti_type=ti.f64)
    sym = build_gtn_uni(steel, LinearHardening(_SIG_Y0, _HARD), strain_only(), **_HOOKS)
    # stress Gaussian wide in stress units so dB/dp is non-degenerate
    both = NucleationBundle.both(
        0.04, 0.1, 0.3, _SIG_N, ti_type=ti.f64, f_N_stress=0.04, s_N_stress=_SN_STRESS
    )
    nuc = build_gtn_uni(steel, LinearHardening(_SIG_Y0, _HARD), both, **_HOOKS)

    stress = ti.Vector.field(6, ti.f64, shape=())
    rate = ti.Vector.field(6, ti.f64, shape=())  # strain rate D of the stress-nucleation step
    scal = ti.field(ti.f64, shape=(4,))  # peeq, f, T, dt
    cep = ti.Matrix.field(6, 6, ti.f64, shape=(4,))
    cmat = ti.Matrix.field(6, 6, ti.f64, shape=(2,))
    out_stress = ti.Vector.field(6, ti.f64, shape=())
    zero = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    @ti.kernel
    def k_cmat():
        cmat[0] = cont.StressModel.elastic.get_Lmat(cont.is_eng)
        cmat[1] = nuc.StressModel.elastic.get_Lmat(nuc.is_eng)

    @ti.kernel
    def k_continuum():
        s = stress[None]
        pe = scal[0]
        f = scal[1]
        T = scal[2]
        dt = scal[3]
        cep[0] = cont.get_Cep_rate_tangent_continuum(zero, s, pe, f, T, dt)
        cep[1] = cont.get_Cep_rate_tangent_continuum(zero, s, pe, f, T, dt, symmetrize=False)
        cep[2] = cont.get_Cep_rate_tangent_continuum(zero, s, pe, f, T, dt, theta=0.5)
        cep[3] = cont.get_Cep_rate_tangent_continuum(zero, s, pe, f, T, dt, isnuc=0)

    @ti.kernel
    def k_sym():
        s = stress[None]
        cep[0] = sym.get_Cep_rate_tangent(
            zero, s, 5.0e-3, 0.15, 293.0, 1.0, 0.0, 0.0, 1.0, False, 0.5, 0
        )
        cep[1] = sym.get_Cep_rate_tangent(
            zero, s, 5.0e-3, 0.15, 293.0, 1.0, 0.0, 0.0, 1.0, True, 0.5, 0
        )

    @ti.kernel
    def k_nuc():
        s = stress[None]
        D = rate[None]
        cep[0] = nuc.get_Cep_rate_tangent(
            D, s, 0.0, 0.02, 293.0, 1.0e-3, 0.0, 0.0, 1.0, False, 1.0, 1
        )
        cep[1] = nuc.get_Cep_rate_tangent(
            D, s, 0.0, 0.02, 293.0, 1.0e-3, 0.0, 0.0, 1.0, False, 1.0, 0
        )

    @ti.kernel
    def k_nuc_step():
        inp = nuc._make_input(rate[None], stress[None], 0.0, 0.02, 293.0, 1.0e-3)
        inp.theta = 1.0
        inp.isnuc = 1
        inp.tol_res = 1e-13
        inp.tol_inc = 1e-16
        inp.max_iter = 100
        inp.line_iter_max = 30
        out_stress[None] = nuc.Stress_Update(inp).stress

    k_cmat()
    c_np = cmat.to_numpy().astype(np.float64)

    def tangents(kernel, sigma, peeq=0.0, f=0.0, T=300.0, dt=1.0e-3):
        stress[None] = ti.Vector(np.asarray(sigma, dtype=np.float64).tolist())
        for i, v in enumerate((peeq, f, T, dt)):
            scal[i] = v
        kernel()
        return cep.to_numpy().astype(np.float64)

    def nuc_step(sigma, D):
        stress[None] = ti.Vector(sigma.tolist())
        rate[None] = ti.Vector(D.tolist())
        k_nuc_step()
        return out_stress[None].to_numpy().astype(np.float64)

    def nuc_tangents(sigma, D):
        rate[None] = ti.Vector(D.tolist())
        return tangents(k_nuc, sigma)[:2]

    yield {
        "continuum": lambda sigma, peeq, f: tangents(k_continuum, sigma, peeq, f),
        "sym": lambda sigma: tangents(k_sym, sigma)[:2],
        "nuc": nuc_tangents,
        "nuc_step": nuc_step,
        "C_cont": c_np[0],
        "C_steel": c_np[1],
    }
    gc.collect()
    ti.reset()


def _plastic_trial_stress(*, triax, eps_M0, over=1.05):
    q_tr = over * (_PRM.sig_y0 + _PRM.H * eps_M0)
    s11 = q_tr / 1.5
    return np.array([s11, -0.5 * s11, -0.5 * s11, 0.0, 0.0, 0.0]) + triax * q_tr * IV


# ----------------------------------------------------------- continuum moduli


def test_continuum_tangent_is_metric_symmetric_and_plastic_up_to_high_triaxiality(env):
    C = env["C_cont"]
    for T in (1.0 / 3.0, 1.0, 3.0, 5.0, 8.0):
        cep = env["continuum"](_plastic_trial_stress(triax=T, eps_M0=0.05), 0.05, 0.02)[0]
        assert np.all(np.isfinite(cep)), f"T={T}"
        assert metric_asymmetry(cep) < 1e-10, f"T={T}"
        assert np.linalg.norm(cep - C) / np.linalg.norm(C) > 1e-3, f"T={T}: elastic passthrough"


def test_continuum_tangent_is_the_elastic_stiffness_on_an_elastic_step(env):
    cep = env["continuum"]([1.0e5, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0, 0.01)[0]
    np.testing.assert_allclose(cep, env["C_cont"], rtol=1e-12, atol=1e-6)
    assert metric_asymmetry(cep) < 1e-12


def test_continuum_tangent_accepts_the_algorithmic_tangent_keywords(env):
    default, nosym, theta_half, isnuc0 = env["continuum"](
        _plastic_trial_stress(triax=1.0, eps_M0=0.05), 0.05, 0.02
    )
    np.testing.assert_allclose(nosym, default, rtol=1e-12, atol=1e-8)  # already symmetric
    assert np.all(np.isfinite(theta_half)) and metric_asymmetry(theta_half) < 1e-10
    assert np.all(np.isfinite(isnuc0))


# ------------------------------------------------- algorithmic tangent symmetry

_SVM = 1.3 * _SIG_Y0
_SYM_STATES = {
    # name: (stress, exact tangent metric-symmetric?) — only hydrostatic flow breaks it
    "uniaxial": (np.array([_SVM, 0.0, 0.0, 0.0, 0.0, 0.0]), False),
    "pure_shear": (np.array([0.0, 0.0, 0.0, _SVM / np.sqrt(3.0), 0.0, 0.0]), True),
    "biaxial_shear": (np.array([_SVM * 0.7, -_SVM * 0.4, 0.0, _SVM * 0.3, 0.0, 0.0]), False),
    "triaxial": (np.array([_SVM, _SVM * 0.8, _SVM * 0.6, _SVM * 0.1, 0.0, 0.0]), False),
}


@pytest.mark.parametrize("state", list(_SYM_STATES))
def test_exact_tangent_asymmetry_tracks_hydrostatic_flow_and_projection_removes_it(env, state):
    """The explicit step's exact tangent is metric-asymmetric only through n_p ≠ 0."""
    sigma, symmetric = _SYM_STATES[state]
    exact, projected = env["sym"](sigma)
    rel = metric_asymmetry(exact)
    if symmetric:
        assert rel < 1e-3, f"{state}: rel={rel:.3e}"
    else:
        assert rel > 5e-3, f"{state}: rel={rel:.3e}"
    assert metric_asymmetry(projected) < 1e-10


# ------------------------------------------------ stress-nucleation FD match

_NUC_STATES = {
    "uniaxial": np.array([3.50e8, 0.0, 0.0, 0.0, 0.0, 0.0]),
    "tri_shear": np.array([3.20e8, 1.10e8, 0.60e8, 0.45e8, 0.0, 0.0]),
    "biaxial_shear": np.array([3.40e8, 1.20e8, 0.0, 0.60e8, 0.0, 0.0]),
}


_NUC_DT = 1.0e-3


@pytest.mark.parametrize("state", list(_NUC_STATES))
def test_exact_tangent_matches_fd_of_the_step_with_stress_nucleation(env, state):
    """The listed states are trial stresses reached from 0.6 of them by a loading step.

    The start state (and with it the stress-nucleation threshold sigma_bar_n + p_n) is held
    fixed and the strain increment is perturbed, as in an FE Newton step.
    """
    trial = _NUC_STATES[state]
    C = env["C_steel"]
    sigma_n = 0.6 * trial
    D = np.linalg.solve(C, trial - sigma_n) / _NUC_DT
    cep, cep_isnuc0 = env["nuc"](sigma_n, D)
    assert np.linalg.norm(cep - C) / np.linalg.norm(C) > 1e-3, f"{state}: not plastic"
    assert np.linalg.norm(cep - cep_isnuc0) / np.linalg.norm(cep) > 1e-6, f"{state}: B inactive"

    h = 1.0e-7
    fd = np.zeros((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h / _NUC_DT
        fd[:, j] = (env["nuc_step"](sigma_n, D + e) - env["nuc_step"](sigma_n, D - e)) / (2.0 * h)
    rel = np.linalg.norm(cep - fd) / np.linalg.norm(fd)
    assert rel < 1e-6, f"{state}: ||Cep - FD||/||FD|| = {rel:.3e}"

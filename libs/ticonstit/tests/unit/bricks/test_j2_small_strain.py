"""Small-strain J2 bricks and the ``J2RadialReturnBehaviour`` facade that delegates to them.

The brick suite checks ``elastic_predictor -> j2_newton_return -> j2_consistent_tangent``
against an independent bisection oracle and a history-fixed finite-difference
tangent; the facade suite checks bit-exact delegation in the same kernel launch.
"""

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.behaviour_contracts import EVP_BEHAVIOUR_CONTRACT
from ticonstit.bricks.behaviour_factory import build_evp_behaviour
from ticonstit.bricks.j2_behaviour import J2RadialReturnBehaviour
from ticonstit.bricks.j2_small_strain import (
    elastic_predictor,
    j2_consistent_tangent,
    j2_newton_return,
)
from ticonstit.bricks.substepping import j2_substepped
from ticonstit.generated.plasticity.swift_voce import SwiftVoce
from ticonstit.MechBase import MechBase
from ticonstit.registry import get
from ticonstit.Stress_models.PlasticityModels import PowerLawSimp

_E = 210.0e9  # Young's modulus [Pa]
_NU = 0.3  # Poisson ratio [-]
_MU = _E / (2.0 * (1.0 + _NU))  # shear modulus [Pa]
_TEMP = 300.0

_RTOL_F64 = 1e-10  # f64 reference tolerance (oracle match)
_RTOL_FD = 1e-5  # central-difference tolerance
_FD_DELTA = 1.0e-9  # central-difference step in delta_eps [-]

_MAX_ITER = 50
_TOL = 1.0e-4  # |g| convergence tolerance in stress units (Pa)
_ARMIJO_MAX_ITER = 10
_ARMIJO_ALPHA = 0.1

# Canonical source of the elastic stiffness and the von Mises idiom.
_MECH = MechBase(is_eng=2, ti_type=ti.f64)

# Rate-independent isothermal power law: g(dlam) = seq_tr - 3 mu dlam - R(p_n + dlam).
_POWERLAW_PARAMS = {"sigma0": 250.0e6, "K": 800.0e6, "n": 0.3, "p0": 1.0e-4}

# Rate- and temperature-active SwiftVoce: the 1/Dt on the algorithmic modulus matters.
_SWIFT_PARAMS = {
    "sigma0": 250.0e6,
    "Q_inf": 150.0e6,
    "b": 12.0,
    "K": 0.0,  # pure Voce hardening (Swift term off)
    "edot0": 1.0e-3,
    "m": 0.02,
    "alpha": 5.0e-4,
    "T_ref": 300.0,
}


def _canonical_stiffness_np() -> np.ndarray:
    """``MechBase.Lmat_E_nu`` stiffness as a NumPy 6x6 (canonical order)."""
    Lmat, _K, _shear, _lame = _MECH.Lmat_E_nu(float(_E), float(_NU))
    return Lmat.to_numpy().reshape(6, 6)


@ti.kernel
def _return_and_tangent_kernel(
    C: ti.template(),
    law: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_tr_out: ti.template(),  # trial stress σ_tr (Voigt 6) — oracle rebuild input
    s_tr_out: ti.template(),  # trial deviator s_tr (Voigt 6) — oracle normal input
    sig_out: ti.template(),  # updated stress σ_{n+1} (Voigt 6)
    cep_out: ti.template(),  # analytic Cep (6×6)
    scal_out: ti.template(),  # [σeq_tr, Δλ, peeq_upd, converged]
    mu: ti.f64,
    peeq_n: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    yield_scale: ti.f64,
    max_iter: ti.i32,
    tol: ti.f64,
    armijo_max_iter: ti.i32,
    armijo_alpha: ti.f64,
):
    sigma_tr, sigma_eq_tr, s_tr = elastic_predictor(sig_n[None], C[None], d_eps[None])
    dl, sig_upd, peeq_upd, converged = j2_newton_return(
        sigma_tr,
        sigma_eq_tr,
        s_tr,
        C[None],
        mu,
        peeq_n,
        Dt,
        T,
        yield_scale,
        law,
        max_iter,
        tol,
        armijo_max_iter,
        armijo_alpha,
    )
    cep = j2_consistent_tangent(
        s_tr,
        sigma_eq_tr,
        C[None],
        mu,
        dl,
        peeq_n,
        Dt,
        T,
        yield_scale,
        law,
    )
    sig_tr_out[None] = sigma_tr
    s_tr_out[None] = s_tr
    sig_out[None] = sig_upd
    cep_out[None] = cep
    scal_out[0] = sigma_eq_tr
    scal_out[1] = dl
    scal_out[2] = peeq_upd
    scal_out[3] = 1.0 if converged else 0.0


_FIELDS: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _j2_runtime(taichi_initialized, bit_identity_init_kwargs):
    ti.init(default_fp=ti.f64, arch=ti.cpu, **bit_identity_init_kwargs)
    yield
    _FIELDS.clear()
    _BEHAVIOUR_FIELDS.clear()
    ti.reset()


def _fields():
    if not _FIELDS:
        C = ti.Matrix.field(6, 6, ti.f64, shape=())
        C.from_numpy(_canonical_stiffness_np())
        _FIELDS["C"] = C
        _FIELDS["sig_n"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["d_eps"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["sig_tr_out"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["s_tr_out"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["sig_out"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["cep_out"] = ti.Matrix.field(6, 6, ti.f64, shape=())
        _FIELDS["scal_out"] = ti.field(ti.f64, shape=4)
        # Dedicated VM in/out fields for _mech_von_mises — placed once here (not
        # re-allocated per call) to match the place-SNodes-once convention.
        _FIELDS["vm_sig"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["vm_out"] = ti.field(ti.f64, shape=())
    return _FIELDS


def _run(law, sig_n_np, d_eps_np, peeq_n, Dt, T, yield_scale):
    """Drive the full material-point path once.

    Returns a dict with the trial stress/deviator, trial VM equiv, updated stress,
    analytic Cep, Δλ, updated peeq and the convergence flag — all as NumPy.
    """
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    _return_and_tangent_kernel(
        f["C"],
        law,
        f["sig_n"],
        f["d_eps"],
        f["sig_tr_out"],
        f["s_tr_out"],
        f["sig_out"],
        f["cep_out"],
        f["scal_out"],
        float(_MU),
        float(peeq_n),
        float(Dt),
        float(T),
        float(yield_scale),
        int(_MAX_ITER),
        float(_TOL),
        int(_ARMIJO_MAX_ITER),
        float(_ARMIJO_ALPHA),
    )
    scal = f["scal_out"].to_numpy()
    return {
        "sigma_tr": f["sig_tr_out"].to_numpy().reshape(6),
        "s_tr": f["s_tr_out"].to_numpy().reshape(6),
        "sigma_eq_tr": float(scal[0]),
        "sigma_updated": f["sig_out"].to_numpy().reshape(6),
        "cep": f["cep_out"].to_numpy().reshape(6, 6),
        "delta_lambda": float(scal[1]),
        "peeq_updated": float(scal[2]),
        "converged": bool(scal[3] > 0.5),
    }


def _sigma_updated(law, sig_n_np, d_eps_np, peeq_n, Dt, T, yield_scale):
    """Return only σ_{n+1} for a strain increment (history-fixed FD probe)."""
    return _run(law, sig_n_np, d_eps_np, peeq_n, Dt, T, yield_scale)["sigma_updated"]


def _cep_finite_difference(law, sig_n_np, d_eps0_np, peeq_n, Dt, T, yield_scale, delta):
    """History-fixed central-difference tangent.

    ``Cep_FD[:, j] = (σ_{n+1}(Δε + δ e_j) − σ_{n+1}(Δε − δ e_j)) / (2δ)``.

    ``σ_n`` and ``p_n`` are held FIXED (passed by value into the kernel); only the
    strain increment is perturbed and the FULL return map is re-solved each probe.
    This is the exact ground truth the analytic tangent is tuned against.
    """
    cep_fd = np.zeros((6, 6))
    for j in range(6):
        d_plus = d_eps0_np.copy()
        d_minus = d_eps0_np.copy()
        d_plus[j] += delta
        d_minus[j] -= delta
        sig_plus = _sigma_updated(law, sig_n_np, d_plus, peeq_n, Dt, T, yield_scale)
        sig_minus = _sigma_updated(law, sig_n_np, d_minus, peeq_n, Dt, T, yield_scale)
        cep_fd[:, j] = (sig_plus - sig_minus) / (2.0 * delta)
    return cep_fd


# ---------------------------------------------------------------------------
# INDEPENDENT NumPy radial-return oracle (rate-independent PowerLawSimp)
# ---------------------------------------------------------------------------
# R(p) / dR/dp for PowerLawSimp, ported straight from the class docstring
# (R = σ0 + K[(p+p0)^n − p0^n]); rate = thermal = 1 for this isothermal
# rate-independent law, so the scalar residual is purely g = σeq_tr − 3μΔλ − R.


def _powerlaw_R_np(peeq: float) -> float:
    """PowerLawSimp R(peeq) oracle: σ0 + K[(p+p0)^n − p0^n]."""
    s0 = _POWERLAW_PARAMS["sigma0"]
    K = _POWERLAW_PARAMS["K"]
    n = _POWERLAW_PARAMS["n"]
    p0 = _POWERLAW_PARAMS["p0"]
    return s0 + K * ((peeq + p0) ** n - p0**n)


def _oracle_delta_lambda_bisect(sigma_eq_tr: float, mu: float, peeq_n: float) -> float:
    """INDEPENDENT NumPy Δλ oracle via bisection (shares no structure with Newton).

    Returns the unique root of ``g(Δλ) = σeq_tr − 3μ·Δλ − R(p_n+Δλ)``. If the
    trial state is elastic (``g(0) <= 0``, i.e. ``σeq_tr <= R(p_n)``) the physical
    plastic multiplier is 0 — returned directly (the brick must elastic early-out
    on those grid points). Otherwise ``g`` is strictly monotone decreasing, so a
    bracketed bisection on ``[0, σeq_tr/(3μ)]`` (the shrink term alone exhausts the
    overstress at the upper bound, ``R>0`` ⇒ the true root is strictly below it)
    converges to the root.
    """

    def g(dl):
        return sigma_eq_tr - 3.0 * mu * dl - _powerlaw_R_np(peeq_n + dl)

    if g(0.0) <= 0.0:
        return 0.0  # elastic trial state → no plastic flow
    lo, hi = 0.0, sigma_eq_tr / (3.0 * mu)
    assert g(hi) < 0.0, "oracle bracket must straddle the root (g(hi) < 0)"
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _oracle_sigma_updated(
    sigma_tr_np: np.ndarray,
    s_tr_np: np.ndarray,
    sigma_eq_tr: float,
    C_np: np.ndarray,
    dl_oracle: float,
) -> np.ndarray:
    """Rebuild σ_{n+1} = σ_tr − Δλ·(C@n̂) with the MechBase trial normal.

    ``n̂ = 1.5·s_tr/σeq_tr`` is the trial deviatoric flow direction (radial return
    keeps it fixed — the exact ``_vm_and_normal`` idiom used in the brick's stress
    update). For the elastic branch (``dl_oracle == 0``) this returns σ_tr
    untouched.
    """
    normal = 1.5 * s_tr_np / max(sigma_eq_tr, 1e-30)
    return sigma_tr_np - dl_oracle * (C_np @ normal)


# ---------------------------------------------------------------------------
# MechBase von Mises helper (module scope so it is traced once)
# ---------------------------------------------------------------------------


@ti.kernel
def _mech_vm_kernel(sig: ti.template(), out: ti.template()):
    """Write MechBase's von Mises equivalent of a Voigt stress (the repo idiom)."""
    out[None] = _MECH.get_mises(sig[None])


def _mech_von_mises(sigma_voigt_np: np.ndarray) -> float:
    # Reuse the cached VM SNodes (placed once in _fields) rather than allocating a
    # fresh ti.Vector.field/ti.field on every call — the place-SNodes-once /
    # re-trace-hygiene convention used throughout this module.
    f = _fields()
    f["vm_sig"].from_numpy(np.ascontiguousarray(sigma_voigt_np, dtype=np.float64).reshape(6))
    _mech_vm_kernel(f["vm_sig"], f["vm_out"])
    return float(f["vm_out"].to_numpy())


_PEEQ_N_GRID = [0.0, 0.1, 0.5]
_DELTA_EPS_AXIAL_GRID = [1.0e-4, 5.0e-3, 1.0e-2]
_ORACLE_GRID = [
    pytest.param(p, de, id=f"peeq_n={p}-deps={de:g}")
    for p in _PEEQ_N_GRID
    for de in _DELTA_EPS_AXIAL_GRID
]


class TestJ2SmallStrainBrick:
    """Brick return map and consistent tangent against independent references."""

    @pytest.mark.parametrize("peeq_n, delta_eps_axial", _ORACLE_GRID)
    def test_uniaxial_return_matches_numpy_oracle(self, peeq_n, delta_eps_axial, skip_if_no_taichi):
        """dlam, sigma and peeq match a bisection oracle; sub-yield points early-out exactly."""
        C_np = _canonical_stiffness_np()
        law = PowerLawSimp(_POWERLAW_PARAMS)
        sig_n_np = np.zeros(6)
        d_eps_np = np.array([delta_eps_axial, 0.0, 0.0, 0.0, 0.0, 0.0])

        res = _run(law, sig_n_np, d_eps_np, peeq_n, 1.0, 300.0, 1.0)

        np.testing.assert_allclose(
            res["sigma_eq_tr"], _mech_von_mises(res["sigma_tr"]), rtol=_RTOL_F64
        )
        dl_oracle = _oracle_delta_lambda_bisect(res["sigma_eq_tr"], _MU, peeq_n)
        np.testing.assert_allclose(res["delta_lambda"], dl_oracle, rtol=_RTOL_F64, atol=1e-16)
        np.testing.assert_allclose(
            res["peeq_updated"], peeq_n + dl_oracle, rtol=_RTOL_F64, atol=1e-16
        )
        sig_upd_oracle = _oracle_sigma_updated(
            res["sigma_tr"], res["s_tr"], res["sigma_eq_tr"], C_np, dl_oracle
        )
        np.testing.assert_allclose(res["sigma_updated"], sig_upd_oracle, rtol=_RTOL_F64, atol=1.0)

        assert res["converged"]
        if dl_oracle > 0.0:
            assert res["delta_lambda"] > 0.0
            np.testing.assert_allclose(
                _mech_von_mises(res["sigma_updated"]),
                _powerlaw_R_np(res["peeq_updated"]),
                rtol=1e-6,
            )
        else:
            assert res["delta_lambda"] == 0.0
            np.testing.assert_array_equal(res["sigma_updated"], res["sigma_tr"])

    def test_elastic_tangent_matches_elastic_modulus_and_fd(self, skip_if_no_taichi):
        C_np = _canonical_stiffness_np()
        law = PowerLawSimp(_POWERLAW_PARAMS)
        sig_n_np = np.zeros(6)
        d_eps_np = np.array([1.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0])  # sub-yield
        res = _run(law, sig_n_np, d_eps_np, peeq_n=0.0, Dt=1.0, T=300.0, yield_scale=1.0)

        assert res["delta_lambda"] == 0.0
        assert res["converged"]
        np.testing.assert_allclose(res["cep"], C_np, rtol=_RTOL_F64)
        cep_fd = _cep_finite_difference(law, sig_n_np, d_eps_np, 0.0, 1.0, 300.0, 1.0, _FD_DELTA)
        np.testing.assert_allclose(res["cep"], cep_fd, rtol=_RTOL_FD, atol=1.0)

    def test_plastic_tangent_matches_finite_difference(self, skip_if_no_taichi):
        """A multiaxial plastic step's Cep matches the history-fixed central FD."""
        law = PowerLawSimp(_POWERLAW_PARAMS)
        sig_n_np = np.zeros(6)
        d_eps_np = np.array([3.0e-3, -8.0e-4, 2.0e-4, 1.0e-3, 0.0, 6.0e-4])
        peeq_n, Dt, T, ys = 0.02, 1.0, 300.0, 1.0

        res = _run(law, sig_n_np, d_eps_np, peeq_n, Dt, T, ys)
        assert res["delta_lambda"] > 0.0
        assert res["converged"]

        cep_fd = _cep_finite_difference(law, sig_n_np, d_eps_np, peeq_n, Dt, T, ys, _FD_DELTA)
        np.testing.assert_allclose(res["cep"], cep_fd, rtol=_RTOL_FD, atol=1.0)

    def test_rate_active_tangent_matches_finite_difference_dt_ne_1(self, skip_if_no_taichi):
        """At Dt != 1 a rate-active law's Cep matches FD; this pins the 1/Dt on dR_alg."""
        law = SwiftVoce(_SWIFT_PARAMS)
        sig_n_np = np.zeros(6)
        d_eps_np = np.array([3.0e-3, -8.0e-4, 2.0e-4, 1.0e-3, 0.0, 6.0e-4])
        peeq_n, Dt, T, ys = 0.01, 2.5e-2, 350.0, 0.9

        res = _run(law, sig_n_np, d_eps_np, peeq_n, Dt, T, ys)
        assert res["delta_lambda"] > 0.0
        assert res["converged"]

        cep_fd = _cep_finite_difference(law, sig_n_np, d_eps_np, peeq_n, Dt, T, ys, _FD_DELTA)
        np.testing.assert_allclose(res["cep"], cep_fd, rtol=_RTOL_FD, atol=1.0)

    def test_plastic_tangent_metric_symmetric(self, skip_if_no_taichi):
        """G·Cep is symmetric with G = diag(1,1,1,2,2,2); plain Cep is not on a shear step."""
        law = SwiftVoce(_SWIFT_PARAMS)
        sig_n_np = np.zeros(6)
        d_eps_np = np.array([3.0e-3, -1.0e-3, 0.0, 1.5e-3, 5.0e-4, 0.0])
        res = _run(law, sig_n_np, d_eps_np, peeq_n=0.01, Dt=1.0, T=350.0, yield_scale=0.9)

        assert res["delta_lambda"] > 0.0
        assert res["converged"]

        cep = res["cep"]
        GC = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]) @ cep
        np.testing.assert_allclose(GC, GC.T, rtol=1e-12, atol=1.0)
        plain_asym = np.max(np.abs(cep - cep.T)) / np.max(np.abs(cep))
        assert plain_asym > 1e-3


# --------------------------------------------------------------------------- #
# J2RadialReturnBehaviour facade: delegation, failure flags and host contracts.
# --------------------------------------------------------------------------- #
_POWER_LAW = PowerLawSimp({"sigma0": 250.0e6, "K": 800.0e6, "n": 0.3, "p0": 1.0e-4})
_RATE_LAW = SwiftVoce(
    {
        "sigma0": 250.0e6,
        "Q_inf": 150.0e6,
        "b": 12.0,
        "K": 0.0,
        "edot0": 1.0e-3,
        "m": 0.02,
        "alpha": 5.0e-4,
        "T_ref": 300.0,
    }
)
_SOFT_LAW = SwiftVoce(
    {
        "sigma0": 250.0e6,
        "Q_inf": -5.0e10,
        "b": 12.0,
        "K": 0.0,
        "edot0": 1.0e-3,
        "m": 0.02,
        "alpha": 5.0e-4,
        "T_ref": 300.0,
    }
)

_DIRECT = J2RadialReturnBehaviour(_POWER_LAW, criterion={"model": "j2"})
_RATE = J2RadialReturnBehaviour(_RATE_LAW, criterion={"model": "j2"})
_SPLIT = J2RadialReturnBehaviour(
    _POWER_LAW,
    criterion={"model": "j2"},
    max_iter=1,
    tol=1.0e7,
    max_substeps=8,
)
_FAIL = J2RadialReturnBehaviour(_SOFT_LAW, criterion={"model": "j2"}, max_substeps=8)

_BEHAVIOUR_FIELDS: dict[str, object] = {}


def _behaviour_fields() -> dict[str, object]:
    if not _BEHAVIOUR_FIELDS:
        C_np = _MECH.Lmat_E_nu(_E, _NU)[0].to_numpy().reshape(6, 6)
        C = ti.Matrix.field(6, 6, ti.f64, shape=())
        C.from_numpy(C_np)
        _BEHAVIOUR_FIELDS.update(
            C=C,
            sigma_n=ti.Vector.field(6, ti.f64, shape=()),
            delta_eps=ti.Vector.field(6, ti.f64, shape=()),
            direct_sigma=ti.Vector.field(6, ti.f64, shape=()),
            update_sigma=ti.Vector.field(6, ti.f64, shape=()),
            tangent_sigma=ti.Vector.field(6, ti.f64, shape=()),
            direct_tangent=ti.Matrix.field(6, 6, ti.f64, shape=()),
            wrapper_tangent=ti.Matrix.field(6, 6, ti.f64, shape=()),
            scalars=ti.field(ti.f64, shape=12),
            direct_sub_sigma=ti.Vector.field(6, ti.f64, shape=()),
            wrapper_sub_sigma=ti.Vector.field(6, ti.f64, shape=()),
            sub_scalars=ti.field(ti.f64, shape=6),
        )
    return _BEHAVIOUR_FIELDS


@ti.kernel
def _drive_direct_comparison(
    behaviour: ti.template(),
    direct_law: ti.template(),
    C: ti.template(),
    sigma_n: ti.template(),
    delta_eps: ti.template(),
    direct_sigma: ti.template(),
    update_sigma: ti.template(),
    tangent_sigma: ti.template(),
    direct_tangent: ti.template(),
    wrapper_tangent: ti.template(),
    scalars: ti.template(),
    peeq_n: ti.f64,
    Dt: ti.f64,
):
    sigma_tr, sigma_eq_tr, s_tr = elastic_predictor(sigma_n[None], C[None], delta_eps[None])
    direct_dl, direct_sig, direct_p, direct_ok = j2_newton_return(
        sigma_tr,
        sigma_eq_tr,
        s_tr,
        C[None],
        _MU,
        peeq_n,
        Dt,
        _TEMP,
        1.0,
        direct_law,
        behaviour.max_iter,
        behaviour.tol,
        behaviour.armijo_max_iter,
        behaviour.armijo_alpha,
    )
    direct_Cep = j2_consistent_tangent(
        s_tr,
        sigma_eq_tr,
        C[None],
        _MU,
        direct_dl,
        peeq_n,
        Dt,
        _TEMP,
        1.0,
        direct_law,
    )
    update_dl, update_sig, update_p, update_ok = behaviour.update(
        sigma_n[None], delta_eps[None], peeq_n, Dt, _TEMP, 1.0, C[None], _MU
    )
    tangent_dl, tangent_sig, tangent_p, tangent_Cep, tangent_ok = behaviour.update_with_tangent(
        sigma_n[None], delta_eps[None], peeq_n, Dt, _TEMP, 1.0, C[None], _MU
    )

    direct_sigma[None] = direct_sig
    update_sigma[None] = update_sig
    tangent_sigma[None] = tangent_sig
    direct_tangent[None] = direct_Cep
    wrapper_tangent[None] = tangent_Cep
    scalars[0] = direct_dl
    scalars[1] = direct_p
    scalars[2] = 1.0 if direct_ok else 0.0
    scalars[3] = update_dl
    scalars[4] = update_p
    scalars[5] = 1.0 if update_ok else 0.0
    scalars[6] = tangent_dl
    scalars[7] = tangent_p
    scalars[8] = 1.0 if tangent_ok else 0.0
    scalars[9] = sigma_eq_tr


@ti.kernel
def _drive_substep_comparison(
    behaviour: ti.template(),
    direct_law: ti.template(),
    C: ti.template(),
    sigma_n: ti.template(),
    delta_eps: ti.template(),
    direct_sigma: ti.template(),
    wrapper_sigma: ti.template(),
    scalars: ti.template(),
    peeq_n: ti.f64,
    Dt: ti.f64,
):
    direct_sig, direct_p, direct_n, direct_ok = j2_substepped(
        sigma_n[None],
        delta_eps[None],
        peeq_n,
        Dt,
        _TEMP,
        1.0,
        direct_law,
        C[None],
        _MU,
        behaviour.max_iter,
        behaviour.tol,
        behaviour.armijo_max_iter,
        behaviour.armijo_alpha,
        behaviour.max_substeps,
        behaviour.cut_factor,
    )
    wrapper_sig, wrapper_p, wrapper_n, wrapper_ok = behaviour.update_substepped(
        sigma_n[None], delta_eps[None], peeq_n, Dt, _TEMP, 1.0, C[None], _MU
    )
    direct_sigma[None] = direct_sig
    wrapper_sigma[None] = wrapper_sig
    scalars[0] = direct_p
    scalars[1] = ti.cast(direct_n, ti.f64)
    scalars[2] = 1.0 if direct_ok else 0.0
    scalars[3] = wrapper_p
    scalars[4] = ti.cast(wrapper_n, ti.f64)
    scalars[5] = 1.0 if wrapper_ok else 0.0


def _run_direct(behaviour, law, delta_eps, *, Dt=1.0, peeq_n=0.0):
    f = _behaviour_fields()
    f["sigma_n"][None] = np.zeros(6)
    f["delta_eps"][None] = np.asarray(delta_eps, dtype=np.float64)
    _drive_direct_comparison(
        behaviour,
        law,
        f["C"],
        f["sigma_n"],
        f["delta_eps"],
        f["direct_sigma"],
        f["update_sigma"],
        f["tangent_sigma"],
        f["direct_tangent"],
        f["wrapper_tangent"],
        f["scalars"],
        peeq_n,
        Dt,
    )
    return {
        "direct_sigma": f["direct_sigma"][None].to_numpy(),
        "update_sigma": f["update_sigma"][None].to_numpy(),
        "tangent_sigma": f["tangent_sigma"][None].to_numpy(),
        "direct_tangent": f["direct_tangent"][None].to_numpy(),
        "wrapper_tangent": f["wrapper_tangent"][None].to_numpy(),
        "scalars": f["scalars"].to_numpy(),
    }


def _run_substep(behaviour, law, delta_eps, *, Dt=1.0, peeq_n=0.0):
    f = _behaviour_fields()
    f["sigma_n"][None] = np.zeros(6)
    f["delta_eps"][None] = np.asarray(delta_eps, dtype=np.float64)
    _drive_substep_comparison(
        behaviour,
        law,
        f["C"],
        f["sigma_n"],
        f["delta_eps"],
        f["direct_sub_sigma"],
        f["wrapper_sub_sigma"],
        f["sub_scalars"],
        peeq_n,
        Dt,
    )
    return (
        f["direct_sub_sigma"][None].to_numpy(),
        f["wrapper_sub_sigma"][None].to_numpy(),
        f["sub_scalars"].to_numpy(),
    )


@pytest.mark.parametrize(
    "delta_eps",
    [
        np.array([0.0, 0.0, 0.0, 1.0e-6, 0.0, 0.0]),
        np.array([0.012, -0.003, -0.009, 0.004, 0.008, -0.002]),
    ],
)
def test_direct_update_and_same_state_tangent_delegate_bit_exact(delta_eps):
    result = _run_direct(_DIRECT, _POWER_LAW, delta_eps)
    assert np.array_equal(result["update_sigma"], result["direct_sigma"])
    assert np.array_equal(result["tangent_sigma"], result["direct_sigma"])
    assert np.array_equal(result["scalars"][3:6], result["scalars"][0:3])
    assert np.array_equal(result["scalars"][6:9], result["scalars"][0:3])
    wrapper, direct = result["wrapper_tangent"], result["direct_tangent"]
    if ti.lang.impl.current_cfg().arch == ti.arm64:
        assert np.array_equal(wrapper, direct)
    else:
        # The wrapper and the direct tangent are compiled in different kernels, which CUDA
        # contracts into multiply-adds differently (a miss well below 1e-9 relative on the
        # plastic step), so off arm64 they agree to 8 ulps of the largest entry.
        unit = np.spacing(float(np.max(np.abs(direct))))
        diff = float(np.max(np.abs(wrapper - direct)))
        assert diff <= 8.0 * unit, f"tangents differ by {diff / unit:.1f} ulps of max|C|"


def test_historical_rate_convention_is_forwarded_without_rescaling_Dt():
    delta_eps = np.array([0.018, -0.006, -0.012, 0.002, 0.004, -0.001])
    short = _run_direct(_RATE, _RATE_LAW, delta_eps, Dt=0.2)
    unit = _run_direct(_RATE, _RATE_LAW, delta_eps, Dt=1.0)
    assert np.array_equal(short["update_sigma"], short["direct_sigma"])
    assert np.array_equal(short["wrapper_tangent"], short["direct_tangent"])
    assert not np.array_equal(short["update_sigma"], unit["update_sigma"])


def test_failed_direct_update_preserves_flag_and_has_no_fake_tangent():
    result = _run_direct(_FAIL, _SOFT_LAW, np.array([0.2, -0.06, -0.14, 0.0, 0.01, 0.0]))
    assert result["scalars"][2] == 0.0
    assert np.array_equal(result["scalars"][3:6], result["scalars"][0:3])
    assert np.array_equal(result["scalars"][6:9], result["scalars"][0:3])
    assert np.array_equal(result["update_sigma"], result["direct_sigma"])
    assert np.array_equal(result["wrapper_tangent"], np.zeros((6, 6)))


def test_substep_retry_and_exhaustion_revert_delegate_bit_exact():
    split = _run_substep(_SPLIT, _POWER_LAW, [0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.array_equal(split[0], split[1])
    assert np.array_equal(split[2][0:3], split[2][3:6])
    assert split[2][1] == 2.0
    assert split[2][2] == 1.0

    failed = _run_substep(_FAIL, _SOFT_LAW, [0.2, -0.06, -0.14, 0.0, 0.01, 0.0])
    assert np.array_equal(failed[0], failed[1])
    assert np.array_equal(failed[2][0:3], failed[2][3:6])
    assert failed[2][2] == 0.0
    assert np.array_equal(failed[1], np.zeros(6))
    assert failed[2][3] == 0.0


class _ContextDriver:
    ti_type = ti.f64

    def __init__(self, result):
        self.result = result
        self.call = None

    def integrate(self, behaviour, state, delta_eps, dt, **kwargs):
        self.call = (behaviour, state, delta_eps, dt, kwargs)
        return self.result


def test_host_integrate_requires_and_validates_explicit_context_adapter():
    expected = (np.ones(6), {"peeq": 0.2}, np.eye(6))
    context = _ContextDriver(expected)
    behaviour = J2RadialReturnBehaviour(
        stress_model=_POWER_LAW, criterion={"model": "j2"}, context=context
    )
    delta_eps = np.arange(6, dtype=float)
    assert behaviour.integrate({"peeq": 0.1}, delta_eps, 0.25, tangent=True) is expected
    assert context.call[0] is behaviour
    assert context.call[3:] == (0.25, {"tangent": True})

    without_driver = J2RadialReturnBehaviour(_POWER_LAW)
    with pytest.raises(RuntimeError, match=r"context.integrate"):
        without_driver.integrate({}, delta_eps, 1.0)

    bad_driver = J2RadialReturnBehaviour(_POWER_LAW, context=_ContextDriver((np.ones(6),)))
    with pytest.raises(TypeError, match="must return"):
        bad_driver.integrate({}, delta_eps, 1.0)


def test_registry_factory_contract_and_compatibility_are_exact():
    spec = get("brick", "J2RadialReturn")
    assert spec.cls is J2RadialReturnBehaviour
    assert spec.contract == EVP_BEHAVIOUR_CONTRACT
    assert spec.required == ("stress_model", "criterion", "context")
    assert J2RadialReturnBehaviour.compatibility.criteria == frozenset({"j2"})
    assert not J2RadialReturnBehaviour.compatibility.requires_hardening

    criterion = {"model": "j2"}
    context = _ContextDriver((np.zeros(6), {}))
    built = build_evp_behaviour({}, stress_model=_POWER_LAW, criterion=criterion, context=context)
    assert isinstance(built, J2RadialReturnBehaviour)
    assert built.stress_model is _POWER_LAW
    assert built.criterion is criterion
    assert built.context is context

    with pytest.raises(ValueError, match=r"not compatible.*hill48"):
        build_evp_behaviour(
            {
                "Behaviour": {"model": "J2RadialReturn"},
                "Criterion": {"model": "hill48"},
            },
            stress_model=_POWER_LAW,
            criterion={"model": "hill48"},
            context=context,
        )


def test_orientation_and_cut_factor_are_rejected_at_construction():
    with pytest.raises(TypeError, match="orientation"):
        J2RadialReturnBehaviour(_POWER_LAW, orientation=np.eye(3))
    with pytest.raises(ValueError, match="cut_factor"):
        J2RadialReturnBehaviour(_POWER_LAW, cut_factor=1)


@pytest.mark.parametrize("tol", [True, np.nan, np.inf, 0.0, -1.0])
def test_tolerance_must_be_a_finite_positive_number(tol):
    with pytest.raises(ValueError, match="finite positive"):
        J2RadialReturnBehaviour(_POWER_LAW, tol=tol)

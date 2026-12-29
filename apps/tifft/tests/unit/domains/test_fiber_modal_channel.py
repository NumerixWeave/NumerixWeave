"""FiberModalChannel -- the compact AT1 rupture channel of one fiber family.

Constants, residual, frozen FISTA subproblem, preconditioner window, the
``apply_D`` gather/scatter and the ``describe()`` record. Every device quantity
is checked against a host dense formula built from ``operator.dense()``.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi objects below.

import gc
import hashlib
import math
import os

import numpy as np
import pytest
import taichi as ti

from tifft.domains.fiber_modal_channel import FiberModalChannel

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

DIMS = (8, 8, 4)
H_SP = (0.025, 0.025, 0.025)
G_F = 2.0
ELL_F = 0.0589
KAPPA = 1.0e-4
CAP = 0.999


@pytest.fixture(autouse=True)
def _ti():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()


def _union():
    """A 2-voxel-thick x-slab (periodic in x) plus a separate 2x2x2 block."""
    act = np.zeros(DIMS, dtype=bool)
    act[:, 1:3, 0:3] = True
    act[4:6, 5:7, 1:3] = True
    return act


def _channel(act=None, **kw):
    args = {
        "name": "warp",
        "mat_id": 2,
        "runtime_phase_id": 1,
        "axis": (1.0, 0.0, 0.0),
        "active": _union() if act is None else act,
        "spacing": H_SP,
        "G_F": G_F,
        "ell_F": ELL_F,
        "kappa": KAPPA,
        "upper_cap": CAP,
    }
    args.update(kw)
    return FiberModalChannel(**args)


def _f(n):
    return ti.field(ti.f64, shape=(n,))


def _host_R(ch, K, phi, H):
    return ch.S_F - 2.0 * (1.0 - KAPPA) * (1.0 - phi) * H + K @ phi


def test_constants_and_residual_match_dense_formula():
    ch = _channel()
    assert ch.c_alpha == pytest.approx(8.0 / 3.0)
    assert pytest.approx(G_F / (8.0 / 3.0 * ELL_F), rel=1e-14) == ch.S_F
    assert ch.q_F == pytest.approx(2.0 * G_F * ELL_F / (8.0 / 3.0), rel=1e-14)
    assert ch.H_c == pytest.approx(3.0 * G_F / (16.0 * (1.0 - KAPPA) * ELL_F), rel=1e-14)
    assert ch.ndof == int(_union().sum())
    assert np.array_equal(ch.dof_to_flat, np.flatnonzero(_union().reshape(-1)))
    K = ch.operator.dense()
    rng = np.random.default_rng(3)
    phi = rng.uniform(0.0, 0.9, ch.ndof)
    H = rng.uniform(0.0, 3.0 * ch.H_c, ch.ndof)
    ch.install(phi)
    ch.H.from_numpy(H)
    ch.residual()
    ref = _host_R(ch, K, phi, H)
    np.testing.assert_allclose(ch.residual_numpy(), ref, rtol=1e-12, atol=1e-10 * ch.S_F)
    # natural map vs host
    lo = np.zeros(ch.ndof)
    up = np.full(ch.ndof, CAP)
    nm = ch.natural_map(lower_np=lo, upper_np=up)
    n_ref = phi - np.clip(phi - ref / ch.S_F, lo, up)
    assert nm["max"] == pytest.approx(np.abs(n_ref).max(), rel=1e-10)
    assert nm["rms"] == pytest.approx(math.sqrt(np.mean(n_ref**2)), rel=1e-10)
    assert nm["l2"] == pytest.approx(np.linalg.norm(n_ref), rel=1e-10)
    assert nm["finite"] and nm["n_dofs"] == ch.ndof and nm["scale_S_F"] == ch.S_F


def test_frozen_quadratic_identity_and_safe_lipschitz():
    ch = _channel()
    K = ch.operator.dense()
    rng = np.random.default_rng(5)
    H = rng.uniform(0.0, 2.0 * ch.H_c, ch.ndof)
    H[::7] = 0.0  # fiber-compressed voxels: zero mass, still exact
    phi = rng.uniform(0.0, 0.5, ch.ndof)
    ch.H.from_numpy(H)
    maj = ch.frozen_system()
    m = 2.0 * (1.0 - KAPPA) * H
    A = np.diag(m) + K
    b = m - ch.S_F
    np.testing.assert_allclose(A @ phi - b, _host_R(ch, K, phi, H), rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(ch._m.to_numpy(), m, rtol=1e-14)
    np.testing.assert_allclose(ch._b.to_numpy(), b, rtol=1e-14)
    lam_max = float(np.linalg.eigvalsh(A).max())
    assert maj["L_safe"] >= lam_max * (1.0 - 1e-12)
    assert maj["L_safe"] == pytest.approx(maj["mass_max"] + maj["K_row_sum_bound"])


def test_solve_frozen_supercritical_reaches_the_natural_map_tolerances():
    ch = _channel()
    ndof = ch.ndof
    H = np.full(ndof, 0.3 * ch.H_c)
    flat = ch.dof_to_flat
    i = np.unravel_index(flat, DIMS)[0]
    H[(i >= 2) & (i <= 4)] = 4.0 * ch.H_c  # a supercritical band across the slab
    ch.H.from_numpy(H)
    lo = np.zeros(ndof)
    up = np.full(ndof, CAP)
    rec, phi_next = ch.solve_frozen(
        anchor=np.zeros(ndof),
        lower=lo,
        upper=up,
        max_iterations=20000,
        certificate_tol=1e-8,
        tol_max=1e-7,
        tol_rms=1e-8,
    )
    assert rec["passed"], rec
    assert rec["status"] == "converged"
    assert phi_next is not None
    assert np.all(phi_next >= lo) and np.all(phi_next <= up)
    assert phi_next.max() > 0.1  # the band actually broke
    assert rec["final_natural_map"]["max"] <= 1e-7
    # the channel's state is untouched; the caller installs
    assert np.all(ch.phi_numpy() == 0.0)
    # independent host re-measure
    K = ch.operator.dense()
    R = _host_R(ch, K, phi_next, H)
    n_ref = phi_next - np.clip(phi_next - R / ch.S_F, lo, up)
    assert np.abs(n_ref).max() <= 1e-7 * (1 + 1e-6)
    for key in ("majorizer", "initial_natural_map", "fista", "bound_activity"):
        assert key in rec
    assert rec["fista"]["converged"] and rec["operator_applications"] > 0
    assert set(rec["majorizer"]) >= {"L_safe", "mass_max", "K_row_sum_bound"}
    w = ch.work()
    assert w["fista_solves"] == 1 and w["fista_iterations"] == rec["fista"]["iterations"]


def test_solve_frozen_subcritical_is_converged_initial_at_zero():
    ch = _channel()
    rng = np.random.default_rng(9)
    ch.H.from_numpy(rng.uniform(0.0, 0.99 * ch.H_c, ch.ndof))
    rec, phi_next = ch.solve_frozen(
        anchor=np.zeros(ch.ndof),
        lower=np.zeros(ch.ndof),
        upper=np.full(ch.ndof, CAP),
        max_iterations=100,
        certificate_tol=1e-8,
        tol_max=1e-7,
        tol_rms=1e-8,
    )
    assert rec["status"] == "converged_initial" and rec["passed"]
    assert "fista" not in rec
    assert np.all(phi_next == 0.0)
    assert ch.work()["fista_solves"] == 0


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_solve_frozen_refuses_a_nonfinite_residual_at_the_lower_bound(value):
    """The clip returns the bound for a NaN trial, so the map alone reads zero there."""
    ch = _channel()
    ch.H.from_numpy(np.full(ch.ndof, 0.5 * ch.H_c))  # subcritical: phi = 0 is the solution
    apply_k = ch._apply_K_add

    def poisoned(y, x):
        apply_k(y, x)
        y[3] = value

    ch._apply_K_add = poisoned
    rec, phi_next = ch.solve_frozen(
        anchor=np.zeros(ch.ndof),
        lower=np.zeros(ch.ndof),
        upper=np.full(ch.ndof, CAP),
        max_iterations=20,
        certificate_tol=1e-8,
        tol_max=1e-7,
        tol_rms=1e-8,
    )
    assert rec["status"] == "fista_not_certified" and not rec["passed"]
    assert phi_next is None
    assert rec["fista"]["stop_reason"] == "nonfinite"
    for key in ("initial_natural_map", "final_natural_map"):
        assert rec[key]["finite"] is False
        assert math.isnan(rec[key]["max"]) and math.isnan(rec[key]["rms"])


def test_frozen_system_counts_nonfinite_drives_only():
    ch = _channel()
    H = np.zeros(ch.ndof)
    for value, count in ((np.nan, 1), (np.inf, 1), (-np.inf, 1), (1.5e300, 0)):
        H[3] = value
        ch.H.from_numpy(H)
        assert ch.frozen_system()["H_nonfinite"] == count


def test_solve_frozen_refuses_a_negative_drive():
    ch = _channel()
    H = np.full(ch.ndof, ch.H_c)
    H[0] = -1.0
    ch.H.from_numpy(H)
    rec, phi_next = ch.solve_frozen(
        anchor=np.zeros(ch.ndof),
        lower=np.zeros(ch.ndof),
        upper=np.full(ch.ndof, CAP),
        max_iterations=10,
        certificate_tol=1e-8,
        tol_max=1e-7,
        tol_rms=1e-8,
    )
    assert rec["status"] == "fiber_phase_invalid_drive" and not rec["passed"]
    assert phi_next is None


def test_apply_D_gather_scatter_against_dense():
    act = _union()
    ch = _channel(act)
    K = ch.operator.dense()
    rng = np.random.default_rng(11)
    H = rng.uniform(0.0, 2.0 * ch.H_c, ch.ndof)
    ch.H.from_numpy(H)
    D = np.diag(2.0 * (1.0 - KAPPA) * H) + K
    v = rng.standard_normal(ch.ndof)
    vf, of = _f(ch.ndof), _f(ch.ndof)
    vf.from_numpy(v)
    ch.apply_D(of, vf)
    np.testing.assert_allclose(of.to_numpy(), D @ v, rtol=1e-12, atol=1e-9)
    # full-lattice twin, with garbage outside the union
    vfull_np = rng.standard_normal(DIMS)
    vfull_np.reshape(-1)[ch.dof_to_flat] = v
    vfull = ti.field(ti.f64, shape=DIMS)
    ofull = ti.field(ti.f64, shape=DIMS)
    vfull.from_numpy(vfull_np)
    ofull.fill(123.0)
    ch.apply_D_full(ofull, vfull)
    out = ofull.to_numpy()
    assert np.all(out[~act] == 0.0)
    np.testing.assert_allclose(out.reshape(-1)[ch.dof_to_flat], D @ v, rtol=1e-12, atol=1e-9)
    # gather / scatter round trip
    cf = _f(ch.ndof)
    ch.gather(cf, vfull)
    np.testing.assert_array_equal(cf.to_numpy(), v)
    ch.scatter(ofull, cf)
    back = ofull.to_numpy()
    assert np.all(back[~act] == 0.0)
    np.testing.assert_array_equal(back[act], vfull_np[act])
    # install scatters into phi_full
    ch.install(np.abs(v) * 0.1)
    pf = ch.phi_full.to_numpy()
    assert np.all(pf[~act] == 0.0)
    np.testing.assert_allclose(pf.reshape(-1)[ch.dof_to_flat], np.abs(v) * 0.1, rtol=0)
    assert ch.work()["D_applications"] == 2


def test_corner_field_is_the_lattice_checkerboard():
    ch = _channel()
    ijk = np.stack(np.unravel_index(ch.dof_to_flat, DIMS))
    np.testing.assert_array_equal(ch.corner.to_numpy(), (-1.0) ** ijk.sum(axis=0))


def _realistic_H(ch, seed=13):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.5, 3.0, ch.ndof) * ch.H_c


def test_refresh_precond_window_and_free_set_empty():
    ch = _channel()
    ch.H.from_numpy(_realistic_H(ch))
    ch.load_free_mask(np.zeros(ch.ndof))
    rep = ch.refresh_precond()
    assert rep["free_set_empty"] is True and rep["n_free"] == 0
    assert rep["checkerboard_ratio"] is None
    mask = np.ones(ch.ndof)
    mask[::5] = 0.0
    ch.load_free_mask(mask)
    mf = ch.mask_full.to_numpy()
    assert np.all(mf[~_union()] == 0.0)
    rep = ch.refresh_precond()
    print("P_F window (degree 6):", rep)
    assert rep["free_set_empty"] is False and rep["n_free"] == int(mask.sum())
    assert 0.5 < rep["checkerboard_ratio"] < 2.0
    assert rep["lower_edge"] == 1.0 and rep["n_dofs"] == ch.ndof
    for key in ("mass_peak", "relative_floor", "floor", "degree", "lambda_max", "beta", "alpha"):
        assert key in rep
    peak = 2.0 * (1.0 - KAPPA) * _realistic_H(ch).max()
    assert rep["mass_peak"] == pytest.approx(peak, rel=1e-14)
    assert rep["floor"] == pytest.approx(1e-3 * max(peak, ch.S_F), rel=1e-14)


def test_precond_before_initiation_floors_on_S_F():
    ch = _channel()
    ch.load_free_mask(np.ones(ch.ndof))
    rep = ch.refresh_precond()  # H == 0 everywhere
    assert rep["mass_peak"] == 0.0
    assert rep["floor"] == pytest.approx(1e-3 * ch.S_F)
    assert np.all(ch.mass_tilde.to_numpy() == pytest.approx(1e-3 * ch.S_F))


def test_precond_inverts_P_F_on_the_free_set_at_high_degree():
    act = _union()
    ch = _channel(act, precond_degree=20)
    H = _realistic_H(ch)
    ch.H.from_numpy(H)
    mask = np.ones(ch.ndof)
    mask[::4] = 0.0
    ch.load_free_mask(mask)
    rep = ch.refresh_precond()
    K = ch.operator.dense()
    mt = np.maximum(np.abs(2.0 * (1.0 - KAPPA) * H), 1e-3 * max(rep["mass_peak"], ch.S_F))
    np.testing.assert_allclose(ch.mass_tilde.to_numpy(), mt, rtol=1e-14)
    P = np.diag(mt) + K
    free = mask > 0.0
    P_FF = P[np.ix_(free, free)]
    rng = np.random.default_rng(17)
    v = np.zeros(ch.ndof)
    v[free] = rng.standard_normal(int(free.sum()))
    r = np.zeros(ch.ndof)
    r[free] = P_FF @ v[free]
    r_full_np = np.zeros(DIMS)
    r_full_np.reshape(-1)[ch.dof_to_flat] = r
    r_full = ti.field(ti.f64, shape=DIMS)
    z_full = ti.field(ti.f64, shape=DIMS)
    r_full.from_numpy(r_full_np)
    ch.precond.apply(z_full, r_full)
    z_np = z_full.to_numpy()
    assert np.all(z_np[~act] == 0.0)
    z = z_np.reshape(-1)[ch.dof_to_flat]
    assert np.all(z[~free] == 0.0)
    err = np.linalg.norm(z[free] - v[free]) / np.linalg.norm(v[free])
    print(f"P_F^-1 P_F v relative error at degree 20: {err:.3e}; window {rep}")
    # Chebyshev on [1, beta] with beta ~ 129: 2 ((sqrt(k)-1)/(sqrt(k)+1))^20 ~ 0.06
    assert err < 0.1
    assert ch.precond.applications == 1 and ch.work()["precond_applications"] == 1


def test_refusals():
    with pytest.raises(ValueError, match="ell_F/h"):
        _channel(ell_F=1.9 * H_SP[0])
    act = _union()
    act[0, 6, 3] = True  # an isolated voxel (no active neighbour)
    with pytest.raises(ValueError, match="isolated"):
        _channel(act)
    ch = _channel(act, isolated_voxels="local_only")
    assert ch.coverage.n_isolated == 1
    with pytest.raises(ValueError, match="empty"):
        _channel(np.zeros(DIMS, dtype=bool))
    with pytest.raises(ValueError, match="kappa"):
        _channel(kappa=0.0)
    with pytest.raises(ValueError, match="G_F"):
        _channel(G_F=float("nan"))
    with pytest.raises(ValueError, match="spacing"):
        _channel(spacing=(0.025, 0.025))


def test_describe_fields_and_stable_dof_hash():
    ch = _channel()
    d = ch.describe()
    for key in (
        "name",
        "mat_id",
        "runtime_phase_id",
        "axis",
        "law",
        "G_F",
        "ell_F",
        "ell_over_h",
        "S_F",
        "q_F",
        "H_c",
        "kappa",
        "upper_cap",
        "coverage",
        "n_dofs",
        "dof_map_sha256",
        "operator",
        "mu_F",
    ):
        assert key in d
    assert d["mu_F"] == 0.0 and d["n_dofs"] == ch.ndof
    assert d["ell_over_h"] == pytest.approx([ELL_F / h for h in H_SP])
    expect = hashlib.sha256(np.flatnonzero(_union().reshape(-1)).astype(np.int64).tobytes())
    assert d["dof_map_sha256"] == expect.hexdigest() == _channel().describe()["dof_map_sha256"]
    assert set(ch.work()) == {
        "residual_evaluations",
        "natural_map_evaluations",
        "fista_solves",
        "fista_iterations",
        "operator_applications",
        "precond_refreshes",
        "precond_applications",
        "D_applications",
    }

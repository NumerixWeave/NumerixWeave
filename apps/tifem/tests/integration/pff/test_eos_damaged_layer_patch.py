"""A hot, sheared-out HEX8 layer under explicit dynamics stays bounded with the EOS return.

45 HEX8 elements (3 x 3 x 5, 10 um cells) of the Zhang 2023 SS304L material (Johnson-Cook,
Mie-Grueneisen, coupled ASB/spall degradation). The middle layer starts fully damaged
(``d_s = 0.2``, ``d_t = 0.99``, combined ``ws ~ 1e-4``), plastically strained and hot
(``E = 25 GJ/m^3``); the top face moves with a shear and closing velocity, the bottom is fixed.

The Gauss-point stress is ticonstit's ``CPP_EOS_eff`` at the kinematic ``J`` (2 x 2 x 2 Gauss
points, Cauchy force on the end configuration, lumped mass, central difference), the same
return the explicit VPF route calls. Heating the EOS energy by the undegraded flow stress let
the damaged layer gain energy while it sheared for free; its compressive pressure then pushed
the layer open until it blew up after about 1400 steps. With the energy heated by the work the
degraded deviator does, the run stays bounded.
"""

import gc

import numpy as np
import pytest

_NX, _NY, _NZ, _H = 3, 3, 5, 10.0e-6
_DT = 1.185e-11
_N_STEPS = 2500
_RHO = 7900.0
_E0_DAMAGED = 25.0e9
_V_TOP = np.array([300.0, 0.0, -150.0])

_MATERIAL = {
    "id": 0,
    "regions": [0],
    "type": "JohnsonCook",
    "Physical": {"rho": _RHO, "cp": 500.0, "taylor_quinney": 0.9},
    "Elastic": {"E": 187.43e9, "nu": 0.3107},
    "Plastic": {
        "A": 0.1e9,
        "B": 1.072e9,
        "n": 0.34,
        "C": 0.05,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": 293.0,
        "T_melt": 1.0e12,
    },
    "EOS": {"eos_type": "Gruneisen", "C0": 4570.0, "S1": 1.48, "gamma0": 1.75, "a": 0.0},
    "PF_model": {
        "pf_type": "coupled",
        "params": {
            "asb": {
                "model": "canonical",
                "Gc": 7600.0,
                "ell": 1.0e-5,
                "xi": 0.0,
                "m": 2.0,
                "a1": 0.8,
                "a2": -0.5,
                "a3": 0.0,
                "c_alpha": 2.0,
                "kappa": 0.0,
                "eta_d": 0.0,
                "drive": {"elastic": True, "plastic": True, "plastic_work": "full"},
            },
            "spall": {
                "model": "zhang_spall_pfczm",
                "Gf": 1000.0,
                "ft": 2.0e9,
                "b": 1.0e-5,
                "volumetric_tangent": "eos",
                "kappa": 0.0,
                "eta_d": 0.0,
                "drive": {"elastic": True, "eos_energy": "full"},
            },
        },
    },
}

# HEX8 natural node coordinates, in the tifem node order.
_XI = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)


def _dN_dxi(p):
    t = 1.0 + _XI * p[None, :]
    d = np.empty((8, 3))
    d[:, 0] = _XI[:, 0] / 8.0 * t[:, 1] * t[:, 2]
    d[:, 1] = _XI[:, 1] / 8.0 * t[:, 0] * t[:, 2]
    d[:, 2] = _XI[:, 2] / 8.0 * t[:, 0] * t[:, 1]
    return d


_DN = np.stack([_dN_dxi(c / np.sqrt(3.0)) for c in _XI])  # (gp, node, xi)


def _gradients(xc):
    """``dN/dx`` (element, gp, node, x) and ``det(dx/dxi)`` (element, gp)."""
    jac = np.einsum("gai,eaj->egij", _DN, xc)
    return np.einsum("gai,egji->egaj", _DN, np.linalg.inv(jac)), np.linalg.det(jac)


def _mesh():
    g = [np.arange(n + 1) * _H for n in (_NX, _NY, _NZ)]
    X = np.array([[x, y, z] for z in g[2] for y in g[1] for x in g[0]])

    def nid(i, j, k):
        return i + (_NX + 1) * (j + (_NY + 1) * k)

    conn, layer = [], []
    for k in range(_NZ):
        for j in range(_NY):
            for i in range(_NX):
                lo = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k)]
                hi = [nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1)]
                conn.append(lo + hi + [nid(i, j + 1, k + 1)])
                layer.append(k)
    return X, np.array(conn), np.array(layer) == _NZ // 2


@pytest.fixture(scope="module")
def model(fresh_taichi_cpu_runtime):
    from tifem.Sim_managers.config.schema import MaterialConfig
    from tifem.Sim_managers.factories.material_factory import MaterialFactory

    ti = fresh_taichi_cpu_runtime
    m = MaterialFactory.create([MaterialConfig(**_MATERIAL)], ti_type=ti.f64)[0]
    assert m.has_asb and m.has_spall and m.has_eos
    m._pf_coupling_combined = True  # set by the operator factory for physics.damage coupling
    yield m
    del m
    gc.collect()


def _gp_kernel(model):
    import taichi as ti

    @ti.kernel
    def update(
        D: ti.types.ndarray(),
        s_eff: ti.types.ndarray(),
        s: ti.types.ndarray(),
        sc: ti.types.ndarray(),
        dt: ti.f64,
    ):
        # sc columns: peeq, El_Temp, J_np1, E, d_s, d_t, p_eos
        for g in range(D.shape[0]):
            so, seo, p, _e, t, _vm, _dep, p_eos, E1 = model.CPP_EOS_eff(
                D[g],
                s_eff[g],
                sc[g, 0],
                sc[g, 1],
                dt,
                sc[g, 2],
                sc[g, 3],
                d_s=sc[g, 4],
                d_t=sc[g, 5],
            )
            s[g] = so
            s_eff[g] = seo
            sc[g, 0] = p
            sc[g, 1] = t
            sc[g, 3] = E1
            sc[g, 6] = p_eos

    return update


def _voigt_to_matrix(sv):
    m = np.empty((*sv.shape[:-1], 3, 3))
    m[..., 0, 0], m[..., 1, 1], m[..., 2, 2] = sv[..., 0], sv[..., 1], sv[..., 2]
    m[..., 0, 1] = m[..., 1, 0] = sv[..., 3]
    m[..., 1, 2] = m[..., 2, 1] = sv[..., 4]
    m[..., 0, 2] = m[..., 2, 0] = sv[..., 5]
    return m


def test_hot_damaged_layer_stays_bounded(model):
    import taichi as ti

    X, conn, damaged = _mesh()
    ne, nn = len(conn), len(X)
    ng = 8 * ne
    _, det0 = _gradients(X[conn])
    mass = np.zeros(nn)
    for e in range(ne):
        np.add.at(mass, conn[e], _RHO * det0[e].sum() / 8.0)
    top = np.flatnonzero(np.isclose(X[:, 2], _NZ * _H))
    bottom = np.flatnonzero(np.isclose(X[:, 2], 0.0))
    free = np.setdiff1d(np.arange(nn), np.concatenate([top, bottom]))

    gp_damaged = np.repeat(damaged, 8)
    sc = np.zeros((ng, 7))
    sc[:, 0] = np.where(gp_damaged, 6.0, 0.3)
    sc[:, 1] = 293.0
    sc[:, 3] = np.where(gp_damaged, _E0_DAMAGED, 0.2e9)
    sc[:, 4] = np.where(gp_damaged, 0.2, 0.0)
    sc[:, 5] = np.where(gp_damaged, 0.99, 0.0)
    s_eff = np.zeros((ng, 6))

    # Affine velocity across the damaged layer, rigid above it.
    z0 = (_NZ // 2) * _H
    v = np.clip((X[:, 2] - z0) / _H, 0.0, 1.0)[:, None] * _V_TOP[None, :]
    u = np.zeros((nn, 3))
    f_int = np.zeros((nn, 3))

    nd_D = ti.Vector.ndarray(6, ti.f64, ng)
    nd_se = ti.Vector.ndarray(6, ti.f64, ng)
    nd_s = ti.Vector.ndarray(6, ti.f64, ng)
    nd_sc = ti.ndarray(ti.f64, (ng, 7))
    update = _gp_kernel(model)

    J_max = 0.0
    E_max = 0.0
    for n in range(_N_STEPS):
        if n > 0:
            v[free] -= _DT * f_int[free] / mass[free, None]
        v[top] = _V_TOP
        v[bottom] = 0.0
        du = _DT * v
        dNdx_mid, _ = _gradients((X + u + 0.5 * du)[conn])
        u = u + du
        dNdx_new, det_new = _gradients((X + u)[conn])
        L = np.einsum("eai,egaj->egij", v[conn], dNdx_mid)
        Dm = 0.5 * (L + np.swapaxes(L, -1, -2))
        Dv = np.stack(
            [
                Dm[..., 0, 0],
                Dm[..., 1, 1],
                Dm[..., 2, 2],
                Dm[..., 0, 1],
                Dm[..., 1, 2],
                Dm[..., 0, 2],
            ],
            -1,
        )
        J = det_new / det0
        assert np.all(J > 0.0), f"inverted element at step {n}"
        sc[:, 2] = J.reshape(-1)
        nd_D.from_numpy(Dv.reshape(ng, 6))
        nd_se.from_numpy(s_eff)
        nd_sc.from_numpy(sc)
        update(nd_D, nd_se, nd_s, nd_sc, _DT)
        s_eff, s, sc = nd_se.to_numpy(), nd_s.to_numpy(), nd_sc.to_numpy()
        assert np.all(np.isfinite(s)) and np.all(np.isfinite(sc)), f"non-finite state at step {n}"
        sig = _voigt_to_matrix(s.reshape(ne, 8, 6))
        fe = np.einsum("egij,egaj,eg->eai", sig, dNdx_new, det_new)
        f_int = np.zeros((nn, 3))
        np.add.at(f_int, conn.reshape(-1), fe.reshape(-1, 3))
        # Element volume ratio: the zero-energy hourglass modes of the sheared-out layer distort
        # single Gauss points, not the element volume.
        J_el = det_new.sum(axis=1) / det0.sum(axis=1)
        J_max = max(J_max, float(J_el[damaged].max()))
        E_max = max(E_max, float(sc[gp_damaged, 3].max()))

    # The layer is sheared almost for free, so its energy barely moves. It carries neither shear
    # nor tension (wt ~ 0), so it may open; the opening and the velocities stay bounded.
    # (Heated by the undegraded flow stress, E passed 1.3 E_0 here and the run blew up.)
    assert E_max < 1.01 * _E0_DAMAGED
    assert J_max < 10.0
    assert np.abs(v[free]).max() < 3.0 * np.abs(_V_TOP).max()

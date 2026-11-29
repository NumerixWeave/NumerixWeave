"""fem/12-like bar with a Mie-Grueneisen EOS: one-point HEX8 + hourglass control against full + F-bar.

A free 3 x 3 x 30 HEX8 bar (0.25 mm cubes) of AISI 4340 Johnson-Cook with coupled spall + ASB
phase field (``mean_stress_unilateral`` closure) and a Grueneisen EOS that owns the pressure. Half of the
cross-section of its first six layers starts at 400 m/s along the bar, the rest at rest: an
off-axis velocity jump that loads the hourglass modes, with no boundary condition, so momentum
and energy are closed. Explicit TL to 1.5 us, once with ``integration: reduced`` +
``hourglass_control: deviatoric_fluctuation`` and once with ``integration: full`` +
``volumetric: fbar`` (the reference without volumetric locking).

Checked on the stabilised run: momentum is conserved, the internal force never returns more work
than it received, the hourglass work is stored or dissipated (W_h = E_h + D_h, D_h non-decreasing),
every element's mean effective stress is minus the EOS pressure at the element J of the mean
deformation gradient, and on elastic steps the stiffness scale is the deviator factor the EOS return
applied (the closure tested at the same EOS mean stress). Against full + F-bar: the peak pressures
of the impact zone and the layer pressure histories along the bar.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.hourglass_vpf import RHO, build_vpf_manager, jc_pf_config, mean_lnJ
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_H = 0.25e-3
_N = (3, 3, 30)
_SPEED = 400.0
_T_END = 1.5e-6
# AISI 4340-like Mie-Grueneisen (Steinberg C0, S1, gamma0) with a = 0, so _pressure applies.
_EOS = {"eos_type": "Gruneisen", "C0": 4578.0, "S1": 1.33, "gamma0": 1.67, "a": 0.0}


def _pressure(chi, energy):
    """Zhang 2023 eqs. 29-30 with a = 0, as in test_explicit_eos_stress (vectorised)."""
    g0, s1 = _EOS["gamma0"], _EOS["S1"]
    beta = np.where(chi > 0.0, (1.0 + (1.0 - 0.5 * g0) * chi) / (1.0 - (s1 - 1.0) * chi) ** 2, 1.0)
    return beta * RHO * _EOS["C0"] ** 2 * chi + g0 * energy


def _bar():
    mesh = hex8_box(_N, (_N[0] * _H, _N[1] * _H, _N[2] * _H), {})
    P = mesh.XYZnp
    flyer = (P[:, 2] < 6 * _H + 1e-12) & (P[:, 0] < 1.5 * _H)
    mesh.point_sets["flyer"] = np.flatnonzero(flyer).astype(np.int32)
    return mesh


def _vm(v):
    dev = v[..., :3] - v[..., :3].sum(axis=-1, keepdims=True) / 3.0
    return np.sqrt(1.5 * ((dev**2).sum(axis=-1) + 2.0 * (v[..., 3:] ** 2).sum(axis=-1)))


def _run(tmp_path, mode):
    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw = jc_pf_config(
        tmp_path / mode,
        hourglass=mode == "hourglass",
        integration="reduced" if mode == "hourglass" else "full",
        closure="mean_stress_unilateral",
        total_time=_T_END,
    )
    if mode == "fbar":
        raw["mesh"]["volumetric"] = "fbar"
    raw["materials"][0]["EOS"] = dict(_EOS)
    raw["boundary_conditions"] = {
        "initial_velocity": [{"region": "flyer", "components": ["z"], "value": _SPEED}]
    }
    mp = pytest.MonkeyPatch()
    try:
        manager = build_vpf_manager(mp, _bar(), raw)
        st = manager.strategy
        st.initialize()
        integ = st._mech_op.integrator
        sim = integ.Sim
        assert integ._eos_stress
        X = np.asarray(sim.position.to_numpy())
        mass = np.asarray(st._lumped_mass).reshape(X.shape)
        v0 = sim.Velocity.to_numpy()
        out = {
            "centroid": X[sim.ICON.to_numpy()].mean(axis=1),
            "ke0": 0.5 * np.sum(mass * v0**2),
            "p0": (mass * v0).sum(axis=0),
            "t": [],
            "p": [],
            "work": [],
            "balance": [],
            "scale_checks": 0,
        }
        u_prev = sim.Displacement.to_numpy()
        f_prev = np.zeros_like(u_prev)
        work = 0.0
        t, k = 0.0, 0
        while t < _T_END * (1 - 1e-9):
            peeq_n = sim.PEEQ.to_numpy()[:, 0]
            k += 1
            st._step_count = k
            st._time = t = st._step().time
            u = sim.Displacement.to_numpy()
            f = sim.Force.to_numpy()
            work += 0.5 * np.sum((u - u_prev) * (f + f_prev))
            u_prev, f_prev = u, f
            stress = sim.Stress.to_numpy()  # (NELM, nGP, 6)
            out["t"].append(t)
            out["p"].append(-stress[..., :3].sum(axis=-1).mean(axis=1) / 3.0)
            out["work"].append(work)
            if mode != "hourglass":
                continue
            out["balance"].append(integ.hourglass_energy_balance().sum(axis=0))
            # Elastic step (r_ep = 1): s is the deviator factor the EOS return applied, whose
            # closure is tested at -p_eos(J, E_n); a damaged element exercises the closure.
            eff = sim.Stress_eff.to_numpy()[:, 0]
            elastic = (sim.PEEQ.to_numpy()[:, 0] == peeq_n) & (_vm(eff) > 1.0e6)
            ws = _vm(stress[:, 0]) / np.maximum(_vm(eff), 1e-30)
            s = integ.hourglass_stiffness_scale()
            np.testing.assert_allclose(s[elastic], ws[elastic], rtol=1e-8, atol=1e-12)
            # Plastic steps: s = ws r_ep with r_ep <= 1, so s never exceeds the return's factor.
            loaded = _vm(eff) > 1.0e6
            assert np.all(s[loaded] <= ws[loaded] * (1.0 + 1e-9) + 1e-12)
            out["scale_checks"] += int(np.count_nonzero(elastic & (ws < 0.999)))
        out["momentum"] = (mass * sim.Velocity.to_numpy()).sum(axis=0)
        out["phi"] = float(sim.Phi.to_numpy().max())
        if mode == "hourglass":
            # The one-point J is the element J of the mean gradient; the EOS return used it.
            eff = sim.Stress_eff.to_numpy()[:, 0]
            J = np.exp(mean_lnJ(sim))
            energy = sim.E_int_eos.to_numpy()[:, 0]
            out["eos_mean"] = eff[:, :3].sum(axis=1) / 3.0
            out["eos_oracle"] = -_pressure(1.0 / J - 1.0, energy)
            out["energy_max"] = float(energy.max())
        return {key: np.asarray(v) if isinstance(v, list) else v for key, v in out.items()}
    finally:
        mp.undo()
        manager = None
        gc.collect()


@pytest.mark.slow
def test_bar_eos_stabilised_energy_and_pressure_against_fbar(tmp_path):
    stab = _run(tmp_path, "hourglass")
    fbar = _run(tmp_path, "fbar")
    # The forward-Euler damage step follows each run's own reaction tangent, so the runs step on
    # different time grids: histories are compared on the stabilised run's output times.
    assert stab["t"][-1] == pytest.approx(_T_END) and fbar["t"][-1] == pytest.approx(_T_END)
    ke0 = float(stab["ke0"])
    assert ke0 == pytest.approx(float(fbar["ke0"]), rel=1e-12)

    # Closed system: momentum is conserved, and the material never returns more work than it got.
    np.testing.assert_allclose(stab["momentum"], stab["p0"], rtol=0, atol=1e-10 * stab["p0"][2])
    assert stab["work"].min() >= 0.0
    assert stab["work"][-1] > 0.05 * ke0  # plastic flow and damage absorb the impact

    # Hourglass work: stored or dissipated, never returned; a small share of the kinetic energy.
    stored, hg_work, dissipated = stab["balance"].T
    np.testing.assert_allclose(hg_work, stored + dissipated, rtol=0, atol=1e-10 * hg_work.max())
    assert np.all(np.diff(dissipated) >= -1e-12 * hg_work.max())
    assert 0.0 < hg_work[-1] < 0.05 * ke0

    # EOS through the one-point J; the closure of the scale (checked per step) was exercised.
    assert stab["energy_max"] > 0.0
    scale = np.abs(stab["eos_oracle"]).max()
    np.testing.assert_allclose(stab["eos_mean"], stab["eos_oracle"], rtol=0, atol=1e-10 * scale)
    assert stab["scale_checks"] > 0

    # Pressure against full + F-bar: impact-zone peaks and the layer histories along the bar.
    zc = stab["centroid"][:, 2]
    np.testing.assert_allclose(fbar["centroid"][:, 2], zc)
    peak_stab = stab["p"].max(axis=0)
    peak_fbar = fbar["p"].max(axis=0)
    impact = zc < 12 * _H
    assert peak_stab[impact].max() == pytest.approx(peak_fbar[impact].max(), rel=0.03)
    map_err = np.linalg.norm(peak_stab - peak_fbar) / np.linalg.norm(peak_fbar)
    layer_err = {}
    for layer in (15, 20, 25):
        sel = np.isclose(zc, (layer + 0.5) * _H)
        a = stab["p"][:, sel].mean(axis=1)
        b = np.interp(stab["t"], fbar["t"], fbar["p"][:, sel].mean(axis=1))
        layer_err[layer] = np.linalg.norm(a - b) / np.linalg.norm(b)
        assert a.max() == pytest.approx(b.max(), rel=0.05)
    print(
        f"\neos bar: peak p {peak_stab[impact].max():.4e} / {peak_fbar[impact].max():.4e} Pa, "
        f"peak-map rel L2 {map_err:.3f}, layer rel L2 {layer_err}, W_int/KE0 "
        f"{stab['work'][-1] / ke0:.3f} / {fbar['work'][-1] / ke0:.3f}, hourglass E/W/D "
        f"{stab['balance'][-1]} J, KE0 {ke0:.4e} J, phi {stab['phi']:.3f} / {fbar['phi']:.3f}, "
        f"elastic damaged scale checks {stab['scale_checks']}"
    )
    assert map_err < 0.12
    assert max(layer_err.values()) < 0.15

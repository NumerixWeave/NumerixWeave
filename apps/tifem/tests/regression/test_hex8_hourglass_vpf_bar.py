"""fem/12-like impact bar: one-point HEX8 + hourglass control against full 2x2x2 integration.

A 3 x 3 x 30 HEX8 bar (0.25 mm cubes) of AISI 4340 Johnson-Cook with coupled spall + ASB phase
field flies at 200 m/s onto a wall that brakes half of its end face (an off-axis impact that
loads the hourglass modes). Explicit TL to 1.2 us, once with ``integration: reduced`` +
``hourglass_control: deviatoric_fluctuation`` and once with ``integration: full``. Compared:
the wave arrival at mid-length, the peak axial stress, and the per-element ln J of the mean
deformation gradient. Under full integration the isochoric flow locks: the Gauss-point mean
stress varies by GPa inside one impact-zone element, its tensile points drive spall and the
elements dilate; the stabilised element keeps ln J within the elastic compressibility of the
peak stress.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.hourglass_vpf import K_BULK, RHO, build_vpf_manager, jc_pf_config, mean_lnJ
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_H = 0.25e-3
_N = (3, 3, 30)
_SPEED = 200.0
_T_END = 1.2e-6
_T_PROBE = 3.5e-7  # the compressive front is inside the impact zone, before any release


def _bar():
    mesh = hex8_box(_N, (_N[0] * _H, _N[1] * _H, _N[2] * _H), {})
    P = mesh.XYZnp
    half_face = (P[:, 2] < 1e-12) & (P[:, 0] < 0.5 * _N[0] * _H + 1e-12)
    mesh.point_sets["impact_face"] = np.flatnonzero(half_face).astype(np.int32)
    return mesh


def _run(tmp_path, integration):
    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw = jc_pf_config(
        tmp_path / integration,
        hourglass=integration == "reduced",
        integration=integration,
        total_time=_T_END,
        impact_speed=_SPEED,
    )
    mp = pytest.MonkeyPatch()
    try:
        manager = build_vpf_manager(mp, _bar(), raw)
        st = manager.strategy
        st.initialize()
        integ = st._mech_op.integrator
        sim = integ.Sim
        X = np.asarray(sim.position.to_numpy())
        centroid = X[sim.ICON.to_numpy()].mean(axis=1)
        out = {"t": [], "szz": [], "lnJ": [], "centroid": centroid}
        t, k = 0.0, 0
        while t < _T_END * (1 - 1e-9):
            k += 1
            st._step_count = k
            result = st._step()
            st._time = t = result.time
            stress = sim.Stress.to_numpy()  # (NELM, nGP, 6)
            out["t"].append(t)
            out["szz"].append(stress[..., 2].mean(axis=1))
            out["lnJ"].append(mean_lnJ(sim))
            if "probe" not in out and t >= _T_PROBE:
                out["probe"] = stress[..., :3].sum(axis=-1) / 3.0  # (NELM, nGP) mean stress
        out["phi"] = float(sim.Phi.to_numpy().max())
        if integration == "reduced":
            out["hourglass"] = integ.hourglass_energy_balance().sum(axis=0)
        mass = np.asarray(st._lumped_mass).reshape(-1)
        out["ke0"] = 0.5 * mass.sum() / 3.0 * _SPEED**2
        return {key: np.asarray(v) if isinstance(v, list) else v for key, v in out.items()}
    finally:
        mp.undo()
        manager = None
        gc.collect()


@pytest.mark.slow
def test_bar_impact_reduced_stabilised_against_full_integration(tmp_path):
    stab = _run(tmp_path, "reduced")
    full = _run(tmp_path, "full")
    # The forward-Euler damage step follows each run's own reaction tangent, so the two runs
    # step on different time grids; arrival times are compared to two of the larger step.
    assert stab["t"][-1] == pytest.approx(_T_END) and full["t"][-1] == pytest.approx(_T_END)
    dt = max(np.diff(stab["t"], prepend=0.0).max(), np.diff(full["t"], prepend=0.0).max())

    # Wave arrival at mid-length: the first time the layer-mean axial stress passes half its peak.
    def arrival(run):
        layer = np.isclose(run["centroid"][:, 2], (_N[2] // 2 + 0.5) * _H)
        s = np.abs(run["szz"][:, layer].mean(axis=1))
        return run["t"][np.argmax(s > 0.5 * s.max())]

    assert abs(arrival(stab) - arrival(full)) <= 2.0 * dt + 1e-15

    peak_stab = np.abs(stab["szz"]).max()
    peak_full = np.abs(full["szz"]).max()
    assert peak_stab == pytest.approx(peak_full, rel=0.03)

    # ln J: the stabilised element dilates no more than the elastic compressibility of the peak.
    lnJ_stab = np.abs(stab["lnJ"]).max()
    lnJ_full = np.abs(full["lnJ"]).max()
    # Impact-zone Gauss-point mean stress at the probe time; full integration's spread inside
    # one element is the locking checkerboard.
    p_full = full["probe"][full["centroid"][:, 2] < 3 * _H]
    spread_full = np.ptp(p_full, axis=1).max()
    print(
        f"\nbar: arrival {arrival(stab):.4e} / {arrival(full):.4e} s, peak |szz| {peak_stab:.4e} / "
        f"{peak_full:.4e} Pa, max|lnJ| {lnJ_stab:.4e} / {lnJ_full:.4e}, phi_spall {stab['phi']:.3f} "
        f"/ {full['phi']:.3f}, full-integration impact-zone point mean "
        f"stress [{p_full.min():.3e}, {p_full.max():.3e}] Pa, intra-element spread {spread_full:.3e} Pa, hourglass E/W/D {stab['hourglass']} J, "
        f"KE0 {stab['ke0']:.4e} J (stabilised / full)"
    )
    assert lnJ_stab <= peak_stab / K_BULK
    # Full integration locks: its points alternate in mean stress inside an element, the tensile
    # ones drive spall and the impact zone dilates far beyond the stabilised element.
    assert spread_full > 0.5 * peak_full
    assert lnJ_full > 3.0 * lnJ_stab

    # Hourglass work: a few per cent of the impact kinetic energy, mostly dissipated or stored.
    stored, work, dissipated = stab["hourglass"]
    assert work == pytest.approx(stored + dissipated, rel=1e-10)
    assert 0.0 < work < 0.05 * stab["ke0"]
    assert stab["ke0"] == pytest.approx(0.5 * RHO * np.prod(_N) * _H**3 * _SPEED**2, rel=1e-10)

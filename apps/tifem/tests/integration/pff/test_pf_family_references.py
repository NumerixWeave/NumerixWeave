"""Reference tests of the ``PFParams.model`` presets on the quasi-static phase-field route.

``at2_miehe`` (AT2, ``xi = 0``): a homogeneous cube under hydrostatic tension, where the spall
drive ``K/2 <tr eps>+^2`` is the whole elastic energy, so the response is the 1-D AT2 bar with
modulus K. ``ticonstit.PFF.normalize_pf_params`` gives ``alpha = d^2``, ``c_alpha = 2`` and
``omega = (1-d)^2`` (``_normalize_at2_miehe``), and ``UniPF_Frac.phase_coeffs_local`` assembles
``a0 + s0 = Gc/(c_alpha ell) alpha'(d) + (1 - kappa) omega'(d) H``: the stationarity of the
textbook AT2 energy ``g(d) H + Gc/(2 ell) d^2``. With ``H = K theta^2 / 2`` (``theta = tr eps``)
the homogeneous damage is ``d = 2 H' / (Gc/ell + 2 H')``, ``H' = (1 - kappa) H``, and the mean
stress ``p = g(d) K theta`` peaks at ``theta_c = sqrt(Gc/(3 K ell))`` with
``p_c = (9/16) sqrt(K Gc/(3 ell))`` (kappa -> 0; at nu = 1/3, K = E and this is the textbook
``(9/16) sqrt(E Gc/(3 ell))``). The whole curve is checked against a NumPy integration of the
irreversible homogeneous evolution written from that energy, not from the kernels.

``wu_pfczm`` (PF-CZM, linear softening): a bar in simple shear, a 1-D problem in
``(tau, gamma)`` with modulus mu, since the ASB drive ``s:s/(4 mu)`` equals ``tau gamma / 2``.
The preset calibrates ``a1 = 4 E Gc/(pi ell ft^2)`` (``_normalize_wu_pfczm``), so damage starts
at ``H = ft^2/(2 E)`` (``omega'(0) = -a1``): the peak shear stress is ``ft sqrt(mu/E)`` and the
energy dissipated per unit cross-section is ``Gc``, both independent of ``ell``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers import pf_family_rig as rig

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

# AT2 cube: nu = 1/3 makes K = E.
E_AT2 = 210.0
NU_AT2 = 1.0 / 3.0
K_AT2 = E_AT2 / (3.0 * (1.0 - 2.0 * NU_AT2))
GC_AT2 = 2.7e-3
ELL_AT2 = 1.0e-2
KAPPA = 1.0e-8
# 60 equal steps to 3 theta_c, so step 20 lands on theta_c.
N_AT2 = 60
STEP_PEAK = 20


def _at2_reference(theta: np.ndarray) -> np.ndarray:
    """Mean stress of the homogeneous AT2 bar (modulus K) along a monotone ``theta`` path.

    History ``H_n = max(H_{n-1}, K theta_n^2 / 2)``; damage minimises ``g(d) H + Gc/(2 ell) d^2``
    with ``g = kappa + (1 - kappa)(1 - d)^2`` on ``[d_{n-1}, 1]``.
    """
    H = 0.0
    d = 0.0
    out = []
    for th in theta:
        H = max(H, 0.5 * K_AT2 * max(th, 0.0) ** 2)
        Hp = (1.0 - KAPPA) * H
        d = max(d, min(1.0, 2.0 * Hp / (GC_AT2 / ELL_AT2 + 2.0 * Hp)))
        g = KAPPA + (1.0 - KAPPA) * (1.0 - d) ** 2
        out.append(g * K_AT2 * th)
    return np.asarray(out)


def test_at2_miehe_homogeneous_peak_and_curve(tmp_path, monkeypatch):
    theta_c = math.sqrt(GC_AT2 / (3.0 * K_AT2 * ELL_AT2))
    p_c = 9.0 / 16.0 * math.sqrt(K_AT2 * GC_AT2 / (3.0 * ELL_AT2))
    strain_end = (theta_c / 3.0) * N_AT2 / STEP_PEAK
    params = {"model": "at2_miehe", "Gc": GC_AT2, "ell": ELL_AT2, "kappa": KAPPA, "eta_d": 0.0}
    raw = rig.config(
        tmp_path,
        [rig.card(0, 0, "spall", params, E=E_AT2, nu=NU_AT2)],
        rig.hydrostatic_dirichlet(strain_end),
        pf_type="spall",
        n_steps=N_AT2,
    )
    manager = rig.build(raw, rig.hydrostatic_cube(), monkeypatch)
    constit = manager.Constit
    assert constit.PF_Spall.Params.xi == 0.0 and constit.PF_Spall.Params.c_alpha == 2.0

    stress = np.asarray(rig.run_steps(manager, N_AT2, rig.mean_stress))
    p = stress[:, :3].mean(axis=1)
    theta = 3.0 * strain_end * np.arange(1, N_AT2 + 1) / N_AT2

    # The state is homogeneous: equal normal stresses, no shear.
    np.testing.assert_allclose(stress[:, 0], stress[:, 2], rtol=1e-9, atol=0.0)
    assert np.abs(stress[:, 3:]).max() <= 1e-9 * np.abs(p).max()

    print(
        f"\npeak/p_c - 1 = {p[STEP_PEAK - 1] / p_c - 1.0:.3e}, curve max rel err = "
        f"{np.max(np.abs(p / _at2_reference(theta) - 1.0)):.3e}"
    )
    # Peak: the discrete maximum sits on the step at theta_c and equals the closed form.
    assert int(np.argmax(p)) == STEP_PEAK - 1
    assert abs(p[STEP_PEAK - 1] / p_c - 1.0) < 1e-6
    np.testing.assert_allclose(p, _at2_reference(theta), rtol=1e-6, atol=0.0)


# Wu shear bar: E = 100, nu = 0.25 (mu = 40), ft = Gc = 1, so tau_c = ft sqrt(mu/E). L = 4 and
# h = ell / 10.
E_WU = 100.0
NU_WU = 0.25
MU_WU = E_WU / (2.0 * (1.0 + NU_WU))
FT_WU = 1.0
GC_WU = 1.0
L_WU = 4.0
TAU_C = FT_WU * math.sqrt(MU_WU / E_WU)
U_P = TAU_C * L_WU / MU_WU


def _wu_params(ell: float) -> dict:
    return {"model": "wu_pfczm", "Gc": GC_WU, "ell": ell, "ft": FT_WU, "kappa": KAPPA, "eta_d": 0.0}


def _crack_energy(x: np.ndarray, d: np.ndarray, ell: float) -> float:
    """``int Gc/(pi ell) (2 d - d^2 + ell^2 d'^2) dx`` of a nodal profile, linear per element."""
    gp = np.array([-1.0, 1.0]) / math.sqrt(3.0)
    total = 0.0
    for i in range(len(x) - 1):
        h = x[i + 1] - x[i]
        slope = (d[i + 1] - d[i]) / h
        for s in gp:
            di = 0.5 * (1 - s) * d[i] + 0.5 * (1 + s) * d[i + 1]
            total += 0.5 * h * (2.0 * di - di * di + ell * ell * slope * slope)
    return GC_WU / (math.pi * ell) * total


@pytest.mark.parametrize("ell", [0.4, 0.2])
def test_wu_pfczm_damage_starts_at_ft(tmp_path, monkeypatch, ell):
    """Damage starts when the drive reaches ``ft^2/(2 E)``: shear stress ``ft sqrt(mu/E)``.

    Element m carries ``tau + f`` (f = 1 % of tau_c), the rest of the bar ``tau``. The phase
    field is nodal, so node m starts to damage when the drive averaged over its two elements,
    ``mu^-1 (tau^2 + (tau + f)^2)/4``, reaches ``ft^2 / (2 E)``: the root mean square of the two
    stresses is ``tau_c``. Loading in 0.05 % steps of the elastic peak displacement brackets it.
    """
    n = round(10 * L_WU / ell)
    m = n // 2
    f = 1.0e-2 * TAU_C
    table = [[0.0, 0.0], [0.25, 0.98 * U_P], [1.0, 1.01 * U_P]]
    n_steps = 64  # 16 steps to 0.98 U_p, then 48 steps of 0.000625 U_p
    raw = rig.config(
        tmp_path,
        [rig.card(0, 0, "asb", _wu_params(ell), E=E_WU, nu=NU_WU)],
        rig.shear_dirichlet(table),
        pf_type="asb",
        n_steps=n_steps,
        max_stagger=2000,
        stagger_tol=1.0e-6,
        phi_rtol=1.0e-10,
        loads=rig.shear_pair_loads(f),
    )
    manager = rig.build(raw, rig.shear_bar(n, L_WU, m), monkeypatch)
    a1 = manager.Constit.PF_ASB.Params.a1
    assert abs(a1 / (4.0 * E_WU * GC_WU / (math.pi * ell * FT_WU**2)) - 1.0) < 1e-14

    strategy = manager.strategy
    strategy.initialize()
    before = None
    for step in range(n_steps):
        result = strategy._advance_execution_step(step)
        strategy._time = result.time
        tau = manager.Stress.to_numpy()[..., 3].mean(axis=1)
        rms = math.sqrt(0.5 * (tau[m - 1] ** 2 + tau[m] ** 2))
        np.testing.assert_allclose(tau[m] - tau[m - 1], f, rtol=1e-6)
        if manager.Phi.to_numpy().max() > 0.0:
            break
        before = rms
    else:
        pytest.fail("no damage within 1.01 U_p")
    print(f"\nell={ell}: rms/tau_c before={before / TAU_C:.6f}, at first damage={rms / TAU_C:.6f}")
    # Last undamaged step at or below tau_c, first damaged step above it, 0.07 % apart.
    assert before <= TAU_C * (1.0 + 1e-9) < rms
    assert rms / before - 1.0 < 1.0e-3


@pytest.mark.parametrize("ell", [0.4, 0.2])
def test_wu_pfczm_crack_band_dissipates_gc(tmp_path, monkeypatch, ell):
    """A fully developed band dissipates ``Gc`` per unit area, whatever ``ell``.

    Every node is prescribed and the whole shear strain sits in element m: a displacement jump
    of twice the linear-softening critical opening ``w_c = 2 Gc / tau_c``, so the cohesive
    traction is gone, element m is broken (``d -> 1`` on its two nodes) and the phase field
    relaxes to the PF-CZM band around it. Its crack functional is ``Gc`` for the profile outside
    plus ``Gc h/(pi ell)`` for the broken element (``alpha(1) = 1``, no gradient). The drive
    stays finite, so ``d`` stops just short of 1 and the functional slightly below that sum.
    """
    n = round(10 * L_WU / ell)
    m = n // 2
    h = L_WU / n
    raw = rig.config(
        tmp_path,
        [rig.card(0, 0, "asb", _wu_params(ell), E=E_WU, nu=NU_WU)],
        rig.shear_jump_dirichlet(m, 2.0 * (2.0 * GC_WU / TAU_C)),
        pf_type="asb",
        n_steps=1,
        max_stagger=200,
        stagger_tol=1.0e-8,
        phi_rtol=1.0e-12,
    )
    mesh = rig.shear_bar(n, L_WU, m)
    manager = rig.build(raw, mesh, monkeypatch)
    rig.run_steps(manager, 1, lambda sim: None)
    phi = manager.Phi.to_numpy()
    layer = np.round(mesh.XYZnp[:, 0] / h).astype(int)
    d = np.array([phi[layer == k].mean() for k in range(n + 1)])
    assert d[m] > 0.99 and d[m + 1] > 0.99
    tau_m = float(manager.Stress.to_numpy()[m, :, 3].mean())
    assert abs(tau_m) < 1.0e-2 * TAU_C  # no cohesive traction left
    j = np.arange(min(m, n - m - 1) + 1)
    np.testing.assert_allclose(d[m - j], d[m + 1 + j], rtol=0.0, atol=1e-8)  # centred on m
    support = np.flatnonzero(d > 1e-9)
    assert support.min() > 0 and support.max() < n
    crack = _crack_energy(np.linspace(0.0, L_WU, n + 1), d, ell)
    expected = GC_WU * (1.0 + h / (math.pi * ell))
    print(f"\nell={ell}: crack/expected={crack / expected:.6f}, d_m={d[m]:.5f}, tau_m={tau_m:.3e}")
    assert abs(crack / expected - 1.0) < 1.0e-2


# HEX20 necked column (AT1, spall, box-constrained phase field). HEX20 evaluates the reaction
# at the nodes with HRZ weights; this pins the load peak and the crack functional that follow.
H20 = 0.5e-3  # [m] element edge
NZ_H20 = 4
GC_H20 = 500.0
ELL_H20 = 5.0e-4
PEAK_H20 = 67.74442138  # [N]
CRACK_H20 = 8.3775704e-05  # [J]


def _necked_hex20_column(path):
    """1 x 1 x ``NZ_H20`` HEX20 column narrowed to 80 % at mid-height (node sets bot, top, all)."""
    meshio = pytest.importorskip("meshio")
    from _helpers.erosion_bar import hex20_column

    column = meshio.read(hex20_column(path, NZ_H20))
    z = column.points[:, 2]
    neck = 1.0 - 0.2 * np.exp(-(((z - 0.5 * z.max()) / (1.5 * H20)) ** 2))
    column.points[:, :2] *= neck[:, None]
    column.point_sets = {
        "bot": np.flatnonzero(np.isclose(z, z.min())),
        "top": np.flatnonzero(np.isclose(z, z.max())),
        "all": np.arange(len(z)),
    }
    meshio.write(path, column, file_format="abaqus")
    return column


def _run_hex20_column(tmp_path, params, *, top_disp, n_steps, on_stagger_failure, **config_kw):
    """Step the necked column; return (top reactions [N], per-step nodal Phi, converged flags,
    final crack functional [J])."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    column = _necked_hex20_column(tmp_path / "column.inp")
    dirichlet = [
        {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
        {"field": "displacement", "region": "bot", "components": ["z"], "value": 0.0},
        {
            "field": "displacement",
            "region": "top",
            "components": ["z"],
            "value": rig._ramp(top_disp),
        },
    ]
    raw = rig.config(
        tmp_path,
        [rig.card(0, 0, "spall", params, E=210.0e9, nu=0.3)],
        dirichlet,
        pf_type="spall",
        n_steps=n_steps,
        **config_kw,
    )
    raw["mesh"].update(file=str(tmp_path / "column.inp"), element_type="hex20")
    raw["mesh"].pop("integration")
    raw["solver"]["damage"]["on_stagger_failure"] = on_stagger_failure
    gc_collect = __import__("gc").collect
    gc_collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)
    manager = UnifiedSimManager(config=SimConfig(**raw))
    mech = manager.components.fe_operators["mechanical"]
    pf = manager.components.fe_operators["phase_field"].integrator
    top = column.point_sets["top"]

    crack_total = ti.field(ti.f64, shape=())

    def crack_kernel(integ, law):
        for e in range(integ.NELM):
            X = integ.Sim.get_el_pos(e)
            phi = integ.Sim.map_scalar_node_to_elem(e, integ.Sim.Phi)
            for g in range(integ.Sim.element.nGP):
                d = integ.Sim.element.val_at_GP(g, phi)
                grad = integ.Sim.element.valGrad_at_GP(g, X, phi)
                crack_total[None] += (
                    law.gamma_density(d, grad) * integ.Sim.Vol0[e, g] * integ.Sim.element.GPs[g][3]
                )

    # This module postpones annotations, so the kernel's are set as objects.
    crack_kernel.__annotations__ = {"integ": ti.template(), "law": ti.template()}
    crack_kernel = ti.kernel(crack_kernel)

    strategy = manager.strategy
    strategy.initialize()
    loads, phis, converged = [], [], []
    for step in range(n_steps):
        result = strategy._advance_execution_step(step)
        strategy._time = result.time
        mech.assemble_residual(manager.Displacement, manager, manager.Force)
        loads.append(float(manager.Force.to_numpy()[top, 2].sum()))
        phis.append(manager.Phi.to_numpy().copy())
        converged.append(bool(result.converged))
    crack_kernel(pf, manager.Constit.PF_Spall)
    return np.array(loads), np.array(phis), converged, float(crack_total[None])


def test_hex20_necked_column_peak_load_and_crack_energy(tmp_path):
    params = {
        "model": "canonical",
        "Gc": GC_H20,
        "ell": ELL_H20,
        "xi": 1.0,
        "m": 2.0,
        "a1": 2.0,
        "a2": -0.5,
        "eta_d": 0.0,
    }
    n_steps = 8
    load, phis, _, energy = _run_hex20_column(
        tmp_path,
        params,
        top_disp=4.0e-6,
        n_steps=n_steps,
        max_stagger=100,
        stagger_tol=1.0e-6,
        phi_rtol=1.0e-10,
        on_stagger_failure="accept_best",
    )
    print(f"\nHEX20 column: loads {load}, crack {energy!r}, phi [{phis.min()}, {phis.max()}]")
    # Box-constrained damage: within [0, 1] at every step.
    assert phis.min() >= 0.0 and phis.max() <= 1.0
    assert 0 < int(np.argmax(load)) < n_steps - 1  # the peak is inside the window
    np.testing.assert_allclose(load.max(), PEAK_H20, rtol=1e-6)
    np.testing.assert_allclose(energy, CRACK_H20, rtol=1e-5)


# The same column with PF-CZM (wu_pfczm, linear softening) on the history route: an
# unconstrained CG increment per stagger pass, clamped to [Phi0, 1]. Every step has to meet
# stagger_tol on the clamped field (on_stagger_failure='raise'). ft = 3e8 Pa keeps the onset
# convex for Gc = 500 J/m^2 and ell = 5e-4 m.
FT_WU_H20 = 3.0e8  # [Pa]
N_WU_H20 = 10
TOP_WU_H20 = 6.0e-6  # [m] final top displacement; the load peaks at step 5 of 10
PEAK_WU_H20 = 79.7510783  # [N]
CRACK_WU_H20 = 1.05646798e-04  # [J]


def test_hex20_necked_column_pf_czm_history_route(tmp_path):
    params = {"model": "wu_pfczm", "Gc": GC_H20, "ell": ELL_H20, "ft": FT_WU_H20}
    n_steps = N_WU_H20
    load, phis, converged, energy = _run_hex20_column(
        tmp_path,
        params,
        top_disp=TOP_WU_H20,
        n_steps=n_steps,
        solver_approach="history",
        phi_solver="cg",
        max_stagger=200,
        stagger_tol=1.0e-7,
        phi_rtol=1.0e-10,
        on_stagger_failure="raise",
    )
    print(
        f"\nHEX20 PF-CZM column: loads {load!r}, crack {energy!r}, "
        f"phi [{phis.min()!r}, {phis.max()!r}]"
    )
    assert all(converged)
    assert phis.min() >= 0.0 and phis.max() <= 1.0
    assert np.all(np.diff(phis, axis=0) >= 0.0)  # irreversible at every node
    assert 0 < int(np.argmax(load)) < n_steps - 1  # the peak is inside the window
    np.testing.assert_allclose(load.max(), PEAK_WU_H20, rtol=1e-6)
    np.testing.assert_allclose(energy, CRACK_WU_H20, rtol=1e-5)

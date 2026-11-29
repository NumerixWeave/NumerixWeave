"""Stabilised one-point HEX8 on the explicit TL Johnson-Cook + coupled phase-field route.

One distorted 2 x 2 x 2 block (an interior node), driven through ``Calc_Inner_Force`` and the
strategy's step: the affine patch test (elastic and plastic), the 12 hourglass-mode energies
in an elastic, a JC-plastic and a damaged state (closure in tension and compression), and
long free vibrations without energy growth. The incremental stabilisation is described in
docs/apps/tifem/workflows/hourglass-control.md.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.hourglass_vpf import MU, build_vpf_manager, jc_pf_config, sim_reference_cells
from _helpers.tiny_hex8_mesh import hex8_box
from scipy.linalg import polar

from tifem.Elements.hex8_hourglass import hex8_hourglass_stiffness
from tifem.Sim_managers.allocation.field_registry import FIELD_REGISTRY
from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_H = 0.5e-3  # element edge [m]


def _distorted_block():
    mesh = hex8_box((2, 2, 2), (2 * _H, 2 * _H, 2 * _H), {})
    P = mesh.XYZnp
    centre = np.flatnonzero(np.all(np.isclose(P, _H), axis=1))[0]
    P[centre] += _H * np.array([0.12, -0.08, 0.06])
    face = np.flatnonzero(np.all(np.isclose(P, [2 * _H, _H, _H]), axis=1))[0]
    P[face] += _H * np.array([0.0, 0.07, -0.05])
    edge = np.flatnonzero(np.all(np.isclose(P, [_H, 0.0, 2 * _H]), axis=1))[0]
    P[edge] += _H * np.array([0.06, 0.0, 0.0])
    return mesh, centre


class _Rig:
    """Direct driver of the built integrator: trial evaluations, commits and snapshots."""

    def __init__(self, manager, centre):
        self.st = manager.strategy
        self.st.initialize()
        self.integ = self.st._mech_op.integrator
        self.sim = self.integ.Sim
        self.dt = float(self.st._dt)
        self.X = np.asarray(self.sim.position.to_numpy(), dtype=np.float64)
        self.cells = sim_reference_cells(self.sim)
        self.A = hex8_hourglass_stiffness(self.cells, MU).stabilisation
        self.interior = int(np.argmin(np.linalg.norm(self.X - self.X[centre], axis=1)))
        names = {fd.name for fields in FIELD_REGISTRY.values() for fd in fields}
        self.fields = {
            name: obj
            for name in sorted(names)
            if isinstance(obj := getattr(self.sim, name, None), (ti.ScalarField, ti.MatrixField))
        }
        self.fields.update(
            {
                name: getattr(self.integ, name)
                for name in ("_hg_g", "_hg_g0", "_hg_s", "_hg_s0", "_hg_ew", "_hg_ew0")
            }
        )
        self.pristine = self.snapshot()

    def snapshot(self):
        return {name: f.to_numpy() for name, f in self.fields.items()}

    def restore(self, snap):
        for name, value in snap.items():
            self.fields[name].from_numpy(value)

    def trial(self, U):
        """Internal force at displacements U from the committed state (no commit)."""
        self.sim.Displacement.from_numpy(U)
        self.sim.dt = self.dt
        self.sim.Force.fill(0.0)
        self.integ.Calc_Inner_Force()
        return self.sim.Force.to_numpy()

    def commit(self):
        self.st._swap_state()

    def affine(self, F):
        return (self.X - self.X.mean(axis=0)) @ (np.asarray(F) - np.eye(3)).T

    def set_damage(self, d_t, d_s):
        self.sim.Phi.fill(d_t)
        self.sim.Phi_shear.fill(d_s)


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    mesh, centre = _distorted_block()
    # A long horizon keeps dt constant (the last step before solver.time.total is shortened).
    raw = jc_pf_config(
        tmp_path_factory.mktemp("vpf_hg"),
        hourglass=True,
        closure="mean_stress_unilateral",
        total_time=1.0,
    )
    mp = pytest.MonkeyPatch()
    try:
        yield _Rig(build_vpf_manager(mp, mesh, raw), centre)
    finally:
        mp.undo()
        gc.collect()


def _rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _path(t, rate):
    """Affine F(t): rotation, isochoric-ish shear and a small stretch; t in [0, 1]."""
    G = np.array([[0.0, 1.0, 0.3], [0.2, 0.0, 0.5], [0.1, 0.0, 0.0]])
    stretch = np.diag([1.0, -0.5, -0.5])
    return _rotation(0.4 * t) @ (np.eye(3) + rate * t * (G + stretch))


def _drive_affine(rig, rate, n_steps, check):
    for k in range(1, n_steps + 1):
        force = rig.trial(rig.affine(_path(k / n_steps, rate)))
        check(force)
        rig.commit()


def _uniform(values, rtol):
    values = np.asarray(values)
    scale = np.abs(values).max()
    return np.abs(values - values[:1]).max() <= rtol * scale


def _qhat(rig, element, U):
    """Host oracle of the rotated amplitudes R^T sum_a H_ak u_a (4 x 3)."""
    H = rig.integ._hg_H.to_numpy()[element]
    gbar = rig.integ._hg_gbar.to_numpy()[element]
    Ue = U[rig.sim.ICON.to_numpy()[element]]
    R, _ = polar(np.eye(3) + Ue.T @ gbar)
    return (H.T @ Ue) @ R


def _mode_energies(rig, U_base, scale_delta):
    """Stored hourglass energy of element 0 for each of its 12 modes added to U_base, with oracle."""
    H = rig.integ._hg_H.to_numpy()[0]
    A = rig.A[0]
    nodes = rig.sim.ICON.to_numpy()[0]
    committed = rig.snapshot()
    out = []
    for k in range(4):
        for i in range(3):
            U = U_base.copy()
            U[nodes, i] += scale_delta * H[:, k]
            rig.trial(U)
            energy = rig.integ.hourglass_energy_balance()[0]
            s = rig.integ.hourglass_stiffness_scale()[0]
            q = _qhat(rig, 0, U).reshape(-1)
            out.append(
                (
                    energy,
                    s,
                    0.5 * s * q @ A @ q,
                    rig.sim.Stress.to_numpy()[0, 0].copy(),
                    rig.sim.Stress_eff.to_numpy()[0, 0].copy(),
                )
            )
            rig.restore(committed)
    return out


def _vm(v):
    dev = v.copy()
    dev[:3] -= v[:3].sum() / 3.0
    return np.sqrt(1.5 * (dev[:3] @ dev[:3] + 2.0 * dev[3:] @ dev[3:])), dev


def test_affine_patch_elastic_and_plastic(rig):
    """Affine finite deformation: no interior force, no hourglass work, uniform state in every cell."""
    rig.restore(rig.pristine)
    interior = rig.interior

    def check(force):
        assert np.abs(force[interior]).max() <= 1e-9 * np.abs(force).max()
        assert np.abs(rig.integ.hourglass_energy_balance()).max() <= 1e-22
        assert _uniform(rig.sim.Stress.to_numpy()[:, 0], 1e-9)
        assert _uniform(rig.sim.PEEQ.to_numpy()[:, 0], 1e-9) or rig.sim.PEEQ.to_numpy().max() == 0

    _drive_affine(rig, 1.0e-3, 5, check)  # elastic (yield strain ~ 3.8e-3)
    assert rig.sim.PEEQ.to_numpy().max() == 0.0
    _drive_affine(rig, 3.0e-2, 20, check)
    assert rig.sim.PEEQ.to_numpy().min() > 1e-3  # yielded everywhere


def test_twelve_mode_energies_elastic_plastic_damaged(rig):
    """Each of the 12 modes stores 1/2 s qhat.A.qhat > 0; s = 1 elastic, the JC tangent ratio plastic,
    times the deviator's damage factor (closure-aware) when damaged."""
    rig.restore(rig.pristine)
    delta = 1.0e-7  # mode amplitude [m], << the affine increments
    # Elastic: one affine step below yield.
    U_el = rig.affine(_path(1.0, 1.0e-3))
    el = _mode_energies(rig, U_el, delta)
    for energy, s, oracle, _sig, _eff in el:
        assert s == pytest.approx(1.0, abs=1e-14)
        assert oracle > 0.0
        assert energy[0] == pytest.approx(oracle, rel=1e-9)
        assert energy[1] == pytest.approx(energy[0], rel=1e-12)  # all work stored (W = E)

    # JC plastic: yield the block, then continue the loading in the mode steps.
    _drive_affine(rig, 3.0e-2, 20, lambda _f: None)
    U_n = rig.sim.Displacement.to_numpy()
    U_pl = U_n + (rig.affine(_path(1.0, 3.0e-2 * 21 / 20)) - rig.affine(_path(1.0, 3.0e-2)))
    committed = rig.snapshot()
    peeq_n = rig.sim.PEEQ.to_numpy()[0, 0]
    rig.trial(U_pl)
    dlam = rig.sim.PEEQ.to_numpy()[0, 0] - peeq_n
    rig.restore(committed)
    assert dlam > 0.0  # the mode steps are plastic
    pl = _mode_energies(rig, U_pl, delta)
    for energy, s, oracle, _sig, eff in pl:
        assert energy[0] == pytest.approx(oracle, rel=1e-9)
        assert oracle > 0.0
        vm, _dev = _vm(eff)
        beta = vm / (vm + 3.0 * MU * dlam)
        # tr(C_alg) / tr(C_el) = beta - rho 3 mu / (5 (3 mu + H_eff)) with H_eff >= 0, 0 < rho <= 1.
        assert beta - 0.2 - 1e-9 <= s < beta
    s_plastic = pl[0][1]

    # Damaged: the same trial with spall and shear damage; s scales by |dev sigma| / |dev sigma_eff|
    # (to the heating of the degraded dissipation, which moves the tangent's temperature). From
    # room temperature the JC factor 1 - T*^m has a slope, so that heating moves s by ~3e-6 (the
    # GP temperature used to start at 0 K, where T* < 0 clamps the factor flat and 1e-6 held).
    for sign in (+1.0, -1.0):  # volumetric tension, then compression
        U_vol = U_pl + sign * rig.affine(np.eye(3) * (1.0 + 2.0e-3))
        rig.set_damage(0.0, 0.0)
        undamaged = _mode_energies(rig, U_vol, delta)
        rig.set_damage(0.4, 0.3)
        damaged = _mode_energies(rig, U_vol, delta)
        rig.restore(committed)
        for (e_u, s_u, _o_u, _sig_u, eff_u), (e_d, s_d, o_d, sig_d, eff_d) in zip(
            undamaged, damaged
        ):
            np.testing.assert_allclose(eff_d, eff_u, rtol=1e-12, atol=1e-6)  # effective state
            ratio = _vm(sig_d)[0] / _vm(eff_d)[0]
            assert s_d == pytest.approx(ratio * s_u, rel=1e-5)
            assert e_d[0] == pytest.approx(o_d, rel=1e-9)
            assert e_d[0] == pytest.approx(ratio * e_u[0], rel=1e-5)
        h = eff_d[:3].sum() / 3.0
        assert np.sign(h) == sign
        if sign > 0:
            ratio_tension = ratio
        else:
            ratio_compression = ratio
    # mean_stress_unilateral: the open (tensile) spall crack also degrades the deviator.
    assert ratio_tension < ratio_compression < 1.0
    assert s_plastic < 1.0


def _host_hourglass(rig, U):
    """Host oracle from the kernel's g and s: true stored energy 1/2 g.(sA)^-1 g (NELM,) and the
    conjugate nodal force R (sum_k H_ak g_k - n x gbar_a) (NELM, 8, 3)."""
    H = rig.integ._hg_H.to_numpy()
    gbar = rig.integ._hg_gbar.to_numpy()
    g = rig.integ._hg_g.to_numpy()
    s = rig.integ._hg_s.to_numpy()
    icon = rig.sim.ICON.to_numpy()
    energy = np.empty(len(icon))
    force = np.empty((len(icon), 8, 3))
    for e, nodes in enumerate(icon):
        Ue = U[nodes]
        R, Ubar = polar(np.eye(3) + Ue.T @ gbar[e])
        q = (H[e].T @ Ue) @ R
        Z = np.trace(Ubar) * np.eye(3) - Ubar
        n = np.linalg.solve(Z, np.cross(q, g[e]).sum(axis=0))
        force[e] = (H[e] @ g[e] - np.cross(n, gbar[e])) @ R.T
        gv = g[e].reshape(-1)
        energy[e] = 0.5 * gv @ np.linalg.solve(rig.A[e], gv) / s[e]
    return energy, force


def _free_vibration(rig, v0, n_steps, damage=None, with_host=False):
    """Free vibration from v0 at constant dt; per step: the discrete-energy drift
    (KE + W_int - dt^2/8 a.M.a)/KE0 - 1 (zero for any force: checks the accounting), W_int/KE0,
    the hourglass balances and the scale s. W_int is the trapezoidal work of the internal force;
    the kinetic energy exceeds KE0 (to the dt^2 term) exactly when W_int < 0, i.e. when the
    element returns more energy than it received. ``with_host`` adds the host oracle per step:
    the true stored energy of the kernel's g and the trapezoidal nodal work of the hourglass force."""
    rig.restore(rig.pristine)
    if damage is not None:
        rig.set_damage(*damage)
    for name in ("Velocity", "Velocity0"):
        getattr(rig.sim, name).from_numpy(v0)
    st = rig.st
    mass = np.asarray(st._lumped_mass).reshape(rig.X.shape)
    ke0 = 0.5 * np.sum(mass * v0**2)
    u_prev = rig.sim.Displacement.to_numpy()
    f_prev = np.zeros_like(u_prev)
    work = 0.0
    drift, works, balances, scales, host = [], [], [], [], []
    icon = rig.sim.ICON.to_numpy()
    fh_prev = np.zeros((len(icon), 8, 3))
    work_h = 0.0
    st._time = 0.0
    for k in range(n_steps):
        st._step_count = k + 1
        result = ExplicitDynamicStrategy._step(st)  # mechanics only: the damage stays frozen
        st._time = result.time
        u = rig.sim.Displacement.to_numpy()
        f = rig.sim.Force.to_numpy()
        work += 0.5 * np.sum((u - u_prev) * (f + f_prev))
        if with_host:
            energy_h, fh = _host_hourglass(rig, u)
            work_h += 0.5 * np.sum((u - u_prev)[icon] * (fh + fh_prev))
            fh_prev = fh
            host.append((energy_h, work_h))
        u_prev, f_prev = u, f
        v = rig.sim.Velocity.to_numpy()
        a = rig.sim.Acceleration.to_numpy()
        # Central difference conserves KE + W_int - dt^2/8 a.M.a exactly for any internal force.
        discrete = 0.5 * np.sum(mass * v**2) + work - st._dt**2 / 8.0 * np.sum(mass * a**2)
        drift.append(discrete / ke0 - 1.0)
        works.append(work / ke0)
        balances.append(rig.integ.hourglass_energy_balance().copy())
        scales.append(rig.integ.hourglass_stiffness_scale().copy())
    out = (np.array(drift), np.array(works), np.array(balances), np.array(scales), ke0)
    return (*out, host) if with_host else out


def _hourglass_velocity(rig, amplitude):
    """Nodal velocity: a checkerboard in z plus an x-y twist about the block centre."""
    idx = np.rint(rig.X / _H).astype(int)
    v = np.zeros_like(rig.X)
    v[:, 2] = amplitude * (-1.0) ** idx.sum(axis=1)
    c = rig.X - rig.X.mean(axis=0)
    v[:, 0] += amplitude * c[:, 2] / _H * np.sign(c[:, 1] + 1e-30)
    return v


def _check_hourglass_balance(balances):
    stored, work, dissipated = balances[..., 0], balances[..., 1], balances[..., 2]
    assert np.all(stored >= -1e-30)
    np.testing.assert_allclose(work, stored + dissipated, rtol=0, atol=1e-12 * work.max())
    assert np.all(np.diff(dissipated, axis=0) >= -1e-12 * work.max())  # D_h never decreases


def _check_host_oracle(balances, host):
    """The kernel's stored energy is the true 1/2 g.(sA)^-1 g, and the hourglass forces' own
    nodal work never falls below it (the stabilisation never returns more than it received)."""
    stored_true = np.array([e for e, _w in host])
    work_nodal = np.array([w for _e, w in host])
    scale = work_nodal.max()
    np.testing.assert_allclose(balances[..., 0], stored_true, rtol=1e-8, atol=1e-14 * scale)
    assert np.all(work_nodal - stored_true.sum(axis=1) >= -1e-6 * scale)


@pytest.mark.slow
def test_free_vibration_no_energy_growth(rig):
    """Elastic and JC-plastic free vibration: the internal force never returns more work than it
    received (W_int >= 0, so KE never exceeds KE0), and the hourglass work is stored or dissipated."""
    for amplitude, n_steps in ((0.5, 4000), (40.0, 2000)):
        drift, works, balances, scales, ke0, host = _free_vibration(
            rig, _hourglass_velocity(rig, amplitude), n_steps, with_host=True
        )
        _check_host_oracle(balances, host)
        assert np.abs(drift).max() <= 1e-9
        assert works.min() >= -1e-9, (amplitude, works.min())
        _check_hourglass_balance(balances)
        assert balances[..., 0].sum(axis=1).max() > 0.1 * ke0  # the hourglass modes carry energy
        if amplitude > 1.0:
            assert rig.sim.PEEQ.to_numpy().max() > 0.0 and scales.min() < 1.0
            assert works[-1] > 0.05  # plastic dissipation removes energy for good
        else:
            # Elastic: constant s = 1, no hourglass dissipation, and the work oscillates without drift.
            assert rig.sim.PEEQ.to_numpy().max() == 0.0
            assert scales.min() == pytest.approx(1.0, abs=1e-14)
            assert np.abs(balances[..., 2]).max() <= 1e-12 * balances[..., 1].max()
            assert works[-n_steps // 4 :].max() <= works[: n_steps // 4].max() * (1 + 1e-3)


@pytest.mark.slow
def test_closure_toggling_never_injects_hourglass_energy(rig):
    """Frozen spall damage + mean_stress_unilateral: s jumps with the sign of the mean stress at every
    volumetric half-cycle, and the hourglass work still equals stored + non-negative dissipation."""
    v0 = _hourglass_velocity(rig, 0.5)
    c = rig.X - rig.X.mean(axis=0)
    v0 += 0.5 * c / _H  # breathing mode: the mean stress changes sign
    _drift, _works, balances, scales, _ke0, host = _free_vibration(
        rig, v0, 2000, damage=(0.5, 0.0), with_host=True
    )
    _check_hourglass_balance(balances)
    _check_host_oracle(balances, host)
    s0 = scales[:, 0]
    assert s0.max() == pytest.approx(1.0, abs=1e-12)  # compression: closed crack keeps the deviator
    assert s0.min() < 0.5  # tension: open crack degrades it
    assert np.count_nonzero(np.abs(np.diff(s0)) > 0.1) >= 4  # the closure toggles repeatedly
    assert balances[-1, :, 2].sum() > 0.0  # the jumps are dissipative, never injective


@pytest.mark.parametrize(
    ("edits", "fragment"),
    [
        ({"_formulation": "small_strain"}, "total_lagrangian"),
        ({"_fbar_mode": "centroid"}, "F-bar"),
        ({"_compose_pf_degradation": True}, "composition seam"),
        ({"has_eos": True}, "eos_closure_mean_stress"),
        ({"no_ratio": True}, "deviatoric_tangent_shear_ratio"),
    ],
    ids=[
        "small_strain",
        "fbar",
        "composition",
        "eos_law_without_closure_mean",
        "law_without_ratio",
    ],
)
def test_integrator_refuses_unsupported_routes(edits, fragment):
    """A configuration that bypasses SimConfig is refused by the integrator itself."""
    from types import SimpleNamespace

    from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator

    law = SimpleNamespace(has_eos=edits.get("has_eos", False))
    if not edits.get("no_ratio"):
        law.deviatoric_tangent_shear_ratio = lambda *a: 1.0
    stub = SimpleNamespace(
        _formulation=edits.get("_formulation", "total_lagrangian"),
        _compose_pf_degradation=edits.get("_compose_pf_degradation", False),
        _fbar_mode=edits.get("_fbar_mode"),
        Sim=SimpleNamespace(Constit=law),
    )
    assert fragment in MechanicalVPFIntegrator._hourglass_route_error(stub)
    supported = SimpleNamespace(
        _formulation="total_lagrangian",
        _compose_pf_degradation=False,
        Sim=SimpleNamespace(
            Constit=SimpleNamespace(has_eos=False, deviatoric_tangent_shear_ratio=abs)
        ),
    )
    assert MechanicalVPFIntegrator._hourglass_route_error(supported) == ""
    # An EOS law that exposes the closure mean stress of its return is supported.
    supported.Sim.Constit.has_eos = True
    supported.Sim.Constit.eos_closure_mean_stress = abs
    assert MechanicalVPFIntegrator._hourglass_route_error(supported) == ""

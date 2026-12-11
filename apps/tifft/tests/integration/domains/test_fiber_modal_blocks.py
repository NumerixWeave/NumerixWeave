"""Fiber-modal phi_F blocks of the Schur coupling against finite differences.

On the shared Schur fixture with the fiber-modal tow law on the pure tow voxels,
``B_d``, ``B_F``, ``C_F``, ``D_F`` and ``C_d`` match central differences of the
production residuals, the cross-damage blocks vanish, and ``Apply_C_deps`` is
the derivative of ``Calc_Stress``.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels under test.

import numpy as np
import pytest
import torch
from schur_block_env import TENSILE, Env, _sym_field

from ticonstit.PFF.FiberModalAmorDamage import FiberModalAmorDamage
from ticonstit.PFF.ModalAmorDamage import ModalAmorModes
from ticonstit.utils.elastic_tensor import (
    axial_modal_amor_basis_from_c4,
    modal_amor_basis_from_c4,
)
from tifft.domains.composite_boxel_fields import physical_c4s_from_models
from tifft.domains.composite_bulk_pf_drive import (
    ConstituentDriveLaw,
    DeviceConstituentDrive,
    FiberModalDrive,
)
from tifft.domains.composite_bulk_pf_schur import BulkSchurCoupling, FiberModalSchurBlocks
from tifft.domains.fiber_modal_channel import FiberModalChannel

FAMILIES = {1: ("m2", (1.0, 0.0, 0.0)), 2: ("m3", (0.0, 1.0, 0.0))}


class FiberEnv:
    """``Env(modal=True)`` plus the fiber-modal families on phases 1 and 2."""

    def __init__(self):
        e = Env(modal=True)
        self.e = e
        sd = e.sd
        from tiprpo.pre.microstructure.composite_boxel_bundle import KIND_PURE

        c4s = physical_c4s_from_models(sd.materials)
        kind = np.asarray(e.bundle.kind)
        mat = np.asarray(e.bundle.runtime_material_id)
        self.fam = {}
        for mat_id, (name, axis) in FAMILIES.items():
            active = (kind == KIND_PURE) & (mat == mat_id)
            assert active.any(), f"fixture has no pure voxels of phase {mat_id}"
            basis = axial_modal_amor_basis_from_c4(np.asarray(c4s[mat_id]), np.asarray(axis))
            modes = ModalAmorModes(basis)
            cm = sd.materials[mat_id]
            pf = cm.StressModel.PF_model[0]
            law = FiberModalAmorDamage(
                modes, pf.degradation, degradation_slope=pf.degradation_slope, kappa_fiber=1e-4
            )
            ch = FiberModalChannel(
                name=f"fiber_{name}",
                mat_id=mat_id,
                runtime_phase_id=mat_id,
                axis=axis,
                active=active,
                spacing=(1.0, 1.0, 1.0),
                G_F=0.3,
                ell_F=2.5,
                kappa=1e-4,
                upper_cap=0.999,
                isolated_voxels="local_only",
            )
            drive = FiberModalDrive(sd, law, ch.operator.dof_to_flat, ch.ndof, dims=e.dims)
            cm.fiber_modal = law
            cm.fiber_modal_phi = ch.phi_full
            self.fam[name] = {
                "mat_id": mat_id,
                "active": active,
                "modes": modes,
                "law": law,
                "ch": ch,
                "drive": drive,
            }
        laws = []
        for p in e.closure.profiles:
            pid = int(p.phase_id)
            fam = next((f for f in self.fam.values() if f["mat_id"] == pid), None)
            C4 = np.asarray(c4s[pid])
            if fam is None:
                laws.append(ConstituentDriveLaw("modal_amor", basis=modal_amor_basis_from_c4(C4)))
            else:
                laws.append(
                    ConstituentDriveLaw(
                        "modal_amor_axial",
                        basis=modal_amor_basis_from_c4(C4),
                        axial_modes=fam["modes"],
                        voxel_to_dof=fam["ch"].voxel_to_dof,
                    )
                )
        e.drive = DeviceConstituentDrive(
            sd,
            e.closure,
            laws,
            [d for d in e.bridge._dm.domains if getattr(d, "local_czm", None) is not None],
            dims=e.dims,
        )
        e.slot = e.drive.new_slot("probe_fiber")
        e.coupling = BulkSchurCoupling(e.bridge, e.device_closure, e.drive)
        for f in self.fam.values():
            f["blocks"] = FiberModalSchurBlocks(e.coupling, f["ch"], f["drive"], f["law"])
        self.v_full = e.coupling.new_damage_field()
        self.out_full = e.coupling.new_damage_field()

    def install_phi(self, phis):
        for name, f in self.fam.items():
            f["ch"].install(np.asarray(phis[name], dtype=np.float64))

    def R_F(self, name):
        f = self.fam[name]
        f["drive"].recover(f["ch"].H)
        f["ch"].residual()
        return np.asarray(f["ch"].residual_numpy(), dtype=np.float64).copy()

    def fiber_mask(self):
        return self.fam["m2"]["active"] | self.fam["m3"]["active"]


@pytest.fixture
def fenv():
    return FiberEnv()


def _base(fe, seed, d0=0.25):
    rng = np.random.default_rng(seed)
    e = fe.e
    # Fiber tension along both axes: the fiber modes are OPEN on the base state.
    eps = _sym_field(rng, e.dims, 1.2e-3, tensile=TENSILE)
    phis = {n: rng.uniform(0.1, 0.5, f["ch"].ndof) for n, f in fe.fam.items()}
    e.set_strain(eps)
    e.install_damage(np.full(e.dims, d0))
    fe.install_phi(phis)
    return rng, eps, phis


def _rel(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
    scale = float(np.max(np.abs(b)))
    assert scale > 0.0, "the finite difference is identically zero on the compared set"
    return float(np.max(np.abs(a - b))) / scale


def test_B_d_of_the_fiber_modal_population_matches_dR_m_dd(fenv):
    fe, e = fenv, fenv.e
    rng, eps, _phis = _base(fe, 91001)
    e.R_m()
    e.coupling.refresh()
    v = rng.uniform(0.2, 1.0, size=e.dims)
    e.v_d.from_numpy(np.ascontiguousarray(v))
    e.coupling.apply_B(e.out_x, e.v_d)
    analytic = np.asarray(e.out_x.to_numpy(), dtype=np.float64).copy()
    kinds = {p.kind for p in e.coupling.populations}
    assert "pure_fiber_modal" in kinds and "pure_spectral" in kinds
    errors = []
    for h in (1.0e-3, 1.0e-4, 1.0e-5):
        e.set_strain(eps)
        e.install_damage(0.25 + h * v)
        plus = e.R_m()
        e.set_strain(eps)
        e.install_damage(0.25 - h * v)
        minus = e.R_m()
        errors.append(_rel(analytic, (plus - minus) / (2.0 * h)))
    assert min(errors) < 1.0e-6, errors


@pytest.mark.parametrize("name", ["m2", "m3"])
def test_B_F_matches_dR_m_dphi(fenv, name):
    fe, e = fenv, fenv.e
    rng, eps, phis = _base(fe, 91002)
    f = fe.fam[name]
    e.R_m()
    e.coupling.refresh()
    v = rng.uniform(0.2, 1.0, f["ch"].ndof)
    fe.v_full.from_numpy(_lattice(e, f["ch"], v))
    f["blocks"].apply_B(e.out_x, fe.v_full)
    analytic = np.asarray(e.out_x.to_numpy(), dtype=np.float64).copy()
    errors = []
    for h in (1.0e-3, 1.0e-4, 1.0e-5):
        e.set_strain(eps)
        fe.install_phi({**phis, name: phis[name] + h * v})
        plus = e.R_m()
        e.set_strain(eps)
        fe.install_phi({**phis, name: phis[name] - h * v})
        minus = e.R_m()
        errors.append(_rel(analytic, (plus - minus) / (2.0 * h)))
    assert min(errors) < 1.0e-6, errors


def _lattice(e, ch, values):
    """``values`` on the family's DOFs, zero elsewhere, as a full-lattice array."""
    lattice = np.zeros(int(np.prod(e.dims)))
    lattice[np.asarray(ch.dof_to_flat, dtype=np.int64)] = np.asarray(values, dtype=np.float64)
    return lattice.reshape(e.dims)


@pytest.mark.parametrize("name", ["m2", "m3"])
def test_C_F_and_D_F_match_dR_F(fenv, name):
    fe, e = fenv, fenv.e
    rng, eps, phis = _base(fe, 91003)
    f = fe.fam[name]
    ch = f["ch"]
    fe.R_F(name)  # base drive in H
    vx = _sym_field(rng, e.dims, 1.0)
    e.v_x.from_numpy(np.ascontiguousarray(vx))
    f["blocks"].apply_C(fe.out_full, e.v_x)
    flat = np.asarray(fe.out_full.to_numpy()).reshape(-1)
    analytic_C = flat[np.asarray(ch.dof_to_flat, dtype=np.int64)].copy()
    assert np.all(flat[~f["active"].reshape(-1)] == 0.0)
    errs = []
    for h in (1.0e-5, 1.0e-6, 1.0e-7):
        e.set_strain(eps + h * vx)
        plus = fe.R_F(name)
        e.set_strain(eps - h * vx)
        minus = fe.R_F(name)
        errs.append(_rel(analytic_C, (plus - minus) / (2.0 * h)))
    assert min(errs) < 1.0e-6, errs
    # D_F: dR_F/dphi at frozen strain (affine in phi: exact at any h).
    e.set_strain(eps)
    fe.R_F(name)
    v = rng.uniform(-1.0, 1.0, ch.ndof)
    fe.v_full.from_numpy(_lattice(e, ch, v))
    fe.install_phi(phis)
    fe.R_F(name)
    f["blocks"].apply_D(fe.out_full, fe.v_full)
    flat = np.asarray(fe.out_full.to_numpy()).reshape(-1)
    analytic_D = flat[np.asarray(ch.dof_to_flat, dtype=np.int64)].copy()
    h = 1.0e-3
    fe.install_phi({**phis, name: phis[name] + h * v})
    plus = fe.R_F(name)
    fe.install_phi({**phis, name: phis[name] - h * v})
    minus = fe.R_F(name)
    assert _rel(analytic_D, (plus - minus) / (2.0 * h)) < 1.0e-10


def test_C_d_on_the_fiber_pure_voxels_matches_dR_d_dx(fenv):
    fe, e = fenv, fenv.e
    rng, eps, _phis = _base(fe, 91004)
    e.R_d()
    e.coupling.refresh()
    vx = _sym_field(rng, e.dims, 1.0)
    e.v_x.from_numpy(np.ascontiguousarray(vx))
    e.coupling.apply_C(e.out_d, e.v_x)
    analytic = np.asarray(e.out_d.to_numpy(), dtype=np.float64).copy()
    mask = fe.fiber_mask()
    errors = []
    for h in (1.0e-5, 1.0e-6, 1.0e-7):
        e.set_strain(eps + h * vx)
        plus = e.R_d()
        e.set_strain(eps - h * vx)
        minus = e.R_d()
        errors.append(_rel(analytic, (plus - minus) / (2.0 * h), mask))
    assert min(errors) < 1.0e-6, errors


def _assert_cross_damage_unchanged(base, repeat, perturbed, *, channel):
    """Bound both repeated evaluation and the perturbation by FP64 roundoff."""
    for result in (base, repeat, perturbed):
        assert np.all(np.isfinite(result)), f"{channel}: nonfinite residual"
    for left, right, comparison in (
        (base, repeat, "identical-input repeat"),
        (base, perturbed, "perturbation vs baseline"),
        (repeat, perturbed, "perturbation vs repeat"),
    ):
        # Spark/ARM can differ by one ULP even with unchanged inputs. Use a
        # pointwise ULP bound, not a norm tolerance that could mask local coupling.
        try:
            np.testing.assert_array_max_ulp(left, right, maxulp=4, dtype=np.float64)
        except AssertionError as exc:
            raise AssertionError(f"{channel}: {comparison}: {exc}") from exc


def test_the_cross_damage_blocks_are_exactly_zero(fenv):
    """The D_dF, D_Fd and D_m2m3 blocks vanish up to residual evaluation roundoff."""
    fe, e = fenv, fenv.e
    _rng, _eps, phis = _base(fe, 91005)
    base_d = e.R_d()
    repeat_d = e.R_d()
    fe.install_phi({n: np.clip(p + 0.3, 0.0, 0.999) for n, p in phis.items()})
    _assert_cross_damage_unchanged(base_d, repeat_d, e.R_d(), channel="R_d vs phi_F")
    fe.install_phi(phis)
    base_F = {n: fe.R_F(n) for n in fe.fam}
    repeat_F = {n: fe.R_F(n) for n in fe.fam}
    e.install_damage(np.full(e.dims, 0.6))
    for n in fe.fam:
        _assert_cross_damage_unchanged(base_F[n], repeat_F[n], fe.R_F(n), channel=f"R_F({n}) vs d")
    base_m2 = fe.R_F("m2")
    repeat_m2 = fe.R_F("m2")
    fe.install_phi({**phis, "m3": np.clip(phis["m3"] + 0.3, 0.0, 0.999)})
    _assert_cross_damage_unchanged(base_m2, repeat_m2, fe.R_F("m2"), channel="R_F(m2) vs phi_m3")


def test_apply_C_deps_is_the_derivative_of_calc_stress_on_the_new_kernels(fenv):
    fe, e = fenv, fenv.e
    sd = e.sd
    rng, eps, _phis = _base(fe, 91006)
    dx = _sym_field(rng, e.dims, 1.0)
    e.set_strain(eps)
    sd.Calc_Stress(sd.res1, sd.res2)
    x = sd.res1.detach().clone()
    x.copy_(torch.from_numpy(np.ascontiguousarray(dx)).to(x.dtype))
    out1 = sd.res1.detach().clone()
    out2 = sd.res2.detach().clone()
    sd.Apply_C_deps(x, out1, out2)
    analytic = out1.cpu().numpy().copy()
    mask = fe.fiber_mask()
    errors = []
    for h in (1.0e-6, 1.0e-7):
        e.set_strain(eps + h * dx)
        sd.Calc_Stress(sd.res1, sd.res2)
        plus = sd.res1.cpu().numpy().copy()
        e.set_strain(eps - h * dx)
        sd.Calc_Stress(sd.res1, sd.res2)
        minus = sd.res1.cpu().numpy().copy()
        errors.append(_rel(analytic, (plus - minus) / (2.0 * h), mask))
    assert min(errors) < 1.0e-7, errors


@pytest.mark.parametrize("d0", [0.25, 0.9])
def test_the_stress_snapshot_is_the_residual_stress_on_the_fiber_pure_voxels(fenv, d0):
    """``sd.stress`` after a snapshot equals what ``Calc_Stress`` gave the residual.

    see lesson L383
    """
    fe, e = fenv, fenv.e
    sd = e.sd
    _rng, eps, _phis = _base(fe, 91007, d0=d0)
    e.set_strain(eps)
    sd.Calc_Stress(sd.res1, sd.res2)
    residual = sd.res1.cpu().numpy().copy()
    mask = fe.fiber_mask()
    sd.stress.fill(0.0)
    e.bridge.snapshot_stress_all_domains()
    assert _rel(sd.stress.to_numpy(), residual, mask) < 1.0e-12
    sd.stress.fill(0.0)
    e.bridge.update_history_for_domain()
    assert _rel(sd.stress.to_numpy(), residual, mask) < 1.0e-12


def _history_lattice(sd, dims):
    """``SimData.History`` scattered onto the lattice, 0 off the PFF DOFs."""
    v2d = np.asarray(sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy(), dtype=np.int64)
    on = v2d >= 0
    out = np.zeros(dims, dtype=np.float64)
    out[on] = np.asarray(sd.History.to_numpy(), dtype=np.float64)[v2d[on]]
    return out


def _seed_history(sd, lattice):
    """Write a lattice ``H_n`` into the compact ``SimData.History``."""
    v2d = np.asarray(sd.domain_manager.pff_dof_map.voxel_to_dof.to_numpy(), dtype=np.int64)
    on = v2d >= 0
    compact = np.zeros(tuple(sd.History.shape), dtype=np.float64)
    compact[v2d[on]] = lattice[on]
    sd.History.from_numpy(compact)


@pytest.mark.parametrize("d0", [0.25, 0.9])
def test_the_history_update_is_the_solver_drive_on_the_fiber_pure_voxels(fenv, d0):
    """``sd.History`` after an update is ``max(H_n, H_d)`` on the fiber pure voxels.

    ``H_d`` is the ``modal_amor_axial`` drive the bulk phase solve reads there
    (``DeviceConstituentDrive``). The other PFF voxels get exactly what they
    get with the fiber-modal law detached.

    see lesson L391
    """
    fe, e = fenv, fenv.e
    sd, bridge = e.sd, e.bridge
    assert bridge._irreversibility_mode == "history", "the max with H_n is not exercised"
    rng, eps, _phis = _base(fe, 91013, d0=d0)
    e.set_strain(eps)
    e.drive.recover(e.slot)
    drive = e.slot.to_numpy()
    slot_of = {int(p.phase_id): a for a, p in enumerate(e.closure.profiles)}
    mask = fe.fiber_mask()
    live = np.zeros(e.dims, dtype=np.float64)
    for f in fe.fam.values():
        live[f["active"]] = drive[..., slot_of[f["mat_id"]]][f["active"]]
    assert float(live[mask].max()) > 0.0, "no fiber voxel carries a drive"
    # H_n above the live drive on about half the voxels, zero elsewhere, so the
    # max takes both branches on the fiber voxels.
    H_n = np.where(rng.uniform(size=e.dims) < 0.5, 2.0 * live + 1.0e-6, 0.0)
    expected = np.maximum(H_n, live)

    # Reference: the same update with the fiber-modal law detached.
    laws = {f["mat_id"]: sd.materials[f["mat_id"]].fiber_modal for f in fe.fam.values()}
    try:
        for mat_id in laws:
            sd.materials[mat_id].fiber_modal = None
        _seed_history(sd, H_n)
        bridge.update_history_for_domain()
        H_plain = _history_lattice(sd, e.dims)
    finally:
        for mat_id, law in laws.items():
            sd.materials[mat_id].fiber_modal = law

    _seed_history(sd, H_n)
    bridge.update_history_for_domain()
    H = _history_lattice(sd, e.dims)
    assert _rel(H, expected, mask) < 1.0e-12
    np.testing.assert_array_equal(H[~mask], H_plain[~mask])
    # The fixture discriminates: the plain modal-Amor drive differs on these voxels.
    assert _rel(H_plain, expected, mask) > 1.0e-3

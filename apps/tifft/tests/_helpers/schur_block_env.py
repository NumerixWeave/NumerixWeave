"""Shared lattice fixture for the reduced-Schur block tests.

``Env`` builds a live bridge on the ``multiphase_junction`` lattice (pure,
composite-pair and multiphase voxels), the device bulk-PF closure and a fresh
``BulkSchurCoupling``, plus the two production residuals the blocks are
differenced against. One ``Env`` per test (each places root SNodes).
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels under test.

import combo_builders
import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.UniPF_Frac import degradation_host, domega_host
from ticonstit.utils.elastic_tensor import (
    bulk_modulus_from_tensor4,
    modal_amor_basis_from_c4,
)
from tifft.domains.composite_boxel_fields import physical_c4s_from_models
from tifft.domains.composite_bulk_pf import (
    CompositeBulkPFClosure,
    CompositeBulkPFOperator,
    resolve_constituent_bulk_pf_profile,
)
from tifft.domains.composite_bulk_pf_device import DeviceBulkPFLinearOperator
from tifft.domains.composite_bulk_pf_drive import (
    ConstituentDriveLaw,
    DeviceBulkPFClosure,
    DeviceBulkResidual,
    DeviceConstituentDrive,
)
from tifft.domains.composite_bulk_pf_schur import (
    BulkSchurCoupling,
)
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    CompositeBoxelInterfaceConfig,
    MaterialConfig,
    MechanicalSolverConfig,
)
from tifft.Sim_managers.factories import MaterialFactory
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import (
    generate_composite_boxel_runtime_configs,
)
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    assemble_composite_boxel_bundle,
)
from tisolvers.utils.layout import Layout

pytest.importorskip("yaml")

FIXTURE = "multiphase_junction"
PHASES = (0, 1, 2, 3)
E_NU = {0: (100.0, 0.25), 1: (200.0, 0.30), 2: (50.0, 0.20), 3: (150.0, 0.28)}
#: One quadratic-AT1 tuple per phase, deliberately NOT identical across
#: phases: a B assembly that read one phase's slope for another would be
#: invisible under a uniform deck. Only the bulk closure reads these
#: coefficients, and it accepts nothing but the quadratic AT1 law; the
#: material cards below state their own (xi, a1, a2).
BULK_PF = {
    0: {"Gc": 1.1e-2, "ell": 2.5, "xi": 1.0, "a1": 2.0, "a2": -0.5, "kappa": 1.0e-4},
    1: {"Gc": 1.7e-2, "ell": 2.5, "xi": 1.0, "a1": 2.0, "a2": -0.5, "kappa": 2.0e-4},
    2: {"Gc": 0.9e-2, "ell": 2.5, "xi": 1.0, "a1": 2.0, "a2": -0.5, "kappa": 1.5e-4},
    3: {"Gc": 1.4e-2, "ell": 2.5, "xi": 1.0, "a1": 2.0, "a2": -0.5, "kappa": 1.0e-4},
}
CARRIER_PF = {"Gc": 1.2e-2, "ell": 2.5, "xi": 1.0, "a1": 1.0, "a2": 0.0}
INTERFACE = {
    "t0n": 5.0,
    "t0t": 5.0,
    "GIc": 10.0,
    "GIIc": 10.0,
    "eta_shape": 0.99,
    "residual": "nonlinear",
    "bulk_coupling": "constituent_degradation",
}


def _pf_elastic_config(material_id: int) -> MaterialConfig:
    """Isotropic elastic with a SCALAR-degradation phase field.

    ``mechanical_degradation`` is left at its default, so this phase's pure
    voxels take ``SimData._calc_stress_domain_elastic`` -- ``sigma = g(d) C :
    eps`` -- which is the branch ``_dsigma_dd_elastic`` differentiates.
    """
    E, nu = E_NU[material_id]
    raw = BULK_PF[material_id]
    return MaterialConfig.model_validate(
        {
            "id": material_id,
            "type": "Elastic",
            "Elastic": {"E": E, "nu": nu, "rho": 1.0},
            "PF_model": {
                "pf_type": "spall",
                "params": {
                    "model": "canonical",
                    "Gc": raw["Gc"],
                    "ell": raw["ell"],
                    "xi": 1.0,
                    "a1": 1.0,
                    "a2": 0.0,
                    "kappa": raw["kappa"],
                },
            },
        }
    )


def _modal_config(material_id: int) -> MaterialConfig:
    """The matched modal-Amor mechanics and drive.

    ``mechanical_degradation='modal_amor'`` does three things at once, and all
    three are the point: the pure voxels dispatch through
    ``eval_spectral_pf``, each constituent inside a pair boxel equilibrates
    under the modal split (``constituent_splits_from_material_configs`` reads
    exactly this field), and ``DeviceConstituentDrive`` will then accept a
    SPLIT drive law -- which routes the pair half of ``C`` through the
    ``dpsi_plus_*_deps`` columns instead of the ``dtrace_*_deps`` ones.

    That difference is not cosmetic. Measured on this fixture, every shear
    column of ``dtrace_*_deps`` is EXACTLY zero, so the trace route cannot
    exercise the Pattern-2 shear convention at all; the ``dpsi`` columns carry
    0.02 to 0.28 there, so this deck is the only one here that can.
    """
    E, nu = E_NU[material_id]
    raw = BULK_PF[material_id]
    return MaterialConfig.model_validate(
        {
            "id": material_id,
            "type": "Elastic",
            "Elastic": {"E": E, "nu": nu, "rho": 1.0},
            "PF_model": {
                "pf_type": "modal_amor",
                "mechanical_degradation": "modal_amor",
                "combo_scalar_fallback": True,
                "params": {
                    "model": "canonical",
                    "Gc": raw["Gc"],
                    "ell": raw["ell"],
                    "xi": 1.0,
                    "a1": 1.0,
                    "a2": 0.0,
                    "kappa": raw["kappa"],
                },
            },
        }
    )


def _spectral_config(material_id: int) -> MaterialConfig:
    """The same phase with a Miehe split, so its pure voxels dispatch spectrally."""
    E, nu = E_NU[material_id]
    raw = BULK_PF[material_id]
    return MaterialConfig.model_validate(
        {
            "id": material_id,
            "type": "Elastic",
            "Elastic": {"E": E, "nu": nu, "rho": 1.0},
            "PF_model": {
                "pf_type": "spectral",
                "mechanical_degradation": "spectral",
                "params": {
                    "model": "at2_miehe",
                    "Gc": raw["Gc"],
                    "ell": raw["ell"],
                    "kappa": raw["kappa"],
                },
            },
        }
    )


class Env:
    """A live bridge plus everything the Schur blocks read off it."""

    def __init__(self, *, spectral: bool = False, modal: bool = False):
        params = combo_builders.params_for_fixture(FIXTURE)
        bundle = assemble_composite_boxel_bundle(params)
        maker = _modal_config if modal else (_spectral_config if spectral else _pf_elastic_config)
        physical = [maker(i) for i in PHASES]
        models = MaterialFactory.create(
            physical,
            composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
        )
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
        gops = GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
        mech_cfg = MechanicalSolverConfig(
            type="implicit_stag",
            linear_solver="cg",
            preconditioner="none",
            rtol=1e-12,
            maxiter=200,
        )
        layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
        solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
        bridge = SimDataBridge(
            grid=grid,
            materials=models,
            material_configs=physical,
            microstructure_phases=bundle.runtime_material_id,
            gops=gops,
            mech_solver_bundle=solver_bundle,
            fft_backend=None,
            ti_type=ti.f64,
            mech_solver_cfg=mech_cfg,
            damage_enabled=True,
            sim_name="schur_blocks",
            output_folder="/tmp/tifft_schur_blocks",
            loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
            composite_bundle=bundle,
            composite_interface=CompositeBoxelInterfaceConfig(**INTERFACE),
            composite_pf=CARRIER_PF,
            output_field_names=["stress", "strain", "damage_full"],
        )
        c4s = physical_c4s_from_models(models)
        profiles = tuple(
            resolve_constituent_bulk_pf_profile(
                f"phase{i}",
                i,
                dict(BULK_PF[i]),
                bulk_modulus=float(bulk_modulus_from_tensor4(np.asarray(c4s[i]))),
            )
            for i in PHASES
        )
        fractions = np.ascontiguousarray(bundle.physical_phase_fractions[..., : len(PHASES)])
        self.bundle = bundle
        self.bridge = bridge
        self.sd = bridge._sim_data
        self.dims = dims
        self.closure = CompositeBulkPFClosure(profiles, fractions)
        self.op = CompositeBulkPFOperator(self.sd, self.closure, 1.0)
        self.device_closure = DeviceBulkPFClosure(self.closure, ti_type=ti.f64)
        # Under the modal deck the drive is a SPLIT, which is what routes the
        # pair half through the psi columns; elsewhere it is the declared
        # volumetric drive, which routes it through the trace columns. One
        # object either way, so the assembly and the oracle can never take
        # different laws.
        if modal:
            laws = [
                ConstituentDriveLaw(
                    "modal_amor",
                    basis=modal_amor_basis_from_c4(np.asarray(c4s[int(p.phase_id)])),
                )
                for p in profiles
            ]
        else:
            laws = [ConstituentDriveLaw("vol_plus", bulk_modulus=p.bulk_modulus) for p in profiles]
        self.drive = DeviceConstituentDrive(
            self.sd,
            self.closure,
            laws,
            [d for d in bridge._dm.domains if getattr(d, "local_czm", None) is not None],
            dims=dims,
        )
        self.slot = self.drive.new_slot("probe")
        self.device_operator = DeviceBulkPFLinearOperator.from_composite_operator(
            self.op, np.ones(dims, dtype=np.float64), name="schur_blocks_device"
        )
        self.residual = DeviceBulkResidual(dims, name="schur_blocks", ti_type=ti.f64)
        self.coupling = BulkSchurCoupling(bridge, self.device_closure, self.drive)
        # ONE set of probe fields per Env, not one per call. Each
        # ``new_*_field`` finalizes its own ``FieldsBuilder`` tree, and a
        # function-scoped fixture that allocated four per test would stack
        # dozens of SNode trees across the conftest's ``ti.reset()`` cycles --
        # the arm64 heap-layout crash recorded in
        # the failure lessons (.knowledge/lessons/). They are overwritten before every
        # read, so sharing them changes nothing measured.
        self.out_x = self.coupling.new_mechanical_field()
        self.v_x = self.coupling.new_mechanical_field()
        self.out_d = self.coupling.new_damage_field()
        self.v_d = self.coupling.new_damage_field()

    # -- state installation, mirroring the driver's _install_bulk_state ----

    def install_damage(self, d):
        """Damage onto the lattice AND onto every consumer, exactly as a pass does."""
        d = np.ascontiguousarray(np.asarray(d, dtype=np.float64))
        self.bridge._damage_full.from_numpy(d)
        self.bridge.gather_damage_from_full()
        g = {
            int(p.phase_id): degradation_host(d, p.kappa, p.m, p.a1, p.a2, p.a3)
            for p in self.closure.profiles
        }
        slopes = {
            int(p.phase_id): (1.0 - float(p.kappa)) * domega_host(d, p.m, p.a1, p.a2, p.a3)
            for p in self.closure.profiles
        }
        self.bridge.apply_bulk_degradation_by_phase_to_local_czm(g)
        # B's pair half reads dg_a/dd off the record: the Schur route must
        # install the slopes whether or not the reduced phase mass is on.
        self.bridge.apply_bulk_degradation_slopes_by_phase_to_local_czm(slopes)

    def set_strain(self, eps):
        eps = np.ascontiguousarray(np.asarray(eps, dtype=np.float64))
        self.sd.strain.from_numpy(eps)
        if self.sd.staggered:
            self.sd.strain_nr.from_numpy(eps)

    # -- the two production residuals --------------------------------------

    def R_m(self):
        """``R_m = F^-1[G : F[sigma]] = -b_mech`` through ``SimData.Mech_RHS``."""
        self.sd.Mech_RHS()
        return -np.asarray(self.sd.b_mech.to_numpy(), dtype=np.float64).copy()

    def R_d(self):
        """``R_b`` through the production drive recovery and device closure.

        ``Calc_Stress`` first, exactly as ``SimData.Mech_RHS`` opens: it
        re-solves each pair boxel's local CZM problem, the only thing that moves
        ``psi_plus_*`` / ``trace_*`` on the record. Without it the pair voxels'
        bulk residual is strain-independent.
        """
        self.sd.Calc_Stress(self.sd.res1, self.sd.res2)
        self.drive.recover(self.slot)
        self.device_closure.bulk_residual(
            self.bridge._damage_full, self.slot, self.device_operator, self.residual
        )
        return self.residual.to_numpy().copy()


def _sym_field(rng, dims, scale, *, tensile=0.0):
    """A symmetric per-voxel field, optionally biased into tension.

    ``tensile`` adds ``tensile * I`` to every voxel. It is not decoration: the
    bulk drive is ``1/2 K <tr eps>_+^2`` and its pair-boxel form is the same
    bracket on the RECOVERED constituent traces, so on a zero-mean random
    strain roughly half the lattice sits on the closed branch where
    ``dH/deps == 0`` exactly. Measured on this fixture, a zero-mean field left
    all three pair boxels compressive and the pair half of ``C`` contributed
    literally nothing (``max|dR_d/dx|`` over the pair voxels was 0.0), so a
    wrong pair contraction could not be detected. A tensile base state puts
    every voxel on the open branch and makes the pair half load-bearing.
    """
    raw = rng.normal(scale=scale, size=(*dims, 3, 3))
    sym = 0.5 * (raw + np.swapaxes(raw, -1, -2))
    if tensile:
        sym = sym + float(tensile) * np.eye(3)
    return np.ascontiguousarray(sym)


#: Enough to keep every voxel's recovered constituent traces positive against
#: the 1.2e-3 fluctuation the tests superpose on it.
TENSILE = 4.0e-3


def _decay(errors):
    """A correct block's error falls; a wrong one sits at the size of the mistake."""
    return errors[-1] < 1.0e-7 or errors[-1] < 0.2 * errors[0]


# Function scope, deliberately: the tifft conftest re-runs ``ti.init()`` /
# ``ti.reset()`` around every test, so a module-scoped bridge would outlive
# the Taichi program that allocated its fields.


def _run_B(e, *, seed, base_damage):
    rng = np.random.default_rng(seed)
    eps = _sym_field(rng, e.dims, 1.2e-3, tensile=TENSILE)
    v = rng.uniform(0.2, 1.0, size=e.dims)
    e.set_strain(eps)
    e.install_damage(base_damage)
    e.R_m()  # leaves every local CZM record converged at the base state
    e.coupling.refresh()
    e.v_d.from_numpy(np.ascontiguousarray(v))
    e.coupling.apply_B(e.out_x, e.v_d)
    analytic = np.asarray(e.out_x.to_numpy(), dtype=np.float64).copy()
    errors = []
    # Largest first. At h = 1e-5 the difference is already at the subtraction
    # floor (measured 5e-11 relative), so a ladder that starts there sees
    # round-off GROWING, not second order falling; starting at 1e-3 puts two
    # rungs above the floor and makes the quadratic decay visible.
    for h in (1.0e-3, 1.0e-4, 1.0e-5):
        e.set_strain(eps)
        e.install_damage(base_damage + h * v)
        plus = e.R_m()
        e.set_strain(eps)
        e.install_damage(base_damage - h * v)
        minus = e.R_m()
        fd = (plus - minus) / (2.0 * h)
        scale = float(np.max(np.abs(fd)))
        errors.append(float(np.max(np.abs(analytic - fd))) / max(scale, 1.0e-30))
    return analytic, errors


def _pair_mask(env):
    from tifft.domains.composite_boxel_fields import unravel_flat_indices

    mask = np.zeros(env.dims, dtype=bool)
    for domain in env.bridge._dm.domains:
        if getattr(domain, "local_czm", None) is None:
            continue
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int32)
        i, j, k = unravel_flat_indices(idx, env.dims)
        mask[i, j, k] = True
    assert mask.any(), "the fixture has no pair boxels"
    return mask


def population_masks(env):
    """The three voxel classes the drive routes differently, from the bundle ``kind`` stamp."""
    from tiprpo.pre.microstructure.composite_boxel_bundle import (
        KIND_MULTIPHASE,
        KIND_PAIR,
        KIND_PURE,
    )

    kind = np.asarray(env.bundle.kind)
    masks = {
        "pure": kind == KIND_PURE,
        "pair": kind == KIND_PAIR,
        "multiphase": kind == KIND_MULTIPHASE,
    }
    missing = [name for name, m in masks.items() if not m.any()]
    assert not missing, f"the fixture carries no {missing} voxels; it cannot cover C"
    return masks

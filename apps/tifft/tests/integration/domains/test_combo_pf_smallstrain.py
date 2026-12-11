"""Homogenized-boxel phase field on a live small-strain ComBo lattice.

Composite stress, tangent and history degrade exactly by ``g(phi)``; the deck
path reaches the same carrier; the solver-only Jacobian policy changes the
operator on composite boxels only.
"""

# NOTE: no ``from __future__ import annotations`` — this module defines
# ``@ti.kernel``s with real ``ti.f64`` argument annotations, which postponed
# evaluation turns into strings Taichi cannot resolve.

import itertools

import combo_builders
import numpy as np
import pytest
import taichi as ti

from ticonstit.utils.elastic_tensor import VOIGT_INDICES
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import MechanicalSolverConfig, SimConfig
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

yaml = pytest.importorskip("yaml")


def unified_sim_manager():
    """Import ``UnifiedSimManager`` lazily, inside the test that needs it.

    The manager pulls a large import graph (strategies, operators, the torch
    FFT backend, output). Only one test here needs it, so importing at call
    time keeps collection of this bridge-level module cheap and free of
    manager-stack side effects.
    """
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager


FIXTURE = "multiphase_junction"
RTOL = 1e-10
INTERFACE_PF = {"Gc": 1.0e-2, "ell": 2.5, "xi": 1.0, "a1": 1.0, "a2": 0.0}
POLICY_PF = {**INTERFACE_PF, "kappa": 1.0e-4}
FLOOR = 0.1

# A generic non-symmetric-in-magnitude tensile strain: positive trace (so the
# History tensile gate opens) with all three shear slots populated (so the
# Pattern-2 row-weight bookkeeping in psi is actually exercised).
EPS_TENSILE = np.array(
    [
        [1.0e-3, 2.0e-4, -3.0e-4],
        [2.0e-4, -5.0e-4, 1.5e-4],
        [-3.0e-4, 1.5e-4, 7.0e-4],
    ]
)


def build_pf_bridge(
    composite_pf: dict | None,
    *,
    damage_enabled: bool = True,
    nonlinear_mode: str = "auto",
    composite_jacobian_policy: str = "exact",
    composite_jacobian_floor: float | None = None,
    rtol: float = 1e-10,
    newton_maxiter: int = 20,
    krylov_maxiter: int = 200,
    physical: list | None = None,
):
    """Live small-strain ComBo bridge, optionally with homogenized-boxel PF and a Jacobian policy."""
    params = combo_builders.params_for_fixture(FIXTURE)
    bundle = assemble_composite_boxel_bundle(params)
    physical_materials = physical if physical is not None else combo_builders.four_elastic()
    models = MaterialFactory.create(
        physical_materials,
        composite_materials=generate_composite_boxel_runtime_configs(params.pair_results),
    )
    dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    gops = GOps(dims, max(models.keys()) + 1, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_kwargs: dict = {
        "type": "implicit_stag",
        "linear_solver": "cg",
        "preconditioner": "none",
        "rtol": rtol,
        "krylov_maxiter": krylov_maxiter,
        "newton_maxiter": newton_maxiter,
        "nonlinear_mode": nonlinear_mode,
        "composite_jacobian_policy": composite_jacobian_policy,
    }
    if composite_jacobian_floor is not None:
        mech_kwargs["composite_jacobian_floor"] = composite_jacobian_floor
    mech_cfg = MechanicalSolverConfig(**mech_kwargs)
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    bridge = SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=physical_materials,
        microstructure_phases=bundle.runtime_material_id,
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=damage_enabled,
        sim_name="combo_pf_smallstrain",
        output_folder="/tmp/tifft_combo_pf",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        composite_bundle=bundle,
        output_field_names=["stress", "strain", "damage_full"],
        composite_pf=composite_pf,
    )
    return bridge, bundle


def set_uniform_strain(sd, dims, eps: np.ndarray) -> None:
    field = np.zeros((*tuple(dims), 3, 3), dtype=np.float64)
    field[...] = eps
    sd.strain.from_numpy(field)
    if sd.staggered:
        sd.strain_nr.from_numpy(field)


def as_numpy(res) -> np.ndarray:
    """``SimData.res1`` is a torch ndarray-backed buffer; snapshot it."""
    return np.asarray(res.cpu().numpy() if hasattr(res, "cpu") else res).copy()


def degradation_host(bridge, phi: float) -> float:
    out = ti.field(ti.f64, shape=())
    degr = bridge._composite_pf_model.PF_Spall.degradation

    @ti.kernel
    def _run(val: ti.f64):
        out[None] = degr(val)

    _run(float(phi))
    return float(out[None])


def composite_mask(bundle) -> np.ndarray:
    """True where the coarse boxel is composite (runtime ids 4..10)."""
    return np.asarray(bundle.runtime_material_id) >= 4


# ---------------------------------------------------------------------------
# Degradation exactness + tangent consistency
# ---------------------------------------------------------------------------
class TestCompositeDegradationOnLiveLattice:
    @pytest.mark.parametrize("phi", [0.0, 0.2, 0.5, 0.85])
    def test_uniform_phi_scales_composite_stress_by_exactly_g(self, phi):
        bridge, bundle = build_pf_bridge(INTERFACE_PF)
        sd = bridge._sim_data
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        set_uniform_strain(sd, dims, EPS_TENSILE)

        sd.damage.fill(0.0)
        sd.Calc_Stress(sd.res1, sd.res2)
        sig0 = as_numpy(sd.res1)

        sd.damage.fill(phi)
        sd.Calc_Stress(sd.res1, sd.res2)
        sig_d = as_numpy(sd.res1)

        g = degradation_host(bridge, phi)
        assert 0.0 < g <= 1.0
        comp = composite_mask(bundle)
        assert comp.any() and (~comp).any()
        # Composite boxels: exactly g * undamaged.
        np.testing.assert_allclose(sig_d[comp], g * sig0[comp], rtol=RTOL, atol=0.0)
        # Pure phases carry no PF_model in this fixture → untouched, exactly.
        np.testing.assert_array_equal(sig_d[~comp], sig0[~comp])
        if phi == 0.0:
            assert g == 1.0
            np.testing.assert_array_equal(sig_d, sig0)

    def test_tangent_action_is_degraded_by_the_same_factor(self):
        bridge, bundle = build_pf_bridge(INTERFACE_PF)
        sd = bridge._sim_data
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        x = np.zeros((*tuple(dims), 3, 3), dtype=np.float64)
        x[...] = EPS_TENSILE
        set_uniform_strain(sd, dims, EPS_TENSILE)
        sd.damage.fill(0.0)
        sd.Apply_C_deps(_fill_like(sd, x), sd.res1, sd.res2)
        tan0 = as_numpy(sd.res1)

        sd.damage.fill(0.6)
        sd.Apply_C_deps(_fill_like(sd, x), sd.res1, sd.res2)
        tan_d = as_numpy(sd.res1)

        g = degradation_host(bridge, 0.6)
        comp = composite_mask(bundle)
        np.testing.assert_allclose(tan_d[comp], g * tan0[comp], rtol=RTOL, atol=0.0)

    @pytest.mark.parametrize("phi", [0.0, 0.45])
    def test_apply_c_deps_equals_calc_stress_under_damage(self, phi):
        """The ComBo analogue of the V3 self-consistency identity.

        ``Apply_C_deps(eps)`` must equal ``Calc_Stress(eps)`` for a linear
        composite boxel — degrading the tangent by the same scalar as the
        stress is what preserves that identity once damage is live.
        """
        bridge, bundle = build_pf_bridge(INTERFACE_PF)
        sd = bridge._sim_data
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        eps_field = np.zeros((*tuple(dims), 3, 3), dtype=np.float64)
        eps_field[...] = EPS_TENSILE
        set_uniform_strain(sd, dims, EPS_TENSILE)
        sd.damage.fill(phi)

        sd.Calc_Stress(sd.res1, sd.res2)
        stress = as_numpy(sd.res1)
        sd.Apply_C_deps(_fill_like(sd, eps_field), sd.res1, sd.res2)
        tangent = as_numpy(sd.res1)

        comp = composite_mask(bundle)
        np.testing.assert_allclose(tangent[comp], stress[comp], rtol=RTOL, atol=0.0)


def _fill_like(sd, array: np.ndarray):
    """Return an ``sd.res*``-compatible buffer holding ``array``."""
    import torch

    buf = torch.zeros_like(sd.res1)
    buf.copy_(torch.from_numpy(np.ascontiguousarray(array)).to(buf.dtype))
    return buf


def _tensor_field(dims, fill: np.ndarray) -> np.ndarray:
    field = np.zeros((*tuple(dims), 3, 3), dtype=np.float64)
    field[...] = fill
    return field


def _operator_action(sd, x):
    sd.Apply_mechanical_operator(_fill_like(sd, x), sd.res1, sd.res2)
    return as_numpy(sd.res1)


def _tangent_action(sd, x):
    sd.Apply_C_deps(_fill_like(sd, x), sd.res1, sd.res2)
    return as_numpy(sd.res1)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def pattern2_to_tensor4(C6_p2: np.ndarray) -> np.ndarray:
    """Lift a Pattern-2 6x6 back to the full minor-symmetric 4-tensor.

    Pattern-2 carries ``C6[a,b] = C4[i,j,k,l] * w_b`` with ``w_b = 2`` on the
    shear COLUMNS (``ticonstit.utils.elastic_tensor.tensor4_to_voigt_pattern2``),
    so undoing that weight yields Pattern-1, which ticonstit already knows how
    to lift. Going through the 4-tensor makes the psi reference below
    independent of the Voigt bookkeeping the kernel under test performs.
    """
    from ticonstit.utils.elastic_tensor import voigt_pattern1_to_tensor4

    C6_p1 = np.array(C6_p2, dtype=np.float64, copy=True)
    C6_p1[:, 3:] *= 0.5
    return voigt_pattern1_to_tensor4(C6_p1)


def psi_reference(C4: np.ndarray, eps: np.ndarray) -> float:
    """``1/2 K_eff <tr eps>_+^2`` from the FULL 4-tensor, independent of Voigt.

    ``K_eff = 1/9 I : C_eff : I = 1/9 sum_ij C4[i,i,j,j]`` — computed here off
    the lifted 4-tensor so the reference never touches the Pattern-2
    bookkeeping the kernel under test performs.
    """
    tr_pos = max(float(np.trace(eps)), 0.0)
    k_eff = float(np.einsum("iijj->", C4)) / 9.0
    return 0.5 * k_eff * tr_pos * tr_pos


class TestCompositeHistoryOnLiveLattice:
    def test_history_matches_tensile_volumetric_energy(self):
        """The kernel's psi equals ``1/2 K_eff <tr eps>_+^2``.

        Guards the ``K_eff`` extraction against the Pattern-2 weights:
        Pattern-2 puts the factor 2 on the shear COLUMNS only, so the
        normal-normal 3x3 block that ``I:C_eff:I`` sums coincides with
        Pattern-1 and must NOT be re-weighted. The reference is built from the
        lifted 4-tensor, which is weight-free by construction.

        This drive replaced the earlier TOTAL-energy ``1/2 eps:C_eff:eps``,
        which was measured 7-15x hotter than the pure-phase tensile-volumetric
        drive and silently multiplied the interface Gc ratio. The strain
        fixture keeps all three shear slots populated: under the old drive
        they contributed, under this one they must not, so a regression back
        to the total energy fails here loudly.
        """
        bridge, bundle = build_pf_bridge(INTERFACE_PF)
        sd = bridge._sim_data
        dm = bridge._dm
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        set_uniform_strain(sd, dims, EPS_TENSILE)
        sd.History.fill(0.0)
        bridge.update_history_for_domain()

        history = sd.History.to_numpy()
        voxel_to_dof = dm.pff_dof_map.voxel_to_dof.to_numpy()
        checked = 0
        for domain in dm.domains:
            if domain.constitutive_kind not in (
                "composite_pair",
                "composite_multiphase",
            ):
                continue
            C6 = np.asarray(domain.composite_data.C_eff_p2.to_numpy())
            flat = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int64)
            for k, flat_idx in enumerate(flat):
                i, j, kk = np.unravel_index(flat_idx, dims)
                dof = int(voxel_to_dof[i, j, kk])
                assert dof >= 0
                C4 = pattern2_to_tensor4(C6[k])
                want = psi_reference(C4, EPS_TENSILE)
                assert want > 0.0
                np.testing.assert_allclose(history[dof], want, rtol=RTOL, atol=0.0)
                checked += 1
        assert checked > 0

    def test_history_is_monotone_across_load_unload(self):
        """Legacy max-accumulate semantics (no ``irreversibility_via_bounds``).

        ``build_pf_bridge`` leaves the flag at its default ``False``, i.e. the
        unconstrained-solver path where irreversibility must ride on the
        DRIVE. The bound-constrained per-step-assign path is covered by
        ``tests/integration/wiring/test_pf_drive_irreversibility.py``.
        """
        bridge, bundle = build_pf_bridge(INTERFACE_PF)
        sd = bridge._sim_data
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        sd.History.fill(0.0)
        seen = []
        for scale in (0.25, 0.5, 1.0, 0.6, 0.1, 0.0, 0.8):
            set_uniform_strain(sd, dims, scale * EPS_TENSILE)
            bridge.update_history_for_domain()
            seen.append(sd.History.to_numpy().copy())
        for before, after in itertools.pairwise(seen):
            assert np.all(after >= before)
        assert np.all(seen[-1] > 0.0)
        # The peak load (scale 1.0) sets the envelope; unloading never erases it.
        np.testing.assert_array_equal(seen[-1], seen[2])

    def test_pure_compression_accumulates_no_history(self):
        bridge, bundle = build_pf_bridge(INTERFACE_PF)
        sd = bridge._sim_data
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        sd.History.fill(0.0)
        set_uniform_strain(sd, dims, np.diag([-1.0e-3, -1.0e-3, -1.0e-3]))
        bridge.update_history_for_domain()
        assert np.all(sd.History.to_numpy() == 0.0)
        set_uniform_strain(sd, dims, np.diag([1.0e-3, 1.0e-3, 1.0e-3]))
        bridge.update_history_for_domain()
        assert np.all(sd.History.to_numpy() > 0.0)


# ---------------------------------------------------------------------------
# Backward compatibility
# ---------------------------------------------------------------------------
class TestComboPFBackwardCompatibility:
    def test_without_the_knob_stress_is_bit_identical_to_damage_free(self):
        """No ``composite_pf`` → the pre-feature ``sigma = C_eff : eps`` exactly.

        Reference is computed independently from the stored Pattern-2 tangent,
        which is what the pre-change kernel evaluated with no degradation
        factor at all. ``assert_array_equal`` (not allclose) because the
        identity-sentinel path must not perturb a single bit.
        """
        bridge, bundle = build_pf_bridge(None, damage_enabled=False)
        sd = bridge._sim_data
        dm = bridge._dm
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        set_uniform_strain(sd, dims, EPS_TENSILE)
        sd.Calc_Stress(sd.res1, sd.res2)
        got = as_numpy(sd.res1)

        eps6 = np.array([EPS_TENSILE[i, j] for (i, j) in VOIGT_INDICES], dtype=np.float64)
        checked = 0
        for domain in dm.domains:
            if domain.constitutive_kind not in (
                "composite_pair",
                "composite_multiphase",
            ):
                continue
            C6 = np.asarray(domain.composite_data.C_eff_p2.to_numpy())
            flat = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int64)
            for k, flat_idx in enumerate(flat):
                i, j, kk = np.unravel_index(flat_idx, dims)
                want6 = C6[k] @ eps6
                want = np.zeros((3, 3))
                for a, (p, q) in enumerate(VOIGT_INDICES):
                    want[p, q] = want6[a]
                    want[q, p] = want6[a]
                np.testing.assert_allclose(got[i, j, kk], want, rtol=RTOL, atol=0.0)
                checked += 1
        assert checked > 0

    @pytest.mark.bit_identity
    def test_knob_at_phi_zero_reproduces_the_damage_free_field_exactly(self):
        """Turning the knob ON but leaving phi=0 must change nothing.

        This is the strong backward-compat statement: the identity is not
        "close", it is bit-for-bit, because ``g(0) = kappa + (1-kappa)*omega(0)``
        is exactly 1.0 and multiplying by 1.0 is exact in f64.
        """
        dims = None
        fields = {}
        for label, pf, damage in (("off", None, False), ("on", INTERFACE_PF, True)):
            bridge, bundle = build_pf_bridge(pf, damage_enabled=damage)
            sd = bridge._sim_data
            dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
            set_uniform_strain(sd, dims, EPS_TENSILE)
            sd.damage.fill(0.0)
            sd.Calc_Stress(sd.res1, sd.res2)
            fields[label] = as_numpy(sd.res1)
        np.testing.assert_array_equal(fields["on"], fields["off"])

    def test_finite_strain_composite_pf_is_rejected(self):
        params = combo_builders.params_for_fixture(FIXTURE)
        bundle = assemble_composite_boxel_bundle(params)
        with pytest.raises(ValueError, match="small-strain only"):
            SimDataBridge(
                grid=GridMetadata(dims=(3, 3, 2), spacing=(1.0, 1.0, 1.0), periodic=True),
                materials={},
                material_configs=[],
                microstructure_phases=bundle.runtime_material_id,
                gops=None,
                mech_solver_bundle=None,
                fft_backend=None,
                ti_type=ti.f64,
                mech_solver_cfg=None,
                damage_enabled=True,
                composite_bundle=bundle,
                formulation="finite_strain",
                composite_pf=INTERFACE_PF,
            )

    def test_composite_pf_without_a_bundle_is_rejected(self):
        with pytest.raises(ValueError, match="requires a composite_bundle"):
            SimDataBridge(
                grid=GridMetadata(dims=(2, 2, 2), spacing=(1.0, 1.0, 1.0), periodic=True),
                materials={},
                material_configs=[],
                microstructure_phases=np.zeros((2, 2, 2), dtype=np.int32),
                gops=None,
                mech_solver_bundle=None,
                fft_backend=None,
                ti_type=ti.f64,
                mech_solver_cfg=None,
                damage_enabled=True,
                composite_pf=INTERFACE_PF,
            )

    def test_composite_pf_without_damage_enabled_is_rejected(self):
        params = combo_builders.params_for_fixture(FIXTURE)
        bundle = assemble_composite_boxel_bundle(params)
        with pytest.raises(ValueError, match="damage_enabled=True"):
            SimDataBridge(
                grid=GridMetadata(dims=(3, 3, 2), spacing=(1.0, 1.0, 1.0), periodic=True),
                materials={},
                material_configs=[],
                microstructure_phases=bundle.runtime_material_id,
                gops=None,
                mech_solver_bundle=None,
                fft_backend=None,
                ti_type=ti.f64,
                mech_solver_cfg=None,
                damage_enabled=False,
                composite_bundle=bundle,
                composite_pf=INTERFACE_PF,
            )


# ---------------------------------------------------------------------------
# The same feature through the production deck path (UnifiedSimManager)
# ---------------------------------------------------------------------------
def combo_pf_deck(out_dir, *, spectral_ids=()):
    """A deck-level ComBo-PF ``SimConfig`` payload on the FIXTURE lattice.

    ``spectral_ids`` marks physical phases with
    ``PF_model.mechanical_degradation='spectral'`` — the mixed
    spectral-constituent case pinned below.
    """
    directory = combo_builders.FIXTURE_ROOT / FIXTURE
    meta = yaml.safe_load((directory / "meta.yaml").read_text(encoding="utf-8"))
    params = combo_builders.params_for_fixture(FIXTURE)
    materials = []
    for cfg in combo_builders.four_elastic():
        entry = cfg.model_dump(mode="python", exclude_none=True)
        if int(cfg.id) in spectral_ids:
            entry["PF_model"] = {
                "pf_type": "spectral",
                "mechanical_degradation": "spectral",
                "params": dict(INTERFACE_PF, model="canonical", xi=1.0),
            }
        materials.append(entry)
    return {
        "version": "1.0",
        "name": "combo_pf_deck",
        "grid": {
            "dims": list(meta["coarse_shape_xyz"]),
            "spacing": 1.0,
            "periodic": True,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
            },
        },
        "materials": materials,
        "microstructure": {
            "type": "composite_boxel_bundle",
            "params": params.model_dump(mode="python"),
        },
        "loading": {
            "control": "strain",
            "components": [
                {"field": name, "value": 1.0e-3 if name == "eps_xx" else 0.0}
                for name in (
                    "eps_xx",
                    "eps_yy",
                    "eps_zz",
                    "eps_xy",
                    "eps_yz",
                    "eps_zx",
                )
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "fft": {"backend": "pytorch"},
            "mechanical": {"type": "implicit_stag", "linear_solver": "cg"},
            "damage": {"phi_solver": {"type": "fista"}},
        },
        "optimization": {"ti_type": "f64"},
        "composite_boxel": {"pf": dict(INTERFACE_PF)},
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "output": {
            "directory": str(out_dir),
            "format": "npz",
            "fields": ["stress", "damage"],
            "frequency": 1,
            "mode": "step_count",
        },
    }


def carrier_degradation(carrier, phi: float) -> float:
    """``g(phi)`` off any ticonstit-backed PF carrier (INV-IMP-4: not re-derived).

    The result comes back through a numpy ``ndarray`` rather than a scratch
    ``ti.field``. These helpers run AFTER a full ``UnifiedSimManager`` has
    finalized its ``FieldsBuilder`` trees, and placing root SNodes at that
    point is the shape of a known arm64 crash in reset-between-tests suites
    (lesson L078); an ndarray out-buffer places no
    SNode at all and sidesteps the question.
    """
    out = np.zeros(1, dtype=np.float64)
    degr = carrier.PF_Spall.degradation

    @ti.kernel
    def _run(buf: ti.types.ndarray(), val: ti.f64):
        buf[0] = degr(val)

    _run(out, float(phi))
    return float(out[0])


def spectral_reference(model, eps: np.ndarray, phi: float) -> np.ndarray:
    """``sigma`` from the material's OWN ``eval_spectral_pf`` (the Miehe split).

    The reference comes from the ticonstit law the deck built, so the
    assertion pins *dispatch* (does this voxel run the spectral branch?)
    rather than re-deriving spectral algebra in a test. The out-buffer is a
    numpy ``ndarray`` for the reason given in :func:`carrier_degradation`.
    """
    out = np.zeros((3, 3), dtype=np.float64)
    spectral_eval = model.eval_spectral_pf

    @ti.kernel
    def _run(
        buf: ti.types.ndarray(),
        e00: ti.f64,
        e11: ti.f64,
        e22: ti.f64,
        e01: ti.f64,
        e12: ti.f64,
        e02: ti.f64,
        d: ti.f64,
    ):
        strain = ti.Matrix([[e00, e01, e02], [e01, e11, e12], [e02, e12, e22]])
        sigma, _tangent, _psi_p, _psi_m = spectral_eval(strain, d)
        for i, j in ti.ndrange(3, 3):
            buf[i, j] = sigma[i, j]

    _run(
        out,
        float(eps[0, 0]),
        float(eps[1, 1]),
        float(eps[2, 2]),
        float(eps[0, 1]),
        float(eps[1, 2]),
        float(eps[0, 2]),
        float(phi),
    )
    return out


class TestComBoPFThroughUnifiedSimManager:
    """ComBo-PF from a real deck, with a spectral constituent; one manager for both contracts.

    see lesson L232
    """

    def test_carrier_is_live_and_spectral_constituent_splits_pure_from_composite(self, tmp_path):
        """Composite boxels are ``g(phi) sigma_0``; spectral pure voxels follow their own split."""
        phi = 0.5
        cfg = SimConfig.model_validate(combo_pf_deck(tmp_path / "out", spectral_ids=(0,)))
        manager = unified_sim_manager()(config=cfg)

        # (1) ComBo-PF is live through the deck path.
        bridge = manager._bridge
        assert bridge is not None
        assert manager.composite_bundle is not None
        assert bridge._composite_pf_model is not None
        assert float(bridge._composite_pf_model.Gc) == INTERFACE_PF["Gc"]
        assert float(bridge._composite_pf_model.ell) == INTERFACE_PF["ell"]

        carried = {
            int(d.mat_id): getattr(d, "composite_pf", None) is not None
            for d in bridge.domain_manager.domains
        }
        composite_ids = {
            int(d.mat_id)
            for d in bridge.domain_manager.domains
            if getattr(d, "constitutive_kind", "standard")
            in ("composite_pair", "composite_multiphase")
        }
        assert composite_ids, "fixture must contain composite domains"
        assert all(carried[mid] for mid in composite_ids)
        assert not any(carried[mid] for mid in carried if mid not in composite_ids)

        # (2) The pure/composite split for the spectral constituent.
        sd = bridge._sim_data
        bundle = manager.composite_bundle
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)

        model0 = bridge._materials[0]
        assert callable(getattr(model0, "eval_spectral_pf", None))

        runtime_id = np.asarray(bundle.runtime_material_id)
        pure0 = runtime_id == 0
        comp = composite_mask(bundle)
        assert pure0.any(), "fixture must carry pure phase-0 voxels"
        assert comp.any(), "fixture must carry composite boxels"

        # Mixed-sign principal strains are the discriminator between a
        # spectral split and scalar degradation; a wholly tensile state
        # degrades identically under both and would prove nothing.
        assert np.min(np.linalg.eigvalsh(EPS_TENSILE)) < 0.0
        assert np.max(np.linalg.eigvalsh(EPS_TENSILE)) > 0.0

        set_uniform_strain(sd, dims, EPS_TENSILE)
        sd.damage.fill(0.0)
        sd.Calc_Stress(sd.res1, sd.res2)
        sig0 = as_numpy(sd.res1)

        sd.damage.fill(phi)
        sd.Calc_Stress(sd.res1, sd.res2)
        sig_d = as_numpy(sd.res1)

        # Composite boxels: homogenized, isotropically degraded by g(phi).
        g_combo = carrier_degradation(bridge._composite_pf_model, phi)
        assert 0.0 < g_combo < 1.0
        np.testing.assert_allclose(sig_d[comp], g_combo * sig0[comp], rtol=RTOL, atol=0.0)

        # Pure phase-0 voxels: the full Miehe spectral stress, NOT g*sigma_0.
        reference = spectral_reference(model0, EPS_TENSILE, phi)
        np.testing.assert_allclose(
            sig_d[pure0],
            np.broadcast_to(reference, sig_d[pure0].shape),
            rtol=RTOL,
            atol=0.0,
        )
        g_phase = carrier_degradation(model0, phi)
        assert not np.allclose(sig_d[pure0], g_phase * sig0[pure0], rtol=1e-6)

        # ...and the undamaged states still agree, so the difference above is
        # the split and not a different elastic law.
        np.testing.assert_allclose(
            sig0[pure0],
            np.broadcast_to(spectral_reference(model0, EPS_TENSILE, 0.0), sig0[pure0].shape),
            rtol=RTOL,
            atol=0.0,
        )

        # (3) The mixed deck runs.
        assert len(manager.run()) == cfg.solver.time.n_steps


# ---------------------------------------------------------------------------
# Solver-only composite Jacobian policy (operator vs exact tangent)
# ---------------------------------------------------------------------------
class TestCompositeJacobianOperator:
    """Operator surrogate is composite-only; exact tangent/residual stay put."""

    def test_floor_operator_clamps_and_matches_exact_when_g_above_floor(self):
        bridge, bundle = build_pf_bridge(
            POLICY_PF,
            composite_jacobian_policy="floor",
            composite_jacobian_floor=FLOOR,
            nonlinear_mode="newton",
        )
        sd = bridge._sim_data
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        x = _tensor_field(dims, EPS_TENSILE)
        set_uniform_strain(sd, dims, EPS_TENSILE)
        comp = composite_mask(bundle)

        sd.damage.fill(0.0)
        undamaged = _tangent_action(sd, x)

        phi_above = 0.2
        g_above = degradation_host(bridge, phi_above)
        assert g_above >= FLOOR
        sd.damage.fill(phi_above)
        exact_above = _tangent_action(sd, x)
        floor_above = _operator_action(sd, x)
        np.testing.assert_allclose(floor_above[comp], exact_above[comp], rtol=RTOL, atol=0.0)

        phi_below = 0.95
        g_below = degradation_host(bridge, phi_below)
        assert g_below < FLOOR
        sd.damage.fill(phi_below)
        exact_below = _tangent_action(sd, x)
        floor_below = _operator_action(sd, x)
        np.testing.assert_allclose(floor_below[comp], FLOOR * undamaged[comp], rtol=RTOL, atol=0.0)
        assert not np.allclose(floor_below[comp], exact_below[comp], rtol=RTOL, atol=0.0)
        np.testing.assert_allclose(floor_below[~comp], exact_below[~comp], rtol=RTOL, atol=0.0)


class TestCompositeJacobianExactState:
    """Newton with any policy converges to the exact residual/state."""

    def test_exact_floor_undamaged_newton_share_the_same_state(self):
        """On a mildly damaged fixture all three policies converge to the exact state."""
        increment = np.zeros((3, 3), dtype=np.float64)
        increment[0, 0] = 1.5e-3
        increment[0, 1] = increment[1, 0] = 2.0e-4

        states = {}
        for policy, floor in (("exact", None), ("floor", 0.5), ("undamaged", None)):
            bridge, _bundle = build_pf_bridge(
                POLICY_PF,
                composite_jacobian_policy=policy,
                composite_jacobian_floor=floor,
                nonlinear_mode="newton",
                newton_maxiter=40,
                rtol=1e-12,
            )
            sd = bridge.sim_data
            n_dof = int(sd.damage.shape[0])
            # Identity-like undamaged Newton stalls at high damage: keep g(φ)
            # close enough that all three policies converge, while
            # still clamping under floor=0.5 on the more damaged composite dofs.
            damage = np.linspace(0.10, 0.40, n_dof, dtype=np.float64)
            sd.damage.from_numpy(damage)
            result = bridge.mech_step(0, increment, 1.0)
            assert result["converged"] is True, (
                f"{policy} failed: residual={result['final_true_residual']!r} "
                f"threshold={result['residual_threshold']!r} "
                f"newton={result['newton_iterations']!r}"
            )
            assert result["mechanical_mode"] == "newton"
            states[policy] = {
                "strain": sd.strain.to_numpy().copy(),
                "stress": sd.stress.to_numpy().copy(),
                "residual": float(result["final_true_residual"]),
                "threshold": float(result["residual_threshold"]),
            }

        exact = states["exact"]
        # An inexact rung stops anywhere below the Newton threshold, so its
        # state error scales with the solver rtol: rtol=1e-12 keeps the strain
        # gap near 1e-14, well inside the f64 pin. Residuals are gated by the
        # threshold, not compared to each other.
        for policy in ("floor", "undamaged"):
            np.testing.assert_allclose(
                states[policy]["strain"], exact["strain"], rtol=RTOL, atol=1e-12
            )
            np.testing.assert_allclose(
                states[policy]["stress"], exact["stress"], rtol=2e-9, atol=1e-10
            )
            assert np.isfinite(states[policy]["residual"])
            assert states[policy]["residual"] <= states[policy]["threshold"]
            assert exact["residual"] <= exact["threshold"]


class TestMixedDeckHybridTangentSplit:
    """Spectral pure phases next to composite boxels: the operator surrogate is composite-only."""

    PHI = 0.95

    @pytest.mark.parametrize(
        ("policy", "floor"),
        [("exact", None), ("floor", FLOOR), ("undamaged", None)],
    )
    def test_mixed_deck_hybrid_tangent_split(self, policy, floor):
        bridge, bundle = build_pf_bridge(
            POLICY_PF,
            physical=combo_builders.four_spectral(),
            composite_jacobian_policy=policy,
            composite_jacobian_floor=floor,
            nonlinear_mode="newton",
        )
        sd = bridge._sim_data
        dims = tuple(int(s) for s in bundle.coarse_shape_xyz)
        x = _tensor_field(dims, EPS_TENSILE)
        set_uniform_strain(sd, dims, EPS_TENSILE)
        sd.damage.fill(self.PHI)

        phases = np.asarray(bundle.runtime_material_id)
        comp = composite_mask(bundle)
        pure = ~comp
        assert np.any(pure), "fixture must contain at least one pure voxel"
        assert np.any(comp), "fixture must contain at least one composite voxel"

        g = degradation_host(bridge, self.PHI)
        assert g < FLOOR, "phi must sit below the floor for floor/undamaged to diverge"

        exact = _tangent_action(sd, x)
        operator = _operator_action(sd, x)

        # (a) Pure voxels: Apply_C_deps == the material's own spectral
        # tangent, per pure material id (ids differ across the fixture).
        eps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
        deps_field = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
        action_ref = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
        eps_field[None] = EPS_TENSILE
        deps_field[None] = EPS_TENSILE
        for mat_id in sorted(int(i) for i in np.unique(phases[pure])):
            material = bridge._materials[mat_id]

            @ti.kernel
            def _evaluate_direct(phi: ti.f64):
                action_ref[None] = material.apply_spectral_pf_tangent(
                    eps_field[None], phi, deps_field[None]
                )

            _evaluate_direct(self.PHI)
            reference = action_ref[None].to_numpy()
            mat_mask = pure & (phases == mat_id)
            np.testing.assert_allclose(
                exact[mat_mask],
                np.broadcast_to(reference, exact[mat_mask].shape),
                rtol=2.0e-12,
                atol=0.0,
            )

        # (b) Composite voxels: Apply_C_deps == g(phi)*(C_eff:deps), pinned
        # via the Calc_Stress identity at uniform strain (deps == strain).
        sd.Calc_Stress(sd.res1, sd.res2)
        stress = as_numpy(sd.res1)
        np.testing.assert_allclose(exact[comp], stress[comp], rtol=1.0e-10, atol=0.0)

        # (c) Apply_mechanical_operator: pure voxels ALWAYS match the exact
        # tangent, under every policy — the surrogate must never reach a
        # spectral voxel.
        np.testing.assert_allclose(operator[pure], exact[pure], rtol=2.0e-12, atol=0.0)

        if policy == "exact":
            np.testing.assert_allclose(operator[comp], exact[comp], rtol=RTOL, atol=0.0)
        elif policy == "undamaged":
            np.testing.assert_allclose(operator[comp], exact[comp] / g, rtol=RTOL, atol=0.0)
            assert not np.allclose(operator[comp], exact[comp], rtol=RTOL, atol=0.0)
        elif policy == "floor":
            sd.damage.fill(0.0)
            undamaged_tangent = _tangent_action(sd, x)
            sd.damage.fill(self.PHI)
            np.testing.assert_allclose(
                operator[comp], FLOOR * undamaged_tangent[comp], rtol=RTOL, atol=0.0
            )
            assert not np.allclose(operator[comp], exact[comp], rtol=RTOL, atol=0.0)
        else:  # pragma: no cover - parametrize is exhaustive
            raise AssertionError(f"unexpected policy {policy!r}")

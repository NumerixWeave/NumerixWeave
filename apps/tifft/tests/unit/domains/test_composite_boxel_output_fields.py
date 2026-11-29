"""``composite_boxel_output``: combo output fields, physical phase averages and six-load ``C_eff``.

Scatter identity and sentinels of the compact combo fields, the four physical
phase averages (runtime ids never surface), the pair/fallback mixture
identities, and the Mandel ``C_eff`` against the exact planar laminate and the
Voigt/Reuss bounds.
"""

from __future__ import annotations

import combo_fixtures
import numpy as np
import pytest
import taichi as ti
from combo_builders import (
    build_combo as _build_combo,
)
from combo_builders import combo_output_bridge
from combo_builders import (
    domain as _domain,
)
from combo_builders import (
    elastic_config as _elastic,
)
from combo_builders import (
    four_elastic as _four_elastic,
)
from combo_builders import (
    synthetic_pair_lattice as _synthetic_pair_lattice,
)

from ticonstit.CompositeBoxel import (
    CompositeBoxelPairDescriptor,
    linear_composite_boxel,
    recover_linear_pair_fields,
)
from ticonstit.utils.elastic_tensor import (
    contract_C4,
    isotropic_C4,
    isotropic_C4_from_Ev,
    lame_from_Ev,
    mandel_to_tensor4,
    tensor4_to_mandel,
    tensor4_to_voigt_pattern1,
    tensor4_to_voigt_pattern2,
    voigt_pattern1_to_tensor4,
)
from tifft.domains.composite_boxel_fields import (
    attach_composite_compact_fields,
    physical_c4s_from_models,
    unravel_flat_indices,
)
from tifft.domains.composite_boxel_output import (
    ATOL_IDENTITY,
    CEFF_SYMMETRY_RTOL,
    COMBO_C_PLUS_SENTINEL,
    COMBO_NORMAL_SENTINEL,
    COMBO_OUTPUT_FIELD_NAMES,
    COMBO_PAIR_CODE_SENTINEL,
    MANDEL_EIG_IMAG_ATOL,
    PHYSICAL_PHASE_IDS,
    RTOL_IDENTITY,
    assemble_ceff_pattern1,
    basis_strain,
    host_boxel_stress,
    mandel_symmetry_error,
    pattern1_to_mandel,
    recover_physical_phase_fields,
    run_six_load_cases,
    scatter_combo_output_fields,
)
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import MechanicalSolverConfig, OutputConfig
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.factories.solver_factory import SolverFactory
from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge
from tisolvers.utils.layout import Layout

# Solver-residual allowance for Voigt/Reuss bounds (not a loosened symmetry bar).
CEFF_BOUNDS_ATOL = 1e-8


def _elastic_bridge(fields: list[str]) -> SimDataBridge:
    phases = combo_fixtures.non_combo_two_phase_phases()
    dims = tuple(int(s) for s in phases.shape)
    physical = [_elastic(0, 1.0, 0.25), _elastic(1, 2.0, 0.30)]
    models = MaterialFactory.create(physical)
    grid = GridMetadata(dims=dims, spacing=(1.0, 1.0, 1.0), periodic=True)
    gops = GOps(dims, 2, 1.0, freq="Standard", ndim=3, default_fp=ti.f64)
    mech_cfg = MechanicalSolverConfig(
        type="implicit_stag",
        linear_solver="cg",
        preconditioner="none",
        rtol=1e-8,
        maxiter=50,
    )
    layout = Layout(ndim=3, dims=dims, kind="matrix", mat_dim=3)
    solver_bundle = SolverFactory.build_mechanical(mech_cfg, layout, dtype=ti.f64)
    return SimDataBridge(
        grid=grid,
        materials=models,
        material_configs=physical,
        microstructure_phases=phases,
        gops=gops,
        mech_solver_bundle=solver_bundle,
        fft_backend=None,
        ti_type=ti.f64,
        mech_solver_cfg=mech_cfg,
        damage_enabled=False,
        sim_name="combo_output_noncombo",
        output_folder="/tmp/tifft_test_combo_output",
        loading_fn=lambda _step: np.zeros((3, 3), dtype=np.float64),
        output_field_names=fields,
    )


def test_output_config_accepts_combo_field_names() -> None:
    cfg = OutputConfig.model_validate(
        {
            "fields": ["stress", "strain", *COMBO_OUTPUT_FIELD_NAMES],
            "format": "npz",
        }
    )
    assert cfg.fields[-1] == "physical_phase_fractions"


def test_requested_combo_fields_have_coarse_shapes() -> None:
    names = ["stress", "strain", *COMBO_OUTPUT_FIELD_NAMES]
    bridge = combo_output_bridge("four_phase_slabs", names)
    snap = bridge.field_provider(0)
    assert set(snap) == set(names)
    shape = tuple(int(s) for s in bridge._composite_bundle.coarse_shape_xyz)
    kind = np.asarray(snap["combo_kind"])
    pair_code = np.asarray(snap["combo_pair_code"])
    c_plus = np.asarray(snap["combo_c_plus"])
    normal = np.asarray(snap["combo_normal"])
    fracs = np.asarray(snap["physical_phase_fractions"])
    assert kind.shape == shape
    assert pair_code.shape == shape
    assert c_plus.shape == shape
    assert normal.shape == (*shape, 3)
    assert fracs.shape == (*shape, 4)
    assert kind.dtype == np.uint8
    assert pair_code.dtype == np.uint8


def test_unrequested_combo_names_are_absent() -> None:
    bridge = combo_output_bridge("four_phase_slabs", ["stress", "strain"])
    snap = bridge.field_provider(0)
    assert set(snap) == {"stress", "strain"}
    for name in COMBO_OUTPUT_FIELD_NAMES:
        assert name not in snap


def test_scatter_identity_and_sentinels() -> None:
    manager, bundle, _models = _build_combo("multiphase_junction")
    fields = scatter_combo_output_fields(bundle, manager)
    shape = tuple(int(s) for s in bundle.coarse_shape_xyz)
    np.testing.assert_array_equal(fields["combo_kind"], bundle.kind)
    np.testing.assert_array_equal(fields["combo_pair_code"], bundle.pair_code)
    np.testing.assert_allclose(
        fields["physical_phase_fractions"],
        bundle.physical_phase_fractions,
        rtol=0.0,
        atol=0.0,
    )
    pair = _domain(manager, 4)
    idx = pair.voxel_indices.to_numpy()
    i, j, k = unravel_flat_indices(idx, shape)
    np.testing.assert_array_equal(
        fields["combo_c_plus"][i, j, k], pair.composite_data.c_plus.to_numpy()
    )
    np.testing.assert_array_equal(
        fields["combo_normal"][i, j, k], pair.composite_data.normal_xyz.to_numpy()
    )
    non_pair = fields["combo_kind"] != 1
    assert np.all(fields["combo_pair_code"][non_pair] == COMBO_PAIR_CODE_SENTINEL)
    np.testing.assert_array_equal(fields["combo_c_plus"][non_pair], COMBO_C_PLUS_SENTINEL)
    np.testing.assert_array_equal(
        fields["combo_normal"][non_pair],
        np.broadcast_to(COMBO_NORMAL_SENTINEL, (int(np.count_nonzero(non_pair)), 3)),
    )
    fallback = _domain(manager, 10)
    fidx = fallback.voxel_indices.to_numpy()
    fi, fj, fk = unravel_flat_indices(fidx, shape)
    np.testing.assert_array_equal(
        fields["physical_phase_fractions"][fi, fj, fk],
        fallback.composite_data.phase_fractions.to_numpy(),
    )


def test_field_provider_scatter_matches_bundle_and_compact() -> None:
    names = list(COMBO_OUTPUT_FIELD_NAMES)
    bridge = combo_output_bridge("planar_x", names)
    snap = bridge.field_provider(0)
    expected = scatter_combo_output_fields(bridge._composite_bundle, bridge.domain_manager)
    for name in names:
        np.testing.assert_array_equal(np.asarray(snap[name]), expected[name])


def test_physical_averages_four_keys_never_runtime_ids() -> None:
    manager, bundle, models = _build_combo("four_phase_slabs")
    dims = tuple(int(s) for s in manager._shape)
    strain = np.zeros((*dims, 3, 3), dtype=np.float64)
    strain[..., 0, 0] = 1.0e-3
    c4s = physical_c4s_from_models(models)
    stress = host_boxel_stress(manager, models, strain, c4s)
    recon = recover_physical_phase_fields(bundle, manager, models, strain, stress, c4s)
    assert set(recon.averages) == set(PHYSICAL_PHASE_IDS)
    assert set(recon.mass) == set(PHYSICAL_PHASE_IDS)
    assert not set(recon.averages) & set(range(4, 11))
    for p in PHYSICAL_PHASE_IDS:
        assert recon.mass[p] > 0.0
        assert recon.averages[p] is not None
        assert recon.averages[p].shape == (3, 3)


def test_planar_x_zero_mass_phases_not_invented() -> None:
    manager, bundle, models = _build_combo("planar_x")
    dims = tuple(int(s) for s in manager._shape)
    strain = np.zeros((*dims, 3, 3), dtype=np.float64)
    strain[..., 1, 1] = 2.0e-3
    c4s = physical_c4s_from_models(models)
    stress = host_boxel_stress(manager, models, strain, c4s)
    recon = recover_physical_phase_fields(bundle, manager, models, strain, stress, c4s)
    assert set(recon.averages) == {0, 1, 2, 3}
    assert recon.mass[0] > 0.0
    assert recon.mass[1] > 0.0
    assert recon.mass[2] == 0.0
    assert recon.mass[3] == 0.0
    assert recon.averages[2] is None
    assert recon.averages[3] is None
    assert 4 not in recon.averages
    assert 10 not in recon.averages


def test_fallback_mixture_matches_boxel_stress() -> None:
    manager, bundle, models = _build_combo("multiphase_junction")
    dims = tuple(int(s) for s in manager._shape)
    strain = np.zeros((*dims, 3, 3), dtype=np.float64)
    strain[..., 0, 1] = strain[..., 1, 0] = 1.5e-3
    c4s = physical_c4s_from_models(models)
    stress = host_boxel_stress(manager, models, strain, c4s)
    recon = recover_physical_phase_fields(bundle, manager, models, strain, stress, c4s)
    assert recon.n_fallback > 0
    np.testing.assert_allclose(
        recon.fallback_mixture_error,
        0.0,
        rtol=0.0,
        atol=max(ATOL_IDENTITY, RTOL_IDENTITY * float(np.max(np.abs(stress)))),
    )


def test_mandel_lift_of_major_symmetric_c4_is_symmetric() -> None:
    C_p1 = tensor4_to_voigt_pattern1(isotropic_C4(100.0, 80.0))
    C_m = pattern1_to_mandel(C_p1)
    assert mandel_symmetry_error(C_m) <= RTOL_IDENTITY
    eigs = np.linalg.eigvals(C_m)
    assert float(np.max(np.abs(np.imag(eigs)))) <= MANDEL_EIG_IMAG_ATOL


def test_assemble_ceff_pattern1_matches_pattern1_not_pattern2() -> None:
    C4 = isotropic_C4(80.0, 40.0)
    stresses = np.stack([contract_C4(C4, basis_strain(alpha)) for alpha in range(6)])
    assembled = assemble_ceff_pattern1(stresses)
    C_p1 = tensor4_to_voigt_pattern1(C4)
    C_p2 = tensor4_to_voigt_pattern2(C4)
    np.testing.assert_allclose(assembled, C_p1, rtol=RTOL_IDENTITY, atol=ATOL_IDENTITY)
    assert not np.allclose(assembled, C_p2, rtol=RTOL_IDENTITY, atol=ATOL_IDENTITY)
    np.testing.assert_allclose(
        assembled[:, 3:], C_p2[:, 3:] * 0.5, rtol=RTOL_IDENTITY, atol=ATOL_IDENTITY
    )


def _invert_c4(C4: np.ndarray) -> np.ndarray:
    return mandel_to_tensor4(np.linalg.inv(tensor4_to_mandel(C4)))


def _voigt_reuss_mandel(
    c4s: dict[int, np.ndarray], fractions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    present = [p for p in PHYSICAL_PHASE_IDS if fractions[p] > 0.0]
    C_V = sum(float(fractions[p]) * c4s[p] for p in present)
    S_R = sum(float(fractions[p]) * _invert_c4(c4s[p]) for p in present)
    return tensor4_to_mandel(C_V), tensor4_to_mandel(_invert_c4(S_R))


def _assert_mandel_extraction_path(report) -> None:
    """Eigs and C_M come from Pattern-1, not Pattern-2."""
    C_m_from_p1 = tensor4_to_mandel(voigt_pattern1_to_tensor4(report.C_eff_pattern1))
    np.testing.assert_allclose(
        report.C_eff_mandel, C_m_from_p1, rtol=RTOL_IDENTITY, atol=ATOL_IDENTITY
    )
    assert mandel_symmetry_error(report.C_eff_mandel) <= CEFF_SYMMETRY_RTOL
    eigs_from_mandel = np.sort(
        np.real(np.linalg.eigvalsh(0.5 * (report.C_eff_mandel + report.C_eff_mandel.T)))
    )
    np.testing.assert_allclose(
        report.mandel_eigenvalues,
        eigs_from_mandel,
        rtol=RTOL_IDENTITY,
        atol=ATOL_IDENTITY,
    )
    C_p2 = report.C_eff_pattern1.copy()
    C_p2[:, 3:] *= 2.0
    assert not np.allclose(report.C_eff_mandel, C_p2, rtol=1e-8, atol=1e-8), (
        "C_eff_mandel must not be the Pattern-2 matrix"
    )
    eigs_from_p2 = np.sort(np.real(np.linalg.eigvalsh(0.5 * (C_p2 + C_p2.T))))
    assert not np.allclose(report.mandel_eigenvalues, eigs_from_p2, rtol=1e-8, atol=1e-8), (
        "mandel_eigenvalues must not be eigvalsh of Pattern-2"
    )


def _assert_voigt_reuss_bounds(report, bridge) -> None:
    c4s = physical_c4s_from_models(bridge._materials)
    fracs = np.mean(bridge._composite_bundle.physical_phase_fractions, axis=(0, 1, 2))
    C_V_M, C_R_M = _voigt_reuss_mandel(c4s, fracs)
    voigt_shear = float(np.max(np.diag(C_V_M)[3:]))
    reuss_shear = float(np.min(np.diag(C_R_M)[3:]))
    shear_diag = np.diag(report.C_eff_mandel)[3:]
    assert np.all(shear_diag <= voigt_shear + CEFF_BOUNDS_ATOL)
    assert np.all(shear_diag >= reuss_shear - CEFF_BOUNDS_ATOL)
    assert np.all(shear_diag < 1.5 * voigt_shear)
    eig_eff = report.mandel_eigenvalues
    eig_hi = float(np.max(np.linalg.eigvalsh(C_V_M)))
    eig_lo = float(np.min(np.linalg.eigvalsh(C_R_M)))
    assert np.all(eig_eff <= eig_hi + CEFF_BOUNDS_ATOL)
    assert np.all(eig_eff >= eig_lo - CEFF_BOUNDS_ATOL)


def test_six_load_case_ceff_mandel_symmetric_and_real() -> None:
    combo_fixtures.requires("four_phase_slabs", "mandel_vs_pattern2")
    combo_fixtures.requires("four_phase_slabs", "six_load_ceff")
    bridge = combo_output_bridge("four_phase_slabs", ["stress", *COMBO_OUTPUT_FIELD_NAMES])
    report = run_six_load_cases(bridge)
    last = report.load_cases[-1]
    assert set(last.phase_averages) == set(PHYSICAL_PHASE_IDS)
    assert not any(p >= 4 for p in last.phase_averages)
    assert report.populations["pair"] == 6
    assert report.pair_mixture_error <= max(ATOL_IDENTITY, RTOL_IDENTITY)
    assert report.symmetry_error <= CEFF_SYMMETRY_RTOL
    assert report.mandel_eig_imag_max <= MANDEL_EIG_IMAG_ATOL
    assert np.all(np.isfinite(report.mandel_eigenvalues))
    assert report.mandel_eigenvalues.shape == (6,)
    _assert_mandel_extraction_path(report)
    _assert_voigt_reuss_bounds(report, bridge)
    payload = report.as_dict()
    assert payload["phase_ids"] == [0, 1, 2, 3]
    for case in payload["load_cases"]:
        assert set(case["phase_averages"]) == {"0", "1", "2", "3"}
        assert not any(int(k) >= 4 for k in case["phase_averages"])


def test_six_load_mixture_errors_vs_snapshot_stress() -> None:
    combo_fixtures.requires("multiphase_junction", "voigt_fallback")
    report = run_six_load_cases(combo_output_bridge("multiphase_junction", ["stress"]))
    assert report.populations["pair"] > 0
    assert report.populations["multiphase"] > 0
    assert report.pair_mixture_error <= max(ATOL_IDENTITY, RTOL_IDENTITY)
    assert report.fallback_mixture_error <= max(ATOL_IDENTITY, RTOL_IDENTITY)


def _independent_pair_averages(manager, models, strain, stress, c4s):
    acc = {p: np.zeros((3, 3), dtype=np.float64) for p in PHYSICAL_PHASE_IDS}
    mass = dict.fromkeys(PHYSICAL_PHASE_IDS, 0.0)
    mix_err = 0.0
    shape = tuple(int(s) for s in manager._shape)
    for domain in manager.domains:
        if domain.constitutive_kind != "composite_pair":
            continue
        desc = models[int(domain.mat_id)]
        plus = int(desc.phase_plus_id)
        minus = int(desc.phase_minus_id)
        idx = domain.voxel_indices.to_numpy()
        i, j, k = unravel_flat_indices(idx, shape)
        c_plus = np.asarray(domain.composite_data.c_plus.to_numpy(), dtype=np.float64)
        normals = np.asarray(domain.composite_data.normal_xyz.to_numpy(), dtype=np.float64)
        for slot in range(domain.n_voxels):
            loc = (int(i[slot]), int(j[slot]), int(k[slot]))
            eps = 0.5 * (strain[loc] + strain[loc].T)
            fields = recover_linear_pair_fields(
                c4s[plus],
                c4s[minus],
                float(c_plus[slot]),
                normals[slot],
                eps,
            )
            cp = float(c_plus[slot])
            acc[plus] += cp * fields.stress_plus
            acc[minus] += (1.0 - cp) * fields.stress_minus
            mass[plus] += cp
            mass[minus] += 1.0 - cp
            mix_err = max(
                mix_err,
                float(np.max(np.abs(fields.stress_bar - stress[loc]))),
            )
    averages = {p: (acc[p] / mass[p] if mass[p] > 0.0 else None) for p in PHYSICAL_PHASE_IDS}
    return averages, mix_err


def test_synthetic_pair_reconstruction_uses_recover_and_orientation() -> None:
    combo_fixtures.requires("synthetic_pair_lattice", "recover")
    combo_fixtures.requires("synthetic_pair_lattice", "plus_minus")
    manager, bundle, models, pairs, mixture = _synthetic_pair_lattice()
    bundle.coarse_shape_xyz = (2, 2, 2)
    attach_composite_compact_fields(
        manager,
        bundle,
        physical_c4s_from_models(models),
        pairs,
        ti.f64,
        mixture_descriptor=mixture,
    )
    dims = (2, 2, 2)
    rng = np.random.default_rng(20260818)
    strain = rng.standard_normal((*dims, 3, 3))
    strain = 0.5 * (strain + np.swapaxes(strain, -1, -2))
    c4s = physical_c4s_from_models(models)
    stress = host_boxel_stress(manager, models, strain, c4s)
    recon = recover_physical_phase_fields(bundle, manager, models, strain, stress, c4s)
    assert recon.n_pair == 8
    assert recon.pair_mixture_error <= max(
        ATOL_IDENTITY, RTOL_IDENTITY * float(np.max(np.abs(stress)))
    )
    expected, mix_err = _independent_pair_averages(manager, models, strain, stress, c4s)
    assert mix_err <= max(ATOL_IDENTITY, RTOL_IDENTITY * float(np.max(np.abs(stress))))
    for p in (0, 1):
        assert recon.averages[p] is not None
        np.testing.assert_allclose(
            recon.averages[p],
            expected[p],
            rtol=RTOL_IDENTITY,
            atol=ATOL_IDENTITY,
        )
    # Using boxel σ̄ for both ± would make ⟨σ⟩_0 = ⟨σ⟩_1 = ⟨σ̄⟩.
    boxel_bar = np.mean(stress, axis=(0, 1, 2))
    assert not np.allclose(recon.averages[0], recon.averages[1], rtol=RTOL_IDENTITY)
    assert not np.allclose(recon.averages[0], boxel_bar, rtol=RTOL_IDENTITY)
    assert not np.allclose(recon.averages[1], boxel_bar, rtol=RTOL_IDENTITY)

    desc = models[4]
    swapped = dict(models)
    swapped[4] = CompositeBoxelPairDescriptor(
        phase_plus_id=int(desc.phase_minus_id),
        phase_minus_id=int(desc.phase_plus_id),
    )
    recon_swap = recover_physical_phase_fields(bundle, manager, swapped, strain, stress, c4s)
    assert not np.allclose(recon.averages[0], recon_swap.averages[0], rtol=RTOL_IDENTITY)
    assert not np.allclose(recon.averages[1], recon_swap.averages[1], rtol=RTOL_IDENTITY)


def test_non_combo_output_path_rejects_combo_field_names() -> None:
    combo_fixtures.requires("non_combo_two_phase", "non_combo_regression")
    bridge = _elastic_bridge(["stress", "strain"])
    snap = bridge.field_provider(0)
    assert set(snap) == {"stress", "strain"}
    assert tuple(int(s) for s in snap["stress"].shape) == (4, 4, 4)
    bridge._output_field_names = ["stress", "combo_kind"]
    with pytest.raises(KeyError, match="composite-boxel diagnostic"):
        bridge.field_provider(0)
    bridge._output_field_names = ["not_a_real_field"]
    with pytest.raises(KeyError, match="not_a_real_field"):
        bridge.field_provider(0)


# Mandel shear slots: 3=xy, 4=xz (n-aligned when n=e_x), 5=yz (in-plane).
_MANDEL_XY = 3
_MANDEL_XZ = 4
_MANDEL_YZ = 5


def _analytic_laminate():
    """Closed-form C_eff for the planar_x pair (phases 0|1, c⁺=½, n=e_x)."""
    physical = _four_elastic()
    ev = {int(cfg.id): (float(cfg.Elastic.E), float(cfg.Elastic.nu)) for cfg in physical}
    C_plus = isotropic_C4_from_Ev(*ev[0])
    C_minus = isotropic_C4_from_Ev(*ev[1])
    result = linear_composite_boxel(
        C_plus, C_minus, 0.5, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    mu_plus = lame_from_Ev(*ev[0])[1]
    mu_minus = lame_from_Ev(*ev[1])[1]
    mu_voigt = 0.5 * (mu_plus + mu_minus)
    mu_reuss = 1.0 / (0.5 / mu_plus + 0.5 / mu_minus)
    return result, mu_voigt, mu_reuss


def test_planar_x_six_load_matches_analytic_laminate() -> None:
    """n = e_x: n-aligned shears are Reuss, the in-plane shear is Voigt."""
    combo_fixtures.requires("planar_x", "analytic_laminate_modes")
    analytic, mu_voigt, mu_reuss = _analytic_laminate()
    C_analytic_mandel = tensor4_to_mandel(analytic.C_eff_tensor)
    C_analytic_p1 = tensor4_to_voigt_pattern1(analytic.C_eff_tensor)

    np.testing.assert_allclose(
        C_analytic_mandel[_MANDEL_YZ, _MANDEL_YZ],
        2.0 * mu_voigt,
        rtol=RTOL_IDENTITY,
        atol=ATOL_IDENTITY,
    )
    np.testing.assert_allclose(
        C_analytic_mandel[_MANDEL_XY, _MANDEL_XY],
        2.0 * mu_reuss,
        rtol=RTOL_IDENTITY,
        atol=ATOL_IDENTITY,
    )
    np.testing.assert_allclose(
        C_analytic_mandel[_MANDEL_XZ, _MANDEL_XZ],
        2.0 * mu_reuss,
        rtol=RTOL_IDENTITY,
        atol=ATOL_IDENTITY,
    )

    bridge = combo_output_bridge("planar_x", ["stress"])
    report = run_six_load_cases(bridge)
    assert report.symmetry_error <= CEFF_SYMMETRY_RTOL
    assert report.pair_mixture_error <= max(ATOL_IDENTITY, RTOL_IDENTITY)
    np.testing.assert_allclose(
        report.C_eff_mandel, C_analytic_mandel, rtol=RTOL_IDENTITY, atol=ATOL_IDENTITY
    )
    np.testing.assert_allclose(
        report.C_eff_pattern1, C_analytic_p1, rtol=RTOL_IDENTITY, atol=ATOL_IDENTITY
    )

    # Discriminate the two mixing rules: yz is not Reuss, xy/xz are not Voigt.
    assert not np.allclose(
        report.C_eff_mandel[_MANDEL_YZ, _MANDEL_YZ],
        2.0 * mu_reuss,
        rtol=1e-6,
        atol=1e-8,
    )
    assert not np.allclose(
        report.C_eff_mandel[_MANDEL_XY, _MANDEL_XY],
        2.0 * mu_voigt,
        rtol=1e-6,
        atol=1e-8,
    )

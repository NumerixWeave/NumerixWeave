"""SimData: the constructor contract, staggered field placement, compact damage/History
allocation, FFT backend injection, and the per-domain kernels ``Calc_Stress``,
``Apply_C_deps``, ``Mult_Q`` and ``_compute_coeff_sums``.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
import torch

from tifft.domains import MaterialDomainManager
from tifft.IOPost.output import Output  # noqa: F401 (preserves taichi init order)
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    FFTSolverConfig,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories.fft_backend_factory import FFTBackendFactory
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.SimManager.SimData import SimData

DIMS = (4, 4, 4)
NDIM = 3
DX = 1.0 / DIMS[0]
STAGING_FIELDS = ("Dstrain", "Ddamage", "strain_nr", "Stag_strain")


def _elastic(mat_id: int, K: float = 10.0, G: float = 4.0) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=K, G=G),
    )


def _spall(
    mat_id: int, K: float = 10.0, G: float = 4.0, Gc: float = 1.0, ell: float = 0.5
) -> MaterialConfig:
    return MaterialConfig(
        id=mat_id,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=K, G=G),
        PF_model=PFModelParams(
            pf_type="spall", params=PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0)
        ),
    )


def _alternating_phases() -> np.ndarray:
    phases = np.zeros(DIMS, dtype=np.int32)
    phases.reshape(-1)[1::2] = 1
    return phases


def _manager(phases: np.ndarray, cfgs: list[MaterialConfig]) -> MaterialDomainManager:
    mgr = MaterialDomainManager(phases=phases, materials=cfgs)
    mgr.build_domains()
    mgr.build_pff_dof_map()
    mgr.build_plastic_dof_map()
    return mgr


def _make_simdata(
    solver: str = "Basic",
    *,
    cfgs: list[MaterialConfig] | None = None,
    phases: np.ndarray | None = None,
    materials: dict | None = None,
    **kwargs,
) -> SimData:
    cfgs = cfgs or [_elastic(0)]
    phases = np.zeros(DIMS, dtype=np.int32) if phases is None else phases
    mgr = _manager(phases, cfgs)
    if materials is None:
        materials = MaterialFactory.create(cfgs, ti_type=ti.f64)
    return SimData(
        steps=1,
        dx=DX,
        ndim=NDIM,
        dims=DIMS,
        Solver=solver,
        domain_manager=mgr,
        materials=materials,
        GOps=GOps(DIMS, len(cfgs), DX, freq="Standard", ndim=NDIM, default_fp=ti.f64),
        output_folder="/tmp/tifft_test_output_simdata",
        sim_name="simdata",
        delete_files=True,
        default_fp=ti.f64,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------
class TestStaggeredFieldPlacement:
    """Staggered-solver fields sit on a 1-element stub unless the solver is staggered."""

    def test_zero_fields(self):
        sd_basic = _make_simdata("Basic")
        sd_basic.zero_fields("Basic")
        assert np.all(sd_basic.stress.to_numpy() == 0.0)
        assert np.all(sd_basic.strain.to_numpy() == 0.0)
        assert np.all(sd_basic.damage.to_numpy() == 0.0)

        sd_stag = _make_simdata("Implicit_Stag")
        sd_stag.zero_fields("Implicit_Stag")
        for name in STAGING_FIELDS:
            assert np.all(getattr(sd_stag, name).to_numpy() == 0.0)

    def test_staggered_flag_and_stub_placement(self):
        sd_basic = _make_simdata("Basic")
        assert sd_basic.staggered is False
        for name in STAGING_FIELDS:
            assert getattr(sd_basic, name).shape == (1,)
        assert sd_basic.stress.shape == DIMS
        assert sd_basic.strain.shape == DIMS

        sd_stag = _make_simdata("Implicit_Stag")
        assert sd_stag.staggered is True
        assert sd_stag.stub_dead_staging_fields is False
        for name in STAGING_FIELDS:
            assert getattr(sd_stag, name).shape == DIMS


class TestStubDeadStagingFields:
    """``stub_dead_staging_fields`` stubs Dstrain/Ddamage/Stag_strain; strain_nr stays live."""

    def test_opt_in_shrinks_only_the_three_dead_fields(self):
        sd = _make_simdata("Implicit_Stag", stub_dead_staging_fields=True)
        assert sd.stub_dead_staging_fields is True
        assert sd.staggered is True
        assert sd.Dstrain.shape == (1,)
        assert sd.Ddamage.shape == (1,)
        assert sd.Stag_strain.shape == (1,)
        assert sd.strain_nr.shape == DIMS

    def test_opt_in_is_a_no_op_for_non_staggered_solver(self):
        sd = _make_simdata("Basic", stub_dead_staging_fields=True)
        assert sd.staggered is False
        for name in STAGING_FIELDS:
            assert getattr(sd, name).shape == (1,)

    def test_all_four_fields_usable_in_both_modes(self):
        for solver in ("Basic", "Implicit_Stag"):
            for stub_flag in (False, True):
                sd = _make_simdata(solver, stub_dead_staging_fields=stub_flag)
                for name in STAGING_FIELDS:
                    field = getattr(sd, name)
                    field.fill(0.0)
                    assert np.all(field.to_numpy() == 0.0)


class TestPartialDofAllocation:
    """damage/History are compact over the PFF dof map."""

    @pytest.mark.parametrize("legacy", [{"nphases": 1}, {"Constit": object()}])
    def test_constructor_rejects_legacy_kwargs(self, legacy):
        with pytest.raises(TypeError):
            _make_simdata(materials={}, **legacy)

    def test_damage_and_history_are_compact_over_the_pff_voxels(self):
        phases = _alternating_phases()
        sd = _make_simdata(cfgs=[_elastic(0), _spall(1)], phases=phases, materials={})
        n_pff = int((phases == 1).sum())
        assert sd.domain_manager.pff_dof_map.ndof == n_pff
        assert sd.damage.shape == (n_pff,)
        assert sd.History.shape == (n_pff,)
        assert sd.domain_manager.plastic_dof_map.ndof == 0

    def test_el_temp_defaults_to_293_kelvin_without_a_thermal_model(self):
        sd = _make_simdata(materials={})
        assert np.all(sd.El_Temp.to_numpy() == pytest.approx(293.0))

    def test_read_damage_at_non_pff_voxel_returns_zero(self):
        phases = _alternating_phases()
        sd = _make_simdata(cfgs=[_elastic(0), _spall(1)], phases=phases, materials={})
        assert phases[0, 0, 0] == 0
        out = ti.field(ti.f64, shape=())

        @ti.kernel
        def probe():
            out[None] = sd._read_damage_at(ti.Vector([0, 0, 0]))

        probe()
        assert float(out[None]) == 0.0


class TestFFTBackendInjection:
    @pytest.mark.parametrize("backend", ["pytorch", "taichi_f64"])
    def test_simdata_exposes_the_injected_backend(self, backend):
        fft_backend = FFTBackendFactory.build(FFTSolverConfig(backend=backend), dims=DIMS)
        sd = _make_simdata(fft_backend=fft_backend)
        assert sd.fft is fft_backend.backend_obj
        assert sd.fft_backend is fft_backend
        assert hasattr(sd.fft, "fft_tensor")
        assert hasattr(sd.fft, "ifft_tensor")

    def test_omitted_backend_falls_back_to_the_default(self):
        sd = _make_simdata(fft_backend=None)
        assert sd.fft is not None
        assert sd.fft_backend is None
        assert hasattr(sd.fft, "fft_tensor")


# ---------------------------------------------------------------------------
# per-domain mechanical kernels
# ---------------------------------------------------------------------------
def _scalar_degradation(result: np.ndarray, undegraded: np.ndarray) -> float:
    """The uniform scalar ``g`` in ``result = g * undegraded`` (by projection).

    Small-strain mechanical degradation is ``g(d) = kappa + (1 - kappa) omega(d)``
    on the full stress/tangent, with ``g(0) = 1`` and ``g(1) = kappa > 0``.
    """
    denom = float(np.vdot(undegraded, undegraded))
    return float(np.vdot(result, undegraded) / denom) if denom > 0.0 else 0.0


def _zero_torch_res() -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res1 = torch.zeros((*DIMS, NDIM, NDIM), dtype=torch.float64, device=device)
    res2 = torch.zeros((*DIMS, NDIM, NDIM), dtype=torch.float64, device=device)
    return res1, res2


def _torch_uniform(eps: np.ndarray) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.from_numpy(np.broadcast_to(eps.astype(np.float64), (*DIMS, 3, 3)).copy()).to(
        device
    )


def _fill_strain_uniform(strain, eps: np.ndarray) -> None:
    strain.from_numpy(np.broadcast_to(eps.astype(np.float64), (*DIMS, 3, 3)).copy())


def _fill_damage_uniform(damage, val: float) -> None:
    damage.from_numpy(np.full(damage.shape, float(val), dtype=np.float64))


def _analytic_hooke(eps: np.ndarray, K: float, mu: float) -> np.ndarray:
    """``sigma = lame tr(eps) I + 2 mu sym(eps)``."""
    lame = K - 2.0 / 3.0 * mu
    eps_sym = 0.5 * (eps + eps.T)
    return lame * np.trace(eps) * np.eye(3) + 2.0 * mu * eps_sym


EPS_GENERIC = np.array(
    [
        [1.0e-3, 2.0e-4, -1.0e-4],
        [2.0e-4, -5.0e-4, 1.0e-4],
        [-1.0e-4, 1.0e-4, 3.0e-4],
    ]
)
EPS_DIAG = np.diag([1.0e-3, -3.0e-4, 5.0e-4])


def _mixed_elastic_spall():
    """Alternating mat 0 (elastic, K=10 G=4) / mat 1 (spall, K=12 G=5) lattice."""
    cfgs = [_elastic(0, K=10.0, G=4.0), _spall(1, K=12.0, G=5.0)]
    return _make_simdata(cfgs=cfgs, phases=_alternating_phases())


class TestCalcStressPerDomain:
    def test_calc_stress_elastic_analytic_hooke(self):
        """Analytic Hooke scaled by one scalar ``g(d)``: ``g(0) = 1``, strictly decreasing."""
        K, G = 10.0, 4.0
        sd = _make_simdata(cfgs=[_spall(0, K=K, G=G)])  # PFF so a damage dof exists
        eps = np.array([[1.0e-3, 2.0e-4, 0.0], [2.0e-4, -5.0e-4, 1.0e-4], [0.0, 1.0e-4, 3.0e-4]])
        _fill_strain_uniform(sd.strain, eps)
        sigma_ref = _analytic_hooke(eps, K, G)
        sigma_ref_norm = np.linalg.norm(sigma_ref)

        gd: dict[float, float] = {}
        for d in (0.0, 0.3, 0.7):
            _fill_damage_uniform(sd.damage, float(d))
            res1, res2 = _zero_torch_res()
            sd.Calc_Stress(res1, res2)
            ti.sync()
            sig = res1.cpu().numpy()
            g = _scalar_degradation(sig[0, 0, 0], sigma_ref)
            err = np.linalg.norm(sig - (g * sigma_ref)[None, None, None]) / max(
                sigma_ref_norm, 1e-30
            )
            assert err < 1e-12, f"d={d}: sigma is not a scalar multiple of sigma_ref ({err:e})"
            assert np.allclose(res2.cpu().numpy(), 0.0, atol=1e-15)
            gd[d] = g
        assert gd[0.0] == pytest.approx(1.0, abs=1e-12)
        assert 0.0 < gd[0.7] < gd[0.3] < gd[0.0]

    def test_calc_stress_voigt_reuss_bracket(self, make_two_material_bridge):
        """Uniform hydrostatic strain on a half/half slab hits the Voigt bound exactly."""
        K_a, G_a = 10.0, 4.0
        K_b, G_b = 30.0, 12.0
        bridge = make_two_material_bridge(
            K_a=K_a, G_a=G_a, K_b=K_b, G_b=G_b, dims=DIMS, split="half"
        )
        sd = bridge.sim_data
        eps0 = 1.0e-3
        _fill_strain_uniform(sd.strain, eps0 * np.eye(3))

        res1, res2 = _zero_torch_res()
        sd.Calc_Stress(res1, res2)
        ti.sync()
        sigma_field = res1.cpu().numpy()
        sigma_kk = sigma_field[..., 0, 0] + sigma_field[..., 1, 1] + sigma_field[..., 2, 2]
        K_eff = float(np.mean(sigma_kk)) / (3.0 * 3.0 * eps0)

        K_voigt = 0.5 * K_a + 0.5 * K_b
        K_reuss = 1.0 / (0.5 / K_a + 0.5 / K_b)
        assert K_voigt > K_reuss
        atol = 1e-9
        assert K_reuss - atol <= K_eff <= K_voigt + atol
        # every voxel sees the same strain, so the volume average of K is arithmetic
        assert abs(K_eff - K_voigt) < atol

    def test_calc_stress_symmetry(self):
        """``sigma = sigma^T`` even when the input strain is non-symmetric."""
        sd = _make_simdata(cfgs=[_elastic(0)])
        eps = np.array([[1.0e-3, 5.0e-4, 0.0], [-2.0e-4, 0.0, 1.0e-4], [3.0e-4, -1.0e-4, 0.0]])
        _fill_strain_uniform(sd.strain, eps)
        res1, res2 = _zero_torch_res()
        sd.Calc_Stress(res1, res2)
        ti.sync()
        sig = res1.cpu().numpy()
        assert float(np.max(np.abs(sig - np.transpose(sig, (0, 1, 2, 4, 3))))) < 1e-12

    def test_calc_stress_linearity(self):
        """``sigma(2 eps) = 2 sigma(eps)`` at d = 0."""
        sd = _make_simdata(cfgs=[_elastic(0)])
        _fill_strain_uniform(sd.strain, EPS_GENERIC)
        res1a, res2a = _zero_torch_res()
        sd.Calc_Stress(res1a, res2a)
        ti.sync()
        sig1 = res1a.cpu().numpy().copy()

        _fill_strain_uniform(sd.strain, 2.0 * EPS_GENERIC)
        res1b, res2b = _zero_torch_res()
        sd.Calc_Stress(res1b, res2b)
        ti.sync()
        sig2 = res1b.cpu().numpy()
        assert np.linalg.norm(sig2 - 2.0 * sig1) / max(np.linalg.norm(sig2), 1e-30) < 1e-12

    def test_sentinel_safe_non_pff_voxels(self):
        """At d = 1 non-PFF voxels keep the undegraded stress, PFF voxels only the residual kappa."""
        sd = _mixed_elastic_spall()
        mgr = sd.domain_manager
        _fill_strain_uniform(sd.strain, EPS_DIAG)
        _fill_damage_uniform(sd.damage, 1.0)

        res1, res2 = _zero_torch_res()
        sd.Calc_Stress(res1, res2)
        ti.sync()
        sig = res1.cpu().numpy()
        v2dof = mgr.pff_dof_map.voxel_to_dof.to_numpy()

        sigma_ref_mat0 = _analytic_hooke(EPS_DIAG, 10.0, 4.0)
        nonpff = np.argwhere(v2dof == -1)
        assert nonpff.size > 0
        for ix, iy, iz in nonpff:
            assert np.linalg.norm(sig[ix, iy, iz] - sigma_ref_mat0) < 1e-12

        sigma_ref_mat1 = _analytic_hooke(EPS_DIAG, 12.0, 5.0)
        pff_voxels = np.argwhere(v2dof != -1)
        assert pff_voxels.size > 0
        for ix, iy, iz in pff_voxels[:4]:
            g1 = _scalar_degradation(sig[ix, iy, iz], sigma_ref_mat1)
            assert np.linalg.norm(sig[ix, iy, iz] - g1 * sigma_ref_mat1) < 1e-12
            assert 0.0 < g1 < 1e-2, f"expected the small residual kappa at d=1, got g={g1:e}"


class TestApplyCDepsPerDomain:
    def test_apply_c_deps_self_consistency_non_symmetric_eps(self):
        """The ddot42 action ``C_ijkl x_lk`` equals ``C : sym(x)`` (minor symmetry)."""
        sd = _make_simdata(cfgs=[_elastic(0)])
        eps = np.array([[0.0, 1.0e-3, 0.0], [-5.0e-4, 0.0, 3.0e-4], [0.0, 0.0, 0.0]])
        _fill_strain_uniform(sd.strain, eps)
        x = _torch_uniform(eps)

        res1_a, res2_a = _zero_torch_res()
        sd.Apply_C_deps(x, res1_a, res2_a)
        ti.sync()
        out_apply = res1_a.cpu().numpy()

        res1_b, res2_b = _zero_torch_res()
        sd.Calc_Stress(res1_b, res2_b)
        ti.sync()
        out_stress = res1_b.cpu().numpy()

        assert float(np.max(np.abs(out_apply - out_stress))) < 1e-12
        assert np.allclose(res2_a.cpu().numpy(), 0.0, atol=1e-15)

    def test_apply_c_deps_damage_scaling_quarter_at_d_half(self):
        """``A(x; d=0.5) == g(0.5) A(x; d=0)`` with ``0 < g < 1``."""
        sd = _make_simdata(cfgs=[_spall(0)])
        x = _torch_uniform(EPS_GENERIC)

        _fill_damage_uniform(sd.damage, 0.0)
        res1_0, res2_0 = _zero_torch_res()
        sd.Apply_C_deps(x, res1_0, res2_0)
        ti.sync()
        out_d0 = res1_0.cpu().numpy()

        _fill_damage_uniform(sd.damage, 0.5)
        res1_h, res2_h = _zero_torch_res()
        sd.Apply_C_deps(x, res1_h, res2_h)
        ti.sync()
        out_d_half = res1_h.cpu().numpy()

        g = _scalar_degradation(out_d_half, out_d0)
        ref = float(np.max(np.abs(out_d0)))
        assert ref > 0.0
        assert float(np.max(np.abs(out_d_half - g * out_d0))) < 1e-12 * max(ref, 1.0)
        assert 0.0 < g < 1.0

    def test_apply_c_deps_linearity(self):
        """``A(2x) = 2 A(x)`` at d = 0."""
        sd = _make_simdata(cfgs=[_elastic(0)])
        res1_a, res2_a = _zero_torch_res()
        sd.Apply_C_deps(_torch_uniform(EPS_GENERIC), res1_a, res2_a)
        ti.sync()
        out_x = res1_a.cpu().numpy().copy()

        res1_b, res2_b = _zero_torch_res()
        sd.Apply_C_deps(_torch_uniform(2.0 * EPS_GENERIC), res1_b, res2_b)
        ti.sync()
        out_2x = res1_b.cpu().numpy()
        assert np.linalg.norm(out_2x - 2.0 * out_x) / max(np.linalg.norm(out_2x), 1e-30) < 1e-12

    def test_apply_c_deps_sentinel_safe_non_pff_voxels(self):
        """At d = 1 non-PFF voxels keep the undegraded tangent, PFF voxels only kappa."""
        sd = _mixed_elastic_spall()
        mgr = sd.domain_manager
        _fill_damage_uniform(sd.damage, 1.0)

        res1, res2 = _zero_torch_res()
        sd.Apply_C_deps(_torch_uniform(EPS_DIAG), res1, res2)
        ti.sync()
        out = res1.cpu().numpy()
        v2dof = mgr.pff_dof_map.voxel_to_dof.to_numpy()

        ref_mat0 = _analytic_hooke(EPS_DIAG, 10.0, 4.0)
        nonpff = np.argwhere(v2dof == -1)
        assert nonpff.size > 0
        for ix, iy, iz in nonpff:
            assert np.linalg.norm(out[ix, iy, iz] - ref_mat0) < 1e-12

        a_ref_mat1 = _analytic_hooke(EPS_DIAG, 12.0, 5.0)
        pff_voxels = np.argwhere(v2dof != -1)
        assert pff_voxels.size > 0
        for ix, iy, iz in pff_voxels[:4]:
            g1 = _scalar_degradation(out[ix, iy, iz], a_ref_mat1)
            assert np.linalg.norm(out[ix, iy, iz] - g1 * a_ref_mat1) < 1e-12
            assert 0.0 < g1 < 1e-2, f"expected the small residual kappa at d=1, got g={g1:e}"


# ---------------------------------------------------------------------------
# phase-field operator coefficients
# ---------------------------------------------------------------------------
def _two_pff_materials():
    """Alternating PFF A (Gc=1, ell=0.5) / PFF B (Gc=3, ell=0.25) lattice."""
    cfgs = [
        _spall(0, Gc=1.0, ell=0.5),
        _spall(1, Gc=3.0, ell=0.25),
    ]
    return _make_simdata(cfgs=cfgs, phases=_alternating_phases())


class TestPhaseFieldOperatorCoefficients:
    def test_mult_q_per_domain_q_lookup(self):
        """Per-domain ``Q = 2 Gc ell / c_alpha``, linearity, and ``Q = 0`` on non-PFF voxels."""
        sd = _two_pff_materials()
        mgr = sd.domain_manager
        Q_A = 2.0 * 1.0 * 0.5 / float(mgr.c_alpha_by_mat[0])
        Q_B = 2.0 * 3.0 * 0.25 / float(mgr.c_alpha_by_mat[1])
        assert pytest.approx(Q_B) != Q_A
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # per-domain Q on a unit gradient vector
        res1 = torch.zeros((*DIMS, NDIM, NDIM), dtype=torch.float64, device=device)
        res2 = torch.zeros_like(res1)
        res1[..., 0, :3] = 1.0
        sd.Mult_Q(res1, res2)
        ti.sync()
        out = res1.cpu().numpy()
        Q_expected = np.where(mgr.mat_id_ti.to_numpy() == 0, Q_A, Q_B)
        for c in range(3):
            np.testing.assert_allclose(out[..., 0, c], Q_expected, rtol=0.0, atol=1e-12)
        assert np.all(res2.cpu().numpy()[..., 0, :3] == 0.0)

        # linearity: Mult_Q(a x + b y) == a Mult_Q(x) + b Mult_Q(y)
        alpha, beta = 2.5, -1.3
        x_vals = np.random.default_rng(42).standard_normal((*DIMS, NDIM, NDIM))
        y_vals = np.random.default_rng(7).standard_normal((*DIMS, NDIM, NDIM))

        def mult_q(vals):
            r = torch.tensor(vals, dtype=torch.float64, device=device)
            sd.Mult_Q(r, torch.zeros_like(r))
            ti.sync()
            return r.cpu().numpy().copy()

        lin_err = np.max(
            np.abs(
                mult_q(alpha * x_vals + beta * y_vals)
                - (alpha * mult_q(x_vals) + beta * mult_q(y_vals))
            )
        )
        assert lin_err < 1e-12, f"Mult_Q linearity violated: max err = {lin_err:e}"

        # purely elastic config: gradient slots zeroed, every other slot untouched
        sd_e = _make_simdata(cfgs=[_elastic(0)])
        sentinel_val = 1234.5678
        res1_e = torch.full((*DIMS, NDIM, NDIM), sentinel_val, dtype=torch.float64, device=device)
        sd_e.Mult_Q(res1_e, torch.zeros_like(res1_e))
        ti.sync()
        out_e = res1_e.cpu().numpy()
        assert np.all(out_e[..., 0, :3] == 0.0)
        untouched = np.ones((NDIM, NDIM), dtype=bool)
        untouched[0, :3] = False
        assert np.all(out_e[..., untouched] == sentinel_val)

    def test_compute_coeff_sums_closed_form_and_additivity(self):
        """Preconditioner sums ``sum alpha'' Gc/(c_alpha ell) n`` and ``sum 2 Gc ell/c_alpha n``:
        closed form on one material, additive over two, ``(0, 0)`` without PFF."""
        npoints = DIMS[0] * DIMS[1] * DIMS[2]

        Gc, lc = 2.5, 0.4
        sd = _make_simdata(cfgs=[_spall(0, Gc=Gc, ell=lc)])
        sums = sd._compute_coeff_sums()
        c_alpha = float(sd.domain_manager.c_alpha_by_mat[0])
        xi = float(sd.materials[0].PF_Spall.Params.xi)
        alpha_pp = 2.0 * (1.0 - xi)  # alpha''(d) = 2 (1 - xi), constant
        assert abs(sums[0] - (alpha_pp * Gc / (c_alpha * lc)) * npoints) < 1e-12
        assert abs(sums[1] - (2.0 * Gc * lc / c_alpha) * npoints) < 1e-12

        sd2 = _two_pff_materials()
        phases_alt = _alternating_phases()
        n_A = int(np.sum(phases_alt == 0))
        n_B = int(np.sum(phases_alt == 1))
        sums2 = sd2._compute_coeff_sums()
        mgr2 = sd2.domain_manager
        c_alpha_A = float(mgr2.c_alpha_by_mat[0])
        c_alpha_B = float(mgr2.c_alpha_by_mat[1])
        app_A = 2.0 * (1.0 - float(sd2.materials[0].PF_Spall.Params.xi))
        app_B = 2.0 * (1.0 - float(sd2.materials[1].PF_Spall.Params.xi))
        expected_k_mass_2 = (app_A * 1.0 / (c_alpha_A * 0.5)) * n_A + (
            app_B * 3.0 / (c_alpha_B * 0.25)
        ) * n_B
        expected_k0_2 = (2.0 * 1.0 * 0.5 / c_alpha_A) * n_A + (2.0 * 3.0 * 0.25 / c_alpha_B) * n_B
        assert abs(sums2[0] - expected_k_mass_2) < 1e-12
        assert abs(sums2[1] - expected_k0_2) < 1e-12

        sd_e = _make_simdata(cfgs=[_elastic(0)])
        assert sd_e._compute_coeff_sums() == (0.0, 0.0) or all(
            v == 0.0 for v in sd_e._compute_coeff_sums()
        )

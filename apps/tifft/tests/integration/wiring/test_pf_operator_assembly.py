"""The assembled phase-field operator: tangent coefficients, the Laplacian pipelines, the Lipschitz bound.

``Make_LHS_pf`` assembles ``K_mass x - k0 lap(x)`` with the coefficients of
``UniPF_Frac.phase_tangent_coeffs``; that real function is the oracle here.
"""

import gc

import numpy as np
import pytest
import taichi as ti
import torch

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    CoupledPFParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory

# NOTE: no ``from __future__ import annotations`` -- the oracle kernel takes
# ``ti.f64`` arguments, which Taichi cannot parse as strings.
from tifft.SimManager.SimData import SimData

DIMS = (4, 4, 4)
NDIM = 3
DX = 1.0 / DIMS[0]


@pytest.fixture(scope="module", autouse=True)
def _taichi_module_init() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _build_manager(phases: np.ndarray, materials: list[MaterialConfig]) -> MaterialDomainManager:
    mgr = MaterialDomainManager(phases=phases, materials=materials)
    mgr.build_domains()
    mgr.build_pff_dof_map()
    mgr.build_plastic_dof_map()
    return mgr


def _make_simdata(
    manager: MaterialDomainManager,
    materials_dict: dict,
    solver: str = "Basic",
    mechanical_frequency: str = "Standard",
    spacing=DX,
) -> SimData:
    gops = GOps(
        DIMS,
        len(manager._materials),
        spacing,
        freq=mechanical_frequency,
        ndim=NDIM,
        default_fp=ti.f64,
    )
    return SimData(
        steps=1,
        dx=DX,
        ndim=NDIM,
        dims=DIMS,
        Solver=solver,
        domain_manager=manager,
        materials=materials_dict,
        GOps=gops,
        output_folder="/tmp/tifft_test_output_pf_operator",
        sim_name="pf_operator_assembly",
        delete_files=True,
        default_fp=ti.f64,
    )


def _make_pff_material(
    mat_id: int,
    pf_type: str,
    Gc: float = 1.0,
    ell: float = 0.5,
    K: float = 10.0,
    G: float = 4.0,
) -> MaterialConfig:
    if pf_type == "coupled":
        params = CoupledPFParams(
            asb=PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0),
            spall=PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0),
        )
    else:
        params = PFParams(Gc=Gc, ell=ell, xi=1.0, a1=1.0, a2=0.0)
    return MaterialConfig(
        id=mat_id,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=K, G=G),
        PF_model=PFModelParams(pf_type=pf_type, params=params),
    )


def _zero_torch_res() -> tuple[torch.Tensor, torch.Tensor]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return (
        torch.zeros((*DIMS, NDIM, NDIM), dtype=torch.float64, device=device),
        torch.zeros((*DIMS, NDIM, NDIM), dtype=torch.float64, device=device),
    )


def _build_tangent_kernel(pfo):
    """A one-shot kernel evaluating ``pfo.phase_tangent_coeffs(d, H)`` (``pfo`` in the closure)."""

    @ti.kernel
    def kern(d: ti.f64, H: ti.f64) -> ti.types.vector(4, ti.f64):
        K_mass, a0, k0, s0 = pfo.phase_tangent_coeffs(d, H)
        return ti.Vector([K_mass, a0, k0, s0])

    return kern


_TANGENT_KERNELS: dict = {}


def _phase_tangent_reference(pf_obj, d_val: float, H_val: float) -> tuple:
    """``(K_mass, a0, k0, s0)`` from the real ``phase_tangent_coeffs`` (one cached kernel per object)."""
    key = id(pf_obj)
    if key not in _TANGENT_KERNELS:
        _TANGENT_KERNELS[key] = _build_tangent_kernel(pf_obj)
    v = _TANGENT_KERNELS[key](float(d_val), float(H_val))
    return float(v[0]), float(v[1]), float(v[2]), float(v[3])


def _twelve_triples(seed: int = 0) -> list[tuple[float, float]]:
    """12 ``(d, H)`` pairs spanning d in (0, 1) and H over several decades."""
    rng = np.random.default_rng(seed)
    d_grid = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    H_grid = [0.0, 0.05, 0.5, 5.0, 50.0, 500.0]
    triples: list[tuple[float, float]] = []
    for i in range(12):
        d = d_grid[i % len(d_grid)]
        H = H_grid[i % len(H_grid)]
        # sprinkle a small jitter so we don't accidentally hit only edge points
        d = float(np.clip(d + 1e-3 * rng.standard_normal(), 1e-4, 1.0 - 1e-4))
        triples.append((d, float(H)))
    return triples


def _set_uniform_damage(sd: SimData, mgr: MaterialDomainManager, d_val: float):
    """Set every PFF dof to ``d_val`` (compact field, same length as ndof)."""
    n = sd.damage.shape[0]
    sd.damage.from_numpy(np.full(n, float(d_val), dtype=np.float64))


def _set_uniform_history(sd: SimData, H_val: float):
    n = sd.History.shape[0]
    sd.History.from_numpy(np.full(n, float(H_val), dtype=np.float64))


def _set_uniform_x(sd: SimData, val: float):
    """Set ``b_pf`` (full-lattice scalar) to ``val`` everywhere."""
    n = DIMS[0] * DIMS[1] * DIMS[2]
    sd.b_pf.from_numpy(np.full(DIMS, float(val), dtype=np.float64))
    assert n == DIMS[0] * DIMS[1] * DIMS[2]


class TestTangentMassDispatch:
    """With ``x = 1`` and no Laplacian contribution, ``Ap_pf`` is the tangent mass ``K_mass``."""

    @pytest.mark.parametrize(("pf_type", "pf_attr"), [("spall", "PF_Spall"), ("asb", "PF_ASB")])
    def test_hom_dispatch_matches_the_material_tangent_mass(self, pf_type, pf_attr):
        cfgs = [_make_pff_material(0, pf_type=pf_type, Gc=1.0, ell=0.5)]
        phases = np.zeros(DIMS, dtype=np.int32)
        mgr = _build_manager(phases, cfgs)
        materials = MaterialFactory.create(cfgs)
        sd = _make_simdata(mgr, materials)
        pf_obj = getattr(materials[0], pf_attr)
        res1, _ = _zero_torch_res()
        _set_uniform_x(sd, 1.0)
        for d_val, H_val in _twelve_triples(seed=hash(pf_type) & 0xFFFF):
            _set_uniform_damage(sd, mgr, d_val)
            _set_uniform_history(sd, H_val)
            sd.Make_LHS_pf(sd.b_pf, res1)
            ti.sync()
            k_mass_ref, _a0, _k0, _s0 = _phase_tangent_reference(pf_obj, d_val, H_val)
            err = float(np.max(np.abs(sd.Ap_pf.to_numpy() - k_mass_ref)))
            assert err < 1e-12, (
                f"{pf_type} at (d={d_val}, H={H_val}): max|Ap_pf - K_mass| = {err:e}"
            )
        assert len(sd._last_pff_diagnostics) == 1
        diag = sd._last_pff_diagnostics[0]
        assert diag["mat_id"] == 0
        assert diag["pf_assembly"] == "hom"
        assert diag["pf_func_name"] == pf_attr

    def test_coupled_tangent_mass_is_the_sum_of_both_drives(self):
        cfgs = [_make_pff_material(0, pf_type="coupled", Gc=1.0, ell=0.5)]
        phases = np.zeros(DIMS, dtype=np.int32)
        mgr = _build_manager(phases, cfgs)
        materials = MaterialFactory.create(cfgs)
        sd = _make_simdata(mgr, materials)

        cm = materials[0]
        assert cm.has_asb and cm.has_spall

        triples = _twelve_triples(seed=42)
        res1, _ = _zero_torch_res()
        _set_uniform_x(sd, 1.0)

        for d_val, H_val in triples:
            _set_uniform_damage(sd, mgr, d_val)
            _set_uniform_history(sd, H_val)
            sd.Make_LHS_pf(sd.b_pf, res1)
            ti.sync()

            # COUPLED: the hom kernel sums the two phase_tangent_coeffs calls,
            # each clamped to ≥1e-10 before the sum.
            k_a, _, _, _ = _phase_tangent_reference(cm.PF_ASB, d_val, H_val)
            k_s, _, _, _ = _phase_tangent_reference(cm.PF_Spall, d_val, H_val)
            expected = k_a + k_s
            ap = sd.Ap_pf.to_numpy()
            err = float(np.max(np.abs(ap - expected)))
            assert err < 1e-12, (
                f"COUPLED mismatch at (d={d_val}, H={H_val}): "
                f"got err {err:e}, expected K_mass_asb+K_mass_spall={expected}"
            )

        # Diagnostics: COUPLED label is "PF_ASB+PF_Spall".
        assert len(sd._last_pff_diagnostics) == 1
        assert sd._last_pff_diagnostics[0]["pf_func_name"] == "PF_ASB+PF_Spall"

    def test_het_dispatch_uses_each_domain_tangent_mass(self):
        """Distinct ``(Gc, ell)`` per material select ``Make_LHS_pf_Het``, per domain."""
        cfgs = [
            _make_pff_material(0, pf_type="spall", Gc=1.0, ell=0.5),
            _make_pff_material(1, pf_type="asb", Gc=2.0, ell=0.25),
        ]
        phases = np.zeros(DIMS, dtype=np.int32)
        # Half-and-half along axis 0.
        phases[DIMS[0] // 2 :, :, :] = 1
        mgr = _build_manager(phases, cfgs)
        materials = MaterialFactory.create(cfgs)
        sd = _make_simdata(mgr, materials)

        # Each domain reports as 'het' since (Gc, lc) differ.
        assert all(d.pf_assembly == "het" for d in mgr.domains)

        res1, _ = _zero_torch_res()
        _set_uniform_x(sd, 1.0)
        _set_uniform_damage(sd, mgr, 0.3)
        _set_uniform_history(sd, 1.0)

        sd.Make_LHS_pf_Het(sd.b_pf, res1)
        ti.sync()

        # Two diagnostic entries, one per domain.
        assert len(sd._last_pff_diagnostics) == 2
        names = {d["pf_func_name"] for d in sd._last_pff_diagnostics}
        assert names == {"PF_Spall", "PF_ASB"}
        for diag in sd._last_pff_diagnostics:
            assert diag["pf_assembly"] == "het"

        # Per-voxel value matches the Picard tangent mass of the local material.
        ap = sd.Ap_pf.to_numpy()
        k_s, _, _, _ = _phase_tangent_reference(materials[0].PF_Spall, 0.3, 1.0)
        k_a, _, _, _ = _phase_tangent_reference(materials[1].PF_ASB, 0.3, 1.0)
        # Lower half = mat 0 (SPALL), upper half = mat 1 (ASB).
        half = DIMS[0] // 2
        err_lo = float(np.max(np.abs(ap[:half] - k_s)))
        err_hi = float(np.max(np.abs(ap[half:] - k_a)))
        assert err_lo < 1e-12, f"Het lower-half mismatch: {err_lo}"
        assert err_hi < 1e-12, f"Het upper-half mismatch: {err_hi}"


def _set_x_fourier_mode(sd: SimData, m: int = 1) -> np.ndarray:
    """Set ``b_pf`` to a single cosine mode along axis 0 and return the array.

    ``x[i, j, k] = cos(2π · m · i / Nx)`` — a pure Fourier mode whose
    spectral Laplacian is exact at every grid point (no truncation
    error). Returns the numpy array used so the caller can build the
    analytic reference without round-tripping back through Taichi.
    """
    Nx = DIMS[0]
    x_1d = np.cos(2.0 * np.pi * float(m) * np.arange(Nx) / float(Nx)).astype(np.float64)
    x_np = np.broadcast_to(x_1d[:, None, None], DIMS).astype(np.float64).copy()
    sd.b_pf.from_numpy(x_np)
    return x_np


class TestLaplacianPipelines:
    """``Ap(cos mode) - Ap(1)`` isolates ``-k0 lap(x)``; hom and het pipelines must agree."""

    def _isolate_lap_contribution(self, sd: SimData, op: str, m: int = 1) -> np.ndarray:
        """``Ap(x_mode) - Ap(1) = K_mass (x_mode - 1) - k0 lap(x_mode)``, and ``x_mode``."""
        # x = const path
        _set_uniform_x(sd, 1.0)
        if op == "hom":
            sd.PF_LHS_Hom(sd.b_pf)
        else:
            sd.PF_LHS_Het(sd.b_pf)
        ti.sync()
        ap_const = sd.Ap_pf.to_numpy().copy()

        # x = single Fourier mode along axis 0
        x_np = _set_x_fourier_mode(sd, m=m)
        if op == "hom":
            sd.PF_LHS_Hom(sd.b_pf)
        else:
            sd.PF_LHS_Het(sd.b_pf)
        ti.sync()
        ap_mode = sd.Ap_pf.to_numpy().copy()

        return ap_mode - ap_const, x_np

    def test_pf_lhs_het_matches_hom_on_uniform_material(self):
        """``grad -> Mult_Q -> div`` equals ``k0 lap`` on a single material (a sign flip shows)."""
        cfgs = [_make_pff_material(0, pf_type="spall", Gc=1.0, ell=0.5)]
        phases = np.zeros(DIMS, dtype=np.int32)
        mgr = _build_manager(phases, cfgs)
        materials = MaterialFactory.create(cfgs)
        sd = _make_simdata(mgr, materials)

        d_const, H_const = 0.3, 1.0
        _set_uniform_damage(sd, mgr, d_const)
        _set_uniform_history(sd, H_const)

        diff_hom, _ = self._isolate_lap_contribution(sd, op="hom", m=1)
        diff_het, _ = self._isolate_lap_contribution(sd, op="het", m=1)

        # FFT round-trip noise is ~1e-6 here; a sign flip would be O(1).
        err = float(np.max(np.abs(diff_hom - diff_het)))
        assert err < 1e-3, (
            f"PF_LHS_Het diverges from PF_LHS_Hom on uniform material — "
            f"likely a sign flip in the het Laplacian contribution. "
            f"max|diff_hom - diff_het| = {err:e}"
        )

    @pytest.mark.parametrize("op", ["hom", "het"])
    def test_phase_operator_is_independent_of_rotated_mechanics(self, op):
        """Phase Helmholtz uses physical ``iq`` even with rotated mechanics."""
        cfgs = [_make_pff_material(0, pf_type="spall", Gc=1.0, ell=0.5)]
        phases = np.zeros(DIMS, dtype=np.int32)
        mgr = _build_manager(phases, cfgs)
        materials = MaterialFactory.create(cfgs)
        spacing = (0.25, 0.4, 0.89)
        standard = _make_simdata(mgr, materials, spacing=spacing)
        rotated = _make_simdata(
            mgr,
            materials,
            mechanical_frequency="Rotated",
            spacing=spacing,
        )
        for sd in (standard, rotated):
            _set_uniform_damage(sd, mgr, 0.3)
            _set_uniform_history(sd, 1.0)

        standard_result, _ = self._isolate_lap_contribution(standard, op=op, m=1)
        rotated_result, _ = self._isolate_lap_contribution(rotated, op=op, m=1)
        assert np.allclose(rotated_result, standard_result, atol=1e-9, rtol=1e-12)

    def test_pf_lhs_het_two_material_gradient_signs(self):
        """Two materials: the recovered ``lap(x)/x`` on a cosine mode is negative everywhere."""
        cfgs = [
            _make_pff_material(0, pf_type="spall", Gc=1.0, ell=0.5),
            _make_pff_material(1, pf_type="asb", Gc=2.0, ell=0.25),
        ]
        phases = np.zeros(DIMS, dtype=np.int32)
        phases[DIMS[0] // 2 :, :, :] = 1
        mgr = _build_manager(phases, cfgs)
        materials = MaterialFactory.create(cfgs)
        sd = _make_simdata(mgr, materials)
        assert all(d.pf_assembly == "het" for d in mgr.domains)

        d_const, H_const = 0.3, 1.0
        _set_uniform_damage(sd, mgr, d_const)
        _set_uniform_history(sd, H_const)

        diff, x_np = self._isolate_lap_contribution(sd, op="het", m=1)

        # Per-material Picard tangent mass K_mass and k0:
        k_0, _, k0_0, _ = _phase_tangent_reference(materials[0].PF_Spall, d_const, H_const)
        k_1, _, k0_1, _ = _phase_tangent_reference(materials[1].PF_ASB, d_const, H_const)
        mass_field = np.empty(DIMS, dtype=np.float64)
        k0_field = np.empty(DIMS, dtype=np.float64)
        half = DIMS[0] // 2
        mass_field[:half] = k_0
        mass_field[half:] = k_1
        k0_field[:half] = k0_0
        k0_field[half:] = k0_1

        # diff = mass·(x − 1) − k0·∇²x  ⇒  lap_recovered = −(diff − mass·(x−1))/k0
        lap_recovered = -(diff - mass_field * (x_np - 1.0)) / k0_field

        # Cosine mode → Laplacian eigenvalue is negative. Sign bug
        # would flip this to positive.
        mask = np.abs(x_np) > 0.5
        ratio = lap_recovered[mask] / x_np[mask]
        assert np.all(ratio < 0.0), (
            f"Het two-material Laplacian eigenvalue must be negative on "
            f"a cosine mode; ratio range = [{ratio.min()}, {ratio.max()}]"
        )


def test_at2_miehe_homogeneous_operator_has_miehe_coefficients() -> None:
    """The assembled hom operator is ``(Gc/ell+(1-kappa)2H)phi-Gc*ell*lap(phi)``.

    The drive half of the tangent mass is ``g''(phi) H = (1-kappa) omega''(phi) H``,
    the second derivative of the degradation ``g = kappa + (1-kappa) omega`` the
    mechanics applies -- not ``omega''(phi) H``. On AT2/Miehe ``omega'' = 2``,
    so the coefficient is ``(1-kappa) 2H``. The schema default ``kappa = 1e-8``
    is three orders above this test's ``rtol = 1e-11``, so the factor cannot be
    absorbed: the expected formula below used to encode the pre-``(1-kappa)``
    tangent. see lesson L311
    """
    Gc, ell, history = 2.7, 0.5, 1.9
    pf_params = PFParams(model="at2_miehe", Gc=Gc, ell=ell)
    kappa = float(pf_params.kappa)
    cfg = MaterialConfig(
        id=0,
        type="Elastic",
        Elastic=BulkShearElasticParams(K=10.0, G=4.0),
        PF_model=PFModelParams(pf_type="spall", params=pf_params),
    )
    phases = np.zeros(DIMS, dtype=np.int32)
    mgr = _build_manager(phases, [cfg])
    sd = _make_simdata(mgr, MaterialFactory.create([cfg]))
    _set_uniform_damage(sd, mgr, 0.37)
    _set_uniform_history(sd, history)

    phi = _set_x_fourier_mode(sd, m=1)
    sd.PF_LHS_Hom(sd.b_pf)
    ti.sync()

    # The standard physical Fourier symbol gives -lap(phi)=q² phi with
    # q=2*pi/L and L=Nx*DX=1 for the test helper's four-voxel domain.
    q_squared = (2.0 * np.pi / (DIMS[0] * DX)) ** 2
    expected = (Gc / ell + (1.0 - kappa) * 2.0 * history + Gc * ell * q_squared) * phi
    np.testing.assert_allclose(sd.Ap_pf.to_numpy(), expected, rtol=1e-11, atol=1e-10)


class TestPffDispatchFailureRoutes:
    def test_select_pf_func_rejects_material_without_pf_model(self):
        """Calling ``_select_pf_func`` on an elastic-only material raises ValueError."""
        from tifft.Sim_managers.config.schema import (
            BulkShearElasticParams,
            MaterialConfig,
        )

        cfgs = [
            MaterialConfig(
                id=0,
                type="Elastic",
                Elastic=BulkShearElasticParams(K=10.0, G=4.0),
            )
        ]
        phases = np.zeros(DIMS, dtype=np.int32)
        mgr = _build_manager(phases, cfgs)
        materials = MaterialFactory.create(cfgs)
        sd = _make_simdata(mgr, materials)

        with pytest.raises(ValueError, match="PF_Spall"):
            sd._select_pf_func(materials[0])

    def test_make_lhs_pf_no_op_for_elastic_only_config(self):
        """No PFF domain: ``Make_LHS_pf`` zeros ``Ap_pf`` and reports no diagnostics."""
        from tifft.Sim_managers.config.schema import (
            BulkShearElasticParams,
            MaterialConfig,
        )

        cfgs = [
            MaterialConfig(
                id=0,
                type="Elastic",
                Elastic=BulkShearElasticParams(K=10.0, G=4.0),
            )
        ]
        phases = np.zeros(DIMS, dtype=np.int32)
        mgr = _build_manager(phases, cfgs)
        materials = MaterialFactory.create(cfgs)
        sd = _make_simdata(mgr, materials)

        res1, _ = _zero_torch_res()
        sd.Make_LHS_pf(sd.b_pf, res1)
        ti.sync()
        assert sd._last_pff_diagnostics == []
        ap = sd.Ap_pf.to_numpy()
        assert float(np.max(np.abs(ap))) == 0.0


# ---------------------------------------------------------------------------
# analytic Lipschitz bound of the live operator
# ---------------------------------------------------------------------------
def _axis_modes(n: int) -> np.ndarray:
    modes = np.arange(n, dtype=np.float64)
    modes[modes > n // 2] -= n
    if n % 2 == 0:
        modes[n // 2] = 0.0
    return modes


def _rho_reference(dims: tuple[int, int, int], spacing: tuple[float, float, float]) -> float:
    return float(
        sum(
            np.max((2.0 * np.pi * _axis_modes(n) / (n * h)) ** 2)
            for n, h in zip(dims, spacing, strict=True)
        )
    )


def test_anisotropic_spectral_and_live_coefficient_bound(
    make_single_pff_bridge,
) -> None:
    """``rho_D`` and the coefficient maxima match the production ingredients."""
    dims = (5, 4, 3)
    spacing = (0.25, 0.40, 0.89)
    safety = 1.07
    bridge = make_single_pff_bridge(
        dims=dims,
        spacing=spacing,
        lipschitz_safety=safety,
        damage_enabled=True,
    )
    sd = bridge.sim_data
    n = sd.damage.shape[0]
    damage = np.linspace(0.0, 0.95, n, dtype=np.float64)
    history = np.linspace(0.1, 2.0, n, dtype=np.float64)
    sd.damage.from_numpy(damage)
    sd.History.from_numpy(history)

    bound = bridge.pff_lipschitz_provider(None, None, None)
    components = sd._last_pf_lipschitz_components

    assert components["rho_D"] == pytest.approx(_rho_reference(dims, spacing), rel=1e-13, abs=1e-13)

    # Independent reduction over the ticonstit tangent function the PF LHS uses.
    pff = bridge._materials[0].PF_Spall
    mass = ti.field(ti.f64, shape=n)
    k0 = ti.field(ti.f64, shape=n)

    @ti.kernel
    def evaluate_reference():
        for i in range(n):
            K_mass, _a0, grad_coeff, _s0 = pff.phase_tangent_coeffs(sd.damage[i], sd.History[i])
            mass[i] = K_mass
            k0[i] = grad_coeff

    evaluate_reference()
    expected_mass = float(np.max(mass.to_numpy()))
    expected_k0 = float(np.max(k0.to_numpy()))
    expected_base = expected_mass + expected_k0 * components["rho_D"]

    assert components["mass_max"] == pytest.approx(expected_mass, rel=1e-13)
    assert components["k0_max"] == pytest.approx(expected_k0, rel=1e-13)
    assert components["base_bound"] == pytest.approx(expected_base, rel=1e-13)
    assert bound == pytest.approx(safety * expected_base, rel=1e-13)


def test_bound_dominates_production_operator_highest_fourier_mode(
    make_single_pff_bridge,
) -> None:
    """The safety-scaled bound dominates a top-frequency Rayleigh quotient."""
    dims = (5, 4, 3)
    spacing = (0.25, 0.40, 0.89)
    safety = 1.05
    bridge = make_single_pff_bridge(
        dims=dims,
        spacing=spacing,
        lipschitz_safety=safety,
        damage_enabled=True,
    )
    sd = bridge.sim_data
    sd.damage.fill(0.2)
    sd.History.fill(0.7)

    bound = bridge.pff_lipschitz_provider(None, None, None)
    components = sd._last_pf_lipschitz_components

    # A real cosine at the separable maximum-|q| bin is an eigenvector of the
    # homogeneous periodic operator. Even-axis Nyquist is explicitly zeroed,
    # so choose the largest surviving component from the production convention.
    max_modes = [int(_axis_modes(n)[np.argmax(np.abs(_axis_modes(n)))]) for n in dims]
    grid = np.indices(dims, dtype=np.float64)
    phase = sum(2.0 * np.pi * w * grid[axis] / dims[axis] for axis, w in enumerate(max_modes))
    x_np = np.cos(phase)
    x = ti.field(ti.f64, shape=dims)
    y = ti.field(ti.f64, shape=dims)
    x.from_numpy(x_np)

    apply_A = bridge.pff_operator_builder(None, None, bridge.damage_full)
    apply_A(y, x)
    y_np = y.to_numpy()
    rayleigh = float(np.sum(x_np * y_np) / np.sum(x_np * x_np))

    assert rayleigh == pytest.approx(components["base_bound"], rel=1e-11, abs=1e-11)
    assert rayleigh <= bound
    assert bound == pytest.approx(safety * rayleigh, rel=1e-11, abs=1e-11)


@pytest.mark.parametrize("initial_damage", [0.0, 0.2])
def test_analytic_unseeded_matches_power_seeded_at2_fista(
    make_single_pff_bridge,
    initial_damage: float,
) -> None:
    """Analytic Lipschitz from the unseeded state reaches the power-iteration (seeded) solution."""
    from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig
    from tifft.Sim_managers.factories.solver_factory import SolverFactory
    from tifft.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver
    from tisolvers.utils.layout import Layout

    dims = (3, 3, 3)
    spacing = (0.25, 0.40, 0.89)

    def solve(mode: str, *, seed_power: bool) -> tuple[np.ndarray, dict]:
        bridge = make_single_pff_bridge(
            dims=dims,
            spacing=spacing,
            damage_enabled=True,
            irreversibility_via_bounds=True,
        )
        bridge.sim_data.damage.fill(initial_damage)
        bridge.sim_data.History.fill(4.0)
        bridge.snapshot_damage_prev_for_load_step()
        state = bridge.pff_state_provider(0)

        cfg = DamageSolverConfig(
            max_stagger=1,
            stagger_tol=1e-9,
            phi_solver=PhiSolverConfig(
                type="fista",
                rtol=1e-9,
                maxiter=1000,
                preconditioner="none",
                lipschitz_mode=mode,
            ),
        )
        layout = Layout(ndim=3, dims=dims, kind="scalar")
        bundle = SolverFactory.build_damage(cfg.phi_solver, layout=layout, dtype=ti.f64)
        bundle.solver.finalize()
        pff = PFFSubSolver(bundle, cfg)
        pff.set_operator_builder(bridge.pff_operator_builder)
        pff.set_rhs_builder(bridge.pff_rhs_builder)
        if mode == "analytic":
            pff.set_lipschitz_provider(bridge.pff_lipschitz_provider)
        if seed_power:
            bridge.enforce_phi_floor_for_fista_call()

        diagnostics = pff.solve(**state)
        return state["phi"].to_numpy(), diagnostics

    power_phi, power_diag = solve("power", seed_power=True)
    analytic_phi, analytic_diag = solve("analytic", seed_power=False)

    assert power_diag["solver_converged"]
    assert analytic_diag["solver_converged"]
    assert power_diag["solve_kwargs"]["lipschitz"] is None
    assert analytic_diag["solve_kwargs"]["lipschitz"] > 0.0
    assert np.allclose(analytic_phi, power_phi, rtol=1e-8, atol=1e-9)

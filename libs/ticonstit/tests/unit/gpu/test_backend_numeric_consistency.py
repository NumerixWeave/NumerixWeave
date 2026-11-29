"""Constitutive primitives give the same results on every available Taichi backend (CPU, CUDA, Vulkan)."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# Eigen-decomposition tolerance across backends.
EIG_RTOL = 1e-8
EIG_ATOL = 1e-10


def get_available_backends():
    """Detect available Taichi backends."""
    backends = []

    # CPU always available
    backends.append(("cpu", ti.cpu))

    # Test CUDA availability using lightweight availability query
    try:
        cuda_mod = getattr(ti, "cuda", None)
        is_available = getattr(cuda_mod, "is_available", None)
        if callable(is_available) and is_available():
            backends.append(("cuda", ti.cuda))
    except Exception:
        # If CUDA availability check fails, simply do not add the backend
        pass

    # Test Vulkan availability using lightweight availability query
    try:
        vulkan_mod = getattr(ti, "vulkan", None)
        is_available = getattr(vulkan_mod, "is_available", None)
        if callable(is_available) and is_available():
            backends.append(("vulkan", ti.vulkan))
    except Exception:
        # If Vulkan availability check fails, simply do not add the backend
        pass

    return backends


AVAILABLE_BACKENDS = get_available_backends()
BACKEND_NAMES = [b[0] for b in AVAILABLE_BACKENDS]


@pytest.fixture(params=AVAILABLE_BACKENDS, ids=BACKEND_NAMES)
def backend(request):
    """Parametrized fixture for testing multiple backends."""
    name, arch = request.param
    gc.collect()
    ti.reset()
    ti.init(arch=arch, default_fp=ti.f64, **_TI_CACHE)
    yield {"name": name, "arch": arch}
    gc.collect()
    ti.reset()


_SYM_MATRICES = {
    "general": [[100.0, 20.0, 10.0], [20.0, 80.0, 15.0], [10.0, 15.0, 60.0]],
    "hydrostatic": [[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 100.0]],
}


@pytest.mark.parametrize("case", sorted(_SYM_MATRICES))
def test_sym_eig_matches_numpy(backend, case):
    """Principal values of a stress-like symmetric matrix, incl. the fully degenerate case."""
    A_np = np.array(_SYM_MATRICES[case], dtype=np.float64)

    @ti.kernel
    def eig_test(A: ti.types.matrix(3, 3, ti.f64)) -> ti.types.vector(3, ti.f64):
        eigenvalues, _ = ti.sym_eig(A)
        return eigenvalues

    np.testing.assert_allclose(
        np.sort(eig_test(ti.Matrix(_SYM_MATRICES[case], ti.f64)).to_numpy()),
        np.sort(np.linalg.eigvalsh(A_np)),
        rtol=EIG_RTOL,
        atol=EIG_ATOL,
        err_msg=f"Eigenvalue error on {backend['name']}",
    )


class TestConstitutiveLawConsistency:
    """Test constitutive law computations across backends."""

    def test_johnson_cook_hardening(self, backend):
        """Test Johnson-Cook hardening across backends."""
        from ticonstit.Stress_models.PlasticityModels import JohnsonCook

        params = {
            "A": 90e6,
            "B": 292e6,
            "n": 0.31,
            "C": 0.025,
            "edot0": 1.0,
            "m": 1.09,
            "T_ref": 298.0,
            "T_melt": 1356.0,
        }
        jc = JohnsonCook(params)

        @ti.kernel
        def jc_test() -> ti.types.vector(3, ti.f64):
            R = jc.get_R(0.1)
            H = jc.get_H(100.0)
            Q = jc.get_Q(500.0)
            return ti.Vector([R, H, Q])

        result = jc_test()

        # All values should be finite and positive
        for i in range(3):
            assert np.isfinite(result[i]), f"JC result {i} not finite on {backend['name']}"
            assert result[i] > 0, f"JC result {i} not positive on {backend['name']}"

    def test_eos_pressure(self, backend):
        """Test EOS pressure computation across backends."""
        from ticonstit.EOS.EOS_functions import EOS_functions

        params = {
            "rho0": 8930.0,
            "C0": 3940.0,
            "S1": 1.489,
            "S2": 0.0,
            "S3": 0.0,
            "Gamma0": 2.02,
            "a": 0.0,
            "PSH": 0.0,
        }
        eos = EOS_functions(params, eos_type="Gruneisen")

        @ti.kernel
        def eos_test() -> ti.types.vector(3, ti.f64):
            p1 = eos.get_pressure(0.0, 0.0)
            p2 = eos.get_pressure(0.1, 0.0)
            p3 = eos.get_pressure(0.1, 1e6)
            return ti.Vector([p1, p2, p3])

        result = eos_test()

        # Verify physically reasonable values
        assert abs(result[0]) < 1e6, f"Zero-state pressure too high on {backend['name']}"
        assert result[1] > 0, f"Compression pressure not positive on {backend['name']}"
        assert result[2] > result[1], (
            f"Internal energy didn't increase pressure on {backend['name']}"
        )

    def test_phase_field_degradation(self, backend):
        """Test phase-field degradation function across backends."""
        from ticonstit.PFF.decomposition_adapter import SPALL
        from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
        from ticonstit.PFF.UniPF_Frac import UniPF_Frac

        params = {
            "Gc": 2700.0,
            "ell": 0.01,
            "kappa": 1e-6,
            "xi": 1.0,
            "m": 2.0,
            "a1": 1.0,
            "a2": 0.0,
            "a3": 0.0,
            "eta_d": 0.0,
        }
        se_decomp = StrainEnergyDecomposition(Use_Is=True, ti_type=ti.f64)
        spall_adapter = SPALL(se_decomp)
        pf = UniPF_Frac(params, spall_adapter, drive_mode="plus")

        @ti.kernel
        def pf_test() -> ti.types.vector(4, ti.f64):
            omega_0 = pf.omega(0.0)
            omega_half = pf.omega(0.5)
            omega_1 = pf.omega(1.0)
            deg_half = pf.degradation(0.5)
            return ti.Vector([omega_0, omega_half, omega_1, deg_half])

        result = pf_test()

        # Check degradation bounds
        assert abs(result[0] - 1.0) < 1e-10, f"omega(0) != 1 on {backend['name']}"
        assert result[1] < 1.0, f"omega(0.5) >= 1 on {backend['name']}"
        assert result[2] < 1e-6, f"omega(1) too high on {backend['name']}"
        assert result[3] > 0, f"degradation(0.5) not positive on {backend['name']}"

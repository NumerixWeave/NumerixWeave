"""Phase-field solver path on SimData: PF copy methods, the homogeneous PF LHS
FFT/Laplacian pipeline, the PF preconditioner and the ``A_avg`` history mean.
"""

import numpy as np
import taichi as ti
import torch

from tifft.domains import MaterialDomainManager
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.SimManager.SimData import SimData

# ---------------------------------------------------------------------------
# Shared helpers — SimData built through the (domain_manager + materials) contract.
# ---------------------------------------------------------------------------

_DIMS = (4, 4, 4)
_NDIM = 3
_NPHASES = 1
_DX = 1.0 / _DIMS[0]
_STEPS = 1


def _build_manager_and_materials() -> tuple[MaterialDomainManager, dict]:
    cfgs = [
        MaterialConfig(
            id=0,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=10.0, G=4.0),
        )
    ]
    phases = np.zeros(_DIMS, dtype=np.int32)
    mgr = MaterialDomainManager(phases=phases, materials=cfgs)
    mgr.build_domains()
    mgr.build_pff_dof_map()
    mgr.build_plastic_dof_map()
    materials = MaterialFactory.create(cfgs, ti_type=ti.f64)
    return mgr, materials


def _make_simdata(solver: str = "Basic") -> SimData:
    gops = GOps(_DIMS, _NPHASES, _DX, freq="Standard", ndim=_NDIM, default_fp=ti.f64)
    mgr, materials = _build_manager_and_materials()
    return SimData(
        steps=_STEPS,
        dx=_DX,
        ndim=_NDIM,
        dims=_DIMS,
        Solver=solver,
        domain_manager=mgr,
        materials=materials,
        GOps=gops,
        output_folder="/tmp/tifft_test_output_pf_solver_path",
        sim_name="pf_solver_path",
        delete_files=True,
        default_fp=ti.f64,
    )


# ---------------------------------------------------------------------------


class TestPFCopyMethods:
    """Scalar <-> matrix-component copy methods used by the PF LHS operators."""

    def test_copy_scalar_matrix_roundtrip(self):
        """copy_scalar_to_matrix_component followed by copy_matrix_component_to_scalar
        recovers a random scalar field exactly (max error < 1e-14).
        """
        sd = _make_simdata("Basic")

        rng = np.random.default_rng(42)
        original = rng.random(_DIMS)

        # Local scalar ndarrays (SimData carries no scalar scratch buffers)
        src_scalar = ti.ndarray(dtype=ti.f64, shape=_DIMS)
        dst_scalar = ti.ndarray(dtype=ti.f64, shape=_DIMS)
        src_scalar.from_numpy(original)
        dst_scalar.fill(0.0)

        # Forward copy: scalar -> matrix component (0,0)
        sd.copy_scalar_to_matrix_component(src_scalar, sd.res1, 0, 0)
        ti.sync()

        # Reverse copy: matrix component (0,0) -> scalar (dst_scalar)
        sd.copy_matrix_component_to_scalar(sd.res1, dst_scalar, 0, 0)
        ti.sync()

        recovered = dst_scalar.to_numpy()
        max_err = np.max(np.abs(original - recovered))
        assert max_err < 1e-14, (
            f"Round-trip copy error {max_err:.3e} exceeds 1e-14. Data was not preserved exactly."
        )


class TestPFLHSHomPipeline:
    """The FFT / Laplacian / IFFT steps of PF_LHS_Hom."""

    def test_pf_lhs_hom_nonzero_impulse(self):
        """A single-voxel impulse (d[0,0,0]=1) gives a nonzero Laplacian.

        Guards against the FFT output at (0,0) being overwritten by stale
        scalar scratch data after the transform, which a zero input would mask.
        """
        sd = _make_simdata("Basic")
        sd.GOps.fill_Xi_complex(sd.Xis, sd.Xis_imag)
        ti.sync()

        # Nonzero impulse input
        x = ti.field(dtype=ti.f64, shape=_DIMS)
        x.fill(0.0)
        x[0, 0, 0] = 1.0

        # Execute steps 1-4 of PF_LHS_Hom (skip step 5: Make_LHS_pf)
        sd.Copy_PF(x, sd.res1, sd.res2)
        ti.sync()
        sd.fft.fft3d(sd.res1, sd.res2, component=(0, 0))
        sd.Apply_lap(sd.res1, sd.res2)
        ti.sync()
        sd.fft.fft3d(sd.res1, sd.res2, inverse=1, component=(0, 0))
        ti.sync()

        result = sd.res1.cpu().numpy()[:, :, :, 0, 0]
        max_val = np.max(np.abs(result))
        assert max_val > 0.1, (
            f"Laplacian of nonzero impulse should be nonzero, got max|result|={max_val:.6e}. "
            f"This indicates the FFT result was overwritten by stale scalar buffers."
        )


class TestPFPreconditionerZeroGuard:
    """``Apply_PF_precond_op`` stays finite when its coefficients vanish."""

    def test_pf_precond_zero_guard(self):
        """With A_avg=0 and G_over_L=0 (precon=0 at DC) the output is finite and
        equals 1.0/self.safety.
        """
        sd = _make_simdata("Basic")

        # Force all preconditioner coefficients to zero → precon=0 without zero-guard
        sd.A_avg[None] = 0.0
        sd.G_over_L[None] = 0.0
        sd.G_times_L[None] = 0.0

        # Fill res1 with 1.0 in the (0,0) component; res2 stays 0
        sd.res1[..., 0, 0] = 1.0
        sd.res2.zero_()
        ti.sync()

        sd.Apply_PF_precond_op(sd.res1, sd.res2)
        ti.sync()

        # Extract the (0,0) component back to check
        result = sd.res1.cpu().numpy()[..., 0, 0]

        assert np.all(np.isfinite(result)), (
            f"NaN or Inf found in Apply_PF_precond_op output with zero coefficients. "
            f"num_non_finite={np.sum(~np.isfinite(result))}"
        )
        expected = 1.0 / sd.safety
        assert np.allclose(result, expected, rtol=1e-10), (
            f"Expected result=1/safety={expected:.6g}, got min={result.min():.6g} max={result.max():.6g}"
        )

    def test_pf_precond_finite_all_points(self):
        """For A_avg = G_over_L = G_times_L = 1.0 every frequency point is finite."""
        sd = _make_simdata("Basic")

        # Set typical non-zero preconditioner coefficients
        sd.A_avg[None] = 1.0
        sd.G_over_L[None] = 1.0
        sd.G_times_L[None] = 1.0

        # Fill res1 (0,0) with random data and res2 (0,0) with separate random data
        rng = np.random.default_rng(7)
        data1 = rng.random(_DIMS)
        data2 = rng.random(_DIMS)

        sd.res1[..., 0, 0] = torch.from_numpy(data1)
        sd.res2[..., 0, 0] = torch.from_numpy(data2)
        ti.sync()

        sd.Apply_PF_precond_op(sd.res1, sd.res2)
        ti.sync()

        # Extract (0,0) components from both outputs
        out1 = sd.res1.cpu().numpy()[..., 0, 0]
        out2 = sd.res2.cpu().numpy()[..., 0, 0]

        assert np.all(np.isfinite(out1)), (
            f"NaN or Inf in res1 output: num_non_finite={np.sum(~np.isfinite(out1))}"
        )
        assert np.all(np.isfinite(out2)), (
            f"NaN or Inf in res2 output: num_non_finite={np.sum(~np.isfinite(out2))}"
        )

    def test_pf_precond_with_uniform_symbol_divides_by_it(self):
        """G_times_L = 0 makes the symbol 2*A_avg + G_over_L = 3 everywhere: output = input / 3."""
        sd = _make_simdata("Basic")
        sd.A_avg[None] = 1.0
        sd.G_over_L[None] = 1.0
        sd.G_times_L[None] = 0.0
        data = np.random.default_rng(99).random(_DIMS)
        sd.res1[..., 0, 0] = torch.from_numpy(data)
        sd.res2.zero_()
        ti.sync()

        sd.Apply_PF_precond_op(sd.res1, sd.res2)
        ti.sync()

        np.testing.assert_allclose(sd.res1.cpu().numpy()[..., 0, 0], data / 3.0, rtol=1e-10)


def test_get_a_avg_is_the_lattice_mean_of_history(tmp_path):
    """A single spall material covers every voxel, so ``A_avg`` equals a uniform History value."""
    cfgs = [
        MaterialConfig(
            id=0,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=10.0, G=4.0),
            PF_model=PFModelParams(
                pf_type="spall", params=PFParams(Gc=1.0, ell=0.5, xi=1.0, a1=1.0, a2=0.0)
            ),
        )
    ]
    mgr = MaterialDomainManager(phases=np.zeros(_DIMS, dtype=np.int32), materials=cfgs)
    mgr.build_domains()
    mgr.build_pff_dof_map()
    mgr.build_plastic_dof_map()
    sd = SimData(
        steps=_STEPS,
        dx=_DX,
        ndim=_NDIM,
        dims=_DIMS,
        Solver="Basic",
        domain_manager=mgr,
        materials=MaterialFactory.create(cfgs, ti_type=ti.f64),
        GOps=GOps(_DIMS, 1, _DX, freq="Standard", ndim=_NDIM, default_fp=ti.f64),
        output_folder=str(tmp_path),
        sim_name="history_average",
        delete_files=True,
        default_fp=ti.f64,
    )
    assert mgr.pff_dof_map.ndof == int(np.prod(_DIMS))

    @ti.kernel
    def fill_history(val: ti.f64):
        for I in ti.grouped(sd.History):
            sd.History[I] = val

    fill_history(3.5)
    sd.get_A_avg()
    assert abs(sd.A_avg[None] - 3.5) < 1e-12

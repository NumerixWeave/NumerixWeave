"""Homogeneous anisotropic Green preconditioner for the displacement J-FFT operator.

Inverts ``K_0 = D^T C_0 D`` mode by mode: ``Q_ik(q) = conj(D_j) C0_ijkl D_l``, apply ``Q^-1``,
zero mode set to 0 (fixes rigid translation). For ``DisplacementElasticJFFT`` layouts only.
"""

import math
import time

import numpy as np
import taichi as ti
import torch

from tifft.Operators.DisplacementElastic import (
    _copy_ndarray_to_vector_field,
    _copy_vector_field_to_ndarray,
    _torch_sync,
    pattern2_to_mandel,
    pattern2_to_tensor4,
)
from tisolvers.linear.base import PreconditionerBase


def _validate_vector_layout(layout, dims) -> None:
    if layout.kind != "vector" or int(layout.vec_dim) != 3:
        raise ValueError(
            "homogeneous elastic Green preconditioning requires Layout(kind='vector', vec_dim=3)"
        )
    if tuple(int(v) for v in layout.dims) != tuple(int(v) for v in dims):
        raise ValueError(f"layout dims {layout.dims} != operator dims {dims}")


def _complex_dtype(real_dtype: torch.dtype) -> torch.dtype:
    return torch.complex64 if real_dtype == torch.float32 else torch.complex128


def checked_reference_stiffness(C_ref_p2) -> tuple[np.ndarray, np.ndarray]:
    """The Pattern-2 reference as an array, and its Mandel eigenvalues in ascending order.

    Raises:
        ValueError: it is not a finite, Mandel-symmetric and positive definite 6x6 matrix.
    """
    C = np.asarray(C_ref_p2, dtype=np.float64)
    if C.shape != (6, 6) or not np.all(np.isfinite(C)):
        raise ValueError("C_ref_p2 must be a finite 6x6 matrix")

    Cm = pattern2_to_mandel(C)
    sym_defect = np.linalg.norm(Cm - Cm.T) / max(np.linalg.norm(Cm), 1.0)
    if sym_defect > 1.0e-10:
        raise ValueError(
            f"reference stiffness is not Mandel-symmetric (relative defect {sym_defect:.3e})"
        )
    eig = np.linalg.eigvalsh(0.5 * (Cm + Cm.T))
    if not float(eig[0]) > 0.0:
        raise ValueError(f"reference stiffness is not SPD; minimum Mandel eigenvalue={eig[0]:.6e}")
    return C, eig


def invert_homogeneous_symbol(
    green_hat: torch.Tensor, D: torch.Tensor, C: np.ndarray, *, relative_regularization: float
) -> tuple[int, int, float]:
    """Fill ``green_hat`` with ``(conj(D_j) C_ijkl D_l)^-1`` per mode, 0 where ``D`` vanishes.

    The modes can be stored in any order and be any part of the lattice.

    Args:
        green_hat: complex ``(*modes, 3, 3)``, overwritten.
        D: the derivative symbol, complex ``(*modes, 3)``.
        C: the Pattern-2 reference stiffness.
        relative_regularization: added to the diagonal, relative to a third of the trace.

    Returns:
        The number of modes inverted, how many of them needed the pseudoinverse, and the largest
        relative Hermitian defect before it was removed.
    """
    device = green_hat.device
    real_dtype = green_hat.real.dtype
    C4 = torch.as_tensor(pattern2_to_tensor4(C), dtype=real_dtype, device=device).to(
        green_hat.dtype
    )

    # setup-only einsum
    Q = torch.einsum("...j,ijkl,...l->...ik", D.conj(), C4, D)
    Q = 0.5 * (Q + Q.conj().transpose(-1, -2))

    q_norm = D.abs().square().sum(dim=-1)
    active = q_norm > (100.0 * torch.finfo(real_dtype).eps)
    green_hat.zero_()

    if relative_regularization > 0.0:
        trace_scale = Q.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1) / 3.0
        reg = relative_regularization * torch.clamp(trace_scale, min=0.0)
        eye = torch.eye(3, dtype=green_hat.dtype, device=device)
        Q = Q + reg[..., None, None] * eye

    active_flat = active.reshape(-1)
    Q_active = Q.reshape(-1, 3, 3)[active_flat]

    inv, info = torch.linalg.inv_ex(Q_active, check_errors=False)
    bad = info != 0
    n_bad = int(bad.sum().item())
    if n_bad:
        # pinv only on failed modes (exactly, only DC is singular and it is masked)
        inv[bad] = torch.linalg.pinv(
            Q_active[bad],
            rtol=max(relative_regularization, 100.0 * torch.finfo(real_dtype).eps),
            hermitian=True,
        )
    green_hat.reshape(-1, 3, 3)[active_flat] = inv

    # PCG needs a Hermitian inverse: enforce it, record the defect
    denom = torch.clamp(torch.linalg.matrix_norm(green_hat), min=1.0)
    defect = torch.linalg.matrix_norm(green_hat - green_hat.conj().transpose(-1, -2)) / denom
    green_hat.copy_(0.5 * (green_hat + green_hat.conj().transpose(-1, -2)))

    if not bool(torch.isfinite(green_hat.real).all().item()) or not bool(
        torch.isfinite(green_hat.imag).all().item()
    ):
        raise RuntimeError("reference Green symbol contains NaN/Inf")
    return int(active.sum().item()), n_bad, float(defect.max().item())


@ti.data_oriented
class HomogeneousElasticGreenPreconditioner(PreconditionerBase):
    """FFT inverse of a homogeneous anisotropic displacement operator.

    ``C_ref_p2`` (Pattern-2) defaults to the mean intact stiffness; ``relative_regularization``
    is a round-off guard relative to ``trace(Q)/3``, never applied to the physical operator.
    """

    def __init__(
        self,
        layout,
        operator,
        C_ref_p2=None,
        relative_regularization=1.0e-12,
    ):
        _validate_vector_layout(layout, operator.dims)
        self.layout = layout
        self.operator = operator
        self.dims = tuple(operator.dims)
        self.device = operator.device
        self.default_fp = operator.dtype
        self.real_dtype = operator.torch_dtype
        self.complex_dtype = _complex_dtype(self.real_dtype)
        self.fft = operator.fft
        self.relative_regularization = float(relative_regularization)
        if not math.isfinite(self.relative_regularization) or self.relative_regularization < 0:
            raise ValueError("relative_regularization must be finite and non-negative")

        self._in = torch.zeros((*self.dims, 3), dtype=self.real_dtype, device=self.device)
        self._out = torch.zeros_like(self._in)
        self._fft_real = torch.zeros_like(self._in)
        self._fft_imag = torch.zeros_like(self._in)
        self.green_hat = torch.empty(
            (*self.dims, 3, 3), dtype=self.complex_dtype, device=self.device
        )
        self.reference_p2 = np.zeros((6, 6), dtype=np.float64)

        self.apply_calls = 0
        self.field_apply_calls = 0
        self._field_fft_projector = None
        self._field_symbol_tree = None
        self.rebuilds = 0
        self.setup_seconds = 0.0
        self.active_modes = 0
        self.failed_inverse_modes = 0
        self.max_hermitian_defect = float("nan")
        self.reference_mandel_eig_min = float("nan")
        self.reference_mandel_eig_max = float("nan")

        if C_ref_p2 is None:
            C_ref_p2 = operator.mean_stiffness(damaged=False)
        self.rebuild(C_ref_p2)

    @classmethod
    def from_operator(
        cls,
        layout,
        operator,
        reference_mode="intact_mean",
        C_ref_p2=None,
        relative_regularization=1.0e-12,
    ):
        """Build from an operator; ``reference_mode`` ('intact_mean' or 'damaged_mean' of g C) applies when ``C_ref_p2`` is None."""
        if C_ref_p2 is None:
            if reference_mode == "intact_mean":
                C_ref_p2 = operator.mean_stiffness(damaged=False)
            elif reference_mode == "damaged_mean":
                C_ref_p2 = operator.mean_stiffness(damaged=True)
            else:
                raise ValueError(
                    f"unknown reference_mode {reference_mode!r}; expected "
                    "'intact_mean' or 'damaged_mean'"
                )
        return cls(
            layout=layout,
            operator=operator,
            C_ref_p2=C_ref_p2,
            relative_regularization=relative_regularization,
        )

    def rebuild(self, C_ref_p2) -> None:
        """Recompute the Fourier inverse for a new constant reference tensor."""
        t0 = time.perf_counter()
        C, eig = checked_reference_stiffness(C_ref_p2)
        self.reference_mandel_eig_min = float(eig[0])
        self.reference_mandel_eig_max = float(eig[-1])
        self.reference_p2[...] = C

        D = self.operator.derivative_symbol().to(self.complex_dtype)
        self.active_modes, self.failed_inverse_modes, self.max_hermitian_defect = (
            invert_homogeneous_symbol(
                self.green_hat, D, C, relative_regularization=self.relative_regularization
            )
        )

        _torch_sync(self.green_hat.real)
        if self._field_symbol_tree is not None:
            self._upload_field_symbol()
        self.rebuilds += 1
        self.setup_seconds += time.perf_counter() - t0

    @ti.kernel
    def _copy_packed_symbol(
        self,
        real: ti.types.ndarray(element_dim=2),
        imag: ti.types.ndarray(element_dim=2),
    ):
        for I in ti.grouped(self._field_symbol_real):
            self._field_symbol_real[I] = real[I]
            self._field_symbol_imag[I] = imag[I]

    def _upload_field_symbol(self):
        real, imag = self.green_hat.real.contiguous(), self.green_hat.imag.contiguous()
        _torch_sync(real)
        self._copy_packed_symbol(real, imag)
        ti.sync()

    def enable_field_fft(self):
        """Keep symbol assembly and legacy tensor API; use fields for solver applications."""
        from tifft.Math.cufft_fields import MechanicalFieldProjector

        if (
            self.device.type != "cuda"
            or self.real_dtype not in (torch.float32, torch.float64)
            or ti.lang.impl.current_cfg().arch != ti.cuda
        ):
            raise ValueError("Field-native JFFT Green requires CUDA with FP32 or FP64")
        if self._field_fft_projector is not None:
            return
        self._field_symbol_real = ti.Matrix.field(3, 3, self.default_fp)
        self._field_symbol_imag = ti.Matrix.field(3, 3, self.default_fp)
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, (*self.dims[:2], self.dims[2] // 2 + 1)).place(
            self._field_symbol_real, self._field_symbol_imag
        )
        self._field_symbol_tree = builder.finalize()
        try:
            self._upload_field_symbol()
            self._field_fft_projector = MechanicalFieldProjector(self, vector_green=True)
        except BaseException:
            self.close_field_fft()
            raise

    def close_field_fft(self):
        if self._field_fft_projector is not None:
            self._field_fft_projector.close()
            self._field_fft_projector = None
        if self._field_symbol_tree is not None:
            self._field_symbol_tree.destroy()
            self._field_symbol_tree = None

    @torch.no_grad()
    def apply_tensor(self, out: torch.Tensor, rhs: torch.Tensor) -> None:
        """Apply the homogeneous inverse to a torch displacement tensor."""
        expected = (*self.dims, 3)
        if tuple(rhs.shape) != expected or tuple(out.shape) != expected:
            raise ValueError(f"expected torch tensors with shape {expected}")

        self._fft_real.copy_(rhs)
        self._fft_imag.zero_()
        self.fft.fft_tensor(self._fft_real, self._fft_imag)
        rhs_hat = torch.complex(self._fft_real, self._fft_imag)
        out_hat = torch.einsum("...ij,...j->...i", self.green_hat, rhs_hat)
        self._fft_real.copy_(out_hat.real)
        self._fft_imag.copy_(out_hat.imag)
        self.fft.ifft_tensor(self._fft_real, self._fft_imag)
        out.copy_(self._fft_real)
        out.sub_(out.mean(dim=(0, 1, 2), keepdim=True))
        self.apply_calls += 1

    def apply(self, z, r) -> None:
        """PreconditionerBase surface: ``z = K_0^+ r``."""
        if self._field_fft_projector is not None:
            self._field_fft_projector.apply_vector_green(
                z, r, self._field_symbol_real, self._field_symbol_imag
            )
            self.apply_calls += 1
            self.field_apply_calls += 1
            return
        _copy_vector_field_to_ndarray(self._in, r)
        ti.sync()
        with torch.no_grad():
            self.apply_tensor(self._out, self._in)
        _torch_sync(self._out)
        _copy_ndarray_to_vector_field(z, self._out)
        ti.sync()

    def assemble(self) -> None:
        """No-op: the reference Green symbol is constant until ``rebuild``."""
        return None

    def apply_and_rz(self, z, r, out_rz) -> bool:
        # The FFT action cannot be fused with tisolvers' Taichi reduction.
        return False

    def apply_metric(self, mz, x):
        raise NotImplementedError(
            "the inverse Green action does not expose the direct K0 metric; use PCG"
        )

    def has_metric(self) -> bool:
        return False

    def stats(self) -> dict:
        symbol_bytes = self.green_hat.numel() * self.green_hat.element_size()
        return {
            "kind": "homogeneous_anisotropic_green",
            "dims": list(self.dims),
            "device": str(self.device),
            "dtype": str(self.real_dtype),
            "rebuilds": int(self.rebuilds),
            "apply_calls": int(self.apply_calls),
            "setup_seconds": float(self.setup_seconds),
            "active_modes": int(self.active_modes),
            "failed_inverse_modes": int(self.failed_inverse_modes),
            "max_hermitian_defect_before_projection": self.max_hermitian_defect,
            "reference_mandel_eig_min": self.reference_mandel_eig_min,
            "reference_mandel_eig_max": self.reference_mandel_eig_max,
            "symbol_bytes": int(symbol_bytes),
            "zero_mode": "pseudoinverse fixed to zero",
        }


EpsHom = HomogeneousElasticGreenPreconditioner

__all__ = ["EpsHom", "HomogeneousElasticGreenPreconditioner"]

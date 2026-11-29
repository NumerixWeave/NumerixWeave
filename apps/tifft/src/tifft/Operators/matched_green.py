"""Matched-coordinate Green action ``G_H = D Q† D*`` on mechanical-discretization descriptors.

``Q = D* D = |D|^2 I`` per Fourier mode, pseudo-inverted on admitted modes. Invariants:
``G_H`` matches live ``Apply_Glocal`` to 1e-10 (f64); ``D (Q† D* H) = H`` on range(D);
for symmetric stress ``D* sigma = B* s``, so ``G_H sigma = D Q† R_u``.
"""

from typing import Any

import numpy as np
import taichi as ti
import torch

from tifft.Operators.GOps import GOps
from tifft.Operators.mechanical_discretization import (
    MechanicalDiscretization,
    _dump_to_numpy,
    _ingest_numpy,
    _require_device_field,
    _ten_shape,
    _vec_shape,
    titlecase_scheme,
)

INVARIANTS = (
    "G_H_equals_D_Qpinv_Dstar",
    "lift_reconstructs_admitted_compatible",
    "G_H_matches_live_Apply_Glocal",
    "G_H_sigma_equals_D_Qpinv_Ru",
    "not_symmetric_strain_projector",
)


class MatchedGreenOperator:
    """Device-resident ``D Q† D*`` wrapping a live ``MechanicalDiscretization``."""

    def __init__(self, disc: MechanicalDiscretization):
        self.disc = disc
        mag2 = (disc._D_hat_torch.real.square() + disc._D_hat_torch.imag.square()).sum(dim=-1)
        self._inv_q = torch.zeros(disc.dims, dtype=disc.torch_dtype, device=disc.device)
        admitted = ~disc._null_torch
        self._inv_q[admitted] = mag2[admitted].real.to(dtype=disc.torch_dtype).reciprocal()
        self._u_hat = torch.empty(
            _vec_shape(disc.dims), dtype=disc.complex_dtype, device=disc.device
        )
        self._work_u = torch.empty(
            _vec_shape(disc.dims), dtype=disc.torch_dtype, device=disc.device
        )

    def _require_vec(self, tensor: torch.Tensor, name: str) -> None:
        _require_device_field(
            tensor,
            device=self.disc.device,
            dtype=self.disc.torch_dtype,
            shape=_vec_shape(self.disc.dims),
            name=name,
            adapter="lift_numpy",
        )

    def _require_ten(self, tensor: torch.Tensor, name: str) -> None:
        _require_device_field(
            tensor,
            device=self.disc.device,
            dtype=self.disc.torch_dtype,
            shape=_ten_shape(self.disc.dims),
            name=name,
            adapter="apply_G_H_numpy",
        )

    @torch.no_grad()
    def apply_Q_pinv(self, out: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """``Q†`` on admitted modes; structural zero on derivative-null bins."""
        self._require_vec(u, "u")
        self._require_vec(out, "out")
        torch.fft.fftn(u, dim=(0, 1, 2), out=self._u_hat)
        self._u_hat.mul_(self._inv_q.to(dtype=self.disc.complex_dtype).unsqueeze(-1))
        self._u_hat[self.disc._null_torch] = 0
        torch.fft.ifftn(self._u_hat, dim=(0, 1, 2), out=self._u_hat)
        out.copy_(self._u_hat.real)
        return out

    @torch.no_grad()
    def lift(self, out_u: torch.Tensor, carrier: torch.Tensor) -> torch.Tensor:
        """``u = Q† D* H``; dropped incompatible content is never used as a restart anchor."""
        self._require_vec(out_u, "out_u")
        self._require_ten(carrier, "carrier")
        self.disc.gradient_adjoint(self._work_u, carrier)
        return self.apply_Q_pinv(out_u, self._work_u)

    @torch.no_grad()
    def apply_G_H(self, out: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        """``G_H T = D Q† D* T`` on the operator device."""
        self._require_ten(out, "out")
        self._require_ten(tensor, "tensor")
        self.lift(self._work_u, tensor)
        return self.disc.gradient(out, self._work_u)

    def apply_G_H_numpy(self, out: np.ndarray, tensor: np.ndarray) -> np.ndarray:
        """NumPy adapter (one host copy; not the production path)."""
        t_t = _ingest_numpy(
            tensor, self.disc.device, self.disc.torch_dtype, _ten_shape(self.disc.dims)
        )
        out_t = torch.empty(
            _ten_shape(self.disc.dims), dtype=self.disc.torch_dtype, device=self.disc.device
        )
        self.apply_G_H(out_t, t_t)
        _dump_to_numpy(out, out_t)
        return out

    def lift_numpy(self, out: np.ndarray, carrier: np.ndarray) -> np.ndarray:
        """NumPy adapter (one host copy; not the production path)."""
        h_t = _ingest_numpy(
            carrier, self.disc.device, self.disc.torch_dtype, _ten_shape(self.disc.dims)
        )
        out_t = torch.empty(
            _vec_shape(self.disc.dims), dtype=self.disc.torch_dtype, device=self.disc.device
        )
        self.lift(out_t, h_t)
        _dump_to_numpy(out, out_t)
        return out

    def certify_lift(self, u: np.ndarray) -> dict[str, Any]:
        """Reconstruction identity on a compatible carrier ``H = D u``."""
        u = np.asarray(u, dtype=np.float64)
        h = np.empty(_ten_shape(self.disc.dims), dtype=np.float64)
        self.disc.gradient_numpy(h, u)
        u_lift = np.empty_like(u)
        self.lift_numpy(u_lift, h)
        u_adm = np.empty_like(u)
        u_lift_adm = np.empty_like(u)
        self.disc.project_unknown_numpy(u_adm, u)
        self.disc.project_unknown_numpy(u_lift_adm, u_lift)
        h_rec = np.empty_like(h)
        self.disc.gradient_numpy(h_rec, u_lift)
        h_hat = np.fft.fftn(h, axes=(0, 1, 2))
        rec_hat = np.fft.fftn(h_rec, axes=(0, 1, 2))
        admitted = self.disc.admitted_mask
        adm_scale = float(np.linalg.norm(h_hat[admitted]))
        if adm_scale == 0.0:
            raise ValueError("declared admitted compatible-carrier scale is zero")
        null_residual = float(np.linalg.norm((h_hat - rec_hat)[self.disc.null_mask]))
        u_scale = max(float(np.linalg.norm(u_adm)), 1.0e-30)
        return {
            "admitted_reconstruction_relative_error": float(
                np.linalg.norm((h_hat - rec_hat)[admitted]) / adm_scale
            ),
            "admitted_scale": adm_scale,
            "null_mode_reconstruction_residual": null_residual,
            "lifted_unknown_relative_error": float(np.linalg.norm(u_lift_adm - u_adm) / u_scale),
        }

    def certify_projector(self, tensor: np.ndarray) -> dict[str, Any]:
        g1 = np.empty(_ten_shape(self.disc.dims), dtype=np.float64)
        g2 = np.empty_like(g1)
        self.apply_G_H_numpy(g1, tensor)
        self.apply_G_H_numpy(g2, g1)
        scale = max(float(np.linalg.norm(g1)), 1.0e-30)
        return {
            "idempotence_relative_error": float(np.linalg.norm(g2 - g1) / scale),
            "scale": scale,
        }


def live_apply_glocal(disc: MechanicalDiscretization, tensor: np.ndarray) -> np.ndarray:
    """Diagnostic real-space ``Apply_Glocal`` via live GOps (hats cross the host)."""
    tensor = np.asarray(tensor, dtype=np.float64)
    expected = _ten_shape(disc.dims)
    if tuple(tensor.shape) != expected:
        raise ValueError(f"tensor must have shape {expected}, got {tuple(tensor.shape)}")
    gops = GOps(
        disc.dims,
        nphases=1,
        dx=disc.spacing,
        freq=titlecase_scheme(disc.scheme),
        ndim=3,
        default_fp=ti.f64,
        nyquist=disc.nyquist_policy,
        formulation="small_strain",
    )
    hat = np.fft.fftn(tensor, axes=(0, 1, 2))
    t_real, t_imag = _apply_glocal_hat(gops, disc.dims, np.real(hat), np.imag(hat))
    out_hat = t_real.astype(np.complex128) + 1j * t_imag.astype(np.complex128)
    return np.real(np.fft.ifftn(out_hat, axes=(0, 1, 2)))


def _apply_glocal_hat(gops: GOps, dims, b_real_np, b_imag_np):
    xi_real = ti.Vector.field(4, dtype=ti.f64, shape=dims)
    xi_imag = ti.Vector.field(4, dtype=ti.f64, shape=dims)
    gops.fill_Xi_complex(xi_real, xi_imag)
    b_real = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    b_imag = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    t_real = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    t_imag = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)

    @ti.kernel
    def load(br: ti.types.ndarray(), bi: ti.types.ndarray()):
        for x, y, z in ti.ndrange(dims[0], dims[1], dims[2]):
            for i, j in ti.static(ti.ndrange(3, 3)):
                b_real[x, y, z][i, j] = br[x, y, z, i, j]
                b_imag[x, y, z][i, j] = bi[x, y, z, i, j]

    load(np.ascontiguousarray(b_real_np), np.ascontiguousarray(b_imag_np))

    @ti.kernel
    def apply():
        for I in ti.grouped(b_real):
            t_real[I], t_imag[I] = gops.Apply_Glocal(xi_real[I], xi_imag[I], b_real[I], b_imag[I])

    apply()
    return t_real.to_numpy(), t_imag.to_numpy()


@ti.kernel
def copy_vector_field_to_ndarray(dst: ti.types.ndarray(element_dim=1), src: ti.template()):
    for I in ti.grouped(src):
        dst[I] = src[I]


@ti.kernel
def copy_ndarray_to_vector_field(dst: ti.template(), src: ti.types.ndarray(element_dim=1)):
    for I in ti.grouped(dst):
        dst[I] = src[I]


@ti.kernel
def copy_matrix_field_to_ndarray(dst: ti.types.ndarray(element_dim=2), src: ti.template()):
    for I in ti.grouped(src):
        dst[I] = src[I]


@ti.kernel
def copy_ndarray_to_matrix_field(dst: ti.template(), src: ti.types.ndarray(element_dim=2)):
    for I in ti.grouped(dst):
        dst[I] = src[I]


def torch_sync(tensor: torch.Tensor) -> None:
    if tensor.device.type == "cuda":
        torch.cuda.synchronize(tensor.device)
    elif tensor.device.type == "mps":
        torch.mps.synchronize()

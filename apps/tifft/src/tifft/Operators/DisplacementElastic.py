"""Periodic small-strain displacement operator ``K_phi u = D^T [g(phi) C : sym(D u)]`` (J-FFT path).

``D`` is the first-order forward difference with its exact periodic adjoint; the local stencil
makes the exact Jacobi diagonal in ``PreCond.Eps_hom_damage`` possible. Linear elastic, 3-D
periodic, Torch-resident; tensorial Voigt ``[xx, yy, zz, xy, xz, yz]`` with Pattern-2 stiffness
(shear columns x2). Not a drop-in for ``SimData.Mech_LHS``: a different spatial discretization.
"""

import math
from typing import Any

import numpy as np
import taichi as ti
import torch

from tifft.Operators.mechanical_kinematics import (
    isotropic_pattern2,
    pattern1_to_pattern2,
    pattern2_to_mandel,
    pattern2_to_pattern1,
    pattern2_to_tensor4,
)


# Bridge kernels at module scope, no postponed annotations: Taichi inspects real annotation objects.
@ti.kernel
def _copy_vector_field_to_ndarray(dst: ti.types.ndarray(element_dim=1), src: ti.template()):
    for I in ti.grouped(src):
        dst[I] = src[I]


@ti.kernel
def _copy_ndarray_to_vector_field(dst: ti.template(), src: ti.types.ndarray(element_dim=1)):
    for I in ti.grouped(dst):
        dst[I] = src[I]


@ti.kernel
def _copy_ndarray_to_matrix_field(dst: ti.template(), src: ti.types.ndarray(element_dim=2)):
    for I in ti.grouped(dst):
        dst[I] = src[I]


@ti.kernel
def _fill_degradation_domain(
    idx_list: ti.template(),
    out: ti.types.ndarray(),
    sim_data: ti.template(),
    degradation: ti.template(),
):
    """Evaluate tifft's *actual* constitutive degradation for one domain."""
    for slot in range(idx_list.shape[0]):
        I = sim_data._unflatten(idx_list[slot])
        out[I] = degradation(sim_data._read_damage_at(I))


# Plain-Python annotation, independent of Taichi's public surface (lesson L210).
def _torch_dtype_from_ti(dtype: Any) -> torch.dtype:
    return torch.float32 if dtype == ti.f32 else torch.float64


def _unwrap_fft_backend(fft_backend: Any) -> Any:
    """Accept either FFTBackend wrapper or the concrete backend object."""
    return getattr(fft_backend, "backend_obj", fft_backend)


def _torch_sync(tensor: torch.Tensor) -> None:
    if tensor.device.type == "cuda":
        torch.cuda.synchronize(tensor.device)
    elif tensor.device.type == "mps":
        torch.mps.synchronize()


def _as_numpy_C6(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (6, 6):
        raise ValueError(f"expected stiffness shape (6, 6), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("stiffness contains NaN/Inf")
    return arr


def _elastic_pattern2(elastic: Any) -> np.ndarray:
    """Read a built ticonstit elastic law without re-deriving anisotropy."""
    if hasattr(elastic, "C_pattern2_np"):
        return _as_numpy_C6(elastic.C_pattern2_np)
    if hasattr(elastic, "C_tensor_np"):
        return pattern1_to_pattern2(_as_numpy_C6(elastic.C_tensor_np))
    if hasattr(elastic, "Lame") and hasattr(elastic, "mu"):
        return isotropic_pattern2(float(elastic.Lame), float(elastic.mu))
    raise TypeError(
        "linear-elastic J-FFT requires an elastic law exposing either "
        "C_pattern2_np, C_tensor_np, or (Lame, mu)"
    )


def build_stiffness_p2_from_sim_data(sim_data: Any) -> np.ndarray:
    """Assemble the live Pattern-2 ``C(x)`` field (pure laws; composite ``C_eff_p2``) in natural order."""
    dims = tuple(int(v) for v in sim_data.dims)
    n_vox = int(np.prod(dims))
    C_flat = np.empty((n_vox, 6, 6), dtype=np.float64)
    filled = np.zeros(n_vox, dtype=bool)

    for domain in sim_data.domain_manager.domains:
        idx = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int64).reshape(-1)
        kind = getattr(domain, "constitutive_kind", "standard")
        if kind in ("composite_pair", "composite_multiphase"):
            if getattr(domain, "composite_cohesive", None) is not None:
                # smeared-cohesive mechanics is the series condensation C_box(phi, contact), not g(phi) C_eff
                raise NotImplementedError(
                    f"domain mat_id={domain.mat_id} carries a smeared_cohesive record; "
                    "formulation='displacement_jfft' does not implement the "
                    "C_box(phi, contact) interface condensation. Use the "
                    "Green-operator formulation with this composite PF family."
                )
            data = getattr(domain, "composite_data", None)
            C_eff = getattr(data, "C_eff_p2", None) if data is not None else None
            if C_eff is None:
                raise ValueError(
                    f"domain mat_id={domain.mat_id} is {kind!r} but has no linear "
                    "C_eff_p2; the displacement J-FFT path is small-strain only"
                )
            values = np.asarray(C_eff.to_numpy(), dtype=np.float64).reshape(-1, 6, 6)
            if values.shape[0] != idx.size:
                raise RuntimeError(
                    f"domain mat_id={domain.mat_id}: C_eff slots={values.shape[0]} "
                    f"!= voxel_indices={idx.size}"
                )
            C_flat[idx] = values
        else:
            model = sim_data.materials.get(int(domain.mat_id))
            if model is None or not hasattr(model, "StressModel"):
                raise TypeError(f"standard domain mat_id={domain.mat_id} has no built StressModel")
            if bool(getattr(model, "requires_history", False)):
                raise ValueError(
                    f"mat_id={domain.mat_id} is history-dependent; the J-FFT fast "
                    "path accepts stateless linear elasticity only"
                )
            elastic = model.StressModel.elastic
            C_flat[idx] = _elastic_pattern2(elastic)
        filled[idx] = True

    if not np.all(filled):
        first = int(np.flatnonzero(~filled)[0])
        raise RuntimeError(f"stiffness assembly left flat voxel {first} unfilled")
    if not np.all(np.isfinite(C_flat)):
        raise ValueError("assembled stiffness field contains NaN/Inf")

    # SPD audit: every unique pure tensor plus a deterministic composite sample
    sample_count = min(512, n_vox)
    sample_idx = np.linspace(0, n_vox - 1, sample_count, dtype=np.int64)
    for flat in sample_idx:
        Cm = pattern2_to_mandel(C_flat[int(flat)])
        symmetry = np.linalg.norm(Cm - Cm.T) / max(np.linalg.norm(Cm), 1.0)
        if symmetry > 1e-9:
            raise ValueError(
                f"stiffness at flat voxel {int(flat)} is not Mandel-symmetric "
                f"(relative defect {symmetry:.3e})"
            )
        eig_min = float(np.linalg.eigvalsh(0.5 * (Cm + Cm.T))[0])
        if not eig_min > 0.0:
            raise ValueError(
                f"stiffness at flat voxel {int(flat)} is not SPD "
                f"(minimum Mandel eigenvalue {eig_min:.6e})"
            )
    return C_flat.reshape(*dims, 6, 6)


def forward_difference_symbols(
    dims, spacing, *, dtype: torch.dtype, device: Any = "cpu"
) -> list[torch.Tensor]:
    """``(exp(i q h) - 1) / h`` of each axis by global mode; the Nyquist bin is kept."""
    complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
    symbols = []
    for N, h in zip(dims, spacing, strict=True):
        q = 2.0 * math.pi * torch.fft.fftfreq(N, d=h, device=device, dtype=dtype)
        symbols.append((torch.exp(1j * q.to(complex_dtype) * h) - 1.0) / h)
    return symbols


@ti.data_oriented
class DisplacementElasticJFFT:
    """Matrix-free periodic ``D^T g C D`` operator on three displacement components.

    ``stiffness_p2`` has shape ``dims + (6, 6)``; ``damage_scale`` is the optional positive ``g(phi)``
    (default 1). ``fft_backend`` is kept only so Green preconditioners share device and convention.
    """

    def __init__(
        self,
        dims,
        spacing,
        stiffness_p2,
        fft_backend,
        dtype=ti.f64,
        damage_scale=None,
    ):
        self.dims = tuple(int(v) for v in dims)
        if len(self.dims) != 3 or any(v <= 1 for v in self.dims):
            raise ValueError(f"J-FFT requires a 3-D grid with dims > 1, got {self.dims}")
        self.spacing = tuple(float(v) for v in spacing)
        if len(self.spacing) != 3 or any((not math.isfinite(v)) or v <= 0 for v in self.spacing):
            raise ValueError(f"spacing must be three finite positive values, got {spacing!r}")

        self.dtype = dtype
        self.torch_dtype = _torch_dtype_from_ti(dtype)
        self.fft = _unwrap_fft_backend(fft_backend)
        device = getattr(self.fft, "device", None)
        if device is None:
            raise TypeError(
                "DisplacementElasticJFFT requires the PyTorch FFT backend (or an "
                "object exposing .device, fft_tensor, and ifft_tensor)"
            )
        if not callable(getattr(self.fft, "fft_tensor", None)) or not callable(
            getattr(self.fft, "ifft_tensor", None)
        ):
            raise TypeError("fft backend must expose fft_tensor/ifft_tensor")
        self.device = torch.device(device)

        C_np = np.asarray(stiffness_p2, dtype=np.float64)
        expected = (*self.dims, 6, 6)
        if C_np.shape != expected:
            raise ValueError(f"stiffness_p2 must have shape {expected}, got {C_np.shape}")
        if not np.all(np.isfinite(C_np)):
            raise ValueError("stiffness_p2 contains NaN/Inf")
        self.C_p2 = torch.as_tensor(C_np, dtype=self.torch_dtype, device=self.device).contiguous()
        self._n_vox = int(np.prod(self.dims))
        self._C_flat = self.C_p2.reshape(self._n_vox, 6, 6)

        shape_v = (*self.dims, 3)
        shape_s = (*self.dims, 6)
        self._u_in = torch.zeros(shape_v, dtype=self.torch_dtype, device=self.device)
        self._u_out = torch.zeros_like(self._u_in)
        self._eps = torch.zeros(shape_s, dtype=self.torch_dtype, device=self.device)
        self._eps_col = self._eps.reshape(self._n_vox, 6, 1)
        self._stress_col = torch.zeros_like(self._eps_col)
        self._stress = self._stress_col.reshape(*self.dims, 6)
        self._tmp_a = torch.empty(self.dims, dtype=self.torch_dtype, device=self.device)
        self._tmp_b = torch.empty_like(self._tmp_a)
        self._state_strain_matrix = torch.empty(
            (*self.dims, 3, 3), dtype=self.torch_dtype, device=self.device
        )
        self._state_stress_matrix = torch.empty_like(self._state_strain_matrix)

        if damage_scale is None:
            self.damage_scale = torch.ones(self.dims, dtype=self.torch_dtype, device=self.device)
        else:
            self.damage_scale = torch.empty(self.dims, dtype=self.torch_dtype, device=self.device)
            self.set_damage_scale(damage_scale)

        self.field_apply_calls = 0
        self._field_stencil = None
        self._tensor_damage_stale = False
        self.apply_calls = 0
        self.damage_refreshes = 0
        self.last_damage_min = float("nan")
        self.last_damage_max = float("nan")

    @classmethod
    def from_sim_data(cls, sim_data, fft_backend=None, dtype=None):
        """Construct from a live, fully attached small-strain ``SimData``."""
        if bool(getattr(sim_data, "finite_strain", False)):
            raise ValueError("DisplacementElasticJFFT is a small-strain operator")
        if bool(getattr(sim_data, "has_plastic_small_strain", False)):
            raise ValueError("DisplacementElasticJFFT does not accept plastic domains")
        if bool(getattr(sim_data, "has_orientation", False)):
            raise NotImplementedError(
                "DisplacementElasticJFFT currently expects stiffness tensors already "
                "expressed in the global frame; per-voxel R_palette/orient_id rotation "
                "must be materialized into C(x) before enabling this path"
            )
        if fft_backend is None:
            fft_backend = sim_data.fft
        if dtype is None:
            dtype = sim_data.default_fp
        freq = sim_data.GOps.Freq
        spacing = (
            float(getattr(freq, "dx", sim_data.dx)),
            float(getattr(freq, "dy", sim_data.dx)),
            float(getattr(freq, "dz", sim_data.dx)),
        )
        C = build_stiffness_p2_from_sim_data(sim_data)
        obj = cls(
            dims=tuple(sim_data.dims),
            spacing=spacing,
            stiffness_p2=C,
            fft_backend=fft_backend,
            dtype=dtype,
        )
        obj.refresh_damage_from_sim_data(sim_data)
        return obj

    def set_damage_scale(self, values) -> None:
        tensor = torch.as_tensor(values, dtype=self.torch_dtype, device=self.device)
        if tuple(tensor.shape) != self.dims:
            raise ValueError(f"damage scale must have shape {self.dims}, got {tuple(tensor.shape)}")
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError("damage scale contains NaN/Inf")
        minimum = float(tensor.min().item())
        if not minimum > 0.0:
            raise ValueError(f"damage scale must be strictly positive, min={minimum:.6e}")
        self.damage_scale.copy_(tensor)
        if getattr(self, "_field_stencil", None) is not None:
            _torch_sync(self.damage_scale)
            self._field_stencil.load_damage(self.damage_scale)
            self._tensor_damage_stale = False
        self.last_damage_min = minimum
        self.last_damage_max = float(tensor.max().item())

    def refresh_damage_from_sim_data(self, sim_data) -> None:
        """Refresh ``g(phi)`` through each domain's live degradation selector (not ``(1-phi)^2``)."""
        if tuple(int(v) for v in sim_data.dims) != self.dims:
            raise ValueError("SimData grid does not match this operator")
        for domain in sim_data.domain_manager.domains:
            kind = getattr(domain, "constitutive_kind", "standard")
            if kind in ("composite_pair", "composite_multiphase"):
                if getattr(domain, "composite_cohesive", None) is not None:
                    raise NotImplementedError(
                        f"domain mat_id={domain.mat_id} carries a smeared_cohesive record; "
                        "formulation='displacement_jfft' cannot express its "
                        "directional interface degradation as a scalar g(phi)."
                    )
                degradation = sim_data._composite_degradation_func(domain)
            else:
                model = sim_data.materials[int(domain.mat_id)]
                degradation = sim_data._select_degradation_func(model)
            if self._field_stencil is not None:
                self._field_stencil.fill_damage_domain(domain.voxel_indices, sim_data, degradation)
            else:
                _fill_degradation_domain(
                    domain.voxel_indices, self.damage_scale, sim_data, degradation
                )
        if self._field_stencil is not None:
            minimum, maximum = self._field_stencil.damage_bounds()
            self._tensor_damage_stale = True
        else:
            ti.sync()
            _torch_sync(self.damage_scale)
            minimum = float(self.damage_scale.min().item())
            maximum = float(self.damage_scale.max().item())
        if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum <= 0.0:
            raise RuntimeError(
                f"live degradation is not finite-positive (min={minimum}, max={maximum})"
            )
        self.last_damage_min = minimum
        self.last_damage_max = maximum
        self.damage_refreshes += 1

    def mean_stiffness(self, damaged=False) -> np.ndarray:
        """Arithmetic mean Pattern-2 stiffness, optionally weighted by ``g``."""
        if damaged:
            self._sync_tensor_damage()
            weighted = self.C_p2 * self.damage_scale[..., None, None]
            mean = weighted.mean(dim=(0, 1, 2))
        else:
            mean = self.C_p2.mean(dim=(0, 1, 2))
        return mean.detach().cpu().numpy().astype(np.float64, copy=False)

    def derivative_symbol(self) -> torch.Tensor:
        """Forward-difference symbol ``(exp(i q h)-1)/h`` in natural order; the Nyquist bin is kept."""
        symbols = forward_difference_symbols(
            self.dims, self.spacing, dtype=self.torch_dtype, device=self.device
        )
        Dx = symbols[0][:, None, None].expand(self.dims)
        Dy = symbols[1][None, :, None].expand(self.dims)
        Dz = symbols[2][None, None, :].expand(self.dims)
        return torch.stack((Dx, Dy, Dz), dim=-1).contiguous()

    def _forward_diff(self, out, field, axis: int) -> None:
        torch.sub(torch.roll(field, shifts=-1, dims=axis), field, out=out)
        out.div_(self.spacing[axis])

    def _adjoint_diff(self, out, field, axis: int) -> None:
        # D u = (u_{i+1}-u_i)/h  ->  D^T s = (s_{i-1}-s_i)/h
        torch.sub(torch.roll(field, shifts=1, dims=axis), field, out=out)
        out.div_(self.spacing[axis])

    def _compute_fluctuation_strain(self, u: torch.Tensor) -> torch.Tensor:
        if tuple(u.shape) != (*self.dims, 3):
            raise ValueError(f"u must have shape {(*self.dims, 3)}, got {tuple(u.shape)}")

        self._forward_diff(self._eps[..., 0], u[..., 0], 0)
        self._forward_diff(self._eps[..., 1], u[..., 1], 1)
        self._forward_diff(self._eps[..., 2], u[..., 2], 2)

        self._forward_diff(self._tmp_a, u[..., 0], 1)
        self._forward_diff(self._tmp_b, u[..., 1], 0)
        torch.add(self._tmp_a, self._tmp_b, out=self._eps[..., 3]).mul_(0.5)

        self._forward_diff(self._tmp_a, u[..., 0], 2)
        self._forward_diff(self._tmp_b, u[..., 2], 0)
        torch.add(self._tmp_a, self._tmp_b, out=self._eps[..., 4]).mul_(0.5)

        self._forward_diff(self._tmp_a, u[..., 1], 2)
        self._forward_diff(self._tmp_b, u[..., 2], 1)
        torch.add(self._tmp_a, self._tmp_b, out=self._eps[..., 5]).mul_(0.5)
        return self._eps

    def _stress_from_current_eps(self) -> torch.Tensor:
        self._sync_tensor_damage()
        torch.bmm(self._C_flat, self._eps_col, out=self._stress_col)
        self._stress.mul_(self.damage_scale[..., None])
        return self._stress

    def _adjoint_divergence(self, out: torch.Tensor, stress: torch.Tensor) -> None:
        if tuple(out.shape) != (*self.dims, 3):
            raise ValueError("output vector shape mismatch")
        out.zero_()

        # rows: D_x^T s_x. + D_y^T s_y. + D_z^T s_z.
        self._adjoint_diff(self._tmp_a, stress[..., 0], 0)
        out[..., 0].add_(self._tmp_a)
        self._adjoint_diff(self._tmp_a, stress[..., 3], 1)
        out[..., 0].add_(self._tmp_a)
        self._adjoint_diff(self._tmp_a, stress[..., 4], 2)
        out[..., 0].add_(self._tmp_a)

        self._adjoint_diff(self._tmp_a, stress[..., 3], 0)
        out[..., 1].add_(self._tmp_a)
        self._adjoint_diff(self._tmp_a, stress[..., 1], 1)
        out[..., 1].add_(self._tmp_a)
        self._adjoint_diff(self._tmp_a, stress[..., 5], 2)
        out[..., 1].add_(self._tmp_a)

        self._adjoint_diff(self._tmp_a, stress[..., 4], 0)
        out[..., 2].add_(self._tmp_a)
        self._adjoint_diff(self._tmp_a, stress[..., 5], 1)
        out[..., 2].add_(self._tmp_a)
        self._adjoint_diff(self._tmp_a, stress[..., 2], 2)
        out[..., 2].add_(self._tmp_a)

        # remove round-off DC drift (exact D^T has zero sum)
        out.sub_(out.mean(dim=(0, 1, 2), keepdim=True))

    @torch.no_grad()
    def apply_torch(self, out: torch.Tensor, u: torch.Tensor) -> None:
        """Compute ``out = K_phi u`` with no host round-trip."""
        self._compute_fluctuation_strain(u)
        self._stress_from_current_eps()
        self._adjoint_divergence(out, self._stress)
        self.apply_calls += 1

    def enable_field_stencil(self):
        from tifft.Operators.jfft_fields import JFFTFieldStencil

        if self.device.type != "cuda" or self.dtype not in (ti.f32, ti.f64):
            raise ValueError("Field-native JFFT stencil requires CUDA with FP32 or FP64")
        if self._field_stencil is None:
            self._field_stencil = JFFTFieldStencil(
                self.dims,
                self.spacing,
                self.C_p2.cpu().numpy(),
                self.damage_scale,
                dtype=self.dtype,
            )

    def _sync_tensor_damage(self):
        if self._tensor_damage_stale:
            self._field_stencil.copy_damage_to_tensor(self.damage_scale)
            ti.sync()
            self._tensor_damage_stale = False

    def close_field_stencil(self):
        if self._field_stencil is not None:
            self._sync_tensor_damage()
            self._field_stencil.close()
            self._field_stencil = None

    def apply(self, out_field, u_field) -> None:
        """tisolvers operator adapter ``apply(out, u)``."""
        if self._field_stencil is not None:
            self._field_stencil.apply(out_field, u_field)
            self.field_apply_calls += 1
            self.apply_calls += 1
            return
        _copy_vector_field_to_ndarray(self._u_in, u_field)
        ti.sync()
        with torch.no_grad():
            self.apply_torch(self._u_out, self._u_in)
        _torch_sync(self._u_out)
        _copy_ndarray_to_vector_field(out_field, self._u_out)
        ti.sync()

    @staticmethod
    def _macro_voigt(macro_strain) -> np.ndarray:
        E = np.asarray(macro_strain, dtype=np.float64)
        if E.shape != (3, 3):
            raise ValueError(f"macro strain must be 3x3, got {E.shape}")
        E = 0.5 * (E + E.T)
        return np.array([E[0, 0], E[1, 1], E[2, 2], E[0, 1], E[0, 2], E[1, 2]])

    @torch.no_grad()
    def rhs_from_macro_strain_torch(self, out: torch.Tensor, macro_strain) -> None:
        """Compute ``out = -D^T[g C : E_bar]``."""
        macro = torch.as_tensor(
            self._macro_voigt(macro_strain), dtype=self.torch_dtype, device=self.device
        )
        self._eps.copy_(macro)
        self._stress_from_current_eps()
        self._adjoint_divergence(out, self._stress)
        out.neg_()

    def rhs_from_macro_strain(self, out_field, macro_strain) -> None:
        if self._field_stencil is not None:
            self._field_stencil.rhs(out_field, self._macro_voigt(macro_strain))
            return
        with torch.no_grad():
            self.rhs_from_macro_strain_torch(self._u_out, macro_strain)
        _torch_sync(self._u_out)
        _copy_ndarray_to_vector_field(out_field, self._u_out)
        ti.sync()

    @staticmethod
    def _voigt_to_matrix(out: torch.Tensor, values: torch.Tensor) -> None:
        out[..., 0, 0] = values[..., 0]
        out[..., 1, 1] = values[..., 1]
        out[..., 2, 2] = values[..., 2]
        out[..., 0, 1] = values[..., 3]
        out[..., 1, 0] = values[..., 3]
        out[..., 0, 2] = values[..., 4]
        out[..., 2, 0] = values[..., 4]
        out[..., 1, 2] = values[..., 5]
        out[..., 2, 1] = values[..., 5]

    @torch.no_grad()
    def state_tensors(self, u: torch.Tensor, macro_strain):
        """Return live workspace views ``(strain, stress)``; overwritten by the next call."""
        macro = torch.as_tensor(
            self._macro_voigt(macro_strain), dtype=self.torch_dtype, device=self.device
        )
        self._compute_fluctuation_strain(u)
        self._eps.add_(macro)
        self._stress_from_current_eps()
        self._voigt_to_matrix(self._state_strain_matrix, self._eps)
        self._voigt_to_matrix(self._state_stress_matrix, self._stress)
        return self._state_strain_matrix, self._state_stress_matrix

    def commit_to_sim_data(self, sim_data, u_field, macro_strain) -> None:
        """Write ``SimData.strain/stress`` after a converged displacement solve (no plastic commit)."""
        if self._field_stencil is not None:
            self._field_stencil.commit(sim_data, u_field, self._macro_voigt(macro_strain))
            return
        _copy_vector_field_to_ndarray(self._u_in, u_field)
        ti.sync()
        with torch.no_grad():
            strain, stress = self.state_tensors(self._u_in, macro_strain)
        _torch_sync(stress)
        _copy_ndarray_to_matrix_field(sim_data.strain, strain)
        _copy_ndarray_to_matrix_field(sim_data.stress, stress)
        if bool(getattr(sim_data, "staggered", False)):
            _copy_ndarray_to_matrix_field(sim_data.strain_nr, strain)
        ti.sync()

    def energy(self, u_field, macro_strain=None) -> float:
        """Discrete elastic energy (unit voxel volume)."""
        if self._field_stencil is not None:
            macro = [0.0] * 6 if macro_strain is None else self._macro_voigt(macro_strain)
            return self._field_stencil.energy(u_field, macro)
        _copy_vector_field_to_ndarray(self._u_in, u_field)
        ti.sync()
        with torch.no_grad():
            self._compute_fluctuation_strain(self._u_in)
            if macro_strain is not None:
                macro = torch.as_tensor(
                    self._macro_voigt(macro_strain),
                    dtype=self.torch_dtype,
                    device=self.device,
                )
                self._eps.add_(macro)
            self._stress_from_current_eps()
            density = (self._stress[..., :3] * self._eps[..., :3]).sum(dim=-1)
            density.add_(2.0 * (self._stress[..., 3:] * self._eps[..., 3:]).sum(dim=-1))
            value = 0.5 * density.sum() * float(np.prod(self.spacing))
        return float(value.item())

    def stats(self) -> dict:
        C_bytes = self.C_p2.numel() * self.C_p2.element_size()
        return {
            "kind": "displacement_jfft_fd",
            "dims": list(self.dims),
            "spacing": list(self.spacing),
            "device": str(self.device),
            "dtype": str(self.torch_dtype),
            "apply_calls": int(self.apply_calls),
            "field_apply_calls": int(self.field_apply_calls),
            "damage_refreshes": int(self.damage_refreshes),
            "damage_min": None if math.isnan(self.last_damage_min) else self.last_damage_min,
            "damage_max": None if math.isnan(self.last_damage_max) else self.last_damage_max,
            "stiffness_bytes": int(C_bytes),
            "discretization": "periodic forward-difference D^T gC D",
        }


__all__ = [
    "DisplacementElasticJFFT",
    "build_stiffness_p2_from_sim_data",
    "forward_difference_symbols",
    "isotropic_pattern2",
    "pattern1_to_pattern2",
    "pattern2_to_mandel",
    "pattern2_to_pattern1",
    "pattern2_to_tensor4",
]

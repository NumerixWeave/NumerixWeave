"""Mechanical derivative/nullspace descriptor wrapping live ``Frequencies`` symbols.

Gradient is the 9-entry carrier ``H_ij = D_j u_i`` (never symmetrized inside D); strain is
tensorial-Voigt ``sym(D u)``. ``q_i = 2 pi w_i / (N_i h_i)``. Invariants: adjoint
``<D u, T> = <u, D* T>``; Hermitian symbol (even-axis Nyquist bin real); ``D 1 = 0``;
``Q_U^2 = Q_U``. Production actions run on the Torch device; ``*_numpy`` are test adapters.
"""

from typing import Any

import numpy as np
import taichi as ti
import torch

from tifft.Operators.Frequencies import Frequencies
from tifft.Operators.mechanical_kinematics import Encoding, Kinematics

# f64 |xi|^2 guard, used only to classify structural derivative-null bins.
_NULL_GUARD = 1.0e-14

_SCHEME_TITLE = {
    "standard": "Standard",
    "rotated": "Rotated",
    "fd": "FD",
    "central": "Central",
}
_ALLOWED_NYQUIST = {
    "standard": ("component", "plane"),
    "rotated": ("component", "plane", "native"),
    "fd": ("component", "plane", "native"),
    "central": ("component", "plane"),
}

INVARIANTS = (
    "adjoint",
    "hermitian_symbol",
    "constant_nullspace",
    "projector",
    "phase_mechanics_split",
    "native_fd_matches_local_stencil",
    "invalid_combo_rejected",
    "physical_get_q",
    "nonsymmetric_gradient_carrier",
)

FFT_BACKEND_ID = "torch.fft.fftn"


def normalize_scheme(scheme: str) -> str:
    key = str(scheme).strip().lower()
    if key not in _SCHEME_TITLE:
        raise ValueError(
            f"Unknown mechanical scheme {scheme!r}; expected one of {sorted(_SCHEME_TITLE)}"
        )
    return key


def titlecase_scheme(scheme: str) -> str:
    return _SCHEME_TITLE[normalize_scheme(scheme)]


def allowed_nyquist_policies(scheme: str) -> tuple[str, ...]:
    return _ALLOWED_NYQUIST[normalize_scheme(scheme)]


def conjugate_partner(array: np.ndarray) -> np.ndarray:
    """``a[(-i) % N, (-j) % N, (-k) % N]`` in natural FFT order."""
    out = array
    for axis in range(3):
        n = array.shape[axis]
        out = np.take(out, (-np.arange(n)) % n, axis=axis)
    return out


def _vec_shape(dims: tuple[int, int, int]) -> tuple[int, int, int, int]:
    return (*dims, 3)


def _ten_shape(dims: tuple[int, int, int]) -> tuple[int, int, int, int, int]:
    return (*dims, 3, 3)


def _voigt_shape(dims: tuple[int, int, int]) -> tuple[int, int, int, int]:
    return (*dims, 6)


def _torch_dtype_from_ti(dtype: Any) -> torch.dtype:
    return torch.float32 if dtype == ti.f32 else torch.float64


def _complex_dtype(real_dtype: torch.dtype) -> torch.dtype:
    return torch.complex64 if real_dtype == torch.float32 else torch.complex128


def _as_spacing(dx: Any) -> tuple[float, float, float]:
    if isinstance(dx, (tuple, list, np.ndarray)):
        if len(dx) != 3:
            raise ValueError(f"spacing must have length 3, got {dx!r}")
        spacing = (float(dx[0]), float(dx[1]), float(dx[2]))
    else:
        value = float(dx)
        spacing = (value, value, value)
    if any((not np.isfinite(h)) or h <= 0.0 for h in spacing):
        raise ValueError(f"spacing must be three finite positive values, got {dx!r}")
    return spacing


class LocalForwardDifferenceStencil:
    """Real-space ``(u_{i+1}-u_i)/h`` stencil; equals the Fourier descriptor only for FD + native."""

    def __init__(self, dims, spacing, device, dtype):
        self.dims = tuple(int(v) for v in dims)
        self.spacing = tuple(float(v) for v in spacing)
        self.device = torch.device(device)
        self.dtype = dtype
        self._tmp = torch.empty(_vec_shape(self.dims), dtype=dtype, device=self.device)

    @torch.no_grad()
    def apply_gradient(self, out: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        _require_device_field(
            u, device=self.device, dtype=self.dtype, shape=_vec_shape(self.dims), name="u"
        )
        _require_device_field(
            out,
            device=self.device,
            dtype=self.dtype,
            shape=_ten_shape(self.dims),
            name="out",
        )
        for axis, h in enumerate(self.spacing):
            torch.sub(torch.roll(u, shifts=-1, dims=axis), u, out=self._tmp)
            self._tmp.div_(h)
            out[..., :, axis].copy_(self._tmp)
        return out

    @torch.no_grad()
    def apply_adjoint(self, out: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        _require_device_field(
            out, device=self.device, dtype=self.dtype, shape=_vec_shape(self.dims), name="out"
        )
        _require_device_field(
            tensor,
            device=self.device,
            dtype=self.dtype,
            shape=_ten_shape(self.dims),
            name="tensor",
        )
        out.zero_()
        for axis, h in enumerate(self.spacing):
            component = tensor[..., :, axis]
            torch.sub(torch.roll(component, shifts=1, dims=axis), component, out=self._tmp)
            self._tmp.div_(h)
            out.add_(self._tmp)
        return out

    def apply_gradient_numpy(self, out: np.ndarray, u: np.ndarray) -> np.ndarray:
        """NumPy adapter (one host copy; not the production path)."""
        u_t, out_t = _ingest_pair(
            u, out, self.device, self.dtype, _vec_shape, _ten_shape, self.dims
        )
        self.apply_gradient(out_t, u_t)
        _dump_to_numpy(out, out_t)
        return out

    def apply_adjoint_numpy(self, out: np.ndarray, tensor: np.ndarray) -> np.ndarray:
        """NumPy adapter (one host copy; not the production path)."""
        t_t, out_t = _ingest_pair(
            tensor, out, self.device, self.dtype, _ten_shape, _vec_shape, self.dims
        )
        self.apply_adjoint(out_t, t_t)
        _dump_to_numpy(out, out_t)
        return out


@ti.data_oriented
class MechanicalDiscretization:
    """Immutable mechanical derivative descriptor wrapping live Frequencies."""

    def __init__(
        self,
        dims,
        spacing,
        scheme,
        nyquist_policy="component",
        phase_scheme="standard",
        kinematics=Kinematics.SMALL_STRAIN,
        encoding=Encoding.TENSORIAL_VOIGT,
        nphases=1,
        default_fp=ti.f64,
        frequencies=None,
        device="cpu",
        fft_backend=None,
    ):
        self.dims = tuple(int(v) for v in dims)
        if len(self.dims) != 3 or any(v < 1 for v in self.dims):
            raise ValueError(f"expected a 3-D grid, got {dims!r}")
        self.spacing = _as_spacing(spacing)
        self.scheme = normalize_scheme(scheme)
        self.nyquist_policy = str(nyquist_policy)
        self.phase_scheme = normalize_scheme(phase_scheme)
        self.kinematics = kinematics
        self.encoding = encoding
        self.quadrature = "uniform_voxel"
        self.sample_location = "voxel"
        self.interpolation = "spectral"
        self.fft_backend_id = FFT_BACKEND_ID
        self.default_fp = default_fp
        self.torch_dtype = _torch_dtype_from_ti(default_fp)
        self.complex_dtype = _complex_dtype(self.torch_dtype)
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._direct_fft = getattr(fft_backend, "backend_obj", fft_backend)
        if self._direct_fft is not None:
            if not callable(getattr(self._direct_fft, "transform_complex", None)):
                raise TypeError("displacement FFT backend must expose transform_complex")
            if (
                tuple(self._direct_fft.dims) != self.dims
                or self._direct_fft.dtype != self.torch_dtype
                or self.device.type != "cuda"
            ):
                raise ValueError(
                    "displacement cuFFT backend must match grid, precision and CUDA device"
                )
            self.fft_backend_id = "cufft"
        self.voxel_volume = float(self.spacing[0] * self.spacing[1] * self.spacing[2])
        self.n_voxels = int(self.dims[0] * self.dims[1] * self.dims[2])

        if frequencies is None:
            # live guards reject native+Standard/Central and native+Rotated/FD phase
            self.freq = Frequencies(
                self.dims,
                int(nphases),
                self.spacing,
                titlecase_scheme(self.scheme),
                freq2=titlecase_scheme(self.phase_scheme),
                ndim=3,
                default_fp=default_fp,
                nyquist=self.nyquist_policy,
            )
        else:
            self.freq = frequencies
            live_nyquist = (
                "plane"
                if self.freq.nyquist_plane
                else ("native" if self.freq.nyquist_native else "component")
            )
            if live_nyquist != self.nyquist_policy:
                raise ValueError(
                    "supplied Frequencies nyquist "
                    f"{live_nyquist!r} != descriptor {self.nyquist_policy!r}"
                )

        self.derivative_id = f"{self.scheme}_{self.nyquist_policy}"
        self.has_local_fd_stencil = self.scheme == "fd" and self.nyquist_policy == "native"

        self._probe_r = ti.Vector.field(3, dtype=ti.f64, shape=())
        self._probe_i = ti.Vector.field(3, dtype=ti.f64, shape=())
        # symbols go straight to device tensors; host views are lazy diagnostics
        symbol_shape = (*self.dims, 3)
        symbol_buffers = [
            torch.empty(symbol_shape, dtype=torch.float64, device=self.device) for _ in range(6)
        ]
        mech_r, mech_i, q, q_mechanical, phase_r, phase_i = symbol_buffers
        self._dump_live_symbols(mech_r, mech_i, q, q_mechanical, phase_r, phase_i)
        ti.sync()

        self._null_torch = (
            torch.sum(mech_r.square() + mech_i.square(), dim=-1) < _NULL_GUARD
        ).contiguous()
        self._D_hat_torch = torch.complex(mech_r, mech_i).to(self.complex_dtype).contiguous()
        self._D_hat_conj = self._D_hat_torch.conj()
        self._mech_r_torch = mech_r
        self._mech_i_torch = mech_i
        self._q_torch = q
        self._q_mechanical_torch = q_mechanical
        self._phase_r_torch = phase_r
        self._phase_i_torch = phase_i
        self._host_diagnostic_cache: dict[str, Any] = {}
        self._work_u_hat = torch.empty(
            _vec_shape(self.dims), dtype=self.complex_dtype, device=self.device
        )
        self._work_h_hat = torch.empty(
            _ten_shape(self.dims), dtype=self.complex_dtype, device=self.device
        )
        self._work_h = torch.empty(
            _ten_shape(self.dims), dtype=self.torch_dtype, device=self.device
        )
        self._work_sym = torch.empty(
            _ten_shape(self.dims), dtype=self.torch_dtype, device=self.device
        )
        self._local_fd = (
            LocalForwardDifferenceStencil(self.dims, self.spacing, self.device, self.torch_dtype)
            if self.has_local_fd_stencil
            else None
        )

    @ti.kernel
    def _dump_live_symbols(
        self,
        mech_r: ti.types.ndarray(element_dim=1),
        mech_i: ti.types.ndarray(element_dim=1),
        q: ti.types.ndarray(element_dim=1),
        q_mechanical: ti.types.ndarray(element_dim=1),
        phase_r: ti.types.ndarray(element_dim=1),
        phase_i: ti.types.ndarray(element_dim=1),
    ):
        for I in ti.grouped(mech_r):
            x, y, z = I
            mr, mi = self.freq.get_mechanical_frequency(x, y, z)
            mech_r[I] = mr
            mech_i[I] = mi
            q[I] = self.freq.get_q(x, y, z)
            q_mechanical[I] = self.freq.get_q_mechanical(x, y, z)
            pr, pi = self.freq.get_phase_frequency(x, y, z)
            phase_r[I] = pr
            phase_i[I] = pi

    def _null_reason(self, index: tuple[int, int, int]) -> str:
        if index == (0, 0, 0):
            return "rigid_translation"
        nyquist_axes = []
        for axis, (coord, n) in enumerate(zip(index, self.dims, strict=True)):
            if n % 2 == 0 and coord == n // 2:
                nyquist_axes.append("xyz"[axis])
        if nyquist_axes and self.nyquist_policy == "plane":
            return "nyquist_plane:" + "".join(nyquist_axes)
        if nyquist_axes and self.nyquist_policy == "component":
            return "nyquist_component_pin:" + "".join(nyquist_axes)
        if nyquist_axes and self.nyquist_policy == "native":
            return f"scheme_null:{self.scheme}:" + "".join(nyquist_axes)
        return "derivative_null"

    def _host_symbol(self, name: str, source: torch.Tensor) -> np.ndarray:
        """Download one explicitly requested diagnostic symbol and cache it."""
        cached = self._host_diagnostic_cache.get(name)
        if cached is None:
            cached = source.detach().cpu().numpy().astype(np.float64, copy=True)
            self._host_diagnostic_cache[name] = cached
        return cached

    @property
    def D_real(self) -> np.ndarray:
        return self._host_symbol("D_real", self._mech_r_torch)

    @property
    def D_imag(self) -> np.ndarray:
        return self._host_symbol("D_imag", self._mech_i_torch)

    @property
    def D_hat(self) -> np.ndarray:
        cached = self._host_diagnostic_cache.get("D_hat")
        if cached is None:
            cached = self.D_real + 1j * self.D_imag
            self._host_diagnostic_cache["D_hat"] = cached
        return cached

    @property
    def q(self) -> np.ndarray:
        return self._host_symbol("q", self._q_torch)

    @property
    def q_mechanical(self) -> np.ndarray:
        return self._host_symbol("q_mechanical", self._q_mechanical_torch)

    @property
    def phase_real(self) -> np.ndarray:
        return self._host_symbol("phase_real", self._phase_r_torch)

    @property
    def phase_imag(self) -> np.ndarray:
        return self._host_symbol("phase_imag", self._phase_i_torch)

    @property
    def phase_hat(self) -> np.ndarray:
        cached = self._host_diagnostic_cache.get("phase_hat")
        if cached is None:
            cached = self.phase_real + 1j * self.phase_imag
            self._host_diagnostic_cache["phase_hat"] = cached
        return cached

    @property
    def null_mask(self) -> np.ndarray:
        cached = self._host_diagnostic_cache.get("null_mask")
        if cached is None:
            cached = self._null_torch.detach().cpu().numpy().astype(np.bool_, copy=True)
            self._host_diagnostic_cache["null_mask"] = cached
        return cached

    @property
    def admitted_mask(self) -> np.ndarray:
        cached = self._host_diagnostic_cache.get("admitted_mask")
        if cached is None:
            cached = ~self.null_mask
            self._host_diagnostic_cache["admitted_mask"] = cached
        return cached

    @property
    def null_indices(self) -> list[tuple[int, int, int]]:
        cached = self._host_diagnostic_cache.get("null_indices")
        if cached is None:
            cached = [tuple(int(v) for v in idx) for idx in np.argwhere(self.null_mask)]
            self._host_diagnostic_cache["null_indices"] = cached
        return cached

    @property
    def null_modes(self) -> list[dict[str, Any]]:
        cached = self._host_diagnostic_cache.get("null_modes")
        if cached is None:
            cached = [
                {
                    "index": list(idx),
                    "derivative_symbol": _complex_components(self.D_hat[idx]),
                    "reason": self._null_reason(idx),
                }
                for idx in self.null_indices
            ]
            self._host_diagnostic_cache["null_modes"] = cached
        return cached

    @property
    def nullspace_id(self) -> str:
        cached = self._host_diagnostic_cache.get("nullspace_id")
        if cached is None:
            cached = (
                f"{self.derivative_id}:n{len(self.null_indices)}:"
                f"{self.n_voxels - len(self.null_indices)}admitted"
            )
            self._host_diagnostic_cache["nullspace_id"] = cached
        return cached

    def derivative_symbol(self) -> np.ndarray:
        return self.D_hat

    def local_stencil(self) -> LocalForwardDifferenceStencil:
        if self._local_fd is None:
            raise ValueError(
                "local_stencil is only the DisplacementElastic forward-difference "
                "operator; that matches FD + native, not "
                f"scheme={self.scheme!r} nyquist={self.nyquist_policy!r}"
            )
        return self._local_fd

    def _require_vec(self, tensor: torch.Tensor, name: str) -> None:
        _require_device_field(
            tensor,
            device=self.device,
            dtype=self.torch_dtype,
            shape=_vec_shape(self.dims),
            name=name,
            adapter="gradient_numpy" if name == "u" else f"{name}_numpy",
        )

    def _require_ten(self, tensor: torch.Tensor, name: str) -> None:
        _require_device_field(
            tensor,
            device=self.device,
            dtype=self.torch_dtype,
            shape=_ten_shape(self.dims),
            name=name,
            adapter="gradient_numpy",
        )

    def _transform(self, value, out, *, inverse=False):
        if self._direct_fft is None:
            transform = torch.fft.ifftn if inverse else torch.fft.fftn
            transform(value, dim=(0, 1, 2), out=out)
        else:
            out.copy_(self._direct_fft.transform_complex(value, inverse=inverse))

    @torch.no_grad()
    def gradient(self, out: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """``out_ij = D_j u_i`` on the operator device. Does not symmetrize."""
        self._require_vec(u, "u")
        self._require_ten(out, "out")
        self._transform(u, self._work_u_hat)
        torch.mul(
            self._work_u_hat.unsqueeze(-1), self._D_hat_torch.unsqueeze(-2), out=self._work_h_hat
        )
        self._transform(self._work_h_hat, self._work_h_hat, inverse=True)
        out.copy_(self._work_h_hat.real)
        return out

    def gradient_numpy(self, out: np.ndarray, u: np.ndarray) -> np.ndarray:
        """NumPy adapter (one host copy; not the production path)."""
        _check_vector(u, self.dims, "u")
        _check_tensor(out, self.dims, "out")
        u_t = _ingest_numpy(u, self.device, self.torch_dtype, _vec_shape(self.dims))
        out_t = torch.empty(_ten_shape(self.dims), dtype=self.torch_dtype, device=self.device)
        self.gradient(out_t, u_t)
        _dump_to_numpy(out, out_t)
        return out

    @torch.no_grad()
    def gradient_adjoint(self, out: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        """``out_i = Σ_j conj(D_j) T_ij`` on the operator device."""
        self._require_vec(out, "out")
        self._require_ten(tensor, "tensor")
        self._transform(tensor, self._work_h_hat)
        self._work_h_hat.mul_(self._D_hat_conj.unsqueeze(-2))
        torch.sum(self._work_h_hat, dim=-1, out=self._work_u_hat)
        self._transform(self._work_u_hat, self._work_u_hat, inverse=True)
        out.copy_(self._work_u_hat.real)
        return out

    def gradient_adjoint_numpy(self, out: np.ndarray, tensor: np.ndarray) -> np.ndarray:
        """NumPy adapter (one host copy; not the production path)."""
        _check_vector(out, self.dims, "out")
        _check_tensor(tensor, self.dims, "tensor")
        t_t = _ingest_numpy(tensor, self.device, self.torch_dtype, _ten_shape(self.dims))
        out_t = torch.empty(_vec_shape(self.dims), dtype=self.torch_dtype, device=self.device)
        self.gradient_adjoint(out_t, t_t)
        _dump_to_numpy(out, out_t)
        return out

    @torch.no_grad()
    def strain(self, out: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Tensorial-Voigt packing of ``sym(D u)``."""
        self._require_vec(u, "u")
        _require_device_field(
            out,
            device=self.device,
            dtype=self.torch_dtype,
            shape=_voigt_shape(self.dims),
            name="out",
            adapter="strain_numpy",
        )
        if self.encoding is not Encoding.TENSORIAL_VOIGT:
            raise ValueError("strain() provider boundary is tensorial-Voigt")
        if self.kinematics is not Kinematics.SMALL_STRAIN:
            raise ValueError("finite-strain F = Fbar + D u is not this small-strain strain()")
        self.gradient(self._work_h, u)
        torch.add(self._work_h, self._work_h.transpose(-1, -2), out=self._work_sym)
        self._work_sym.mul_(0.5)
        out[..., 0].copy_(self._work_sym[..., 0, 0])
        out[..., 1].copy_(self._work_sym[..., 1, 1])
        out[..., 2].copy_(self._work_sym[..., 2, 2])
        out[..., 3].copy_(self._work_sym[..., 0, 1])
        out[..., 4].copy_(self._work_sym[..., 0, 2])
        out[..., 5].copy_(self._work_sym[..., 1, 2])
        return out

    def strain_numpy(self, out: np.ndarray, u: np.ndarray) -> np.ndarray:
        """NumPy adapter (one host copy; not the production path)."""
        _check_vector(u, self.dims, "u")
        if tuple(out.shape) != _voigt_shape(self.dims):
            raise ValueError(
                f"strain out must have shape {_voigt_shape(self.dims)}, got {tuple(out.shape)}"
            )
        u_t = _ingest_numpy(u, self.device, self.torch_dtype, _vec_shape(self.dims))
        out_t = torch.empty(_voigt_shape(self.dims), dtype=self.torch_dtype, device=self.device)
        self.strain(out_t, u_t)
        _dump_to_numpy(out, out_t)
        return out

    @torch.no_grad()
    def strain_adjoint(self, out: torch.Tensor, stress: torch.Tensor) -> torch.Tensor:
        """Adjoint of tensorial-Voigt ``sym(D)``; the dual is physical stress."""
        self._require_vec(out, "out")
        _require_device_field(
            stress,
            device=self.device,
            dtype=self.torch_dtype,
            shape=_voigt_shape(self.dims),
            name="stress",
            adapter="strain_adjoint_numpy",
        )
        self._work_h.zero_()
        self._work_h[..., 0, 0].copy_(stress[..., 0])
        self._work_h[..., 1, 1].copy_(stress[..., 1])
        self._work_h[..., 2, 2].copy_(stress[..., 2])
        self._work_h[..., 0, 1].copy_(stress[..., 3])
        self._work_h[..., 1, 0].copy_(stress[..., 3])
        self._work_h[..., 0, 2].copy_(stress[..., 4])
        self._work_h[..., 2, 0].copy_(stress[..., 4])
        self._work_h[..., 1, 2].copy_(stress[..., 5])
        self._work_h[..., 2, 1].copy_(stress[..., 5])
        return self.gradient_adjoint(out, self._work_h)

    def strain_adjoint_numpy(self, out: np.ndarray, stress: np.ndarray) -> np.ndarray:
        """NumPy adapter (one host copy; not the production path)."""
        _check_vector(out, self.dims, "out")
        if tuple(stress.shape) != _voigt_shape(self.dims):
            raise ValueError(
                f"stress must have shape {_voigt_shape(self.dims)}, got {tuple(stress.shape)}"
            )
        s_t = _ingest_numpy(stress, self.device, self.torch_dtype, _voigt_shape(self.dims))
        out_t = torch.empty(_vec_shape(self.dims), dtype=self.torch_dtype, device=self.device)
        self.strain_adjoint(out_t, s_t)
        _dump_to_numpy(out, out_t)
        return out

    @torch.no_grad()
    def project_unknown(self, out: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Orthogonal Fourier projector Q_U on the operator device."""
        self._require_vec(u, "u")
        self._require_vec(out, "out")
        self._transform(u, self._work_u_hat)
        self._work_u_hat[self._null_torch] = 0
        self._transform(self._work_u_hat, self._work_u_hat, inverse=True)
        out.copy_(self._work_u_hat.real)
        return out

    def project_unknown_numpy(self, out: np.ndarray, u: np.ndarray) -> np.ndarray:
        """NumPy adapter (one host copy; not the production path)."""
        _check_vector(u, self.dims, "u")
        _check_vector(out, self.dims, "out")
        u_t = _ingest_numpy(u, self.device, self.torch_dtype, _vec_shape(self.dims))
        out_t = torch.empty(_vec_shape(self.dims), dtype=self.torch_dtype, device=self.device)
        self.project_unknown(out_t, u_t)
        _dump_to_numpy(out, out_t)
        return out

    def inner_u(self, u: np.ndarray, v: np.ndarray) -> float:
        return self.voxel_volume * float(np.vdot(np.ravel(u), np.ravel(v)).real)

    def inner_h(self, a: np.ndarray, b: np.ndarray) -> float:
        return self.voxel_volume * float(np.vdot(np.ravel(a), np.ravel(b)).real)

    def certify_adjoint(self, fixture: dict[str, Any] | None = None) -> dict[str, Any]:
        if fixture is None:
            rng = np.random.default_rng(1729)
            u = rng.normal(size=_vec_shape(self.dims))
            tensor = rng.normal(size=_ten_shape(self.dims))
        else:
            u = np.asarray(fixture["u"], dtype=np.float64)
            tensor = np.asarray(fixture["tensor"], dtype=np.float64)
        du = np.empty(_ten_shape(self.dims), dtype=np.float64)
        adj = np.empty(_vec_shape(self.dims), dtype=np.float64)
        self.gradient_numpy(du, u)
        self.gradient_adjoint_numpy(adj, tensor)
        lhs = self.inner_h(du, tensor)
        rhs = self.inner_u(u, adj)
        scale = max(abs(lhs), abs(rhs), 1.0e-30)
        full_defect = abs(lhs - rhs) / scale

        u_admitted = np.empty_like(u)
        self.project_unknown_numpy(u_admitted, u)
        du_adm = np.empty_like(du)
        adj_adm = np.empty_like(adj)
        self.gradient_numpy(du_adm, u_admitted)
        self.gradient_adjoint_numpy(adj_adm, tensor)
        lhs_a = self.inner_h(du_adm, tensor)
        rhs_a = self.inner_u(u_admitted, adj_adm)
        scale_a = max(abs(lhs_a), abs(rhs_a), 1.0e-30)
        admitted_defect = abs(lhs_a - rhs_a) / scale_a

        u_null = u - u_admitted
        du_null = np.empty_like(du)
        self.gradient_numpy(du_null, u_null)
        null_action = self.inner_h(du_null, du_null) ** 0.5
        return {
            "lhs": lhs,
            "rhs": rhs,
            "full_relative_defect": full_defect,
            "admitted_relative_defect": admitted_defect,
            "null_gradient_norm": null_action,
            "admitted_scale": scale_a,
        }

    def fourier_action_defect(self, u: np.ndarray) -> dict[str, float]:
        """Compare FFT(D u) to û ⊗ D̂ on admitted bins; null bins separately."""
        du = np.empty(_ten_shape(self.dims), dtype=np.float64)
        self.gradient_numpy(du, u)
        u_hat = torch.fft.fftn(torch.as_tensor(u, dtype=torch.float64), dim=(0, 1, 2)).numpy()
        du_hat = torch.fft.fftn(torch.as_tensor(du, dtype=torch.float64), dim=(0, 1, 2)).numpy()
        expected = u_hat[..., :, None] * self.D_hat[..., None, :]
        admitted = self.admitted_mask
        residual = du_hat - expected
        adm_scale = float(np.linalg.norm(expected[admitted]))
        if adm_scale == 0.0:
            raise ValueError("declared admitted Fourier scale is zero")
        null_got = float(np.linalg.norm(du_hat[self.null_mask]))
        null_exp = float(np.linalg.norm(expected[self.null_mask]))
        return {
            "admitted_relative_error": float(np.linalg.norm(residual[admitted]) / adm_scale),
            "admitted_scale": adm_scale,
            "null_got_norm": null_got,
            "null_expected_norm": null_exp,
        }

    def hermitian_defect(self) -> dict[str, float]:
        partner = conjugate_partner(self.D_hat)
        residual = self.D_hat - np.conj(partner)
        admitted = self.admitted_mask
        scale = float(np.linalg.norm(self.D_hat[admitted]))
        if scale == 0.0:
            raise ValueError("declared admitted symbol scale is zero")
        self_paired = []
        for axis, n in enumerate(self.dims):
            if n % 2 == 0:
                idx = [0, 0, 0]
                idx[axis] = n // 2
                self_paired.append(tuple(idx))
        nyquist_imag = [
            {
                "index": list(idx),
                "imag": [float(v) for v in np.imag(self.D_hat[idx])],
                "real": [float(v) for v in np.real(self.D_hat[idx])],
            }
            for idx in self_paired
        ]
        return {
            "admitted_relative_error": float(np.linalg.norm(residual[admitted]) / scale),
            "full_relative_error": float(
                np.linalg.norm(residual) / max(float(np.linalg.norm(self.D_hat)), 1.0e-30)
            ),
            "scale": scale,
            "nyquist_self_paired": nyquist_imag,
        }

    def projector_defect(self, u: np.ndarray) -> dict[str, float]:
        qu = np.empty_like(u, dtype=np.float64)
        qqu = np.empty_like(u, dtype=np.float64)
        self.project_unknown_numpy(qu, u)
        self.project_unknown_numpy(qqu, qu)
        scale = max(float(np.linalg.norm(qu)), 1.0e-30)
        ones = np.ones(_vec_shape(self.dims), dtype=np.float64)
        q_ones = np.empty_like(ones)
        d_ones = np.empty(_ten_shape(self.dims), dtype=np.float64)
        self.project_unknown_numpy(q_ones, ones)
        self.gradient_numpy(d_ones, ones)
        return {
            "idempotence_relative_error": float(np.linalg.norm(qqu - qu) / scale),
            "constant_projected_norm": float(np.linalg.norm(q_ones)),
            "constant_gradient_norm": float(np.linalg.norm(d_ones)),
            "null_mode_count": len(self.null_indices),
        }

    def live_symbol_at(self, index: tuple[int, int, int]) -> dict[str, Any]:
        i, j, k = (int(v) for v in index)
        return {
            "index": [i, j, k],
            "q": self.q[i, j, k].tolist(),
            "q_mechanical": self.q_mechanical[i, j, k].tolist(),
            "D": _complex_components(self.D_hat[i, j, k]),
            "phase": _complex_components(self.phase_hat[i, j, k]),
            "null": bool(self.null_mask[i, j, k]),
        }

    def probe_live_mechanical(self, index: tuple[int, int, int]) -> np.ndarray:
        """Re-read ``get_mechanical_frequency`` at one bin (not the dumped cache)."""
        i, j, k = (int(v) for v in index)
        self._fill_probe_mechanical(i, j, k)
        return np.asarray(self._probe_r.to_numpy(), dtype=np.float64) + 1j * np.asarray(
            self._probe_i.to_numpy(), dtype=np.float64
        )

    def probe_live_q(self, index: tuple[int, int, int]) -> np.ndarray:
        i, j, k = (int(v) for v in index)
        self._fill_probe_q(i, j, k)
        return np.asarray(self._probe_r.to_numpy(), dtype=np.float64).copy()

    def probe_live_q_mechanical(self, index: tuple[int, int, int]) -> np.ndarray:
        i, j, k = (int(v) for v in index)
        self._fill_probe_q_mechanical(i, j, k)
        return np.asarray(self._probe_r.to_numpy(), dtype=np.float64).copy()

    def probe_live_phase(self, index: tuple[int, int, int]) -> np.ndarray:
        i, j, k = (int(v) for v in index)
        self._fill_probe_phase(i, j, k)
        return np.asarray(self._probe_r.to_numpy(), dtype=np.float64) + 1j * np.asarray(
            self._probe_i.to_numpy(), dtype=np.float64
        )

    @ti.kernel
    def _fill_probe_mechanical(self, x: ti.i32, y: ti.i32, z: ti.i32):
        r, im = self.freq.get_mechanical_frequency(x, y, z)
        self._probe_r[None] = r
        self._probe_i[None] = im

    @ti.kernel
    def _fill_probe_q(self, x: ti.i32, y: ti.i32, z: ti.i32):
        self._probe_r[None] = self.freq.get_q(x, y, z)

    @ti.kernel
    def _fill_probe_q_mechanical(self, x: ti.i32, y: ti.i32, z: ti.i32):
        self._probe_r[None] = self.freq.get_q_mechanical(x, y, z)

    @ti.kernel
    def _fill_probe_phase(self, x: ti.i32, y: ti.i32, z: ti.i32):
        r, im = self.freq.get_phase_frequency(x, y, z)
        self._probe_r[None] = r
        self._probe_i[None] = im


def _check_vector(array: np.ndarray, dims: tuple[int, int, int], name: str) -> None:
    expected = _vec_shape(dims)
    if tuple(array.shape) != expected:
        raise ValueError(f"{name} must have shape {expected}, got {tuple(array.shape)}")


def _check_tensor(array: np.ndarray, dims: tuple[int, int, int], name: str) -> None:
    expected = _ten_shape(dims)
    if tuple(array.shape) != expected:
        raise ValueError(f"{name} must have shape {expected}, got {tuple(array.shape)}")


def _require_device_field(
    tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    name: str,
    adapter: str = "gradient_numpy",
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor on {device}; use {adapter} for F0 host copies"
        )
    if tensor.device != device:
        raise ValueError(f"{name} device {tensor.device} != operator {device}")
    if tensor.dtype != dtype:
        raise ValueError(f"{name} dtype {tensor.dtype} != operator {dtype}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _ingest_numpy(
    array: np.ndarray, device: torch.device, dtype: torch.dtype, shape: tuple[int, ...]
) -> torch.Tensor:
    src = np.ascontiguousarray(array, dtype=np.float64)
    if tuple(src.shape) != shape:
        raise ValueError(f"ingest shape {src.shape} != {shape}")
    buf = torch.empty(shape, dtype=dtype, device=device)
    buf.copy_(torch.from_numpy(src))
    return buf


def _ingest_pair(src, dst, device, dtype, src_shape, dst_shape, dims):
    src_t = _ingest_numpy(src, device, dtype, src_shape(dims))
    dst_t = torch.empty(dst_shape(dims), dtype=dtype, device=device)
    return src_t, dst_t


def _dump_to_numpy(out: np.ndarray, tensor: torch.Tensor) -> None:
    """Copy a device tensor into a host array (tests only)."""
    np.copyto(out, tensor.detach().to("cpu").numpy())


def _complex_components(vec: np.ndarray) -> list[list[float]]:
    return [[float(np.real(v)), float(np.imag(v))] for v in np.asarray(vec).reshape(3)]

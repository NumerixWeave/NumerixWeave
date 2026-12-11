r"""Device-resident matrix-free adapter ``y = M x + D_h* diag(K_b) D_h x``.

:class:`DeviceBulkPFLinearOperator` adds the frozen local mass ``M`` to the
``K_b`` gradient action already installed on ``SimData`` (``PF_Grad_Form_Het``);
the apply path has no lattice host transfer. Step bound:
``L_safe = max(M) + max(K_b) * max_k |q(k)|^2``. See lesson L314.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import taichi as ti

from ticonstit.PFF.UniPF_Frac import K_MASS_FLOOR
from tisolvers.utils.snode_trees import finalize_tree

_RES_NDARRAY = ti.types.ndarray(element_dim=2)

# Float-noise slack for detecting voxels clamped to K_MASS_FLOOR; not a second floor.
_MASS_FLOOR_RTOL = 1.0e-9

__all__ = [
    "BulkPFDeviceOperator",
    "BulkPFLipschitzDiagnostics",
    "CompositeBulkPFDeviceOperator",
    "CompositeBulkPFFrozenDeviceOperator",
    "DeviceBulkPFLinearOperator",
    "standard_phase_symbol_sq_max",
]


def _as_dims(dims: Any) -> tuple[int, int, int]:
    values = tuple(int(v) for v in dims)
    if len(values) != 3 or any(v < 1 for v in values):
        raise ValueError(f"dims must contain three positive entries; got {values!r}")
    return values


def _coefficient_array(value: Any, dims: tuple[int, int, int], name: str) -> np.ndarray:
    """Validate one frozen local coefficient without retaining a caller view."""
    if np.isscalar(value):
        arr = np.full(dims, float(value), dtype=np.float64)
    else:
        arr = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
    if tuple(arr.shape) != dims:
        raise ValueError(f"{name} must have shape {dims}; got {tuple(arr.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if float(arr.min()) < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return arr.copy()


def _phase_symbol_config(sim_data: Any) -> tuple[str, str, tuple[float, float, float]]:
    """Validate and describe the phase callback used by SimData."""
    gops = getattr(sim_data, "GOps", None)
    frequencies = getattr(gops, "Freq", None)
    if frequencies is None:
        raise TypeError("sim_data must expose GOps.Freq for the phase symbol")
    scheme = getattr(gops, "laplacian_scheme", None)
    phase_callback = getattr(frequencies, "get_phase_frequency", None)
    callback_name = getattr(phase_callback, "__name__", None)
    if not isinstance(scheme, str) or callback_name is None:
        raise ValueError(
            "SimData phase-frequency configuration is incomplete: "
            f"scheme={scheme!r}, callback={callback_name!r}"
        )
    if bool(getattr(frequencies, "nyquist_native", False)):
        nyquist = "native"
    elif bool(getattr(frequencies, "nyquist_plane", False)):
        nyquist = "plane"
    else:
        nyquist = "component"
    spacing = tuple(float(getattr(frequencies, axis)) for axis in ("dx", "dy", "dz"))
    if any(not np.isfinite(h) or h <= 0.0 for h in spacing):
        raise ValueError(f"phase spacing must be positive and finite; got {spacing!r}")
    return scheme, nyquist, spacing


def _max_pinned_mode(N: int) -> int:
    """Return the largest absolute natural mode after Standard pinning."""
    if N % 2 == 0:
        return max(N // 2 - 1, 0)
    return N // 2


def standard_phase_symbol_sq_max(
    dims: tuple[int, int, int],
    spacing: tuple[float, float, float],
    *,
    nyquist: str = "component",
) -> float:
    """Return the exact ``max_k |q(k)|²`` for the Nyquist-pinned Standard symbol.

    ``q_i = 2 pi w_i / (N_i h_i)``; ``w_i,max = N_i/2 - 1`` (even) or ``floor(N_i/2)``
    (odd). Native Nyquist is rejected.
    """
    dims = _as_dims(dims)
    h = tuple(float(v) for v in spacing)
    if nyquist not in ("component", "plane"):
        raise ValueError(
            f"Standard phase symbol requires component or plane pinning; got {nyquist!r}"
        )
    if len(h) != 3 or any(not np.isfinite(v) or v <= 0.0 for v in h):
        raise ValueError(f"spacing must contain three positive finite entries; got {h!r}")
    return float(
        sum(
            (2.0 * np.pi * _max_pinned_mode(N) / (N * h_axis)) ** 2
            for N, h_axis in zip(dims, h, strict=True)
        )
    )


@dataclass(frozen=True)
class BulkPFLipschitzDiagnostics:
    """Scalar diagnostics for one frozen SimData-backed operator."""

    L_used: float
    L_safe: float
    mass_max: float
    k_b_max: float
    d_hat_sq_max: float
    coefficient_uploads: int
    phase_scheme: str = "Standard"
    nyquist: str = "component"
    rayleigh: float | None = None
    power: float | None = None
    symmetry_error: float | None = None
    # mass_min and the floored-voxel count expose the ill-conditioning mass_max hides.
    mass_min: float = float("nan")
    mass_floor_count: int = 0
    mass_floor_fraction: float = 0.0

    @property
    def safe(self) -> bool:
        """Whether the configured step bound is conservative."""
        return bool(self.L_used >= self.L_safe)

    def as_dict(self) -> dict[str, float | int | str | bool | None]:
        return {
            "L_used": self.L_used,
            "L_safe": self.L_safe,
            "mass_max": self.mass_max,
            "mass_min": self.mass_min,
            "mass_floor_count": self.mass_floor_count,
            "mass_floor_fraction": self.mass_floor_fraction,
            "K_b_max": self.k_b_max,
            "Dhat_h_sq_max": self.d_hat_sq_max,
            "coefficient_uploads": self.coefficient_uploads,
            "phase_scheme": self.phase_scheme,
            "nyquist": self.nyquist,
            "rayleigh": self.rayleigh,
            "power": self.power,
            "symmetry_error": self.symmetry_error,
            "safe": self.safe,
        }


@ti.data_oriented
class DeviceBulkPFLinearOperator:
    """Frozen ``diag(M) + D_h*diag(K_b)D_h`` operator on Taichi fields.

    ``sim_data`` must already carry ``K_b`` from ``CompositeBulkPFOperator``;
    SimData keeps ownership of the coefficient field.
    """

    def __init__(
        self,
        sim_data: Any,
        mass: Any,
        *,
        L_used: float | None = None,
        name: str = "bulk_pf_device",
    ) -> None:
        self.sim_data = sim_data
        self.dims = _as_dims(getattr(sim_data, "dims", ()))
        if getattr(sim_data, "default_fp", None) not in (ti.f32, ti.f64):
            raise TypeError("sim_data.default_fp must be ti.f32 or ti.f64")
        self.dtype = sim_data.default_fp
        self._np_dtype = np.float32 if self.dtype == ti.f32 else np.float64
        self.phase_scheme, self.nyquist, self.spacing = _phase_symbol_config(sim_data)
        # SimData reduces the live phase-frequency callback; a closed form covers Standard only.
        self._d_hat_sq_max = float(self.sim_data.prepare_pf_spectral_bound())
        if not np.isfinite(self._d_hat_sq_max) or self._d_hat_sq_max < 0.0:
            raise ValueError(
                f"SimData phase-symbol squared norm is invalid: {self._d_hat_sq_max!r}"
            )
        self.name = str(name)
        self._require_installed_bulk_coefficient()
        self._installed_bulk_field = self.sim_data._pf_bulk_k
        self._k_b_max = float(sim_data._pf_bulk_k_max)
        self._bound_rtol = 1.0e-5 if self.dtype == ti.f32 else 1.0e-12
        self._mass_floor = float(K_MASS_FLOOR)
        self._n_voxels = int(np.prod(self.dims))

        self.mass = ti.field(dtype=self.dtype, name=f"{self.name}_M")
        self.M = self.mass
        self._scratch = ti.field(dtype=self.dtype, name=f"{self.name}_scratch")
        self._scratch_alt = ti.field(dtype=self.dtype, name=f"{self.name}_scratch_alt")
        self._power = ti.field(dtype=self.dtype, shape=(), name=f"{self.name}_power")
        self._norm_sq = ti.field(dtype=self.dtype, shape=(), name=f"{self.name}_norm_sq")
        self._mass_min_red = ti.field(dtype=self.dtype, shape=(), name=f"{self.name}_mass_min")
        self._mass_floor_red = ti.field(
            dtype=self.dtype, shape=(), name=f"{self.name}_mass_floor_count"
        )
        self._symmetry_num = ti.field(dtype=self.dtype, shape=(), name=f"{self.name}_symmetry_num")
        self._symmetry_den = ti.field(dtype=self.dtype, shape=(), name=f"{self.name}_symmetry_den")
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, self.dims).place(
            self.mass,
            self._scratch,
            self._scratch_alt,
        )
        self._snode = finalize_tree(builder)
        self._power[None] = 0.0
        self._norm_sq[None] = 0.0
        self._mass_min_red[None] = 0.0
        self._mass_floor_red[None] = 0.0
        self._symmetry_num[None] = 0.0
        self._symmetry_den[None] = 0.0

        self._mass_host = np.zeros(self.dims, dtype=np.float64)
        self._mass_max = 0.0
        self._mass_min = 0.0
        self._mass_floor_count = 0
        self._mass_floor_fraction = 0.0
        self._coefficient_uploads = 0
        self._last_rayleigh: float | None = None
        self._last_power: float | None = None
        self._last_symmetry_error: float | None = None
        self.refresh(mass=mass, L_used=L_used)

    @classmethod
    def from_composite_operator(
        cls,
        composite_operator: Any,
        mass: Any,
        **kwargs: Any,
    ):
        """Build directly from a ``CompositeBulkPFOperator`` instance."""
        return cls(composite_operator.sim_data, mass, **kwargs)

    def _require_installed_bulk_coefficient(self, *, read_scalar: bool = True) -> None:
        field = getattr(self.sim_data, "_pf_bulk_k", None)
        if field is None:
            raise RuntimeError(
                "DeviceBulkPFLinearOperator requires CompositeBulkPFOperator to "
                "install K_b on SimData before construction"
            )
        installed_field = getattr(self, "_installed_bulk_field", field)
        if field is not installed_field:
            raise RuntimeError(
                "SimData K_b field changed after construction; rebuild the "
                "device adapter after installing the new CompositeBulkPFOperator"
            )
        if tuple(getattr(field, "shape", ())) != self.dims:
            raise ValueError("SimData K_b field shape does not match sim_data.dims")
        if read_scalar:
            k_b_max = float(getattr(self.sim_data, "_pf_bulk_k_max", np.nan))
            if not np.isfinite(k_b_max) or k_b_max < 0.0:
                raise ValueError(f"SimData K_b maximum is invalid: {k_b_max!r}")

    def refresh(
        self,
        *,
        mass: Any | None = None,
        L_used: float | None = None,
        k_b: Any | None = None,
    ) -> BulkPFLipschitzDiagnostics:
        """Upload the frozen local mass and recompute ``L_safe``; ``k_b`` is rejected."""
        if k_b is not None:
            raise TypeError("K_b is owned by SimData; install it through CompositeBulkPFOperator")
        self._require_installed_bulk_coefficient()
        if mass is None and self._mass_host is None:
            raise RuntimeError(
                "refresh(mass=None) after refresh_device_mass(): the host mass mirror was "
                "invalidated by a device-side assembly; pass the mass explicitly"
            )
        new_mass = self._mass_host if mass is None else _coefficient_array(mass, self.dims, "mass")
        mass_max = float(np.max(new_mass))
        mass_min = float(np.min(new_mass))
        floor_tol = self._mass_floor * _MASS_FLOOR_RTOL
        floor_count = int(np.count_nonzero(new_mass <= self._mass_floor + floor_tol))
        k_b_max = float(self.sim_data._pf_bulk_k_max)
        safe = mass_max + k_b_max * self._d_hat_sq_max
        if not np.isfinite(safe) or safe <= 0.0:
            raise ValueError(f"computed L_safe must be finite and positive; got {safe!r}")
        used = safe if L_used is None else float(L_used)
        if not np.isfinite(used) or used <= 0.0:
            raise ValueError(f"L_used must be finite and positive; got {L_used!r}")
        if used < safe:
            raise ValueError(f"L_used={used} is below conservative L_safe={safe}")
        self.mass.from_numpy(np.ascontiguousarray(new_mass, dtype=self._np_dtype))
        self._mass_host = np.array(new_mass, dtype=np.float64, copy=True)
        self._mass_max = mass_max
        self._mass_min = mass_min
        self._mass_floor_count = floor_count
        self._mass_floor_fraction = floor_count / self._n_voxels if self._n_voxels else 0.0
        self._k_b_max = k_b_max
        self._coefficient_uploads += 1
        self._L_safe = safe
        self._L_used = used
        return self.diagnostics()

    def refresh_device_mass(self, *, L_used: float | None = None) -> BulkPFLipschitzDiagnostics:
        """Recompute ``L_safe`` for a mass already written into ``self.mass`` on device.

        Scalar reductions only. Invalidates the host mass mirror, so a later
        ``refresh(mass=None)`` raises.
        """
        self._require_installed_bulk_coefficient()
        floor_atol = self._mass_floor * _MASS_FLOOR_RTOL
        self._reduce_mass_stats(self.mass, self._mass_floor, floor_atol)
        ti.sync()
        mass_max = float(self._norm_sq[None])
        mass_min = float(self._mass_min_red[None])
        floor_count = round(float(self._mass_floor_red[None]))
        if not np.isfinite(mass_max) or mass_max < 0.0:
            raise ValueError(f"device mass maximum is invalid: {mass_max!r}")
        if not np.isfinite(mass_min):
            raise ValueError(f"device mass minimum is invalid: {mass_min!r}")
        k_b_max = float(self.sim_data._pf_bulk_k_max)
        safe = mass_max + k_b_max * self._d_hat_sq_max
        if not np.isfinite(safe) or safe <= 0.0:
            raise ValueError(f"computed L_safe must be finite and positive; got {safe!r}")
        used = safe if L_used is None else float(L_used)
        if not np.isfinite(used) or used <= 0.0:
            raise ValueError(f"L_used must be finite and positive; got {L_used!r}")
        if used < safe:
            raise ValueError(f"L_used={used} is below conservative L_safe={safe}")
        self._mass_host = None
        self._mass_max = mass_max
        self._mass_min = mass_min
        self._mass_floor_count = floor_count
        self._mass_floor_fraction = floor_count / self._n_voxels if self._n_voxels else 0.0
        self._k_b_max = k_b_max
        self._coefficient_uploads += 1
        self._L_safe = safe
        self._L_used = used
        return self.diagnostics()

    @ti.kernel
    def _reduce_max(self, x: ti.template()):
        self._norm_sq[None] = 0.0
        for I in ti.grouped(x):
            ti.atomic_max(self._norm_sq[None], x[I])

    @ti.kernel
    def _reduce_mass_stats(self, x: ti.template(), floor: ti.f64, floor_atol: ti.f64):
        """Max, min and floored-voxel count of ``x`` in one pass."""
        self._norm_sq[None] = x[0, 0, 0]
        self._mass_min_red[None] = x[0, 0, 0]
        self._mass_floor_red[None] = 0.0
        for I in ti.grouped(x):
            v = x[I]
            ti.atomic_max(self._norm_sq[None], v)
            ti.atomic_min(self._mass_min_red[None], v)
            if v <= floor + floor_atol:
                ti.atomic_add(self._mass_floor_red[None], 1.0)

    @ti.kernel
    def _combine_mass_and_gradient(
        self,
        y: ti.template(),
        x: ti.template(),
        gradient: _RES_NDARRAY,
    ):
        for I in ti.grouped(x):
            y[I] = self.mass[I] * x[I] + gradient[I][0, 0]

    @ti.kernel
    def _combine_mass_and_field_gradient(
        self, y: ti.template(), x: ti.template(), gradient: ti.template()
    ):
        for I in ti.grouped(x):
            y[I] = self.mass[I] * x[I] + gradient[I]

    @ti.kernel
    def _copy_gradient(self, y: ti.template(), gradient: _RES_NDARRAY):
        for I in ti.grouped(y):
            y[I] = gradient[I][0, 0]

    @ti.kernel
    def _reduce_quadratic(self, x: ti.template(), ax: ti.template()):
        self._power[None] = 0.0
        self._norm_sq[None] = 0.0
        for I in ti.grouped(x):
            ti.atomic_add(self._power[None], x[I] * ax[I])
            ti.atomic_add(self._norm_sq[None], x[I] * x[I])

    @ti.kernel
    def _reduce_symmetry(
        self,
        x: ti.template(),
        ax: ti.template(),
        v: ti.template(),
        av: ti.template(),
    ):
        self._symmetry_num[None] = 0.0
        self._symmetry_den[None] = 0.0
        for I in ti.grouped(x):
            ti.atomic_add(self._symmetry_num[None], x[I] * av[I])
            ti.atomic_add(self._symmetry_den[None], v[I] * ax[I])

    def _check_field(self, field: Any, name: str) -> None:
        shape = getattr(field, "shape", None)
        if shape is not None and tuple(shape) != self.dims:
            raise ValueError(f"{name} must have shape {self.dims}; got {tuple(shape)}")

    def apply(self, y: Any, x: Any) -> None:
        """Compute ``y = M*x + SimData.PF_Grad_Form_Het(x)`` on device fields."""
        self._check_field(y, "y")
        self._check_field(x, "x")
        self._require_installed_bulk_coefficient(read_scalar=False)
        if getattr(self.sim_data, "_phase_field_fft_enabled", False):
            self._combine_mass_and_field_gradient(y, x, self.sim_data.phase_gradient_form_field(x))
            return
        self.sim_data.PF_Grad_Form_Het(x)
        self._combine_mass_and_gradient(y, x, self.sim_data.res1)

    def apply_A(self, y: Any, x: Any) -> None:
        """Alias suitable for ``tisolvers`` matrix-free operator callbacks."""
        self.apply(y, x)

    __call__ = apply_A

    def apply_gradient(self, y: Any, x: Any) -> None:
        """Apply the installed spectral ``D_h*diag(K_b)D_h`` leg only."""
        self._check_field(y, "y")
        self._check_field(x, "x")
        self._require_installed_bulk_coefficient(read_scalar=False)
        if getattr(self.sim_data, "_phase_field_fft_enabled", False):
            self.sim_data._copy_phase_fft_field(y, self.sim_data.phase_gradient_form_field(x))
            return
        self.sim_data.PF_Grad_Form_Het(x)
        self._copy_gradient(y, self.sim_data.res1)

    def rayleigh_quotient(self, x: Any) -> float:
        """Return ``<x, A x>/<x, x>`` after device reductions."""
        self._check_field(x, "x")
        self.apply(self._scratch, x)
        self._reduce_quadratic(x, self._scratch)
        ti.sync()
        power = float(self._power[None])
        norm_sq = float(self._norm_sq[None])
        if norm_sq == 0.0:
            self._last_power = 0.0
            self._last_rayleigh = 0.0
            return 0.0
        self._last_power = power
        self._last_rayleigh = power / norm_sq
        return self._last_rayleigh

    def power_check(self, x: Any, v: Any | None = None) -> dict[str, float | bool | None]:
        """Read scalar power/Rayleigh diagnostics and optionally test symmetry."""
        rayleigh = self.rayleigh_quotient(x)
        symmetry_error: float | None = None
        if v is not None:
            self._check_field(v, "v")
            self.apply(self._scratch_alt, v)
            self._reduce_symmetry(x, self._scratch, v, self._scratch_alt)
            ti.sync()
            numerator = float(self._symmetry_num[None])
            denominator = float(self._symmetry_den[None])
            symmetry_error = float(
                abs(numerator - denominator) / max(abs(numerator), abs(denominator), 1.0e-300)
            )
            self._last_symmetry_error = symmetry_error
        return {
            "power": self._last_power,
            "rayleigh": rayleigh,
            "L_safe": self._L_safe,
            "L_used": self._L_used,
            "rayleigh_le_L_safe": bool(rayleigh <= self._L_safe * (1.0 + self._bound_rtol)),
            "symmetry_error": symmetry_error,
        }

    def diagnostics(self) -> BulkPFLipschitzDiagnostics:
        """Return setup and last-check scalars; no lattice readback occurs."""
        return BulkPFLipschitzDiagnostics(
            L_used=float(self._L_used),
            L_safe=float(self._L_safe),
            mass_max=float(self._mass_max),
            k_b_max=float(self._k_b_max),
            d_hat_sq_max=float(self._d_hat_sq_max),
            coefficient_uploads=int(self._coefficient_uploads),
            phase_scheme=self.phase_scheme,
            nyquist=self.nyquist,
            rayleigh=self._last_rayleigh,
            power=self._last_power,
            symmetry_error=self._last_symmetry_error,
            mass_min=float(self._mass_min),
            mass_floor_count=int(self._mass_floor_count),
            mass_floor_fraction=float(self._mass_floor_fraction),
        )

    @property
    def L_used(self) -> float:
        return float(self._L_used)

    @property
    def L_safe(self) -> float:
        return float(self._L_safe)

    @property
    def d_hat_sq_max(self) -> float:
        return float(self._d_hat_sq_max)

    @property
    def gradient_symbol_sq_max(self) -> float:
        """Alias for the conservative ``max |q|²`` diagnostic."""
        return self.d_hat_sq_max

    @property
    def coefficient_uploads(self) -> int:
        return int(self._coefficient_uploads)


CompositeBulkPFDeviceOperator = DeviceBulkPFLinearOperator
CompositeBulkPFFrozenDeviceOperator = DeviceBulkPFLinearOperator
BulkPFDeviceOperator = DeviceBulkPFLinearOperator

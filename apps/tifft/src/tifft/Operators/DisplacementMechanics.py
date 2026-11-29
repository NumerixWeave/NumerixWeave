"""Displacement-coordinate mechanical operator ``R_u = B* s``, ``Jv = B* (C_alg (B v))``.

``B``/``B*`` come from ``MechanicalDiscretization`` (any admitted scheme), ``s``/``C_alg``
from ``PureMaterialResponseProvider`` (per-domain, oriented domains supported). Unlike
``DisplacementElasticJFFT`` it is not tied to the FD-native stencil and holds no dense
stiffness. The production apply stays on the Torch device; NumPy adapters are for tests.
"""

from __future__ import annotations

import numpy as np
import taichi as ti
import torch

from tifft.domains.mechanical_response import PureMaterialResponseProvider, ResponseToken
from tifft.Operators.mechanical_discretization import (
    MechanicalDiscretization,
    _dump_to_numpy,
    _ingest_numpy,
    _require_device_field,
    _ten_shape,
    _vec_shape,
)


def _macro_sym(macro_strain) -> np.ndarray:
    E = np.asarray(macro_strain, dtype=np.float64)
    if E.shape != (3, 3):
        raise ValueError(f"macro strain must be 3x3, got {E.shape}")
    return 0.5 * (E + E.T)


class DisplacementMechanics:
    """Matrix-free periodic ``B* (provider) B`` operator on three displacement components.

    ``damage`` is a full-lattice Torch tensor on ``disc.device`` (0 = undamaged voxel).
    """

    def __init__(
        self,
        disc: MechanicalDiscretization,
        provider: PureMaterialResponseProvider,
        damage: torch.Tensor,
    ):
        self.disc = disc
        self.provider = provider
        _require_device_field(
            damage,
            device=disc.device,
            dtype=disc.torch_dtype,
            shape=disc.dims,
            name="damage",
            adapter="apply_torch",
        )
        self.damage = damage
        dims = disc.dims
        self._h = torch.empty(_ten_shape(dims), dtype=disc.torch_dtype, device=disc.device)
        self._s = torch.empty(_ten_shape(dims), dtype=disc.torch_dtype, device=disc.device)
        self._s_imag = torch.empty_like(self._s)
        self._macro_bcast = torch.empty_like(self._h)
        self._strain_sym = torch.empty_like(self._h)
        # persistent adapter workspaces: per-product allocation syncs the CUDA allocator
        self._solver_in = torch.empty(_vec_shape(dims), dtype=disc.torch_dtype, device=disc.device)
        self._solver_out = torch.empty_like(self._solver_in)
        self._macro_key: tuple[float, ...] | None = None
        self._macro_uploads = 0
        self._damage_generation = 0
        self.apply_calls = 0
        self.residual_calls = 0
        self._token: ResponseToken | None = None

    @classmethod
    def from_sim_data(cls, disc: MechanicalDiscretization, sim_data) -> DisplacementMechanics:
        """Build provider and damage workspace from one live ``SimData``."""
        provider = PureMaterialResponseProvider.from_sim_data(sim_data)
        damage = torch.empty(disc.dims, dtype=disc.torch_dtype, device=disc.device)
        provider.copy_damage_from_sim_data(damage)
        return cls(disc, provider, damage)

    def _require_vec(self, tensor: torch.Tensor, name: str) -> None:
        _require_device_field(
            tensor,
            device=self.disc.device,
            dtype=self.disc.torch_dtype,
            shape=_vec_shape(self.disc.dims),
            name=name,
            adapter=f"{name}_numpy",
        )

    @torch.no_grad()
    def apply_jv_torch(self, out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``out = B*(C_alg (B v))``; directional action, no macro strain."""
        self._require_vec(v, "v")
        self._require_vec(out, "out")
        if self._token is None:
            raise RuntimeError("apply_jv_torch requires a preceding residual_torch call")
        self.disc.gradient(self._h, v)
        token = self.provider.apply_jv(
            self._token,
            self._h,
            self.damage,
            self._s,
            self._s_imag,
            damage_generation=self._damage_generation,
        )
        if token is not self._token:
            raise RuntimeError("provider changed the frozen token during Jv")
        self.disc.gradient_adjoint(out, self._s)
        self.apply_calls += 1
        return out

    def apply(self, out_field, u_field) -> None:
        """tisolvers ``apply(out, u)`` adapter on Taichi vector fields."""
        from tifft.Operators.matched_green import (
            copy_ndarray_to_vector_field,
            copy_vector_field_to_ndarray,
            torch_sync,
        )

        copy_vector_field_to_ndarray(self._solver_in, u_field)
        ti.sync()
        self.apply_jv_torch(self._solver_out, self._solver_in)
        torch_sync(self._solver_out)
        copy_ndarray_to_vector_field(out_field, self._solver_out)
        ti.sync()

    @torch.no_grad()
    def residual_torch(self, out: torch.Tensor, u: torch.Tensor, macro_strain) -> torch.Tensor:
        """``out = R_u = B*(s(B u + macro_strain))`` (pre-projection residual)."""
        self._require_vec(u, "u")
        self._require_vec(out, "out")
        self.disc.gradient(self._h, u)
        self._h.add_(self._macro_tensor(macro_strain))
        self._token = self.provider.stress(
            self._h,
            self.damage,
            self._s,
            self._s_imag,
            damage_generation=self._damage_generation,
        )
        self.disc.gradient_adjoint(out, self._s)
        self.residual_calls += 1
        return out

    @torch.no_grad()
    def rhs_from_macro_strain_torch(self, out: torch.Tensor, macro_strain) -> torch.Tensor:
        """``out = -B*(s(macro_strain))``, the homogeneous-load RHS."""
        self._require_vec(out, "out")
        h = self._macro_tensor(macro_strain)
        self._token = self.provider.stress(
            h,
            self.damage,
            self._s,
            self._s_imag,
            damage_generation=self._damage_generation,
        )
        self.disc.gradient_adjoint(out, self._s)
        out.neg_()
        return out

    def _macro_tensor(self, macro_strain) -> torch.Tensor:
        e = _macro_sym(macro_strain)
        key = tuple(float(value) for value in e.reshape(-1))
        if key != self._macro_key:
            # host copy only when the macro state changes
            t = torch.as_tensor(e, dtype=self.disc.torch_dtype, device=self.disc.device)
            self._macro_bcast.copy_(t)
            self._macro_key = key
            self._macro_uploads += 1
        return self._macro_bcast

    def mark_damage_changed(self) -> None:
        """Invalidate the frozen token after a non-Torch damage mutation."""
        self._damage_generation += 1
        self._token = None

    def refresh_damage_from_sim_data(self) -> None:
        """Device-to-device refresh from the provider's authoritative SimData."""
        self.provider.copy_damage_from_sim_data(self.damage)
        self.mark_damage_changed()

    @torch.no_grad()
    def state_tensors(self, u: torch.Tensor, macro_strain) -> tuple[torch.Tensor, torch.Tensor]:
        """Return live workspace views ``(strain, stress)``; overwritten by the next call."""
        self._require_vec(u, "u")
        self.disc.gradient(self._h, u)
        self._h.add_(self._macro_tensor(macro_strain))
        torch.add(self._h, self._h.transpose(-1, -2), out=self._strain_sym)
        self._strain_sym.mul_(0.5)
        self._token = self.provider.stress(
            self._h,
            self.damage,
            self._s,
            self._s_imag,
            damage_generation=self._damage_generation,
        )
        return self._strain_sym, self._s

    def apply_jv_numpy(self, out: np.ndarray, v: np.ndarray) -> np.ndarray:
        v_t = _ingest_numpy(v, self.disc.device, self.disc.torch_dtype, _vec_shape(self.disc.dims))
        out_t = torch.empty(
            _vec_shape(self.disc.dims), dtype=self.disc.torch_dtype, device=self.disc.device
        )
        self.apply_jv_torch(out_t, v_t)
        _dump_to_numpy(out, out_t)
        return out

    def residual_numpy(self, out: np.ndarray, u: np.ndarray, macro_strain) -> np.ndarray:
        u_t = _ingest_numpy(u, self.disc.device, self.disc.torch_dtype, _vec_shape(self.disc.dims))
        out_t = torch.empty(
            _vec_shape(self.disc.dims), dtype=self.disc.torch_dtype, device=self.disc.device
        )
        self.residual_torch(out_t, u_t, macro_strain)
        _dump_to_numpy(out, out_t)
        return out

    def stats(self) -> dict:
        return {
            "kind": "displacement_mechanics_generalized",
            "dims": list(self.disc.dims),
            "scheme": self.disc.scheme,
            "nyquist_policy": self.disc.nyquist_policy,
            "device": str(self.disc.device),
            "apply_calls": int(self.apply_calls),
            "residual_calls": int(self.residual_calls),
            "solver_adapter_full_grid_allocations_per_apply": 0,
            "macro_uploads": int(self._macro_uploads),
            "provider": self.provider.field_allocation_report(),
        }


__all__ = ["DisplacementMechanics"]

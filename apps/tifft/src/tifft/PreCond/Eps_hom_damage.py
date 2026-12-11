"""Damage-aware symmetric Green-Jacobi preconditioner ``M^-1 = J^-1/2 K_0^+ J^-1/2`` for J-FFT.

``J = diag(K_phi)`` is assembled exactly with 24 operator actions (3 components x 8 parity
colourings) on a 3-D even grid; rebuild after each accepted damage update, fixed within a PCG solve.
"""

import itertools
import math
import time

import taichi as ti
import torch

from tifft.Operators.DisplacementElastic import (
    _copy_ndarray_to_vector_field,
    _copy_vector_field_to_ndarray,
    _torch_sync,
)
from tisolvers.linear.base import PreconditionerBase


def _validate_layout(layout, operator) -> None:
    if layout.kind != "vector" or int(layout.vec_dim) != 3:
        raise ValueError("damage-aware J-FFT requires Layout(kind='vector', vec_dim=3)")
    if tuple(int(v) for v in layout.dims) != tuple(operator.dims):
        raise ValueError("layout/operator grid mismatch")


@ti.data_oriented
class DamageAwareJFFTPreconditioner(PreconditionerBase):
    """Symmetric damage-aware ``J^-1/2 G J^-1/2`` inverse.

    The diagonal floors are preconditioner-only safeguards; ``strict_positive`` raises on a non-positive
    assembled entry (usually a sign, stencil or stiffness-convention error).
    """

    def __init__(
        self,
        layout,
        operator,
        green,
        diag_floor_relative=1.0e-12,
        diag_floor_absolute=0.0,
        strict_positive=True,
    ):
        _validate_layout(layout, operator)
        if green.operator is not operator:
            raise ValueError("green preconditioner and Jacobi scaling must share one operator")
        self.layout = layout
        self.operator = operator
        self.green = green
        self.dims = tuple(operator.dims)
        self.device = operator.device
        self.dtype = operator.torch_dtype

        if any((n % 2) != 0 for n in self.dims):
            raise ValueError(
                "the exact 24-action parity diagonal requires even dimensions; "
                f"got {self.dims}. Use a wider graph coloring for odd grids."
            )
        self.diag_floor_relative = float(diag_floor_relative)
        self.diag_floor_absolute = float(diag_floor_absolute)
        self.strict_positive = bool(strict_positive)
        if (
            not math.isfinite(self.diag_floor_relative)
            or self.diag_floor_relative < 0.0
            or not math.isfinite(self.diag_floor_absolute)
            or self.diag_floor_absolute < 0.0
        ):
            raise ValueError("Jacobi floors must be finite and non-negative")

        shape = (*self.dims, 3)
        self._in = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self._out = torch.zeros_like(self._in)
        self._comb = torch.zeros_like(self._in)
        self._response = torch.zeros_like(self._in)
        self._scaled = torch.zeros_like(self._in)
        self._green_out = torch.zeros_like(self._in)
        self.diagonal = torch.zeros_like(self._in)
        self.jacobi_sqrt = torch.ones_like(self._in)

        self.assemblies = 0
        self.apply_calls = 0
        self.field_apply_calls = 0
        self._field_tree = None
        self._tensor_diag_stale = False
        self.operator_actions_for_setup = 0
        self.setup_seconds = 0.0
        self.diag_min = float("nan")
        self.diag_max = float("nan")
        self.floor_value = float("nan")
        self.floored_entries = 0
        self.nonpositive_entries = 0

    def enable_field_path(self):
        if self._field_tree is not None:
            return
        self._field_diagonal, self._field_sqrt, self._field_comb, self._field_response = (
            ti.Vector.field(3, self.operator.dtype) for _ in range(4)
        )
        self._field_mean = ti.Vector.field(3, ti.f64)
        self._field_bounds = ti.Vector.field(2, ti.f64)
        self._field_checks = ti.Vector.field(3, ti.i32)
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, self.dims).place(
            self._field_diagonal, self._field_sqrt, self._field_comb, self._field_response
        )
        builder.place(self._field_mean, self._field_bounds, self._field_checks)
        self._field_tree = builder.finalize()
        self._field_ready = False

    @ti.kernel
    def _field_fill_comb(self, a: ti.i32, b: ti.i32, c: ti.i32, comp: ti.i32):
        for i, j, k in self._field_comb:
            v = ti.Vector.zero(self.operator.dtype, 3)
            if i % 2 == a and j % 2 == b and k % 2 == c:
                v[comp] = 1.0
            self._field_comb[i, j, k] = v

    @ti.kernel
    def _field_capture_diag(self, a: ti.i32, b: ti.i32, c: ti.i32, comp: ti.i32):
        for i, j, k in self._field_comb:
            if i % 2 == a and j % 2 == b and k % 2 == c:
                self._field_diagonal[i, j, k][comp] = self._field_response[i, j, k][comp]

    @ti.kernel
    def _field_collect_bounds(self):
        self._field_bounds[None] = ti.Vector([1.7976931348623157e308, -1.7976931348623157e308])
        self._field_checks[None] = ti.Vector.zero(ti.i32, 3)
        for I in ti.grouped(self._field_diagonal):
            for a in ti.static(range(3)):
                v = self._field_diagonal[I][a]
                if ti.math.isnan(v) or ti.math.isinf(v):
                    ti.atomic_add(self._field_checks[None][0], 1)
                else:
                    ti.atomic_min(self._field_bounds[None][0], v)
                    ti.atomic_max(self._field_bounds[None][1], v)
                    if v <= 0.0:
                        ti.atomic_add(self._field_checks[None][1], 1)

    @ti.kernel
    def _field_make_sqrt(self, floor: ti.f64):
        for I in ti.grouped(self._field_diagonal):
            for a in ti.static(range(3)):
                v = self._field_diagonal[I][a]
                if v < floor:
                    ti.atomic_add(self._field_checks[None][2], 1)
                self._field_sqrt[I][a] = ti.rsqrt(ti.max(v, floor))

    def _assemble_fields(self):
        t0 = time.perf_counter()
        for comp in range(3):
            for a, b, c in itertools.product((0, 1), repeat=3):
                self._field_fill_comb(a, b, c, comp)
                self.operator.apply(self._field_response, self._field_comb)
                self._field_capture_diag(a, b, c, comp)
        self._field_collect_bounds()
        invalid, nonpositive, _ = map(int, self._field_checks[None])
        lo, hi = map(float, self._field_bounds[None])
        if invalid:
            raise RuntimeError("assembled J-FFT diagonal contains NaN/Inf")
        if (self.strict_positive and nonpositive) or hi <= 0.0:
            raise RuntimeError(f"J-FFT diagonal is not positive: min={lo:.6e}, max={hi:.6e}")
        floor = max(self.diag_floor_absolute, self.diag_floor_relative * hi)
        if floor <= 0.0:
            floor = torch.finfo(self.dtype).tiny
        self._field_make_sqrt(floor)
        self.diag_min, self.diag_max, self.floor_value = lo, hi, floor
        self.nonpositive_entries = nonpositive
        self.floored_entries = int(self._field_checks[None][2])
        self.assemblies += 1
        self.operator_actions_for_setup += 24
        self.setup_seconds += time.perf_counter() - t0
        self._tensor_diag_stale = True
        self._field_ready = True

    @ti.kernel
    def _scale_field(self, out: ti.template(), source: ti.template()):
        for I in ti.grouped(out):
            out[I] = self._field_sqrt[I] * source[I]

    @ti.kernel
    def _remove_field_mean(self, out: ti.template(), count: ti.f64):
        self._field_mean[None] = ti.Vector.zero(ti.f64, 3)
        for I in ti.grouped(out):
            self._field_mean[None] += out[I] / count
        for I in ti.grouped(out):
            out[I] -= self._field_mean[None]

    def _sync_tensor_diagonal(self):
        if self._tensor_diag_stale:
            _copy_vector_field_to_ndarray(self.diagonal, self._field_diagonal)
            _copy_vector_field_to_ndarray(self.jacobi_sqrt, self._field_sqrt)
            ti.sync()
            self._tensor_diag_stale = False

    def close_field_path(self):
        if self._field_tree is not None:
            self._sync_tensor_diagonal()
            ti.sync()
            self._field_tree.destroy()
            self._field_tree = None

    @torch.no_grad()
    def assemble(self) -> None:
        """Rebuild the exact diagonal (24 actions); refresh the operator's damage first."""
        if self._field_tree is not None:
            self._assemble_fields()
            return
        t0 = time.perf_counter()
        self.diagonal.zero_()
        actions = 0

        for component in range(3):
            for offset in itertools.product((0, 1), repeat=3):
                self._comb.zero_()
                view = self._comb[
                    offset[0] :: 2,
                    offset[1] :: 2,
                    offset[2] :: 2,
                    component,
                ]
                view.fill_(1.0)
                self.operator.apply_torch(self._response, self._comb)
                self.diagonal[
                    offset[0] :: 2,
                    offset[1] :: 2,
                    offset[2] :: 2,
                    component,
                ].copy_(
                    self._response[
                        offset[0] :: 2,
                        offset[1] :: 2,
                        offset[2] :: 2,
                        component,
                    ]
                )
                actions += 1

        if not bool(torch.isfinite(self.diagonal).all().item()):
            raise RuntimeError("assembled J-FFT diagonal contains NaN/Inf")
        raw_min = float(self.diagonal.min().item())
        raw_max = float(self.diagonal.max().item())
        nonpositive = int((self.diagonal <= 0.0).sum().item())
        self.nonpositive_entries = nonpositive
        if self.strict_positive and nonpositive:
            raise RuntimeError(
                "J-FFT diagonal is not strictly positive: "
                f"min={raw_min:.6e}, max={raw_max:.6e}, "
                f"nonpositive_entries={nonpositive}. This normally indicates "
                "an operator-sign or stiffness-convention defect."
            )
        if not raw_max > 0.0:
            raise RuntimeError(f"J-FFT diagonal has no positive scale (max={raw_max:.6e})")

        floor = max(self.diag_floor_absolute, self.diag_floor_relative * raw_max)
        if floor <= 0.0:
            floor = torch.finfo(self.dtype).tiny
        floored = int((self.diagonal < floor).sum().item())
        self.jacobi_sqrt.copy_(torch.clamp(self.diagonal, min=floor).rsqrt())

        self.assemblies += 1
        self.operator_actions_for_setup += actions
        self.setup_seconds += time.perf_counter() - t0
        self.diag_min = raw_min
        self.diag_max = raw_max
        self.floor_value = float(floor)
        self.floored_entries = floored
        _torch_sync(self.jacobi_sqrt)

    @torch.no_grad()
    def apply_tensor(self, out: torch.Tensor, rhs: torch.Tensor) -> None:
        if self.assemblies == 0:
            raise RuntimeError(
                "DamageAwareJFFTPreconditioner.apply called before assemble(); "
                "rebuild after each damage update and before PCG"
            )
        expected = (*self.dims, 3)
        if tuple(rhs.shape) != expected or tuple(out.shape) != expected:
            raise ValueError(f"expected torch tensors with shape {expected}")
        self._sync_tensor_diagonal()
        torch.mul(self.jacobi_sqrt, rhs, out=self._scaled)
        self.green.apply_tensor(self._green_out, self._scaled)
        torch.mul(self.jacobi_sqrt, self._green_out, out=out)
        out.sub_(out.mean(dim=(0, 1, 2), keepdim=True))
        self.apply_calls += 1

    def apply(self, z, r) -> None:
        if self._field_tree is not None:
            if not self._field_ready:
                raise RuntimeError("assemble the field-native JFFT diagonal before PCG")
            self._scale_field(self._field_comb, r)
            self.green.apply(self._field_response, self._field_comb)
            self._scale_field(z, self._field_response)
            self._remove_field_mean(z, float(math.prod(self.dims)))
            self.field_apply_calls += 1
            self.apply_calls += 1
            return
        _copy_vector_field_to_ndarray(self._in, r)
        ti.sync()
        with torch.no_grad():
            self.apply_tensor(self._out, self._in)
        _torch_sync(self._out)
        _copy_ndarray_to_vector_field(z, self._out)
        ti.sync()

    def apply_and_rz(self, z, r, out_rz) -> bool:
        return False

    def apply_metric(self, mz, x):
        raise NotImplementedError(
            "the composite inverse J^(1/2) G J^(1/2) has no cheap direct metric; use PCG"
        )

    def has_metric(self) -> bool:
        return False

    def stats(self) -> dict:
        bytes_each = self.diagonal.numel() * self.diagonal.element_size()
        return {
            "kind": "damage_aware_green_jacobi",
            "dims": list(self.dims),
            "device": str(self.device),
            "dtype": str(self.dtype),
            "assemblies": int(self.assemblies),
            "apply_calls": int(self.apply_calls),
            "setup_seconds": float(self.setup_seconds),
            "operator_actions_for_setup": int(self.operator_actions_for_setup),
            "actions_per_assembly": 24,
            "diag_min": None if math.isnan(self.diag_min) else self.diag_min,
            "diag_max": None if math.isnan(self.diag_max) else self.diag_max,
            "floor_value": None if math.isnan(self.floor_value) else self.floor_value,
            "floored_entries": int(self.floored_entries),
            "nonpositive_entries": int(self.nonpositive_entries),
            "diagonal_bytes": int(bytes_each),
            "jacobi_sqrt_bytes": int(bytes_each),
            "composition": "J^-1/2 K0^+ J^-1/2",
        }


EpsHomDamage = DamageAwareJFFTPreconditioner

__all__ = ["DamageAwareJFFTPreconditioner", "EpsHomDamage"]

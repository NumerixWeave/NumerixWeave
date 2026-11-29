"""Device-resident fracture functional and reduced V0/V1 objectives.

Entry points: ``DeviceCompositeFractureEnergy``, ``DevicePureV0Energy``, ``DeviceV1Energy``.
"""

import math

import numpy as np
import taichi as ti

from ticonstit.VariationalBulkEnergyDevice import DeviceVariationalConstituentEnergy


@ti.data_oriented
class DeviceCompositeFractureEnergy:
    """Exact AT1/AT2 mixture value, gradient and Hessian action on FP64 fields.

    Local curvature ``2 * sum(f_a a0_a (1-xi_a))`` may be zero (AT1); no floor.
    """

    def __init__(self, closure, device_operator, *, voxel_volume: float) -> None:
        dims = tuple(int(n) for n in closure.dims)
        if len(dims) != 3 or any(n < 1 for n in dims):
            raise ValueError("device fracture functional requires a nonempty 3D lattice")
        if tuple(device_operator.dims) != dims or device_operator.dtype != ti.f64:
            raise ValueError("device operator must match the closure lattice and use FP64")
        if not math.isfinite(voxel_volume) or voxel_volume <= 0.0:
            raise ValueError("voxel_volume must be finite and positive")
        self.dims = dims
        self.operator = device_operator
        self.voxel_volume = float(voxel_volume)
        linear = np.zeros(dims, dtype=np.float64)
        quadratic = np.zeros(dims, dtype=np.float64)
        for phase, profile in enumerate(closure.profiles):
            coeff = closure.fractions[..., phase] * profile.local_coefficient
            linear += coeff * profile.xi
            quadratic += coeff * (1.0 - profile.xi)
        self._linear = ti.field(ti.f64, shape=dims)
        self._quadratic = ti.field(ti.f64, shape=dims)
        self._spectral = ti.field(ti.f64, shape=dims)
        self._spectral_direction = ti.field(ti.f64, shape=dims)
        self._local_sum = ti.field(ti.f64, shape=())
        self._gradient_sum = ti.field(ti.f64, shape=())
        self._quadratic_sum = ti.field(ti.f64, shape=())
        self._linear.from_numpy(linear)
        self._quadratic.from_numpy(quadratic)

    def _check_field(self, field, name: str) -> None:
        if tuple(getattr(field, "shape", ())) != self.dims or field.dtype != ti.f64:
            raise ValueError(f"{name} must be an FP64 scalar field of shape {self.dims}")
        if field in (self._spectral, self._spectral_direction):
            raise ValueError(f"{name} aliases internal spectral scratch")

    @ti.kernel
    def _reduce_value(self, damage: ti.template(), spectral: ti.template()):
        self._local_sum[None] = 0.0
        self._gradient_sum[None] = 0.0
        for I in ti.grouped(damage):
            d = damage[I]
            ti.atomic_add(self._local_sum[None], self._linear[I] * d + self._quadratic[I] * d * d)
            ti.atomic_add(self._gradient_sum[None], d * spectral[I])

    def value(self, damage) -> float:
        self._check_field(damage, "damage")
        self.operator.apply_gradient(self._spectral, damage)
        self._reduce_value(damage, self._spectral)
        return self.voxel_volume * (
            float(self._local_sum[None]) + 0.5 * float(self._gradient_sum[None])
        )

    @ti.kernel
    def _assemble_gradient(self, damage: ti.template(), out: ti.template()):
        for I in ti.grouped(damage):
            out[I] = self._linear[I] + 2.0 * self._quadratic[I] * damage[I] + self._spectral[I]

    def gradient(self, out, damage) -> None:
        self._check_field(out, "out")
        self._check_field(damage, "damage")
        if out is damage:
            raise ValueError("gradient output must not alias damage")
        self.operator.apply_gradient(self._spectral, damage)
        self._assemble_gradient(damage, out)

    @ti.kernel
    def _assemble_hvp(self, direction: ti.template(), out: ti.template()):
        for I in ti.grouped(direction):
            out[I] = 2.0 * self._quadratic[I] * direction[I] + self._spectral[I]

    def hessian_action(self, out, direction) -> None:
        self._check_field(out, "out")
        self._check_field(direction, "direction")
        if out is direction:
            raise ValueError("Hessian output must not alias direction")
        self.operator.apply_gradient(self._spectral, direction)
        self._assemble_hvp(direction, out)

    @ti.kernel
    def _reduce_change(
        self,
        damage: ti.template(),
        increment: ti.template(),
        spectral_damage: ti.template(),
        spectral_increment: ti.template(),
    ):
        self._local_sum[None] = 0.0
        self._gradient_sum[None] = 0.0
        self._quadratic_sum[None] = 0.0
        for I in ti.grouped(damage):
            d = damage[I]
            v = increment[I]
            ti.atomic_add(
                self._local_sum[None],
                self._linear[I] * v + self._quadratic[I] * (2.0 * d * v + v * v),
            )
            ti.atomic_add(self._gradient_sum[None], v * spectral_damage[I])
            ti.atomic_add(self._quadratic_sum[None], v * spectral_increment[I])

    def energy_change(self, damage, increment) -> float:
        self._check_field(damage, "damage")
        self._check_field(increment, "increment")
        self.operator.apply_gradient(self._spectral, damage)
        self.operator.apply_gradient(self._spectral_direction, increment)
        self._reduce_change(damage, increment, self._spectral, self._spectral_direction)
        return self.voxel_volume * (
            float(self._local_sum[None])
            + float(self._gradient_sum[None])
            + 0.5 * float(self._quadratic_sum[None])
        )


@ti.data_oriented
class DevicePureV0Energy:
    """Pure-material V0 objective (no local laminate unknowns; pair/V1 boxels excluded)."""

    def __init__(
        self,
        law,
        fracture: DeviceCompositeFractureEnergy,
        projector,
        *,
        strain_scale: float,
        energy_density_scale: float,
        macro_strain,
    ) -> None:
        if law.split != "full_scalar":
            raise ValueError("pure V0 device route requires the declared full_scalar law")
        if not math.isfinite(strain_scale) or strain_scale <= 0.0:
            raise ValueError("strain_scale must be finite and positive")
        if not math.isfinite(energy_density_scale) or energy_density_scale <= 0.0:
            raise ValueError("energy_density_scale must be finite and positive")
        macro = np.asarray(macro_strain, dtype=np.float64)
        if macro.shape != (3, 3) or not np.all(np.isfinite(macro)):
            raise ValueError("macro_strain must be a finite 3x3 tensor")
        self.dims = fracture.dims
        self.fracture = fracture
        self.projector = projector
        self.bulk = DeviceVariationalConstituentEnergy(law, self.dims)
        self.strain_scale = float(strain_scale)
        self.energy_density_scale = float(energy_density_scale)
        self._macro = ti.Matrix.field(3, 3, ti.f64, shape=())
        self._macro[None] = 0.5 * (macro + macro.T)
        self._strain = ti.Matrix.field(3, 3, ti.f64, shape=self.dims)
        self._strain_direction = ti.Matrix.field(3, 3, ti.f64, shape=self.dims)
        self._stress = ti.Matrix.field(3, 3, ti.f64, shape=self.dims)
        self._stress_action = ti.Matrix.field(3, 3, ti.f64, shape=self.dims)
        self._projected = ti.Matrix.field(3, 3, ti.f64, shape=self.dims)
        self._bulk_energy = ti.field(ti.f64, shape=self.dims)
        self._drive = ti.field(ti.f64, shape=self.dims)
        self._drive_action = ti.field(ti.f64, shape=self.dims)
        self._fracture_gradient = ti.field(ti.f64, shape=self.dims)
        self._frozen_damage = ti.field(ti.f64, shape=self.dims)
        self._bulk_sum = ti.field(ti.f64, shape=())
        self._frozen = False

    @ti.kernel
    def _physical_strain(self, strain_hat: ti.template()):
        for I in ti.grouped(strain_hat):
            self._strain[I] = self._macro[None] + self.strain_scale * 0.5 * (
                strain_hat[I] + strain_hat[I].transpose()
            )

    @ti.kernel
    def _physical_direction(self, direction: ti.template()):
        for I in ti.grouped(direction):
            self._strain_direction[I] = (
                self.strain_scale * 0.5 * (direction[I] + direction[I].transpose())
            )

    @ti.kernel
    def _reduce_bulk(self):
        self._bulk_sum[None] = 0.0
        for I in ti.grouped(self._bulk_energy):
            ti.atomic_add(self._bulk_sum[None], self._bulk_energy[I])

    @ti.kernel
    def _assemble_gradient(self, mechanical_out: ti.template(), damage_out: ti.template()):
        for I in ti.grouped(damage_out):
            mechanical_out[I] = self.strain_scale / self.energy_density_scale * self._projected[I]
            damage_out[I] = (
                self._drive[I] + self._fracture_gradient[I]
            ) / self.energy_density_scale

    def value_and_gradient(self, strain_hat, damage, mechanical_out, damage_out) -> float:
        self._frozen = False
        self.fracture._check_field(damage, "damage")
        self.fracture._check_field(damage_out, "damage_out")
        self.bulk._check(strain_hat, "strain_hat", tensor=True)
        self.bulk._check(mechanical_out, "mechanical_out", tensor=True)
        if damage_out is damage or mechanical_out is strain_hat:
            raise ValueError("gradient outputs must not alias candidate fields")
        self._physical_strain(strain_hat)
        self.bulk.evaluate(self._strain, damage, self._bulk_energy, self._stress, self._drive)
        fracture_energy = self.fracture.value(damage)
        self.fracture.gradient(self._fracture_gradient, damage)
        self.projector.project(self._projected, self._stress)
        self._assemble_gradient(mechanical_out, damage_out)
        self._reduce_bulk()
        total_volume = math.prod(self.dims) * self.fracture.voxel_volume
        self._frozen = False
        return (self.fracture.voxel_volume * float(self._bulk_sum[None]) + fracture_energy) / (
            total_volume * self.energy_density_scale
        )

    @ti.kernel
    def _copy_frozen_damage(self, damage: ti.template()):
        for I in ti.grouped(damage):
            self._frozen_damage[I] = damage[I]

    def freeze_hessian(self, strain_hat, damage) -> None:
        self._frozen = False
        self.bulk._check(strain_hat, "strain_hat", tensor=True)
        self.fracture._check_field(damage, "damage")
        self.bulk._validate_damage(damage)
        self._physical_strain(strain_hat)
        self._copy_frozen_damage(damage)
        self._frozen = True

    @ti.kernel
    def _assemble_hvp(self, mechanical_out: ti.template(), damage_out: ti.template()):
        for I in ti.grouped(damage_out):
            mechanical_out[I] = self.strain_scale / self.energy_density_scale * self._projected[I]
            damage_out[I] = (
                self._drive_action[I] + self._fracture_gradient[I]
            ) / self.energy_density_scale

    def hessian_action(
        self, mechanical_direction, damage_direction, mechanical_out, damage_out
    ) -> None:
        if not self._frozen:
            raise RuntimeError("freeze_hessian must bind the base mechanics before an HVP")
        self.fracture._check_field(damage_direction, "damage_direction")
        self.fracture._check_field(damage_out, "damage_out")
        self.bulk._check(mechanical_direction, "mechanical_direction", tensor=True)
        self.bulk._check(mechanical_out, "mechanical_out", tensor=True)
        if damage_out is damage_direction or mechanical_out is mechanical_direction:
            raise ValueError("Hessian outputs must not alias directions")
        self._physical_direction(mechanical_direction)
        self.bulk.hessian_action(
            self._strain,
            self._frozen_damage,
            self._strain_direction,
            damage_direction,
            self._stress_action,
            self._drive_action,
        )
        self.fracture.hessian_action(self._fracture_gradient, damage_direction)
        self.projector.project(self._projected, self._stress_action)
        self._assemble_hvp(mechanical_out, damage_out)


@ti.data_oriented
class DeviceV1Energy:
    """Reduced V0/V1 objective; HVP uses the factors of the latest successful settlement."""

    def __init__(
        self,
        local,
        fracture: DeviceCompositeFractureEnergy,
        projector,
        *,
        strain_scale: float,
        energy_density_scale: float,
        macro_strain,
        local_tolerance: float = 1e-9,
    ) -> None:
        if local.dims != fracture.dims:
            raise ValueError("local and fracture lattices must match")
        if not math.isfinite(strain_scale) or strain_scale <= 0.0:
            raise ValueError("strain_scale must be finite and positive")
        if not math.isfinite(energy_density_scale) or energy_density_scale <= 0.0:
            raise ValueError("energy_density_scale must be finite and positive")
        macro = np.asarray(macro_strain, dtype=np.float64)
        if macro.shape != (3, 3) or not np.all(np.isfinite(macro)):
            raise ValueError("macro_strain must be a finite 3x3 tensor")
        self.dims = fracture.dims
        self.local = local
        self.fracture = fracture
        self.projector = projector
        self.strain_scale = float(strain_scale)
        self.energy_density_scale = float(energy_density_scale)
        self.local_tolerance = float(local_tolerance)
        self._macro = ti.Matrix.field(3, 3, ti.f64, shape=())
        self._macro[None] = 0.5 * (macro + macro.T)
        self._strain = ti.Matrix.field(3, 3, ti.f64, shape=self.dims)
        self._strain_direction = ti.Matrix.field(3, 3, ti.f64, shape=self.dims)
        self._stress_action = ti.Matrix.field(3, 3, ti.f64, shape=self.dims)
        self._drive_action = ti.field(ti.f64, shape=self.dims)
        self._projected = ti.Matrix.field(3, 3, ti.f64, shape=self.dims)
        self._fracture_gradient = ti.field(ti.f64, shape=self.dims)
        self._local_sum = ti.field(ti.f64, shape=())
        self._frozen = False
        self._frozen_generation = None
        self.macro_strain = 0.5 * (macro + macro.T)
        self.macro_strain.setflags(write=False)

    def set_macro_strain(self, value):
        """Install a load target outside candidate evaluation."""
        macro = np.array(value, dtype=np.float64, copy=True)
        if (
            macro.shape != (3, 3)
            or not np.all(np.isfinite(macro))
            or not np.allclose(macro, macro.T, rtol=0.0, atol=1e-14)
        ):
            raise ValueError("macro strain must be a finite symmetric 3x3 tensor")
        macro.setflags(write=False)
        self._macro[None] = macro
        self.macro_strain = macro
        self._frozen = False
        self._frozen_generation = None

    @ti.kernel
    def _restore_physical_strain(self):
        for I in ti.grouped(self._strain):
            self._strain[I] = self.local.strain_base[I]

    def restore_linearization(self, snapshot):
        """Restore saved local factors; no constitutive or equilibrium solve."""
        self.local.restore_snapshot(snapshot)
        self._restore_physical_strain()
        self._frozen = snapshot.valid
        self._frozen_generation = self.local.generation if snapshot.valid else None

    def bind_accepted_state(self, seed_q, accepted_z) -> None:
        """Bind a copied accepted anchor for all sibling candidate evaluations."""
        self.local.bind_accepted_state(seed_q, accepted_z)
        self._frozen = False
        self._frozen_generation = None

    @ti.kernel
    def _physical_strain(self, strain_hat: ti.template()):
        for I in ti.grouped(strain_hat):
            self._strain[I] = self._macro[None] + self.strain_scale * 0.5 * (
                strain_hat[I] + strain_hat[I].transpose()
            )

    @ti.kernel
    def _physical_direction(self, direction: ti.template()):
        for I in ti.grouped(direction):
            self._strain_direction[I] = (
                self.strain_scale * 0.5 * (direction[I] + direction[I].transpose())
            )

    @ti.kernel
    def _reduce_local(self):
        self._local_sum[None] = 0.0
        for I in ti.grouped(self.local.energy):
            ti.atomic_add(self._local_sum[None], self.local.energy[I])

    @ti.kernel
    def _assemble_gradient(self, mechanical_out: ti.template(), damage_out: ti.template()):
        for I in ti.grouped(damage_out):
            mechanical_out[I] = self.strain_scale / self.energy_density_scale * self._projected[I]
            damage_out[I] = (
                self.local.envelope_drive[I] + self._fracture_gradient[I]
            ) / self.energy_density_scale

    def value_and_gradient(self, strain_hat, damage, mechanical_out, damage_out) -> float:
        self.local.yarn._check(strain_hat, "strain_hat", tensor=True)
        self.local.yarn._check(mechanical_out, "mechanical_out", tensor=True)
        self.fracture._check_field(damage, "damage")
        self.fracture._check_field(damage_out, "damage_out")
        if mechanical_out is strain_hat or damage_out is damage:
            raise ValueError("gradient outputs must not alias candidate fields")
        self._frozen = False
        self._frozen_generation = None
        self.local.restore_accepted_state()
        self._physical_strain(strain_hat)
        failed = self.local.settle(self._strain, damage, tolerance=self.local_tolerance)
        if failed:
            raise RuntimeError(
                f"local_minimization_failed in {failed} voxel(s): {self.local.failure_context()}"
            )
        fracture_energy = self.fracture.value(damage)
        self.fracture.gradient(self._fracture_gradient, damage)
        self.projector.project(self._projected, self.local.envelope_stress)
        self._assemble_gradient(mechanical_out, damage_out)
        self._reduce_local()
        total_volume = math.prod(self.dims) * self.fracture.voxel_volume
        self._frozen = True
        self._frozen_generation = self.local.generation
        return (self.fracture.voxel_volume * float(self._local_sum[None]) + fracture_energy) / (
            total_volume * self.energy_density_scale
        )

    @ti.kernel
    def _assemble_hvp(self, mechanical_out: ti.template(), damage_out: ti.template()):
        for I in ti.grouped(damage_out):
            mechanical_out[I] = self.strain_scale / self.energy_density_scale * self._projected[I]
            damage_out[I] = (
                self._drive_action[I] + self._fracture_gradient[I]
            ) / self.energy_density_scale

    def hessian_action(
        self, mechanical_direction, damage_direction, mechanical_out, damage_out
    ) -> None:
        if not self._frozen:
            raise RuntimeError("V1 Hessian requires a successful coherent evaluation")
        if self.local.generation != self._frozen_generation:
            raise RuntimeError("V1 frozen factors were invalidated by another local operation")
        self.local.yarn._check(mechanical_direction, "mechanical_direction", tensor=True)
        self.local.yarn._check(mechanical_out, "mechanical_out", tensor=True)
        self.fracture._check_field(damage_direction, "damage_direction")
        self.fracture._check_field(damage_out, "damage_out")
        if mechanical_out is mechanical_direction or damage_out is damage_direction:
            raise ValueError("Hessian outputs must not alias directions")
        self._physical_direction(mechanical_direction)
        self.local.hessian_action(
            self._strain_direction,
            damage_direction,
            self._stress_action,
            self._drive_action,
        )
        self.fracture.hessian_action(self._fracture_gradient, damage_direction)
        self.projector.project(self._projected, self._stress_action)
        self._assemble_hvp(mechanical_out, damage_out)

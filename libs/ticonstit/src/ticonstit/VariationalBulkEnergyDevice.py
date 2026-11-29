"""Batched FP64 full-scalar constituent potential on a 3-D Taichi lattice.

Parameters come from a ``VariationalConstituentEnergy`` host law; strains,
damage, stress/drive and Hessian directions stay in Taichi fields.
"""

import numpy as np
import taichi as ti


@ti.data_oriented
class DeviceVariationalConstituentEnergy:
    """Quadratic-AT1 full-scalar energy and exact field derivatives; other splits are rejected."""

    def __init__(self, law, dims, *, stiffness_mandel=None) -> None:
        self.dims = tuple(int(n) for n in dims)
        if len(self.dims) != 3 or any(n < 1 for n in self.dims):
            raise ValueError("constituent device batch requires a nonempty 3D lattice")
        if law.split != "full_scalar":
            raise ValueError("device constituent batch currently supports full_scalar only")
        p = law.degradation
        if (p.m, p.a1, p.a2, p.a3) != (2.0, 2.0, -0.5, 0.0):
            raise ValueError("device constituent batch requires quadratic AT1 degradation")
        self.kappa = float(p.kappa)
        # Mandel 6x6 storage: inlining the 81-term C4 contraction bloats the JIT.
        self.heterogeneous_stiffness = stiffness_mandel is not None
        if self.heterogeneous_stiffness:
            values = np.asarray(stiffness_mandel, dtype=np.float64)
            if values.shape != (*self.dims, 6, 6) or not np.all(np.isfinite(values)):
                raise ValueError("voxel stiffness must be finite with shape dims+(6,6)")
            if not np.allclose(values, values.swapaxes(-1, -2), rtol=1e-12, atol=1e-12):
                raise ValueError("voxel stiffness must be symmetric")
            self.c_mandel = ti.Matrix.field(6, 6, ti.f64, shape=self.dims)
            self.c_mandel.from_numpy(np.ascontiguousarray(values))
        else:
            self.c_mandel = ti.field(ti.f64, shape=(6, 6))
            self.c_mandel.from_numpy(np.ascontiguousarray(law.C_mandel, dtype=np.float64))
        self._invalid_damage = ti.field(ti.i32, shape=())

    def _check(self, field, name, *, tensor=False) -> None:
        if tuple(getattr(field, "shape", ())) != self.dims or field.dtype != ti.f64:
            raise ValueError(f"{name} must be an FP64 field of shape {self.dims}")
        if tensor and (getattr(field, "m", None), getattr(field, "n", None)) != (3, 3):
            raise ValueError(f"{name} must hold 3x3 tensors")
        if not tensor and getattr(field, "m", None) is not None:
            raise ValueError(f"{name} must be scalar")

    @ti.kernel
    def _count_invalid_damage(self, damage: ti.template()):
        self._invalid_damage[None] = 0
        for I in ti.grouped(damage):
            d = damage[I]
            if ti.math.isnan(d) or ti.math.isinf(d) or d < 0.0 or d > 1.0:
                ti.atomic_add(self._invalid_damage[None], 1)

    def _validate_damage(self, damage) -> None:
        """Reject an invalid resident damage field using one scalar reduction."""
        self._check(damage, "damage")
        self._count_invalid_damage(damage)
        if self._invalid_damage[None]:
            raise ValueError("damage must be finite and within [0, 1]")

    @ti.func
    def _elastic_stress(self, strain, I):
        shear = ti.sqrt(2.0)
        eps = ti.Vector(
            [
                strain[0, 0],
                strain[1, 1],
                strain[2, 2],
                shear * 0.5 * (strain[0, 1] + strain[1, 0]),
                shear * 0.5 * (strain[0, 2] + strain[2, 0]),
                shear * 0.5 * (strain[1, 2] + strain[2, 1]),
            ],
            dt=ti.f64,
        )
        result = ti.Vector.zero(ti.f64, 6)
        for i in ti.static(range(6)):
            for j in ti.static(range(6)):
                if ti.static(self.heterogeneous_stiffness):
                    result[i] += self.c_mandel[I][i, j] * eps[j]
                else:
                    result[i] += self.c_mandel[i, j] * eps[j]
        return ti.Matrix(
            [
                [result[0], result[3] / shear, result[4] / shear],
                [result[3] / shear, result[1], result[5] / shear],
                [result[4] / shear, result[5] / shear, result[2]],
            ],
            dt=ti.f64,
        )

    @ti.func
    def _elastic_energy(self, strain, stress):
        energy = 0.0
        for i, j in ti.static(ti.ndrange(3, 3)):
            energy += 0.25 * (strain[i, j] + strain[j, i]) * stress[i, j]
        return energy

    @ti.kernel
    def _evaluate(
        self,
        strain: ti.template(),
        damage: ti.template(),
        energy: ti.template(),
        stress: ti.template(),
        drive: ti.template(),
    ):
        for I in ti.grouped(damage):
            d = damage[I]
            elastic_stress = self._elastic_stress(strain[I], I)
            psi = self._elastic_energy(strain[I], elastic_stress)
            degradation = self.kappa + (1.0 - self.kappa) * (1.0 - d) ** 2
            degradation_prime = -2.0 * (1.0 - self.kappa) * (1.0 - d)
            energy[I] = degradation * psi
            stress[I] = degradation * elastic_stress
            drive[I] = degradation_prime * psi

    def evaluate(self, strain, damage, energy, stress, drive) -> None:
        self._check(strain, "strain", tensor=True)
        self._check(damage, "damage")
        self._check(energy, "energy")
        self._check(stress, "stress", tensor=True)
        self._check(drive, "drive")
        if energy is damage or drive is damage or energy is drive or stress is strain:
            raise ValueError("output fields must not alias inputs or each other")
        self._validate_damage(damage)
        self._evaluate(strain, damage, energy, stress, drive)

    @ti.kernel
    def _hessian_action(
        self,
        strain: ti.template(),
        damage: ti.template(),
        strain_direction: ti.template(),
        damage_direction: ti.template(),
        stress_action: ti.template(),
        drive_action: ti.template(),
    ):
        for I in ti.grouped(damage):
            d = damage[I]
            dd = damage_direction[I]
            elastic_stress = self._elastic_stress(strain[I], I)
            elastic_action = self._elastic_stress(strain_direction[I], I)
            psi = self._elastic_energy(strain[I], elastic_stress)
            degradation = self.kappa + (1.0 - self.kappa) * (1.0 - d) ** 2
            gp = -2.0 * (1.0 - self.kappa) * (1.0 - d)
            gpp = 2.0 * (1.0 - self.kappa)
            mixed = 0.0
            for i, j in ti.static(ti.ndrange(3, 3)):
                mixed += (
                    0.5
                    * (strain_direction[I][i, j] + strain_direction[I][j, i])
                    * (elastic_stress[i, j])
                )
            stress_action[I] = degradation * elastic_action + gp * dd * elastic_stress
            drive_action[I] = gp * mixed + gpp * psi * dd

    def hessian_action(
        self, strain, damage, strain_direction, damage_direction, stress_action, drive_action
    ) -> None:
        for name, field, tensor in (
            ("strain", strain, True),
            ("damage", damage, False),
            ("strain_direction", strain_direction, True),
            ("damage_direction", damage_direction, False),
            ("stress_action", stress_action, True),
            ("drive_action", drive_action, False),
        ):
            self._check(field, name, tensor=tensor)
        if stress_action in (strain, strain_direction) or drive_action in (
            damage,
            damage_direction,
        ):
            raise ValueError("Hessian output fields must not alias inputs")
        self._validate_damage(damage)
        self._hessian_action(
            strain, damage, strain_direction, damage_direction, stress_action, drive_action
        )

"""Batched V1 laminate energy minimization on FP64 Taichi fields.

Device twin of :mod:`CompositeLocalEnergy`; pure, perfect-bond and V1 interface
boxels use 0, 3 and 6 local coordinates.
"""

import math

import numpy as np
import taichi as ti

from . import _nw_engine
from .CohesiveVariational import VariationalInterfaceInput, VariationalInterfaceLaw
from .CompositeLocalCZM import interface_frame
from .utils.finiteness import finite_as, isnan_as
from .VariationalBulkEnergyDevice import DeviceVariationalConstituentEnergy

LOCAL_VALID = 0
LOCAL_NONPOSITIVE_CURVATURE = 1
LOCAL_NOT_CONVERGED = 2
LOCAL_REDUCED_NONSMOOTH = 3
LOCAL_NONFINITE = 4
LOCAL_ASYMMETRIC_HESSIAN = 5
LOCAL_INVALID_DAMAGE = 6

CHOLESKY_FACTOR = "solvers.cholesky_factor"
CHOLESKY_SOLVE = "solvers.cholesky_solve"

# (operation, dtype, backend) triples that take the native path by default: f64 (the only
# working dtype here) on x64, arm64 and CUDA.
QUALIFIED = frozenset(
    (operation, "f64", arch)
    for operation in (CHOLESKY_FACTOR, CHOLESKY_SOLVE)
    for arch in ("x64", "arm64", "cuda")
)


def selected_cholesky_path(operation: str) -> str:
    """``"native"`` or ``"reference"`` for ``operation`` on f64 in the kernel being compiled."""
    return _nw_engine.select_path(
        operation,
        QUALIFIED,
        dtype=str(ti.f64),
        arch=_nw_engine.current_arch_name(),
        differentiated=_nw_engine.compiling_differentiated_kernel(),
    )


def _use_native(operation: str) -> bool:
    return selected_cholesky_path(operation) == _nw_engine.NATIVE


class DeviceLocalEnergySnapshot:
    """Preallocated local state and factors; rebinding the anchor invalidates older snapshots."""

    def __init__(self, owner):
        self.owner = owner
        self.anchor_generation = -1
        self.valid = False
        self.initialized = False
        self.names = (
            "q",
            "strain_base",
            "damage_base",
            "energy",
            "envelope_stress",
            "envelope_drive",
            "factor",
            "local_hessian",
            "status",
            "iterations",
            "branch_code",
            "z_trial",
            "local_kkt",
            "min_cholesky_pivot",
            "local_symmetry_defect",
        )
        for name in self.names:
            source = getattr(owner, name)
            if name == "q":
                field = ti.Vector.field(source.n, source.dtype, shape=owner.dims)
            elif getattr(source, "m", None) is not None:
                field = ti.Matrix.field(source.n, source.m, source.dtype, shape=owner.dims)
            elif getattr(source, "n", None) is not None:
                field = ti.Vector.field(source.n, source.dtype, shape=owner.dims)
            else:
                field = ti.field(source.dtype, shape=owner.dims)
            setattr(self, name, field)
        self.fields = tuple(getattr(self, name) for name in self.names)


class DeviceLocalAcceptedSnapshot:
    """Preallocated physical-anchor backup for exception-safe publication."""

    def __init__(self, owner):
        self.owner = owner
        self.q = ti.Vector.field(6, ti.f64, shape=owner.dims)
        self.z = ti.field(ti.f64, shape=owner.dims)
        self.generation = -1


@ti.data_oriented
class DeviceLocalLaminateEnergy:
    """Resident six-coordinate V1 local minimizer; never mutates accepted ``z``."""

    def __init__(
        self,
        yarn_law,
        matrix_law,
        interface_params,
        *,
        fractions_yarn,
        area_density,
        normals,
        accepted_interface_damage,
        constituent_stiffnesses=None,
    ) -> None:
        fy = np.asarray(fractions_yarn, dtype=np.float64)
        area = np.asarray(area_density, dtype=np.float64)
        normals = np.asarray(normals, dtype=np.float64)
        zn = np.asarray(accepted_interface_damage, dtype=np.float64)
        dims = tuple(int(n) for n in fy.shape)
        if len(dims) != 3 or any(n < 1 for n in dims):
            raise ValueError("local device batch requires a nonempty 3D lattice")
        if area.shape != dims or zn.shape != dims or normals.shape != (*dims, 3):
            raise ValueError("local geometry/history field shapes disagree")
        if (
            not np.all(np.isfinite(fy))
            or not np.all(np.isfinite(area))
            or not np.all(np.isfinite(zn))
            or not np.all(np.isfinite(normals))
            or np.any(fy < 0.0)
            or np.any(fy > 1.0)
            or np.any(area < 0.0)
            or np.any(zn < 0.0)
            or np.any(zn > 1.0)
        ):
            raise ValueError("local device batch requires finite geometry and valid accepted z")
        pure = np.minimum(fy, 1.0 - fy) <= 1e-14
        if np.any(pure & (area > 0.0)):
            raise ValueError("a pure constituent cannot carry positive interface area")
        dimensions = np.where(pure, 0, np.where(area == 0.0, 3, 6)).astype(np.int32)
        if interface_params is None and np.any(dimensions == 6):
            raise ValueError("positive interface area requires a variational interface law")
        frames = np.empty((*dims, 3, 3), dtype=np.float64)
        for index in np.ndindex(dims):
            frames[index] = (
                np.eye(3)
                if dimensions[index] == 0
                else np.column_stack(interface_frame(normals[index]))
            )
        self.dims = dims
        cy, cm = (None, None) if constituent_stiffnesses is None else constituent_stiffnesses
        self.yarn = DeviceVariationalConstituentEnergy(yarn_law, dims, stiffness_mandel=cy)
        self.matrix = DeviceVariationalConstituentEnergy(matrix_law, dims, stiffness_mandel=cm)
        self.has_interface = interface_params is not None
        self.interface = VariationalInterfaceLaw(interface_params) if self.has_interface else None
        self.f_y = ti.field(ti.f64, shape=dims)
        self.area = ti.field(ti.f64, shape=dims)
        self.frame = ti.Matrix.field(3, 3, ti.f64, shape=dims)
        self.z_accepted = ti.field(ti.f64, shape=dims)
        self._accepted_q = ti.Vector.field(6, ti.f64, shape=dims)
        self.local_dimension = ti.field(ti.i32, shape=dims)
        self.q = ti.Vector.field(6, ti.f64, shape=dims)
        self.strain_base = ti.Matrix.field(3, 3, ti.f64, shape=dims)
        self.damage_base = ti.field(ti.f64, shape=dims)
        self.energy = ti.field(ti.f64, shape=dims)
        self.envelope_stress = ti.Matrix.field(3, 3, ti.f64, shape=dims)
        self.envelope_drive = ti.field(ti.f64, shape=dims)
        self.factor = ti.Matrix.field(6, 6, ti.f64, shape=dims)
        self.local_hessian = ti.Matrix.field(6, 6, ti.f64, shape=dims)
        self.status = ti.field(ti.i32, shape=dims)
        self.iterations = ti.field(ti.i32, shape=dims)
        self.branch_code = ti.field(ti.i32, shape=dims)
        self.z_trial = ti.field(ti.f64, shape=dims)
        self.local_kkt = ti.field(ti.f64, shape=dims)
        self.min_cholesky_pivot = ti.field(ti.f64, shape=dims)
        self.local_symmetry_defect = ti.field(ti.f64, shape=dims)
        self._failure_count = ti.field(ti.i32, shape=())
        self._first_failure = ti.field(ti.i32, shape=())
        self._invalid_accepted = ti.field(ti.i32, shape=())
        self.f_y.from_numpy(fy)
        self.area.from_numpy(area)
        self.frame.from_numpy(frames)
        self.z_accepted.from_numpy(zn)
        self.local_dimension.from_numpy(dimensions)
        self.q.fill(0.0)
        self._first_failure[None] = math.prod(dims)
        self._valid_factors = False
        self._accepted_bound = False
        self.generation = 0
        self._anchor_generation = 0

    @ti.func
    def _sym_outer(self, vector, normal):
        return 0.5 * (vector.outer_product(normal) + normal.outer_product(vector))

    @ti.func
    def _frobenius(self, left, right):
        total = 0.0
        for i, j in ti.static(ti.ndrange(3, 3)):
            total += left[i, j] * right[i, j]
        return total

    @ti.func
    def _local_energy_increment(self, I, q, dq, gradient, damage):
        """Termwise trial-minus-base local energy; see lesson L369"""
        fy = self.f_y[I]
        fm = 1.0 - fy
        area = self.area[I]
        Q = self.frame[I]
        normal = ti.Vector([Q[0, 0], Q[1, 0], Q[2, 0]], dt=ti.f64)
        db = ti.Vector([dq[0], dq[1], dq[2]], dt=ti.f64)
        ds = ti.Vector([dq[3], dq[4], dq[5]], dt=ti.f64)
        dEy = fm * self._sym_outer(db, normal) - area * self._sym_outer(ds, normal)
        dEm = -fy * self._sym_outer(db, normal) - area * self._sym_outer(ds, normal)
        gy = self.yarn.kappa + (1.0 - self.yarn.kappa) * (1.0 - damage) ** 2
        gm = self.matrix.kappa + (1.0 - self.matrix.kappa) * (1.0 - damage) ** 2
        quadratic = 0.5 * fy * gy * self._frobenius(dEy, self.yarn._elastic_stress(dEy, I))
        quadratic += 0.5 * fm * gm * self._frobenius(dEm, self.matrix._elastic_stress(dEm, I))
        increment = gradient.dot(dq) + quadratic
        if ti.static(self.has_interface):
            separation = Q.transpose() @ ti.Vector([q[3], q[4], q[5]], dt=ti.f64)
            increment += area * self.interface.energy_remainder(
                separation, Q.transpose() @ ds, self.z_accepted[I]
            )
        return increment

    @ti.func
    def _evaluate_local(self, I, q, E, damage):
        fy = self.f_y[I]
        fm = 1.0 - fy
        area = self.area[I]
        Q = self.frame[I]
        normal = ti.Vector([Q[0, 0], Q[1, 0], Q[2, 0]], dt=ti.f64)
        b = ti.Vector([q[0], q[1], q[2]], dt=ti.f64)
        s = ti.Vector([q[3], q[4], q[5]], dt=ti.f64)
        common = E - area * self._sym_outer(s, normal)
        Ey = common + fm * self._sym_outer(b, normal)
        Em = common - fy * self._sym_outer(b, normal)
        sy0 = self.yarn._elastic_stress(Ey, I)
        sm0 = self.matrix._elastic_stress(Em, I)
        psiy = self.yarn._elastic_energy(Ey, sy0)
        psim = self.matrix._elastic_energy(Em, sm0)
        gy = self.yarn.kappa + (1.0 - self.yarn.kappa) * (1.0 - damage) ** 2
        gm = self.matrix.kappa + (1.0 - self.matrix.kappa) * (1.0 - damage) ** 2
        gyp = -2.0 * (1.0 - self.yarn.kappa) * (1.0 - damage)
        gmp = -2.0 * (1.0 - self.matrix.kappa) * (1.0 - damage)
        sy = gy * sy0
        sm = gm * sm0
        sb = fy * sy + fm * sm
        traction = ti.Vector.zero(ti.f64, 3)
        tangent_global = ti.Matrix.zero(ti.f64, 3, 3)
        interface_energy = 0.0
        interface_z = self.z_accepted[I]
        branch = 0
        margin = 1e100
        if ti.static(self.has_interface):
            local_s = Q.transpose() @ s
            inp = VariationalInterfaceInput(
                s_n=local_s[0],
                s_t1=local_s[1],
                s_t2=local_s[2],
                z_n=self.z_accepted[I],
            )
            interface = self.interface.update(inp)
            traction = Q @ ti.Vector([interface.t_n, interface.t_t1, interface.t_t2], dt=ti.f64)
            Tint = ti.Matrix(
                [
                    [interface.dtn_dsn, interface.dtn_dst1, interface.dtn_dst2],
                    [interface.dtt1_dsn, interface.dtt1_dst1, interface.dtt1_dst2],
                    [interface.dtt2_dsn, interface.dtt2_dst1, interface.dtt2_dst2],
                ],
                dt=ti.f64,
            )
            tangent_global = Q @ Tint @ Q.transpose()
            interface_energy = interface.total
            interface_z = interface.z
            if interface.zhat > self.z_accepted[I]:
                branch += 1
            if local_s[0] < 0.0:
                branch += 2
            if interface.z >= 1.0:
                branch += 4
            envelope_margin = ti.abs(
                interface.q - 1.0 / (1.0 - self.interface.eta * self.z_accepted[I])
            )
            if interface.q > 1.0:
                raw_zhat = (interface.q - 1.0) / (self.interface.eta * interface.q)
                envelope_margin = ti.min(envelope_margin, ti.abs(raw_zhat - self.z_accepted[I]))
                envelope_margin = ti.min(envelope_margin, ti.abs(raw_zhat - 1.0))
            # An envelope tie selects a one-sided tangent, not a failure; see lesson L370
            if self.z_accepted[I] >= 1.0 or envelope_margin > 1e-10:
                margin = envelope_margin
            if interface.z > 0.0:
                contact_margin = ti.abs(local_s[0]) / self.interface.s0n
                if contact_margin > 1e-10:
                    margin = ti.min(margin, contact_margin)
        traction_jump = (sy - sm) @ normal
        interface_residual = traction - sb @ normal
        grad = ti.Vector.zero(ti.f64, 6)
        for k in ti.static(range(3)):
            grad[k] = fy * fm * traction_jump[k]
            grad[k + 3] = area * interface_residual[k]
        H = ti.Matrix.zero(ti.f64, 6, 6)
        for col in ti.static(range(6)):
            db = ti.Vector.zero(ti.f64, 3)
            ds = ti.Vector.zero(ti.f64, 3)
            if ti.static(col < 3):
                db[col] = 1.0
            else:
                ds[col - 3] = 1.0
            dEy = fm * self._sym_outer(db, normal) - area * self._sym_outer(ds, normal)
            dEm = -fy * self._sym_outer(db, normal) - area * self._sym_outer(ds, normal)
            dsy = gy * self.yarn._elastic_stress(dEy, I)
            dsm = gm * self.matrix._elastic_stress(dEm, I)
            db_grad = fy * fm * ((dsy - dsm) @ normal)
            ds_grad = area * (tangent_global @ ds - (fy * dsy + fm * dsm) @ normal)
            for row in ti.static(range(3)):
                H[row, col] = db_grad[row]
                H[row + 3, col] = ds_grad[row]
        energy = fy * gy * psiy + fm * gm * psim + area * interface_energy
        drive = fy * gyp * psiy + fm * gmp * psim
        kkt = 0.0
        if self.local_dimension[I] == 3:
            kkt = traction_jump.norm()
        elif self.local_dimension[I] == 6:
            kkt = ti.max(traction_jump.norm(), interface_residual.norm())
        if self.local_dimension[I] < 6:
            margin = 1e100
            branch = 0
        return energy, grad, H, sb, drive, kkt, branch, interface_z, margin

    @ti.func
    def _cholesky(self, H):
        """Lower factor of ``H`` (lower triangle read), validity flag and smallest pivot.

        A diagonal value ``d <= 1e-12 * max(1, max |H|)`` or NaN marks ``H`` not positive
        definite; the smallest pivot is the minimum of ``d`` over the diagonal. On the
        native path (``ti.nw.solvers.cholesky_factor``, same threshold) it is recomputed as
        the minimum of ``L[i, i]**2``. After a failure the native factor is all zeros, so the
        native path returns a zero factor and a smallest pivot of exactly 0, where the
        reference returns its partial factor and the smallest ``d`` it computed (which says
        how indefinite ``H`` is). Recovering that ``d`` would mean redoing the elimination, so
        on the native path only "not positive definite" survives in the pivot that
        ``_settle`` stores and ``failure_context`` exports. No solve reads the factor after a
        failure.
        """
        L = ti.Matrix.zero(ti.f64, 6, 6)
        valid = 1
        minimum = 1e100
        scale = 1.0
        for i in ti.static(range(6)):
            for j in ti.static(range(6)):
                scale = ti.max(scale, ti.abs(H[i, j]))
        if ti.static(_use_native(CHOLESKY_FACTOR)):
            factor = ti.nw.solvers.cholesky_factor(H, diag_tol=ti.cast(1e-12 * scale, ti.f64))
            L = factor.l
            if factor.status != ti.nw.solvers.STATUS_OK:
                valid = 0
            for i in ti.static(range(6)):
                minimum = ti.min(minimum, L[i, i] * L[i, i])
        else:
            for i in ti.static(range(6)):
                for j in ti.static(range(i + 1)):
                    value = H[i, j]
                    for k in ti.static(range(j)):
                        value -= L[i, k] * L[j, k]
                    if ti.static(i == j):
                        minimum = ti.min(minimum, value)
                        if value <= 1e-12 * scale or isnan_as(value, ti.f64):
                            valid = 0
                        else:
                            L[i, j] = ti.sqrt(value)
                    else:
                        if L[j, j] <= 0.0:
                            valid = 0
                        else:
                            L[i, j] = value / L[j, j]
        return L, valid, minimum

    @ti.func
    def _solve_cholesky(self, L, rhs):
        """Solve ``L L^T x = rhs`` for a lower factor from a successful ``_cholesky``.

        The native path (``ti.nw.solvers.cholesky_solve``) wraps ``L`` as a factor with
        status OK, so like the reference it checks nothing: callers pass only valid factors.
        """
        y = ti.Vector.zero(ti.f64, 6)
        x = ti.Vector.zero(ti.f64, 6)
        if ti.static(_use_native(CHOLESKY_SOLVE)):
            factor = ti.nw.solvers.CholeskyFactor.from_tuple(
                (L, ti.nw.solvers.STATUS_OK), 6, ti.f64
            )
            x = ti.nw.solvers.cholesky_solve(factor, rhs)
        else:
            for i in ti.static(range(6)):
                value = rhs[i]
                for j in ti.static(range(i)):
                    value -= L[i, j] * y[j]
                y[i] = value / L[i, i]
            for i in ti.static(range(5, -1, -1)):
                value = y[i]
                for j in ti.static(range(i + 1, 6)):
                    value -= L[j, i] * x[j]
                x[i] = value / L[i, i]
        return x

    @ti.func
    def _negative_mode(self, H):
        """Minimum-Rayleigh probe of ``H`` by power iteration on ``shift*I - H``."""
        shift = 0.0
        for i in ti.static(range(6)):
            row = 0.0
            for j in ti.static(range(6)):
                row += ti.abs(H[i, j])
            shift = ti.max(shift, row)
        direction = ti.Vector([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dt=ti.f64)
        direction /= direction.norm()
        for _ in range(32):
            next_direction = shift * direction - H @ direction
            norm = next_direction.norm()
            if norm > 0.0 and not isnan_as(norm, ti.f64):
                direction = next_direction / norm
        return direction, direction.dot(H @ direction)

    @ti.kernel
    def _settle(self, strain: ti.template(), damage: ti.template(), tolerance: ti.f64):
        self._failure_count[None] = 0
        self._first_failure[None] = self.dims[0] * self.dims[1] * self.dims[2]
        for I in ti.grouped(damage):
            q = self.q[I]
            dimension = self.local_dimension[I]
            for a in ti.static(range(6)):
                if a >= dimension:
                    q[a] = 0.0
            E = 0.5 * (strain[I] + strain[I].transpose())
            d = damage[I]
            finite_damage = finite_as(d, ti.f64)
            invalid_damage = not finite_damage or d < 0.0 or d > 1.0
            if invalid_damage:
                self.q[I] = q
                self.strain_base[I] = E
                self.damage_base[I] = d
                self.energy[I] = 0.0
                self.envelope_stress[I] = ti.Matrix.zero(ti.f64, 3, 3)
                self.envelope_drive[I] = 0.0
                self.local_hessian[I] = ti.Matrix.zero(ti.f64, 6, 6)
                self.factor[I] = ti.Matrix.zero(ti.f64, 6, 6)
                self.status[I] = LOCAL_NONFINITE if not finite_damage else LOCAL_INVALID_DAMAGE
                self.iterations[I] = 0
                self.branch_code[I] = 0
                self.z_trial[I] = self.z_accepted[I]
                self.local_kkt[I] = 0.0
                self.min_cholesky_pivot[I] = 0.0
                self.local_symmetry_defect[I] = 0.0
                ti.atomic_add(self._failure_count[None], 1)
                ordinal = (I[0] * self.dims[1] + I[1]) * self.dims[2] + I[2]
                ti.atomic_min(self._first_failure[None], ordinal)
                continue
            local_status = LOCAL_NOT_CONVERGED
            accepted = 0
            radius = 0.05
            iteration = 0
            for step in range(40):
                iteration = step + 1
                value, grad, H, _stress, _drive, kkt, _branch, _z, margin = self._evaluate_local(
                    I, q, E, d
                )
                scale_b = ti.max(E.norm(), 1e-8)
                scale_s = 1.0
                if ti.static(self.has_interface):
                    scale_s = ti.max(ti.min(self.interface.s0n, self.interface.s0t), 1e-14)
                    scale_b = ti.max(scale_b, self.area[I] * scale_s)
                scales = ti.Vector(
                    [scale_b, scale_b, scale_b, scale_s, scale_s, scale_s], dt=ti.f64
                )
                gs = ti.Vector.zero(ti.f64, 6)
                Hs = ti.Matrix.zero(ti.f64, 6, 6)
                for a in ti.static(range(6)):
                    if a < dimension:
                        gs[a] = scales[a] * grad[a]
                    for b in ti.static(range(6)):
                        if a < dimension and b < dimension:
                            Hs[a, b] = scales[a] * H[a, b] * scales[b]
                        elif a == b and a >= dimension:
                            Hs[a, b] = 1.0
                Ls, positive, _pivot = self._cholesky(Hs)
                if positive == 1 and gs.norm() <= tolerance and kkt <= tolerance:
                    local_status = LOCAL_VALID
                    break
                p = ti.Vector.zero(ti.f64, 6)
                if positive == 0:
                    mode, curvature = self._negative_mode(Hs)
                    if curvature >= -1e-10 or isnan_as(curvature, ti.f64):
                        local_status = LOCAL_NONPOSITIVE_CURVATURE
                        break
                    p = radius * mode
                    if gs.dot(p) > 0.0:
                        p = -p
                else:
                    p = self._solve_cholesky(Ls, -gs)
                    pnorm = p.norm()
                    if pnorm > radius:
                        p *= radius / pnorm
                pnorm = p.norm()
                accepted_this_step = 0
                for _trial in range(8):
                    predicted = -gs.dot(p) - 0.5 * p.dot(Hs @ p)
                    if predicted > 0.0 and not isnan_as(predicted, ti.f64):
                        dq = scales * p
                        actual = -self._local_energy_increment(I, q, dq, grad, d)
                        if actual > 0.1 * predicted:
                            q += dq
                            accepted += 1
                            accepted_this_step = 1
                            if actual > 0.75 * predicted and pnorm >= 0.9 * radius:
                                radius = ti.min(2.0 * radius, 1.0)
                            break
                    radius *= 0.25
                    p *= 0.25
                if accepted_this_step == 0:
                    local_status = LOCAL_NOT_CONVERGED
                    break
            value, grad, H, stress, drive, kkt, branch, z, margin = self._evaluate_local(I, q, E, d)
            for a in ti.static(range(6)):
                if a >= dimension:
                    for b in ti.static(range(6)):
                        H[a, b] = 0.0
                        H[b, a] = 0.0
                    H[a, a] = 1.0
            symmetry_defect = 0.0
            curvature_scale = 1.0
            for a, b in ti.static(ti.ndrange(6, 6)):
                symmetry_defect = ti.max(symmetry_defect, ti.abs(H[a, b] - H[b, a]))
                curvature_scale = ti.max(curvature_scale, ti.abs(H[a, b]))
            factor, positive, pivot = self._cholesky(H)
            if not finite_as(value, ti.f64) or not finite_as(kkt, ti.f64):
                local_status = LOCAL_NONFINITE
            elif local_status == LOCAL_VALID and margin <= 1e-10:
                local_status = LOCAL_REDUCED_NONSMOOTH
            elif local_status == LOCAL_VALID and symmetry_defect > 1e-9 * curvature_scale:
                local_status = LOCAL_ASYMMETRIC_HESSIAN
            elif local_status == LOCAL_VALID and positive == 0:
                local_status = LOCAL_NONPOSITIVE_CURVATURE
            self.q[I] = q
            self.strain_base[I] = E
            self.damage_base[I] = d
            self.energy[I] = value
            self.envelope_stress[I] = stress
            self.envelope_drive[I] = drive
            self.local_hessian[I] = H
            self.factor[I] = factor
            self.status[I] = local_status
            self.iterations[I] = iteration
            self.branch_code[I] = branch
            self.z_trial[I] = z
            self.local_kkt[I] = kkt
            self.min_cholesky_pivot[I] = pivot
            self.local_symmetry_defect[I] = symmetry_defect
            if local_status != LOCAL_VALID:
                ti.atomic_add(self._failure_count[None], 1)
                ordinal = (I[0] * self.dims[1] + I[1]) * self.dims[2] + I[2]
                ti.atomic_min(self._first_failure[None], ordinal)

    def settle(self, strain, damage, *, tolerance: float = 1e-9) -> int:
        """Return failed voxel count; detailed status remains resident."""
        self.yarn._check(strain, "strain", tensor=True)
        self.yarn._check(damage, "damage")
        if not math.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("local tolerance must be finite and positive")
        self._valid_factors = False
        self._settle(strain, damage, float(tolerance))
        self.generation += 1
        failures = int(self._failure_count[None])
        self._valid_factors = failures == 0
        return failures

    def failure_context(self):
        """Export only the first failed voxel for an explicit bounded replay.

        ``min_cholesky_pivot`` is the smallest diagonal value of the final local Cholesky. On
        the native Cholesky path it is exactly 0 after a failed factor, so it says only that
        the Hessian was not positive definite, not by how much (see ``_cholesky``).
        """
        ordinal = int(self._first_failure[None])
        if ordinal >= math.prod(self.dims):
            return None
        index = tuple(int(n) for n in np.unravel_index(ordinal, self.dims))
        return {
            "index": index,
            "status": int(self.status[index]),
            "iterations": int(self.iterations[index]),
            "q": np.asarray(self.q[index], dtype=np.float64).tolist(),
            "strain": np.asarray(self.strain_base[index], dtype=np.float64).tolist(),
            "damage": float(self.damage_base[index]),
            "accepted_z": float(self.z_accepted[index]),
            "local_kkt": float(self.local_kkt[index]),
            "min_cholesky_pivot": float(self.min_cholesky_pivot[index]),
            "symmetry_defect": float(self.local_symmetry_defect[index]),
            "branch_code": int(self.branch_code[index]),
        }

    @ti.kernel
    def _copy_snapshot_fields(self, sources: ti.template(), targets: ti.template()):
        for I in ti.grouped(self.q):
            for j in ti.static(range(len(sources))):
                targets[j][I] = sources[j][I]

    def capture_into(self, snapshot):
        """Copy the current local state into already allocated storage."""
        if snapshot.owner is not self:
            raise ValueError("local snapshot belongs to another batch")
        sources = tuple(getattr(self, name) for name in snapshot.names)
        self._copy_snapshot_fields(sources, snapshot.fields)
        snapshot.anchor_generation = self._anchor_generation
        snapshot.valid = self._valid_factors
        snapshot.initialized = True

    def capture_accepted_into(self, snapshot):
        if snapshot.owner is not self:
            raise ValueError("physical-anchor backup belongs to another batch")
        self._copy_snapshot_fields((self._accepted_q, self.z_accepted), (snapshot.q, snapshot.z))
        snapshot.generation = self._anchor_generation

    def rollback_accepted(self, snapshot):
        """Restore a physical transaction backup, including its snapshot epoch."""
        if snapshot.owner is not self or snapshot.generation < 0:
            raise ValueError("physical-anchor backup is foreign or uninitialized")
        self._copy_snapshot_fields((snapshot.q, snapshot.z), (self._accepted_q, self.z_accepted))
        self._anchor_generation = snapshot.generation
        self.restore_accepted_state()

    def restore_snapshot(self, snapshot):
        """Restore retained factors without performing local minimization."""
        if snapshot.owner is not self or not snapshot.initialized:
            raise ValueError("local snapshot is foreign or uninitialized")
        if snapshot.anchor_generation != self._anchor_generation:
            raise ValueError("local snapshot belongs to an old physical anchor")
        targets = tuple(getattr(self, name) for name in snapshot.names)
        self._copy_snapshot_fields(snapshot.fields, targets)
        self._valid_factors = snapshot.valid
        self.generation += 1

    @ti.func
    def _bulk_remainder(self, law: ti.template(), I, E, de, d, dd):
        stress0 = law._elastic_stress(E, I)
        psi0 = law._elastic_energy(E, stress0)
        elastic_work = self._frobenius(stress0, de)
        quadratic = law._elastic_energy(de, law._elastic_stress(de, I))
        g0 = law.kappa + (1.0 - law.kappa) * (1.0 - d) ** 2
        dg = (1.0 - law.kappa) * dd * (dd - 2.0 * (1.0 - d))
        return (
            g0 * quadratic + dg * (elastic_work + quadratic) + ((1.0 - law.kappa) * dd * dd * psi0)
        )

    @ti.kernel
    def _increment_correction(self, out: ti.template(), base: ti.template(), trial: ti.template()):
        for I in ti.grouped(out):
            fy, fm, area = self.f_y[I], 1.0 - self.f_y[I], self.area[I]
            Q = self.frame[I]
            n = ti.Vector([Q[0, 0], Q[1, 0], Q[2, 0]])
            q, dq = base.q[I], trial.q[I] - base.q[I]
            b, s = ti.Vector([q[0], q[1], q[2]]), ti.Vector([q[3], q[4], q[5]])
            db = ti.Vector([dq[0], dq[1], dq[2]])
            ds = ti.Vector([dq[3], dq[4], dq[5]])
            common = base.strain_base[I] - area * self._sym_outer(s, n)
            Ey, Em = common + fm * self._sym_outer(b, n), common - fy * self._sym_outer(b, n)
            de = trial.strain_base[I] - base.strain_base[I] - area * self._sym_outer(ds, n)
            dey, dem = de + fm * self._sym_outer(db, n), de - fy * self._sym_outer(db, n)
            d, dd = base.damage_base[I], trial.damage_base[I] - base.damage_base[I]
            gy = self.yarn.kappa + (1.0 - self.yarn.kappa) * (1.0 - d) ** 2
            gm = self.matrix.kappa + (1.0 - self.matrix.kappa) * (1.0 - d) ** 2
            sy, sm = gy * self.yarn._elastic_stress(Ey, I), gm * self.matrix._elastic_stress(Em, I)
            remainder = fy * self._bulk_remainder(self.yarn, I, Ey, dey, d, dd)
            remainder += fm * self._bulk_remainder(self.matrix, I, Em, dem, d, dd)
            traction = ti.Vector.zero(ti.f64, 3)
            if ti.static(self.has_interface):
                ls, lds = Q.transpose() @ s, Q.transpose() @ ds
                interface = self.interface.update(
                    VariationalInterfaceInput(
                        s_n=ls[0], s_t1=ls[1], s_t2=ls[2], z_n=self.z_accepted[I]
                    )
                )
                traction = Q @ ti.Vector([interface.t_n, interface.t_t1, interface.t_t2])
                remainder += area * self.interface.energy_remainder(ls, lds, self.z_accepted[I])
            local_work = fy * fm * ((sy - sm) @ n).dot(db)
            local_work += area * (traction - (fy * sy + fm * sm) @ n).dot(ds)
            out[I] = local_work + remainder

    def increment_correction(self, out, base, trial):
        """Local-coordinate work plus nonlinear remainder, in energy/volume."""
        self.yarn._check(out, "increment output")
        for snapshot in (base, trial):
            if (
                snapshot.owner is not self
                or not snapshot.initialized
                or not snapshot.valid
                or snapshot.anchor_generation != self._anchor_generation
            ):
                raise ValueError("energy increment requires valid snapshots of this anchor")
        self._increment_correction(out, base, trial)

    @ti.kernel
    def certificate_components(self, out: ti.template()):
        """Scaled local-gradient, traction and kinematic norms in host-oracle units."""
        for I in ti.grouped(self.q):
            fy, fm, area = self.f_y[I], 1.0 - self.f_y[I], self.area[I]
            Q, E, d, q = self.frame[I], self.strain_base[I], self.damage_base[I], self.q[I]
            n = ti.Vector([Q[0, 0], Q[1, 0], Q[2, 0]])
            b, s = ti.Vector([q[0], q[1], q[2]]), ti.Vector([q[3], q[4], q[5]])
            common = E - area * self._sym_outer(s, n)
            Ey, Em = common + fm * self._sym_outer(b, n), common - fy * self._sym_outer(b, n)
            sy = (
                self.yarn.kappa + (1.0 - self.yarn.kappa) * (1.0 - d) ** 2
            ) * self.yarn._elastic_stress(Ey, I)
            sm = (
                self.matrix.kappa + (1.0 - self.matrix.kappa) * (1.0 - d) ** 2
            ) * self.matrix._elastic_stress(Em, I)
            traction, scaled, kin = 0.0, 0.0, 0.0
            if self.local_dimension[I] > 0:
                jump = (sy - sm) @ n
                scale_b = ti.max(E.norm(), 1e-8)
                interface_residual = ti.Vector.zero(ti.f64, 3)
                scale_s = 0.0
                if ti.static(self.has_interface):
                    if self.local_dimension[I] == 6:
                        ls = Q.transpose() @ s
                        law = self.interface.update(
                            VariationalInterfaceInput(
                                s_n=ls[0], s_t1=ls[1], s_t2=ls[2], z_n=self.z_accepted[I]
                            )
                        )
                        t = Q @ ti.Vector([law.t_n, law.t_t1, law.t_t2])
                        interface_residual = t - (fy * sy + fm * sm) @ n
                        scale_s = ti.max(ti.min(self.interface.s0n, self.interface.s0t), 1e-14)
                        scale_b = ti.max(scale_b, area * scale_s)
                scaled = ti.sqrt(
                    (scale_b * fy * fm) ** 2 * jump.dot(jump)
                    + (scale_s * area) ** 2 * interface_residual.dot(interface_residual)
                )
                traction = ti.max(jump.norm(), interface_residual.norm())
                kin = (fy * Ey + fm * Em + area * self._sym_outer(s, n) - E).norm()
            out[I] = ti.Vector([scaled, traction, kin])

    @ti.kernel
    def _restore_seed(self, seed: ti.template()):
        for I in ti.grouped(self.q):
            q = seed[I]
            for a in ti.static(range(6)):
                if a >= self.local_dimension[I]:
                    q[a] = 0.0
            self.q[I] = q

    def restore_seed(self, seed) -> None:
        """Restore one accepted local seed before a sibling candidate."""
        if tuple(getattr(seed, "shape", ())) != self.dims or (
            getattr(seed, "n", None),
            seed.dtype,
        ) != (6, ti.f64):
            raise ValueError("local seed must be an FP64 six-vector field on the batch")
        self._restore_seed(seed)
        self._valid_factors = False
        self.generation += 1

    @ti.kernel
    def _check_accepted(self, seed: ti.template(), accepted_z: ti.template()):
        self._invalid_accepted[None] = 0
        for I in ti.grouped(accepted_z):
            z = accepted_z[I]
            invalid = not finite_as(z, ti.f64) or z < 0.0 or z > 1.0
            for a in ti.static(range(6)):
                value = seed[I][a]
                invalid = invalid or not finite_as(value, ti.f64)
            if invalid:
                ti.atomic_add(self._invalid_accepted[None], 1)

    @ti.kernel
    def _copy_accepted(self, seed: ti.template(), accepted_z: ti.template()):
        for I in ti.grouped(accepted_z):
            q = seed[I]
            for a in ti.static(range(6)):
                if a >= self.local_dimension[I]:
                    q[a] = 0.0
            self._accepted_q[I] = q
            self.z_accepted[I] = accepted_z[I]

    def bind_accepted_state(self, seed, accepted_z) -> None:
        """Copy a validated anchor onto private fields before candidate trials."""
        if tuple(getattr(seed, "shape", ())) != self.dims or (
            getattr(seed, "n", None),
            seed.dtype,
        ) != (6, ti.f64):
            raise ValueError("accepted q must be an FP64 six-vector field on the batch")
        self.yarn._check(accepted_z, "accepted_z")
        self._check_accepted(seed, accepted_z)
        if self._invalid_accepted[None]:
            raise ValueError("accepted q/z contains nonfinite or out-of-range values")
        self._copy_accepted(seed, accepted_z)
        self._accepted_bound = True
        self._anchor_generation += 1
        self._valid_factors = False
        self.generation += 1

    def restore_accepted_state(self) -> None:
        """Reset a sibling candidate to the copied accepted local q."""
        if not self._accepted_bound:
            raise RuntimeError("accepted local q/z has not been bound")
        self._restore_seed(self._accepted_q)
        self._valid_factors = False
        self.generation += 1

    @ti.kernel
    def _hessian_action(
        self,
        strain_direction: ti.template(),
        damage_direction: ti.template(),
        stress_out: ti.template(),
        drive_out: ti.template(),
    ):
        for I in ti.grouped(damage_direction):
            fy = self.f_y[I]
            fm = 1.0 - fy
            area = self.area[I]
            Q = self.frame[I]
            n = ti.Vector([Q[0, 0], Q[1, 0], Q[2, 0]], dt=ti.f64)
            q = self.q[I]
            b = ti.Vector([q[0], q[1], q[2]], dt=ti.f64)
            s = ti.Vector([q[3], q[4], q[5]], dt=ti.f64)
            E = self.strain_base[I]
            d = self.damage_base[I]
            common = E - area * self._sym_outer(s, n)
            Ey = common + fm * self._sym_outer(b, n)
            Em = common - fy * self._sym_outer(b, n)
            sy0 = self.yarn._elastic_stress(Ey, I)
            sm0 = self.matrix._elastic_stress(Em, I)
            psiy = self.yarn._elastic_energy(Ey, sy0)
            psim = self.matrix._elastic_energy(Em, sm0)
            gy = self.yarn.kappa + (1.0 - self.yarn.kappa) * (1.0 - d) ** 2
            gm = self.matrix.kappa + (1.0 - self.matrix.kappa) * (1.0 - d) ** 2
            gyp = -2.0 * (1.0 - self.yarn.kappa) * (1.0 - d)
            gmp = -2.0 * (1.0 - self.matrix.kappa) * (1.0 - d)
            gypp = 2.0 * (1.0 - self.yarn.kappa)
            gmpp = 2.0 * (1.0 - self.matrix.kappa)
            dE = 0.5 * (strain_direction[I] + strain_direction[I].transpose())
            dd = damage_direction[I]
            dsy = gy * self.yarn._elastic_stress(dE, I) + gyp * dd * sy0
            dsm = gm * self.matrix._elastic_stress(dE, I) + gmp * dd * sm0
            dbar = fy * dsy + fm * dsm
            drive = fy * (gyp * self._frobenius(sy0, dE) + gypp * psiy * dd) + fm * (
                gmp * self._frobenius(sm0, dE) + gmpp * psim * dd
            )
            rhs = ti.Vector.zero(ti.f64, 6)
            jump = fy * fm * ((dsy - dsm) @ n)
            sep = -area * (dbar @ n)
            for a in ti.static(range(3)):
                rhs[a] = jump[a]
                rhs[a + 3] = sep[a]
            dq = self._solve_cholesky(self.factor[I], -rhs)
            db = ti.Vector([dq[0], dq[1], dq[2]], dt=ti.f64)
            ds = ti.Vector([dq[3], dq[4], dq[5]], dt=ti.f64)
            dEy = fm * self._sym_outer(db, n) - area * self._sym_outer(ds, n)
            dEm = -fy * self._sym_outer(db, n) - area * self._sym_outer(ds, n)
            dsy_local = gy * self.yarn._elastic_stress(dEy, I)
            dsm_local = gm * self.matrix._elastic_stress(dEm, I)
            dbar += fy * dsy_local + fm * dsm_local
            drive += fy * gyp * self._frobenius(sy0, dEy)
            drive += fm * gmp * self._frobenius(sm0, dEm)
            stress_out[I] = dbar
            drive_out[I] = drive

    def hessian_action(self, strain_direction, damage_direction, stress_out, drive_out) -> None:
        """Apply the frozen physical Schur Hessian without a local re-solve."""
        if not self._valid_factors:
            raise RuntimeError("local factors are absent or a voxel failed settlement")
        self.yarn._check(strain_direction, "strain_direction", tensor=True)
        self.yarn._check(damage_direction, "damage_direction")
        self.yarn._check(stress_out, "stress_out", tensor=True)
        self.yarn._check(drive_out, "drive_out")
        if stress_out is strain_direction or drive_out is damage_direction:
            raise ValueError("condensed Hessian outputs must not alias inputs")
        self._hessian_action(strain_direction, damage_direction, stress_out, drive_out)

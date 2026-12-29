"""Device-resident per-constituent bulk drive and closure for the bulk phase-field equation.

:class:`ConstituentDriveLaw` (``psi_a^+`` via ticonstit), :class:`DriveSlot`,
:class:`DeviceConstituentDrive`, :class:`FiberModalDrive` and
:class:`DeviceBulkPFClosure` (device twin of ``CompositeBulkPFClosure``).
Voigt order ``(xx, yy, zz, xy, xz, yz)`` with TENSORIAL shears; engineering
shears would quadruple the deviatoric drive.
"""

# No ``from __future__ import annotations``: ``ti.template()`` args below.

from dataclasses import dataclass
from typing import Any

import numpy as np
import taichi as ti

from ticonstit.PFF.decomposition_adapter import SPALL
from ticonstit.PFF.ModalAmorDamage import ModalAmorModes
from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
from ticonstit.PFF.UniPF_Frac import K_MASS_FLOOR, UniPF_Frac
from ticonstit.utils.elastic_tensor import ModalAmorBasis, modal_amor_basis_from_c4
from ticonstit.utils.math_utils import mult_voigt, to_voigt
from tisolvers.utils.reductions import finite_as, isnan_as
from tisolvers.utils.snode_trees import finalize_tree

__all__ = [
    "DRIVE_KINDS",
    "ConstituentDriveLaw",
    "DeviceBulkPFClosure",
    "DeviceBulkResidual",
    "DeviceConstituentDrive",
    "DriveSlot",
    "FiberModalDrive",
    "pf_carrier_for_profile",
]

DRIVE_KINDS = ("vol_plus", "amor", "modal_amor", "modal_amor_axial")
_FINITE_BIG = 1.0e300


@ti.data_oriented
class ConstituentDriveLaw:
    """``psi_a^+`` of one bulk constituent at a voxel strain, on device.

    ``kind`` is one of :data:`DRIVE_KINDS`. Modal kinds must receive the same
    basis / modes object the mechanics evaluator holds.
    """

    def __init__(
        self,
        kind: str,
        *,
        bulk_modulus: float | None = None,
        shear_modulus: float | None = None,
        basis: ModalAmorBasis | None = None,
        C4: np.ndarray | None = None,
        axial_modes: ModalAmorModes | None = None,
        voxel_to_dof=None,
        ti_type=ti.f64,
    ) -> None:
        if kind not in DRIVE_KINDS:
            raise ValueError(f"unknown drive kind {kind!r}; expected one of {DRIVE_KINDS}")
        self.kind = str(kind)
        self.float_ti = ti_type
        self.decomp = StrainEnergyDecomposition(ti_type=ti_type)
        self.K = 0.0
        self.mu = 0.0
        self.modes = None
        if kind in ("vol_plus", "amor"):
            if bulk_modulus is None or not np.isfinite(bulk_modulus) or bulk_modulus <= 0.0:
                raise ValueError(f"{kind}: bulk_modulus must be positive; got {bulk_modulus!r}")
            self.K = float(bulk_modulus)
        if kind == "amor":
            if shear_modulus is None or not np.isfinite(shear_modulus) or shear_modulus <= 0.0:
                raise ValueError(f"amor: shear_modulus must be positive; got {shear_modulus!r}")
            self.mu = float(shear_modulus)
        if kind in ("modal_amor", "modal_amor_axial"):
            if basis is None:
                if C4 is None:
                    raise ValueError(f"{kind}: supply the constituent basis or its C4")
                basis = modal_amor_basis_from_c4(np.asarray(C4, dtype=np.float64))
            self.modes = ModalAmorModes(basis, ti_type=ti_type)
            self.basis = basis
        self.axial_modes = None
        self.voxel_to_dof = None
        if kind == "modal_amor_axial":
            # Pure family voxels (voxel_to_dof >= 0): H_d = sum_{b>=1 open} 1/2 (w_b . eps)^2,
            # the fiber mode's energy drives phi_F instead; elsewhere the eigen-basis psi+.
            if axial_modes is None or not bool(getattr(axial_modes, "has_fiber_row", False)):
                raise ValueError(
                    "modal_amor_axial: supply the ModalAmorModes image of the tow's "
                    "AxialModalAmorBasis (the one the mechanics evaluator holds)"
                )
            if voxel_to_dof is None:
                raise ValueError(
                    "modal_amor_axial: supply the fiber channel's voxel_to_dof map "
                    "(the pure-voxel support of the axial law)"
                )
            self.axial_modes = axial_modes
            self.voxel_to_dof = voxel_to_dof

    @ti.func
    def psi_plus(self, eps):
        """Crack-driving energy at the SYMMETRIC strain ``eps`` (3x3)."""
        out = 0.0
        if ti.static(self.kind == "vol_plus"):
            out = self.decomp.volumetric_energy_tensile(self.K, to_voigt(eps))
        elif ti.static(self.kind == "amor"):
            v = to_voigt(eps)
            out = self.decomp.volumetric_energy_tensile(self.K, v) + self.decomp.deviatoric_energy(
                self.mu, v
            )
        else:
            plus, _minus = self.modes.energy_parts(self.modes.mandel_from_tensor(eps))
            out = plus
        return out

    @ti.func
    def psi_plus_at(self, i, j, k, eps):
        """:meth:`psi_plus` at voxel ``(i, j, k)``; only ``modal_amor_axial`` depends on it."""
        out = 0.0
        if ti.static(self.kind == "modal_amor_axial"):
            if self.voxel_to_dof[i, j, k] >= 0:
                h_d, _h_f, _minus = self.axial_modes.energy_parts_axial(
                    self.axial_modes.mandel_from_tensor(eps)
                )
                out = h_d
            else:
                out = self.psi_plus(eps)
        else:
            out = self.psi_plus(eps)
        return out

    @ti.func
    def dpsi_plus_at(self, i, j, k, eps, deps):
        """:meth:`dpsi_plus` at voxel ``(i, j, k)`` (see :meth:`psi_plus_at`)."""
        out = 0.0
        if ti.static(self.kind == "modal_amor_axial"):
            if self.voxel_to_dof[i, j, k] >= 0:
                modes = self.axial_modes
                em = modes.mandel_from_tensor(eps)
                coefficients = modes.modal_coefficients(em)
                flags = modes.closed_flags(coefficients)
                dc = modes.modal_coefficients(modes.mandel_from_tensor(deps))
                for a in ti.static(range(1, 6)):
                    if flags[a] <= 0.0:
                        out += coefficients[a] * dc[a]
            else:
                out = self.dpsi_plus(eps, deps)
        else:
            out = self.dpsi_plus(eps, deps)
        return out

    @ti.func
    def psi_plus_from_trace(self, trace):
        """The volumetric drive of a recovered trace (``vol_plus`` only)."""
        t = ti.max(trace, 0.0)
        return 0.5 * self.K * t * t

    @ti.func
    def dpsi_plus(self, eps, deps):
        """``d psi_a^+ / d eps : deps`` (Schur ``C`` block); both 3x3 args pre-symmetrised.

        Macaulay bracket and modal closed set are held at ``eps``.
        ``amor`` uses ``mult_voigt`` as ``deviatoric_energy`` does (tensorial-shear factor).
        """
        out = 0.0
        if ti.static(self.kind == "vol_plus"):
            v = to_voigt(eps)
            tr_pos = self.decomp.macaulay_positive(self.decomp.volumetric_strain(v))
            out = self.K * tr_pos * self.decomp.volumetric_strain(to_voigt(deps))
        elif ti.static(self.kind == "amor"):
            v = to_voigt(eps)
            dv = to_voigt(deps)
            tr_pos = self.decomp.macaulay_positive(self.decomp.volumetric_strain(v))
            out = self.K * tr_pos * self.decomp.volumetric_strain(dv) + 2.0 * self.mu * mult_voigt(
                self.decomp.deviatoric_strain(v), self.decomp.deviatoric_strain(dv)
            )
        else:
            em = self.modes.mandel_from_tensor(eps)
            coefficients = self.modes.modal_coefficients(em)
            flags = self.modes.closed_flags(coefficients)
            dc = self.modes.modal_coefficients(self.modes.mandel_from_tensor(deps))
            for a in ti.static(range(6)):
                if flags[a] <= 0.0:
                    out += coefficients[a] * dc[a]
        return out

    @ti.func
    def dpsi_plus_from_trace(self, trace, dtrace):
        """``K <tr>_+ d(tr)/dd``, Macaulay branch held at ``trace``."""
        return self.K * ti.max(trace, 0.0) * dtrace


@ti.data_oriented
class DriveSlot:
    """One ``(*dims, n_constituents)`` per-constituent drive lattice on device."""

    def __init__(self, dims, n_constituents: int, *, name: str, ti_type=ti.f64) -> None:
        self.dims = tuple(int(v) for v in dims)
        self.n = int(n_constituents)
        self.name = str(name)
        self.field = ti.field(ti_type, name=f"drive_{self.name}")
        self._red = ti.field(ti_type, name=f"drive_{self.name}_red")
        # Reductions in the same tree: root-placed scalars mid-run crash arm64 reset cycles.
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijkl, (*self.dims, self.n)).place(self.field)
        builder.dense(ti.i, 2).place(self._red)
        self._snode = finalize_tree(builder)

    @ti.kernel
    def _copy_from(self, src: ti.template()):
        for I in ti.grouped(self.field):
            self.field[I] = src[I]

    @ti.kernel
    def _max_abs_diff(self, other: ti.template()):
        self._red[0] = 0.0
        for I in ti.grouped(self.field):
            ti.atomic_max(self._red[0], ti.abs(self.field[I] - other[I]))

    @ti.kernel
    def _count_nonfinite(self):
        self._red[1] = 0.0
        for I in ti.grouped(self.field):
            if not finite_as(self.field[I], self.field.dtype):
                ti.atomic_add(self._red[1], 1.0)

    def copy_from(self, other: "DriveSlot") -> "DriveSlot":
        self._check(other)
        self._copy_from(other.field)
        return self

    def max_abs_diff(self, other: "DriveSlot") -> float:
        """``max |self - other|`` as ONE scalar read."""
        self._check(other)
        self._max_abs_diff(other.field)
        return float(self._red[0])

    def all_finite(self) -> bool:
        self._count_nonfinite()
        return float(self._red[1]) == 0.0

    def to_numpy(self) -> np.ndarray:
        """Host copy -- reports, checkpoints and test oracles only."""
        return np.asarray(self.field.to_numpy(), dtype=np.float64)

    def _check(self, other) -> None:
        if not isinstance(other, DriveSlot) or other.dims != self.dims or other.n != self.n:
            raise ValueError("DriveSlot operands must share one lattice and constituent count")


@dataclass(frozen=True)
class _PairSource:
    """How one pair record feeds the drive: its index list and the two slots it fills."""

    idx_list: Any
    record: Any
    yarn_slot: int
    matrix_slot: int
    yarn_from_split: bool
    matrix_from_split: bool


@ti.data_oriented
class DeviceConstituentDrive:
    """Recover the per-constituent drive of a live bridge into a :class:`DriveSlot`.

    Non-pair voxels use ``laws[a]`` at the symmetrised voxel strain. Pair voxels
    take the local-CZM export: ``psi_a^+`` at the recovered strain for split
    drives (requires the record's law to be ``modal_amor``) or the volumetric
    drive of the recovered trace for ``vol_plus``.
    """

    def __init__(self, sim_data, closure, laws, records, *, dims) -> None:
        self.sim_data = sim_data
        self.closure = closure
        self.dims = tuple(int(v) for v in dims)
        self.laws = tuple(laws)
        n = len(closure.profiles)
        if len(self.laws) != n:
            raise ValueError(f"expected one drive law per profile ({n}); got {len(self.laws)}")
        slot_of = {int(p.phase_id): a for a, p in enumerate(closure.profiles)}
        sources = []
        for domain in records:
            local = domain.local_czm
            yslot = slot_of[int(local.yarn_phase_id)]
            mslot = slot_of[int(local.matrix_phase_id)]
            y_split = self.laws[yslot].kind != "vol_plus"
            m_split = self.laws[mslot].kind != "vol_plus"
            for name, want_split, declared in (
                ("yarn", y_split, local.split_yarn),
                ("matrix", m_split, local.split_matrix),
            ):
                if want_split and declared != "modal_amor":
                    raise ValueError(
                        f"pair record mat_id={domain.mat_id}: the {name} constituent's bulk "
                        f"drive is a split, but the record equilibrates it under the "
                        f"{declared!r} law, whose exported psi+ is the full elastic energy "
                        "rather than the declared drive. Declare mechanical_degradation="
                        "'modal_amor' on that phase so the pair solve carries the split."
                    )
            sources.append(
                _PairSource(
                    idx_list=domain.voxel_indices,
                    record=local,
                    yarn_slot=yslot,
                    matrix_slot=mslot,
                    yarn_from_split=y_split,
                    matrix_from_split=m_split,
                )
            )
        self.sources = tuple(sources)

    def new_slot(self, name: str) -> DriveSlot:
        return DriveSlot(self.dims, len(self.laws), name=name, ti_type=self.sim_data.default_fp)

    @ti.kernel
    def _pure_kernel(self, strain: ti.template(), H: ti.template()):
        for i, j, k in strain:
            e = strain[i, j, k]
            e = 0.5 * (e + e.transpose())
            for a in ti.static(range(len(self.laws))):
                H[i, j, k, a] = self.laws[a].psi_plus_at(i, j, k, e)

    @ti.kernel
    def _pair_kernel(
        self,
        idx_list: ti.template(),
        ny: ti.i32,
        nz: ti.i32,
        psi_y: ti.template(),
        trace_y: ti.template(),
        psi_m: ti.template(),
        trace_m: ti.template(),
        H: ti.template(),
        yslot: ti.template(),
        mslot: ti.template(),
        y_split: ti.template(),
        m_split: ti.template(),
    ):
        """Same C-order unflatten as ``local_czm_fields._gather_strain_kernel``."""
        for k in range(idx_list.shape[0]):
            flat = idx_list[k]
            x = flat // (ny * nz)
            y = (flat // nz) % ny
            z = flat % nz
            if ti.static(y_split):
                H[x, y, z, yslot] = psi_y[k]
            else:
                H[x, y, z, yslot] = self.laws[yslot].psi_plus_from_trace(trace_y[k])
            if ti.static(m_split):
                H[x, y, z, mslot] = psi_m[k]
            else:
                H[x, y, z, mslot] = self.laws[mslot].psi_plus_from_trace(trace_m[k])

    @ti.kernel
    def _zero_kernel(self, dH: ti.template()):
        for I in ti.grouped(dH):
            dH[I] = 0.0

    @ti.kernel
    def _pair_derivative_kernel(
        self,
        idx_list: ti.template(),
        ny: ti.i32,
        nz: ti.i32,
        dpsi_y: ti.template(),
        trace_y: ti.template(),
        dtrace_y: ti.template(),
        dpsi_m: ti.template(),
        trace_m: ti.template(),
        dtrace_m: ti.template(),
        dH: ti.template(),
        yslot: ti.template(),
        mslot: ti.template(),
        y_split: ti.template(),
        m_split: ti.template(),
    ):
        """Scatter ``dH_a/dd`` onto pair voxels along the same route ``_pair_kernel`` took."""
        for k in range(idx_list.shape[0]):
            flat = idx_list[k]
            x = flat // (ny * nz)
            y = (flat // nz) % ny
            z = flat % nz
            if ti.static(y_split):
                dH[x, y, z, yslot] = dpsi_y[k]
            else:
                dH[x, y, z, yslot] = self.laws[yslot].dpsi_plus_from_trace(trace_y[k], dtrace_y[k])
            if ti.static(m_split):
                dH[x, y, z, mslot] = dpsi_m[k]
            else:
                dH[x, y, z, mslot] = self.laws[mslot].dpsi_plus_from_trace(trace_m[k], dtrace_m[k])

    def recover_derivative(self, slot: DriveSlot) -> DriveSlot:
        """Fill ``slot`` with ``dH/dd``: zero, then pair voxels (no host traffic).

        Pure voxels stay zero: their drive moves only through global equilibrium.
        """
        self._zero_kernel(slot.field)
        ny, nz = int(self.dims[1]), int(self.dims[2])
        for s in self.sources:
            r = s.record
            self._pair_derivative_kernel(
                s.idx_list,
                ny,
                nz,
                r.dpsi_plus_yarn,
                r.trace_yarn,
                r.dtrace_yarn,
                r.dpsi_plus_matrix,
                r.trace_matrix,
                r.dtrace_matrix,
                slot.field,
                s.yarn_slot,
                s.matrix_slot,
                s.yarn_from_split,
                s.matrix_from_split,
            )
        return slot

    def recover(self, slot: DriveSlot) -> DriveSlot:
        """Fill ``slot`` from the live strain and the live pair records (no host traffic)."""
        sd = self.sim_data
        src = sd.strain_nr if getattr(sd, "staggered", False) else sd.strain
        self._pure_kernel(src, slot.field)
        ny, nz = int(self.dims[1]), int(self.dims[2])
        for s in self.sources:
            r = s.record
            self._pair_kernel(
                s.idx_list,
                ny,
                nz,
                r.psi_plus_yarn,
                r.trace_yarn,
                r.psi_plus_matrix,
                r.trace_matrix,
                slot.field,
                s.yarn_slot,
                s.matrix_slot,
                s.yarn_from_split,
                s.matrix_from_split,
            )
        return slot


@ti.data_oriented
class FiberModalDrive:
    """``H_F = <s>_+^2 / (2 E_a)`` and ``s`` on one fiber family's compact DOFs.

    ``s = q : eps`` is the intact fiber-direction normal stress at the live
    strain, via the mechanics' own ``FiberModalAmorDamage`` law; no history.
    ``dof_to_flat`` maps DOF to C-order flat voxel index.
    """

    def __init__(self, sim_data, law, dof_to_flat, ndof: int, *, dims, ti_type=ti.f64) -> None:
        self.sim_data = sim_data
        self.law = law
        self.dof_to_flat = dof_to_flat
        self.ndof = int(ndof)
        self.dims = tuple(int(v) for v in dims)
        self.s = ti.field(ti_type, name="fiber_modal_s")
        self._red = ti.field(ti_type, name="fiber_modal_s_red")
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, self.ndof).place(self.s)
        builder.dense(ti.i, 2).place(self._red)
        self._snode = finalize_tree(builder)

    def _strain(self):
        sd = self.sim_data
        return sd.strain_nr if getattr(sd, "staggered", False) else sd.strain

    @ti.kernel
    def _recover(self, strain: ti.template(), H: ti.template()):
        ny = ti.static(self.dims[1])
        nz = ti.static(self.dims[2])
        for d in range(self.ndof):
            f = self.dof_to_flat[d]
            e = strain[f // (ny * nz), (f // nz) % ny, f % nz]
            e = 0.5 * (e + e.transpose())
            _h_d, h_f, s = self.law.drives(e)
            H[d] = h_f
            self.s[d] = s

    @ti.kernel
    def _derivative(self, strain: ti.template(), vx: ti.template(), out: ti.template()):
        ny = ti.static(self.dims[1])
        nz = ti.static(self.dims[2])
        for d in range(self.ndof):
            f = self.dof_to_flat[d]
            i = f // (ny * nz)
            j = (f // nz) % ny
            k = f % nz
            e = strain[i, j, k]
            e = 0.5 * (e + e.transpose())
            de = vx[i, j, k]
            de = 0.5 * (de + de.transpose())
            out[d] = self.law.dH_F(e, de)

    @ti.kernel
    def _reduce_s(self):
        self._red[0] = -_FINITE_BIG
        self._red[1] = 0.0
        for d in range(self.ndof):
            ti.atomic_max(self._red[0], self.s[d])
            if not finite_as(self.s[d], self.s.dtype):
                ti.atomic_add(self._red[1], 1.0)

    def recover(self, H) -> None:
        """Fill the compact ``H`` (and ``self.s``) from the live strain; no host traffic."""
        self._recover(self._strain(), H)

    def derivative(self, vx, out) -> None:
        """``out = dH_F/deps : sym(vx)`` on the DOFs, branch held at the live strain."""
        self._derivative(self._strain(), vx, out)

    def s_max(self) -> float:
        """``max s`` over the DOFs at the last :meth:`recover` (one scalar read)."""
        self._reduce_s()
        return float(self._red[0])


def pf_carrier_for_profile(profile, ti_type=ti.f64) -> UniPF_Frac:
    """One ``UniPF_Frac`` carrying exactly a profile's stored canonical tuple.

    The SPALL adapter is a required placeholder; no drive is evaluated through it.
    """
    params = {
        "model": "canonical",
        "Gc": float(profile.Gc),
        "ell": float(profile.ell),
        "kappa": float(profile.kappa),
        "xi": float(profile.xi),
        "m": float(profile.m),
        "a1": float(profile.a1),
        "a2": float(profile.a2),
        "a3": float(profile.a3),
        "c_alpha": float(profile.c_alpha),
    }
    decomp = SPALL(StrainEnergyDecomposition(ti_type=ti_type), use_EOS=False)
    return UniPF_Frac(params, decomp_adapter=decomp, drive_mode="vol+", ti_type=ti_type)


@ti.data_oriented
class DeviceBulkResidual:
    """A lattice residual on device plus its natural-map reductions."""

    def __init__(self, dims, *, name: str, ti_type=ti.f64) -> None:
        self.dims = tuple(int(v) for v in dims)
        self.field = ti.field(ti_type, name=f"bulk_residual_{name}")
        self._red = ti.field(ti_type, name=f"bulk_residual_{name}_red")
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, self.dims).place(self.field)
        builder.dense(ti.i, 3).place(self._red)
        self._snode = finalize_tree(builder)

    @ti.kernel
    def _natural_map(
        self, d: ti.template(), lower: ti.template(), upper: ti.template(), inv_scale: ti.f64
    ):
        """``_red = (max |N|, sum N^2, entries with a non-finite input)``.

        The inputs are tested, not ``N``: the clip returns the bound for a NaN or infinite trial.
        """
        self._red[0] = 0.0
        self._red[1] = 0.0
        self._red[2] = 0.0
        for I in ti.grouped(self.field):
            trial = d[I] - self.field[I] * inv_scale
            n = d[I] - ti.min(ti.max(trial, lower[I]), upper[I])
            ti.atomic_max(self._red[0], ti.abs(n))
            ti.atomic_add(self._red[1], n * n)
            usable = (
                finite_as(d[I], d.dtype)
                and finite_as(self.field[I], self.field.dtype)
                and finite_as(lower[I], lower.dtype)
                and finite_as(upper[I], upper.dtype)
                and not isnan_as(trial, d.dtype)
            )
            if not usable:
                ti.atomic_add(self._red[2], 1.0)

    def natural_map(self, d_field, lower_field, upper_field, residual_scale: float) -> dict:
        """Max / rms / l2 of the natural map ``N_b = d - Pi_[l,u](d - R_b / S_b)``.

        All three are NaN when ``finite`` is False, so a gate that reads only them fails.
        """
        s_b = float(residual_scale)
        if not (s_b > 0.0):
            raise ValueError(f"the bulk residual scale must be positive; got {s_b!r}")
        self._natural_map(d_field, lower_field, upper_field, 1.0 / s_b)
        n_vox = float(np.prod(self.dims))
        peak, sq, n_bad = (float(self._red[i]) for i in range(3))
        finite = n_bad == 0.0
        if not finite:
            peak = sq = float("nan")
        return {
            "max": peak,
            "rms": float(np.sqrt(sq / n_vox)) if n_vox else 0.0,
            "l2": float(np.sqrt(sq)),
            "scale_S_b": s_b,
            "finite": finite,
        }

    def to_numpy(self) -> np.ndarray:
        """Host copy -- test oracles only."""
        return np.asarray(self.field.to_numpy(), dtype=np.float64)


@ti.data_oriented
class DeviceBulkPFClosure:
    """Device twin of :class:`CompositeBulkPFClosure` for the runtime assembly.

    ``assemble_frozen_system`` writes the frozen quadratic into mass/rhs fields:
    ``K_mass = max(sum_a f_a [c_a alpha''_a + (1-kappa_a) omega''_a H_a], floor)``,
    ``b = K_mass d - sum_a f_a [c_a alpha'_a + (1-kappa_a) omega'_a H_a]``,
    ``c_a = Gc_a/(c_alpha_a ell_a)``. The gradient leg comes from ``DeviceBulkPFLinearOperator``.
    ``viscosity`` ``eta > 0`` adds Duvaut-Lions ``mu (d - d_n)``, ``mu = eta/dt``.
    """

    def __init__(self, closure, *, ti_type=ti.f64, viscosity=0.0, viscous_dt=1.0) -> None:
        self.closure = closure
        self.dims = tuple(int(v) for v in closure.dims)
        self.n = len(closure.profiles)
        self.pf = tuple(pf_carrier_for_profile(p, ti_type) for p in closure.profiles)
        self.local_coefficient = tuple(float(p.local_coefficient) for p in closure.profiles)
        self.one_minus_kappa = tuple(1.0 - float(p.kappa) for p in closure.profiles)
        self.viscosity = float(viscosity)
        self.viscous_dt = float(viscous_dt)
        if not np.isfinite(self.viscosity) or self.viscosity < 0.0:
            raise ValueError(f"viscosity must be finite and >= 0; got {viscosity!r}")
        if not np.isfinite(self.viscous_dt) or self.viscous_dt <= 0.0:
            raise ValueError(f"viscous_dt must be finite and > 0; got {viscous_dt!r}")
        # ti.static gate: at eta = 0 nothing viscous is compiled (bit-identical quasi-static).
        self.viscous_enabled = self.viscosity > 0.0
        self.viscous_mu = self.viscosity / self.viscous_dt if self.viscous_enabled else 0.0
        self.fractions = ti.field(ti_type, name="bulk_pf_fractions")
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijkl, (*self.dims, self.n)).place(self.fractions)
        self.d_anchor = None
        self._visc_mu = None
        self._anchor_staged = False
        if self.viscous_enabled:
            # d_n: accepted damage of the previous increment, staged once per attempt.
            self.d_anchor = ti.field(ti_type, name="bulk_pf_viscous_anchor")
            # mu in the same builder: a mid-run root SNode segfaults arm64 reset cycles.
            self._visc_mu = ti.field(ti_type, name="bulk_pf_viscous_mu")
            builder.dense(ti.ijk, self.dims).place(self.d_anchor)
            builder.dense(ti.i, 1).place(self._visc_mu)
        self._snode = finalize_tree(builder)
        if self.viscous_enabled:
            self._visc_mu[0] = self.viscous_mu
        self.fractions.from_numpy(np.ascontiguousarray(closure.fractions, dtype=np.float64))
        self.k_mass_floor = float(K_MASS_FLOOR)

    # Viscous term enters only through _diagonal_terms (sign as ticonstit's eta_d), so
    # every residual and diagonal agrees; mu is added before the mass floor.

    def set_viscous_dt(self, dt: float) -> None:
        """Re-bind ``dt`` in ``mu = eta / dt`` (scalar upload, no recompile)."""
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"viscous_dt must be finite and > 0; got {dt!r}")
        self.viscous_dt = dt
        if self.viscous_enabled:
            self.viscous_mu = self.viscosity / dt
            self._visc_mu[0] = self.viscous_mu

    def stage_viscous_anchor(self, d_prev) -> None:
        """Bind ``d_n`` once per load-step attempt; re-anchoring per pass loses the viscous term."""
        if not self.viscous_enabled:
            raise ValueError(
                "stage_viscous_anchor on a closure built with viscosity = 0; "
                "there is no viscous term to anchor"
            )
        arr = np.ascontiguousarray(np.asarray(d_prev, dtype=np.float64))
        if tuple(arr.shape) != self.dims:
            raise ValueError(
                f"the viscous anchor must have shape {self.dims}; got {tuple(arr.shape)}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("the viscous anchor must be finite")
        self.d_anchor.from_numpy(arr)
        self._anchor_staged = True

    def _require_viscous_anchor(self) -> None:
        """Raise if viscous and no anchor is staged (zeros would make ``mu d``)."""
        if self.viscous_enabled and not self._anchor_staged:
            raise ValueError(
                "this closure carries a viscous term (eta="
                f"{self.viscosity!r}) but no anchor d_n has been staged; call "
                "stage_viscous_anchor(d_accepted) once per load-step attempt"
            )

    @ti.func
    def _diagonal_terms(self, i, j, k, dI, H: ti.template()):
        """``(local' + drive', local'' + drive'')`` at one voxel."""
        res = 0.0
        jac = 0.0
        for a in ti.static(range(self.n)):
            f = self.fractions[i, j, k, a]
            h = H[i, j, k, a]
            pf = self.pf[a]
            c = ti.static(self.local_coefficient[a])
            w = ti.static(self.one_minus_kappa[a])
            res += f * (c * pf.dalpha(dI) + w * h * pf.domega(dI))
            jac += f * (c * pf.ddalpha(dI) + w * h * pf.ddomega(dI))
        if ti.static(self.viscous_enabled):
            # Backward Euler of eta d_dot = -R_d: residual and diagonal together.
            mu = self._visc_mu[0]
            res += mu * (dI - self.d_anchor[i, j, k])
            jac += mu
        return res, jac

    @ti.kernel
    def assemble_frozen_system(
        self, d: ti.template(), H: ti.template(), mass: ti.template(), rhs: ti.template()
    ):
        for i, j, k in d:
            dI = d[i, j, k]
            res, jac = self._diagonal_terms(i, j, k, dI, H)
            k_mass = ti.max(jac, self.k_mass_floor)
            mass[i, j, k] = k_mass
            rhs[i, j, k] = k_mass * dI - res

    @ti.func
    def _drive_feedback(self, i, j, k, dI, dH: ti.template()):
        """``sum_a f_a (1-kappa_a) omega'_a(d) dH_a/dd`` at one voxel (typically negative)."""
        fb = 0.0
        for a in ti.static(range(self.n)):
            fb += (
                self.fractions[i, j, k, a]
                * ti.static(self.one_minus_kappa[a])
                * dH[i, j, k, a]
                * self.pf[a].domega(dI)
            )
        return fb

    @ti.kernel
    def assemble_reduced_system(
        self,
        d: ti.template(),
        H: ti.template(),
        dH: ti.template(),
        mass: ti.template(),
        rhs: ti.template(),
    ):
        """:meth:`assemble_frozen_system` with the total derivative as the mass.

        The residual is unchanged; ``rhs`` must use the same ``k_mass``.
        """
        for i, j, k in d:
            dI = d[i, j, k]
            res, jac = self._diagonal_terms(i, j, k, dI, H)
            jac += self._drive_feedback(i, j, k, dI, dH)
            k_mass = ti.max(jac, self.k_mass_floor)
            mass[i, j, k] = k_mass
            rhs[i, j, k] = k_mass * dI - res

    @ti.kernel
    def _unfloored_diagonal_action(
        self,
        d: ti.template(),
        H: ti.template(),
        dH: ti.template(),
        v: ti.template(),
        out: ti.template(),
    ):
        """``out = [local'' + drive'' + drive-feedback] * v``; unfloored, so negatives survive."""
        for i, j, k in d:
            dI = d[i, j, k]
            _res, jac = self._diagonal_terms(i, j, k, dI, H)
            jac += self._drive_feedback(i, j, k, dI, dH)
            out[i, j, k] = jac * v[i, j, k]

    def apply_coupled_damage_jacobian(self, d_field, H, dH, v, out, device_operator):
        """``D v = dR_d/dd|_x v`` into ``out`` (no host traffic).

        ``H``, ``dH``: ``(*dims, n_constituents)`` fields; ``dH`` is mandatory.
        ``device_operator`` supplies the ``D_h* K_b D_h`` leg.
        """
        if dH is None:
            raise ValueError(
                "apply_coupled_damage_jacobian requires an explicit dH field; None "
                "would silently substitute the frozen D for the total "
                "fixed-mechanics D"
            )
        self._require_viscous_anchor()
        self._unfloored_diagonal_action(d_field, H, dH, v, out)
        device_operator.apply_gradient(device_operator._scratch, v)
        self._add_gradient_leg(out, device_operator._scratch)
        return out

    @ti.kernel
    def _drive_coupling_action(self, d: ti.template(), dH: ti.template(), out: ti.template()):
        """``out = sum_a f_a (1-kappa_a) omega'_a(d) dH_a``, one voxel at a time."""
        for i, j, k in d:
            out[i, j, k] = self._drive_feedback(i, j, k, d[i, j, k], dH)

    def apply_drive_coupling(self, d_field, dH, out):
        """``C v_x = dR_d/dx v_x`` into ``out`` (no host traffic).

        ``dH``: the ``(*dims, n_constituents)`` drive perturbation at frozen damage,
        weighted through the same ``_drive_feedback`` as ``D``. No gradient leg: it
        is independent of the mechanical state.
        """
        if dH is None:
            raise ValueError(
                "apply_drive_coupling requires an explicit dH field; None would make "
                "C the zero block, which is the staggered solve wearing the name of a "
                "coupled one"
            )
        self._drive_coupling_action(d_field, dH, out)
        return out

    @ti.kernel
    def local_plus_drive_residual(self, d: ti.template(), H: ti.template(), out: ti.template()):
        for i, j, k in d:
            res, _jac = self._diagonal_terms(i, j, k, d[i, j, k], H)
            out[i, j, k] = res

    @ti.kernel
    def _add_gradient_leg(self, out: ti.template(), grad: ti.template()):
        for I in ti.grouped(out):
            out[I] += grad[I]

    def bulk_residual(self, d_field, slot: DriveSlot, device_operator, out: DeviceBulkResidual):
        """``R_b = local' + drive' + D_h* K_b D_h d`` (+ ``mu (d - d_n)``) into ``out``."""
        self._require_viscous_anchor()
        self.local_plus_drive_residual(d_field, slot.field, out.field)
        device_operator.apply_gradient(device_operator._scratch, d_field)
        self._add_gradient_leg(out.field, device_operator._scratch)
        return out

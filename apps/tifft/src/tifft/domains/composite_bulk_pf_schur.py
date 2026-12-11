"""Lattice assembly of the off-diagonal ``B`` and ``C`` blocks for the reduced Schur route.

System ``[A B; C D][dx; dd] = -[R_m; R_d]``, ``S = D - C A^-1 B``.
``B v_d = F^-1[G : F[(dsigma/dd) v_d]]`` via ``SimData.project_stress_perturbation``;
``C`` uses ``delta eps = sym(v_x)`` (small strain only; finite strain is refused).
Entry points: :class:`BulkSchurCoupling`, :class:`BulkSchurPhasePreconditioner`,
:class:`FiberModalSchurBlocks`. Populations without an exact derivative raise at construction.
"""

# No ``from __future__ import annotations``: Taichi cannot resolve stringified ti.template().

from dataclasses import dataclass
from typing import Any

import numpy as np
import taichi as ti

from ticonstit.CompositeLocalCZM_ti import allocate_schur_sensitivity
from ticonstit.PFF.UniPF_Frac import degradation_host
from ticonstit.utils.math_utils import from_voigt, to_voigt
from tifft.domains import PHYS_PLASTIC
from tisolvers.linear.masked_chebyshev import MaskedScalarChebyshevInverse
from tisolvers.utils.snode_trees import finalize_tree

__all__ = [
    "BulkSchurCoupling",
    "BulkSchurPhasePreconditioner",
    "FiberModalSchurBlocks",
    "SchurPopulation",
    "SchurUnsupportedPopulation",
]


class SchurUnsupportedPopulation(RuntimeError):
    """A voxel population whose ``d sigma / d d`` cannot be formed exactly (never zeroed)."""


@dataclass(frozen=True)
class SchurPopulation:
    """One domain's route through the ``B`` assembly, resolved once, host side."""

    kind: str
    mat_id: int
    n_voxels: int
    detail: str = ""


@ti.kernel
def _zero_matrix_field(f: ti.template()):
    for I in ti.grouped(f):
        f[I] = ti.zero(f[I])


@ti.kernel
def _zero_scalar_field(f: ti.template()):
    for I in ti.grouped(f):
        f[I] = 0.0


@ti.kernel
def _field_to_res(dst: ti.types.ndarray(element_dim=2), src: ti.template()):
    """``res1 <- src`` (the projector's real input)."""
    for I in ti.grouped(src):
        dst[I] = src[I]


@ti.kernel
def _zero_res(dst: ti.types.ndarray(element_dim=2), like: ti.template()):
    """``res2 <- 0`` (the projector's imaginary input)."""
    for I in ti.grouped(like):
        dst[I] = ti.zero(like[I])


@ti.kernel
def _res_to_field(dst: ti.template(), src: ti.types.ndarray(element_dim=2)):
    for I in ti.grouped(dst):
        dst[I] = src[I]


@ti.kernel
def _neg_field_to_field(dst: ti.template(), src: ti.template()):
    """``dst = -src`` between two Taichi fields.

    Not merged with :func:`_res_to_field`: a field bound as ``ndarray(element_dim=2)``
    binds flat and only fails at the first 3-index subscript.
    """
    for I in ti.grouped(dst):
        dst[I] = -src[I]


@ti.kernel
def _axpy_matrix_field(dst: ti.template(), a: float, x: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = dst[I] + a * x[I]


# d sigma / d d kernels: each mirrors its ``SimData.Calc_Stress`` branch, same ``staggered`` read.


@ti.kernel
def _dsigma_dd_elastic(
    sim_data: ti.template(),
    idx_list: ti.template(),
    elastic: ti.template(),
    slope_func: ti.template(),
    v: ti.template(),
    out: ti.template(),
):
    """``dsigma/dd v = g'(d) v (C : eps)`` for ``_calc_stress_domain_elastic``."""
    for k in range(idx_list.shape[0]):
        I = sim_data._unflatten(idx_list[k])
        eps = sim_data.strain[I]
        if ti.static(sim_data.staggered):
            eps = sim_data.strain_nr[I]
        d = sim_data._read_damage_at(I)
        out[I] = (sim_data._degrade_at(slope_func, d, I) * v[I]) * elastic.apply_C(eps)


@ti.kernel
def _dsigma_dd_composite_linear(
    sim_data: ti.template(),
    idx_list: ti.template(),
    C_eff_p2: ti.template(),
    slope_func: ti.template(),
    v: ti.template(),
    out: ti.template(),
):
    """``dsigma/dd v = g'(d) v (C_eff : sym(eps))`` for the composite-linear branch."""
    for k in range(idx_list.shape[0]):
        I = sim_data._unflatten(idx_list[k])
        eps = sim_data.strain[I]
        if ti.static(sim_data.staggered):
            eps = sim_data.strain_nr[I]
        eps6 = to_voigt(sim_data._sym(eps))
        sig6 = sim_data.vec6(0.0)
        for a in ti.static(range(6)):
            acc = 0.0
            for b in ti.static(range(6)):
                acc += C_eff_p2[k, a, b] * eps6[b]
            sig6[a] = acc
        d = sim_data._read_damage_at(I)
        out[I] = (sim_data._degrade_at(slope_func, d, I) * v[I]) * from_voigt(sig6)


@ti.kernel
def _dsigma_dd_spectral(
    sim_data: ti.template(),
    idx_list: ti.template(),
    spectral_eval: ti.template(),
    slope_func: ti.template(),
    phi_a: ti.f64,
    phi_b: ti.f64,
    inv_delta_g: ti.f64,
    v: ti.template(),
    out: ti.template(),
):
    """Spectral / modal-Amor pure voxels: ``dsigma/dd = g'(d) dsigma/dg``.

    The split law is affine in ``g``, so
    ``dsigma/dg = [sigma(eps, phi_a) - sigma(eps, phi_b)] * inv_delta_g`` is exact.
    ``slope_func`` uses the default ell-ratio, as the split law's own ``g`` does.
    """
    for k in range(idx_list.shape[0]):
        I = sim_data._unflatten(idx_list[k])
        eps = sim_data.strain[I]
        if ti.static(sim_data.staggered):
            eps = sim_data.strain_nr[I]
        d = sim_data._read_damage_at(I)
        sigma_a, _ca, _pa, _ma = spectral_eval(eps, phi_a)
        sigma_b, _cb, _pb, _mb = spectral_eval(eps, phi_b)
        out[I] = (slope_func(d) * inv_delta_g * v[I]) * (sigma_a - sigma_b)


@ti.kernel
def _dsigma_dd_fiber_modal(
    sim_data: ti.template(),
    idx_list: ti.template(),
    law: ti.template(),
    v: ti.template(),
    out: ti.template(),
):
    """Fiber-modal pure tow voxels: ``dsigma/dd v = g'(d) sum_{b>=1 open} w_b c_b v``.

    Analytic; two degradations, so the two-point spectral route does not apply.
    """
    for k in range(idx_list.shape[0]):
        I = sim_data._unflatten(idx_list[k])
        eps = sim_data.strain[I]
        if ti.static(sim_data.staggered):
            eps = sim_data.strain_nr[I]
        d = sim_data._read_damage_at(I)
        out[I] = v[I] * law.dstress_dd(eps, d)


@ti.kernel
def _dsigma_dphi_fiber_modal(
    sim_data: ti.template(),
    idx_list: ti.template(),
    law: ti.template(),
    phi_fiber: ti.template(),
    v: ti.template(),
    out: ti.template(),
):
    """``dsigma/dphi_F v = g_F'(phi_F) [s > 0] c_0 w_0 v`` on the family's pure voxels."""
    for k in range(idx_list.shape[0]):
        I = sim_data._unflatten(idx_list[k])
        eps = sim_data.strain[I]
        if ti.static(sim_data.staggered):
            eps = sim_data.strain_nr[I]
        out[I] = v[I] * law.dstress_dphi(eps, phi_fiber[I])


@ti.kernel
def _dsigma_dd_pair(
    sim_data: ti.template(),
    idx_list: ti.template(),
    dsig_bar_dd: ti.template(),
    ok: ti.template(),
    v: ti.template(),
    out: ti.template(),
):
    """Composite pair boxels: condensed ``dsigma_bar/dd`` from ``schur_sensitivity``.

    ``ok[k] == 0`` writes zero; failures are reported host side beforehand.
    """
    for k in range(idx_list.shape[0]):
        I = sim_data._unflatten(idx_list[k])
        s = sim_data.mat3(0.0)
        if ok[k] != 0:
            for a, b in ti.static(ti.ndrange(3, 3)):
                s[a, b] = dsig_bar_dd[k, a, b]
        out[I] = v[I] * s


@ti.data_oriented
class _DriveStrainGradient:
    """``delta H_a`` from a mechanical direction, along ``DeviceConstituentDrive``'s routes."""

    def __init__(self, drive) -> None:
        self.laws = drive.laws
        self.sources = drive.sources
        self.dims = drive.dims
        self.sim_data = drive.sim_data

    @ti.kernel
    def _pure_kernel(self, strain: ti.template(), vx: ti.template(), dH: ti.template()):
        for i, j, k in strain:
            e = strain[i, j, k]
            e = 0.5 * (e + e.transpose())
            de = vx[i, j, k]
            de = 0.5 * (de + de.transpose())
            for a in ti.static(range(len(self.laws))):
                dH[i, j, k, a] = self.laws[a].dpsi_plus_at(i, j, k, e, de)

    @ti.kernel
    def _pair_kernel(
        self,
        idx_list: ti.template(),
        ny: ti.i32,
        nz: ti.i32,
        vx: ti.template(),
        dtrace_y: ti.template(),
        dtrace_m: ti.template(),
        dpsi_y: ti.template(),
        dpsi_m: ti.template(),
        trace_y: ti.template(),
        trace_m: ti.template(),
        ok: ti.template(),
        dH: ti.template(),
        yslot: ti.template(),
        mslot: ti.template(),
        y_split: ti.template(),
        m_split: ti.template(),
    ):
        """Contract per-pair ``dH_a/deps_bar`` six-vectors with the direction.

        Coefficients are TENSORIAL ``(de00, de11, de22, de01, de02, de12)``, matching
        the local CZM's ``_VOIGT_PAIRS``; engineering doubles would be silently wrong.
        """
        for k in range(idx_list.shape[0]):
            flat = idx_list[k]
            x = flat // (ny * nz)
            y = (flat // nz) % ny
            z = flat % nz
            de = vx[x, y, z]
            de = 0.5 * (de + de.transpose())
            c = ti.Vector([de[0, 0], de[1, 1], de[2, 2], de[0, 1], de[0, 2], de[1, 2]])
            tr_y = 0.0
            tr_m = 0.0
            psi_y = 0.0
            psi_m = 0.0
            for alpha in ti.static(range(6)):
                tr_y += dtrace_y[k, alpha] * c[alpha]
                tr_m += dtrace_m[k, alpha] * c[alpha]
                psi_y += dpsi_y[k, alpha] * c[alpha]
                psi_m += dpsi_m[k, alpha] * c[alpha]
            if ok[k] == 0:
                tr_y = 0.0
                tr_m = 0.0
                psi_y = 0.0
                psi_m = 0.0
            if ti.static(y_split):
                dH[x, y, z, yslot] = psi_y
            else:
                dH[x, y, z, yslot] = self.laws[yslot].dpsi_plus_from_trace(trace_y[k], tr_y)
            if ti.static(m_split):
                dH[x, y, z, mslot] = psi_m
            else:
                dH[x, y, z, mslot] = self.laws[mslot].dpsi_plus_from_trace(trace_m[k], tr_m)

    def fill(self, vx, dH, sensitivities) -> None:
        sd = self.sim_data
        src = sd.strain_nr if getattr(sd, "staggered", False) else sd.strain
        self._pure_kernel(src, vx, dH)
        ny, nz = int(self.dims[1]), int(self.dims[2])
        for s in self.sources:
            r = s.record
            sens = sensitivities[id(r)]
            self._pair_kernel(
                s.idx_list,
                ny,
                nz,
                vx,
                sens.dtrace_yarn_deps,
                sens.dtrace_matrix_deps,
                sens.dpsi_plus_yarn_deps,
                sens.dpsi_plus_matrix_deps,
                r.trace_yarn,
                r.trace_matrix,
                sens.ok,
                dH,
                s.yarn_slot,
                s.matrix_slot,
                s.yarn_from_split,
                s.matrix_from_split,
            )


@ti.data_oriented
class BulkSchurCoupling:
    """``B v_d`` and ``C v_x`` on the live bridge, on device.

    Per Schur solve: equilibrate mechanics and install damage, call
    :meth:`refresh`, then apply :meth:`apply_B` / :meth:`apply_C` against that
    frozen linearization. Holds no state copy; refresh whenever the base moves.
    """

    def __init__(self, bridge, device_closure, device_drive) -> None:
        sd = bridge._sim_data
        if bool(getattr(sd, "finite_strain", False)):
            raise SchurUnsupportedPopulation(
                "the reduced Schur B/C assembly is small-strain only: under "
                "formulation='finite_strain' the mechanical unknown is F and the "
                "tangent is dP/dF, so neither 'v_x IS a strain perturbation' nor "
                "the Cauchy-stress damage derivative below holds. Refusing rather "
                "than reinterpreting the direction."
            )
        self.bridge = bridge
        self.sim_data = sd
        self.closure = device_closure
        self.drive = device_drive
        self.dims = tuple(int(n) for n in device_drive.dims)
        self.n_constituents = len(device_drive.laws)
        self._gradient = _DriveStrainGradient(device_drive)
        self._populations: list[SchurPopulation] = []
        self._elastic: list[tuple] = []
        self._composite_linear: list[tuple] = []
        self._spectral: list[tuple] = []
        self._pairs: list[tuple] = []
        self._fiber_modal: dict[int, tuple] = {}
        self._sensitivities: dict[int, Any] = {}
        self._classify()

        # Own SNode tree, so routes that never build this object allocate nothing.
        fp = sd.default_fp
        self._dsigma = ti.Matrix.field(3, 3, dtype=fp)
        self._dH = ti.field(fp)
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(0, 1, 2), self.dims).place(self._dsigma)
        builder.dense(ti.ijkl, (*self.dims, self.n_constituents)).place(self._dH)
        self._snode = finalize_tree(builder)
        self._res1_save = self._res2_save = None
        self.b_applications = 0
        self.c_applications = 0
        self.b_fiber_applications = 0
        self.refreshes = 0

    def _classify(self) -> None:
        """Resolve every domain's ``B`` route in ``Calc_Stress`` dispatch order, or raise."""
        sd = self.sim_data
        dm = sd.domain_manager
        for domain in dm.domains:
            mat_id = int(getattr(domain, "mat_id", -1))
            n_vox = int(domain.voxel_indices.shape[0])
            c_eff = sd._composite_linear_c_eff(domain)
            if c_eff is not None:
                local = sd._local_czm_for(domain)
                if local is not None:
                    self._classify_pair(domain, local, mat_id, n_vox)
                    continue
                if sd._composite_cohesive_for(domain) is not None:
                    raise SchurUnsupportedPopulation(
                        f"composite domain mat_id={mat_id} is served by the smeared "
                        "cohesive condensation; its d sigma / d phi runs through the "
                        "interface acoustic tensor and is not assembled here"
                    )
                self._composite_linear.append(
                    (
                        domain.voxel_indices,
                        c_eff,
                        sd._composite_degradation_slope_func(domain),
                    )
                )
                self._populations.append(
                    SchurPopulation("composite_multiphase", mat_id, n_vox, "g'(d) C_eff : eps")
                )
                continue
            if sd._yarn_cohesive_for(domain) is not None:
                raise SchurUnsupportedPopulation(
                    f"pure domain mat_id={mat_id} carries a yarn cohesive plane; its "
                    "stress derivative runs through the plane condensation and is not "
                    "assembled here"
                )
            if domain.phys_flags & PHYS_PLASTIC:
                raise SchurUnsupportedPopulation(
                    f"pure domain mat_id={mat_id} is plastic; its stress derivative "
                    "with respect to damage runs through the return map and is not "
                    "assembled here"
                )
            cm = sd.materials[domain.mat_id]
            if getattr(cm, "fiber_modal", None) is not None:
                self._classify_fiber_modal(domain, cm, mat_id, n_vox)
                continue
            if callable(getattr(cm, "eval_spectral_pf", None)):
                self._classify_spectral(domain, cm, mat_id, n_vox)
                continue
            self._elastic.append(
                (
                    domain.voxel_indices,
                    cm.StressModel.elastic,
                    sd._select_degradation_slope_func(cm),
                )
            )
            self._populations.append(
                SchurPopulation("pure_elastic", mat_id, n_vox, "g'(d) C : eps")
            )

    def _classify_pair(self, domain, local, mat_id: int, n_vox: int) -> None:
        mode = str(getattr(local, "residual_mode", "nonlinear"))
        if mode != "nonlinear":
            # Identity degradation (C_alg : eps): d sigma / d d is exactly zero.
            self._populations.append(
                SchurPopulation(
                    "composite_pair_condensed_linear",
                    mat_id,
                    n_vox,
                    "identity degradation -> d sigma / d d == 0 exactly",
                )
            )
            return
        if str(getattr(local, "bulk_coupling", "none")) != "constituent_degradation":
            raise SchurUnsupportedPopulation(
                f"composite pair domain mat_id={mat_id} declares "
                f"bulk_coupling={local.bulk_coupling!r}: the bulk damage never reaches "
                "its constituents, so B would be zero there while the run reports a "
                "coupled solve"
            )
        handle = local.device
        sens = allocate_schur_sensitivity(int(handle.n_voxels))
        self._sensitivities[id(local)] = sens
        self._pairs.append((domain.voxel_indices, local, sens))
        self._populations.append(
            SchurPopulation("composite_pair", mat_id, n_vox, "condensed d sigma_bar / d d")
        )

    def _classify_fiber_modal(self, domain, cm, mat_id: int, n_vox: int) -> None:
        """Fiber-modal tow law: analytic ``B_d`` plus its own ``B_F``; one domain per material."""
        if mat_id in self._fiber_modal:
            raise SchurUnsupportedPopulation(
                f"pure domain mat_id={mat_id}: a second fiber-modal domain on the same "
                "material; the family's phi_F carrier is one union"
            )
        if getattr(cm, "fiber_modal_phi", None) is None:
            raise SchurUnsupportedPopulation(
                f"pure domain mat_id={mat_id} carries a fiber-modal law but no phi_F "
                "carrier; its B_F block cannot be formed"
            )
        self._fiber_modal[mat_id] = (domain.voxel_indices, cm.fiber_modal, cm.fiber_modal_phi)
        self._populations.append(
            SchurPopulation(
                "pure_fiber_modal",
                mat_id,
                n_vox,
                "g'(d) sum_{b>=1 open} w_b c_b (analytic); B_F = g_F'(phi_F) [s>0] c0 w0",
            )
        )

    @property
    def fiber_modal_materials(self) -> tuple:
        """Material ids whose pure voxels run the fiber-modal law (sorted)."""
        return tuple(sorted(self._fiber_modal))

    def _classify_spectral(self, domain, cm, mat_id: int, n_vox: int) -> None:
        """Pin the two-point-in-``g`` route, or refuse (see :func:`_dsigma_dd_spectral`)."""
        if bool(getattr(cm, "has_dev_degradation", False)):
            raise SchurUnsupportedPopulation(
                f"pure domain mat_id={mat_id} uses a split traceful/traceless "
                "degradation (dev_degradation_beta != 1): its stress is affine in TWO "
                "functions of phi, so the single two-point-in-g reconstruction below "
                "is not its derivative"
            )
        pf_models = getattr(cm.StressModel, "PF_model", None)
        if not pf_models or len(pf_models) != 1:
            raise SchurUnsupportedPopulation(
                f"pure domain mat_id={mat_id} dispatches a spectral/modal split but "
                f"carries {0 if not pf_models else len(pf_models)} phase-field models; "
                "the split law was built from exactly one, and which degradation to "
                "differentiate would be a guess"
            )
        pf = pf_models[0]
        p = pf.Params
        g_a = float(degradation_host(0.0, p.kappa, p.m, p.a1, p.a2, p.a3))
        g_b = float(degradation_host(1.0, p.kappa, p.m, p.a1, p.a2, p.a3))
        delta = g_a - g_b
        if not np.isfinite(delta) or abs(delta) < 1.0e-12:
            raise SchurUnsupportedPopulation(
                f"pure domain mat_id={mat_id}: g(0) - g(1) = {delta!r}, so the "
                "two-point reconstruction of d sigma / d g is not usable; this "
                "degradation is effectively constant and the population would need "
                "its own analytic derivative"
            )
        self._spectral.append(
            (
                domain.voxel_indices,
                cm.eval_spectral_pf,
                self.sim_data._select_degradation_slope_func(cm),
                0.0,
                1.0,
                1.0 / delta,
            )
        )
        self._populations.append(
            SchurPopulation(
                "pure_spectral",
                mat_id,
                n_vox,
                f"g'(d) [sigma(0) - sigma(1)] / {delta:.17g}",
            )
        )

    @property
    def populations(self) -> tuple:
        return tuple(self._populations)

    def inventory(self) -> dict:
        """What the run differentiates, per population."""
        return {
            "b_populations": [
                {
                    "kind": p.kind,
                    "mat_id": p.mat_id,
                    "voxels": p.n_voxels,
                    "d_sigma_d_d": p.detail,
                }
                for p in self._populations
            ],
            "pair_records": len(self._pairs),
            "constituents": self.n_constituents,
            "projector": (
                "SimData.project_mechanical_fields (field-native)"
                if getattr(self.sim_data, "_field_fft_enabled", False)
                else "SimData.project_stress_perturbation (shared with Mech_RHS/Mech_LHS)"
            ),
        }

    def refresh(self) -> dict:
        """Re-export pair-boxel local sensitivities at the current base state.

        Call after equilibrium and damage install, and again whenever either moves
        (including checkpoint restore). Reads the stored converged ``q_l``; raises
        (``strict=True``) if any voxel has no usable derivative.
        """
        from tifft.domains.local_czm_fields import gather_local_czm_strain

        sd = self.sim_data
        src = sd.strain_nr if getattr(sd, "staggered", False) else sd.strain
        voxels = 0
        for idx_list, local, sens in self._pairs:
            handle = local.device
            # Live strain, but stored q_l: valid only if Calc_Stress ran at this strain.
            gather_local_czm_strain(local, idx_list, src, self.dims)
            handle.solver.schur_sensitivity(
                handle.n_voxels,
                handle.eps_record,
                handle.inputs,
                handle.state,
                sens,
                strict=True,
            )
            voxels += int(handle.n_voxels)
        self.refreshes += 1
        return {"pair_records": len(self._pairs), "pair_voxels": voxels}

    def apply_B(self, out_x, v_d) -> None:
        """``out_x = F^-1[G : F[(d sigma / d d) v_d]]``; FFT scratch is saved and restored.

        ``v_d``: scalar damage-layout field; ``out_x``: 3x3 mechanical-layout field.
        """
        sd = self.sim_data
        _zero_matrix_field(self._dsigma)
        for idx_list, elastic, slope in self._elastic:
            _dsigma_dd_elastic(sd, idx_list, elastic, slope, v_d, self._dsigma)
        for idx_list, c_eff, slope in self._composite_linear:
            _dsigma_dd_composite_linear(sd, idx_list, c_eff, slope, v_d, self._dsigma)
        for idx_list, spectral, slope, phi_a, phi_b, inv_dg in self._spectral:
            _dsigma_dd_spectral(
                sd, idx_list, spectral, slope, phi_a, phi_b, inv_dg, v_d, self._dsigma
            )
        for idx_list, _local, sens in self._pairs:
            _dsigma_dd_pair(sd, idx_list, sens.dsig_bar_dd, sens.ok, v_d, self._dsigma)
        for idx_list, law, _phi in self._fiber_modal.values():
            _dsigma_dd_fiber_modal(sd, idx_list, law, v_d, self._dsigma)
        self._project_dsigma(out_x)
        self.b_applications += 1

    def apply_B_fiber(self, out_x, v_phi, mat_id: int) -> None:
        """``out_x = F^-1[G : F[(d sigma / d phi_F) v]]`` for one fiber family.

        ``v_phi`` is the full-lattice carrier direction; only pure family voxels contribute.
        """
        sd = self.sim_data
        idx_list, law, phi = self._fiber_modal[int(mat_id)]
        _zero_matrix_field(self._dsigma)
        _dsigma_dphi_fiber_modal(sd, idx_list, law, phi, v_phi, self._dsigma)
        self._project_dsigma(out_x)
        self.b_fiber_applications += 1

    def _project_dsigma(self, out_x) -> None:
        """Project ``self._dsigma`` through SimData's one equilibrium projector."""
        sd = self.sim_data
        if getattr(sd, "_field_fft_enabled", False):
            sd.project_mechanical_fields(out_x, self._dsigma)
            return
        if self._res1_save is None:
            self._res1_save = sd.res1.detach().clone()
            self._res2_save = sd.res2.detach().clone()
        self._res1_save.copy_(sd.res1)
        self._res2_save.copy_(sd.res2)
        try:
            _field_to_res(sd.res1, self._dsigma)
            _zero_res(sd.res2, self._dsigma)
            ti.sync()
            sd.project_stress_perturbation()
            _res_to_field(out_x, sd.res1)
        finally:
            sd.res1.copy_(self._res1_save)
            sd.res2.copy_(self._res2_save)

    def apply_C(self, out_d, v_x) -> None:
        """``out_d = sum_a f_a (1-kappa_a) omega'_a(d) delta H_a`` with ``delta eps = sym(v_x)``.

        On pair boxels this is the condensed ``dH_a/deps_bar``; a finite-difference
        check must re-run ``Calc_Stress``, since the drive is read off the local record.
        """
        self._gradient.fill(v_x, self._dH, self._sensitivities)
        self.closure.apply_drive_coupling(self.bridge._damage_full, self._dH, out_d)
        self.c_applications += 1

    def new_damage_field(self):
        """A fresh scalar lattice field on its own SNode tree (Schur workspace)."""
        f = ti.field(self.sim_data.default_fp)
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(0, 1, 2), self.dims).place(f)
        builder.finalize()
        return f

    def new_mechanical_field(self):
        """A fresh mechanical-layout matrix field on its own SNode tree."""
        f = ti.Matrix.field(3, 3, dtype=self.sim_data.default_fp)
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(0, 1, 2), self.dims).place(f)
        builder.finalize()
        return f

    def load_mechanical_residual(self, out_x) -> None:
        """``out_x = R_m = -b_mech``, with ``b_mech = -F^-1[G : F[sigma]]``."""
        _neg_field_to_field(out_x, self.sim_data.b_mech)

    def add_mechanical_predictor(self, alpha: float, delta_x) -> None:
        """``strain += alpha dx`` (and the staggered mirror) as an initial guess.

        ``dx`` is mean-free, so the macro strain is untouched.
        """
        sd = self.sim_data
        _axpy_matrix_field(sd.strain, float(alpha), delta_x)
        if getattr(sd, "staggered", False):
            _axpy_matrix_field(sd.strain_nr, float(alpha), delta_x)

    def work(self) -> dict:
        """Application and refresh counters."""
        out = {
            "schur_B_applications": self.b_applications,
            "schur_C_applications": self.c_applications,
            "schur_local_sensitivity_refreshes": self.refreshes,
        }
        if self._fiber_modal:
            # Only with a fiber-modal family, keeping fiber-off ledgers unchanged.
            out["schur_B_fiber_applications"] = self.b_fiber_applications
        return out


@ti.data_oriented
class BulkSchurPhasePreconditioner:
    """``P_D = diag(m~) + D_h* K_b D_h`` as the outer Schur preconditioner.

    ``P_D^-1 S`` is identity plus the coupling ``-C A^-1 B``. ``m~ = max(|D_loc|,
    relative_floor * peak)`` keeps ``P_D`` SPD at the problem scale; ``P_D^-1`` is a
    fixed-degree masked Chebyshev polynomial (a linear map, as non-flexible GMRES
    needs). :meth:`refresh` reports the spectral window; an under-estimated
    ``lambda_max`` makes the inverse sign-flip on Nyquist-corner modes.
    """

    def __init__(
        self,
        device_closure,
        device_operator,
        dims,
        dtype,
        *,
        relative_floor: float = 1.0e-3,
        degree: int = 20,
        free_mask=None,
        estimate_method: str | None = None,
        estimate_steps: int | None = None,
        exact_diagonal_scaling: bool = False,
    ):
        self.device_closure = device_closure
        self.device_operator = device_operator
        self.dims = tuple(int(n) for n in dims)
        self.relative_floor = float(relative_floor)
        self.degree = int(degree)
        self.estimate_method = None if estimate_method is None else str(estimate_method)
        self.estimate_steps = None if estimate_steps is None else int(estimate_steps)
        self.exact_diagonal_scaling = bool(exact_diagonal_scaling)
        self.mass = ti.field(dtype, shape=self.dims)
        self._ones = ti.field(dtype, shape=self.dims)
        self._ones.fill(1.0)
        self._gradient = ti.field(dtype, shape=self.dims)
        self._peak = ti.field(dtype, shape=())
        self._edge = ti.field(dtype, shape=())
        self._symbol_sq = ti.field(dtype, shape=())
        self._sim_data = None
        self.mean_phase_symbol_sq = None
        self.refreshes = 0
        self.window = None
        # Optional exact-diagonal scaling m~_i + K_b,i <|q|^2> narrows the band when most
        # voxels sit on the relative floor (eta = 0); it does not cure the spread.
        self._gradient_diagonal = None
        self._scaling = self.mass
        if self.exact_diagonal_scaling:
            self._gradient_diagonal = ti.field(dtype, shape=self.dims)
            self._scaling = ti.field(dtype, shape=self.dims)
        self._inverse = MaskedScalarChebyshevInverse(
            self.dims,
            self.apply_P,
            self._scaling,
            free_mask=free_mask,
            degree=self.degree,
            dtype=dtype,
            # B = I + m~^-1/2 (D_h* K_b D_h) m~^-1/2 >= I (PSD gradient leg), so lambda_min = 1;
            # under exact-diagonal scaling it is recomputed per refresh.
            lower_edge=1.0,
            **self._estimate_kwargs(),
        )

    def _estimate_kwargs(self) -> dict:
        """Spectral-estimate knobs forwarded to the library polynomial.

        The library default can under-estimate ``lambda_max`` of this operator on
        3-D grids, which sign-flips ``P_D^-1`` on Nyquist-corner modes.
        """
        kwargs = {}
        if self.estimate_method is not None:
            kwargs["estimate_method"] = self.estimate_method
        if self.estimate_steps is not None:
            kwargs["estimate_steps"] = self.estimate_steps
        return kwargs

    def refresh(self, d_field, drive, drive_derivative) -> dict:
        """Rebuild ``m~`` at the current base linearization, then the polynomial.

        ``m~`` is read off ``D`` itself by applying the unfloored diagonal to ones
        (so it includes any viscous ``+ mu``).
        """
        self.device_closure._unfloored_diagonal_action(
            d_field, drive, drive_derivative, self._ones, self.mass
        )
        signed = self.mass.to_numpy()
        self._absolute_peak()
        self._to_magnitude(self.relative_floor * self._peak[None])
        lower_edge = 1.0
        if self.exact_diagonal_scaling:
            self._build_gradient_diagonal()
            self._compose_scaling()
            lower_edge = self._lower_edge()
        self._inverse.assemble(lower_edge=lower_edge)
        # checkerboard_ratio ~1 for a sane inverse; ~-1e5 means lambda_max undershot.
        self.window = self._inverse.window_report()
        self.refreshes += 1
        return {
            "mass_signed_min": float(signed.min()),
            "mass_signed_max": float(signed.max()),
            "mass_negative_fraction": float((signed < 0.0).mean()),
            "mass_peak": float(self._peak[None]),
            "relative_floor": self.relative_floor,
            "degree": self.degree,
            "lambda_max": self.window["lambda_max"],
            "beta": self.window["beta"],
            "alpha": self.window["alpha"],
            "checkerboard_ratio": self.window["checkerboard_ratio"],
            "free_set_empty": bool(self.window.get("free_set_empty", False)),
            "estimate_method": self._inverse._chebyshev.estimate_method,
            "estimate_steps": int(self._inverse._chebyshev.estimate_steps),
            "exact_diagonal_scaling": self.exact_diagonal_scaling,
            "lower_edge": float(lower_edge),
        }

    def _build_gradient_diagonal(self) -> None:
        """``g_i = K_b,i <|q|^2>``, the gradient leg's diagonal (exact for uniform ``K_b``).

        ``<|q|^2>`` is reduced from the live ``GOps.phase_frequency`` symbol.
        """
        sim_data = getattr(self.device_operator, "sim_data", None)
        frequencies = getattr(getattr(sim_data, "GOps", None), "phase_frequency", None)
        bulk_k = getattr(sim_data, "_pf_bulk_k", None)
        if frequencies is None or bulk_k is None:
            raise TypeError(
                "exact_diagonal_scaling needs the device operator's SimData "
                "(GOps.phase_frequency for <|q|^2> and _pf_bulk_k for K_b); "
                f"got sim_data={type(sim_data).__name__}"
            )
        self._sim_data = sim_data
        modes = int(np.prod(tuple(int(n) for n in sim_data.Xis.shape)))
        if modes <= 0:
            raise ValueError("the phase-symbol grid is empty")
        self._reduce_phase_symbol_sq()
        mean_q_sq = float(self._symbol_sq[None]) / modes
        if not np.isfinite(mean_q_sq) or mean_q_sq < 0.0:
            raise ValueError(f"mean |q|^2 of the live phase symbol is invalid: {mean_q_sq!r}")
        self.mean_phase_symbol_sq = mean_q_sq
        self._scale_bulk_coefficient(self._gradient_diagonal, bulk_k, mean_q_sq)

    @ti.kernel
    def _reduce_phase_symbol_sq(self):
        """``sum_k |D(k)|^2`` over the live phase symbol."""
        self._symbol_sq[None] = 0.0
        for I in ti.grouped(self._sim_data.Xis):
            x, y, z = I
            d_real, d_imag = self._sim_data.GOps.phase_frequency(x, y, z)
            ti.atomic_add(self._symbol_sq[None], d_real.norm_sqr() + d_imag.norm_sqr())

    @ti.kernel
    def _scale_bulk_coefficient(self, out: ti.template(), k_b: ti.template(), scale: float):
        for I in ti.grouped(out):
            out[I] = k_b[I] * scale

    @ti.kernel
    def _compose_scaling(self):
        for I in ti.grouped(self._scaling):
            self._scaling[I] = self.mass[I] + self._gradient_diagonal[I]

    @ti.kernel
    def _reduce_lower_edge(self):
        """``min_i m~_i / (m~_i + g_i)``: a safe (conservative) lower bound on ``lambda_min(B)``."""
        self._edge[None] = 1.0
        for I in ti.grouped(self.mass):
            total = self.mass[I] + self._gradient_diagonal[I]
            ratio = 1.0
            if total > 0.0:
                ratio = self.mass[I] / total
            ti.atomic_min(self._edge[None], ratio)

    def _lower_edge(self) -> float:
        self._reduce_lower_edge()
        edge = float(self._edge[None])
        return min(max(edge, 1.0e-12), 1.0)

    @ti.kernel
    def _absolute_peak(self):
        self._peak[None] = 0.0
        for I in ti.grouped(self.mass):
            ti.atomic_max(self._peak[None], ti.abs(self.mass[I]))

    @ti.kernel
    def _to_magnitude(self, floor: float):
        for I in ti.grouped(self.mass):
            self.mass[I] = ti.max(ti.abs(self.mass[I]), floor)

    @ti.kernel
    def _mass_plus(self, out: ti.template(), v: ti.template(), gradient: ti.template()):
        for I in ti.grouped(out):
            out[I] = self.mass[I] * v[I] + gradient[I]

    def apply_P(self, out, v) -> None:
        """``out = m~ * v + D_h* K_b D_h v`` -- SPD by construction."""
        self.device_operator.apply_gradient(self._gradient, v)
        self._mass_plus(out, v, self._gradient)

    @property
    def preconditioner(self):
        """The object to hand to ``ReducedSchurNewton(preconditioner=...)``."""
        return self._inverse


@ti.data_oriented
class FiberModalSchurBlocks:
    """The ``phi_F`` blocks of one fiber family on the monolithic route.

    ``B_F v = G[g_F'(phi_F) [s>0] c0 w0 v]``; ``C_F v_x = g_F'(phi_F) [s>0] c0 (w0 . d eps)``;
    ``D_F v = 2 (1-kappa) H_F v + K_F v``. ``phi_F`` fields use the full-lattice
    carrier layout; phase fields couple only through the mechanics.
    """

    def __init__(self, coupling, channel, drive, law) -> None:
        self.coupling = coupling
        self.channel = channel
        self.drive = drive
        self.law = law
        self.mat_id = int(channel.mat_id)
        if self.mat_id not in coupling.fiber_modal_materials:
            raise SchurUnsupportedPopulation(
                f"fiber family {channel.name!r} (mat_id={self.mat_id}) has no fiber-modal "
                "pure-voxel population in the B assembly; its blocks would be zero"
            )
        n = int(channel.ndof)
        self._dH = ti.field(coupling.sim_data.default_fp, name=f"fiber_{channel.name}_dH")
        self._out = ti.field(coupling.sim_data.default_fp, name=f"fiber_{channel.name}_cF")
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, n).place(self._dH, self._out)
        self._snode = finalize_tree(builder)
        self.b_applications = 0
        self.c_applications = 0
        self.d_applications = 0

    @ti.kernel
    def _scale_by_slope(self, phi: ti.template(), dH: ti.template(), out: ti.template()):
        for d in range(out.shape[0]):
            out[d] = self.law.fiber_degradation_slope(phi[d]) * dH[d]

    def apply_B(self, out_x, v_full) -> None:
        self.coupling.apply_B_fiber(out_x, v_full, self.mat_id)
        self.b_applications += 1

    def apply_C(self, out_full, v_x) -> None:
        self.drive.derivative(v_x, self._dH)
        self._scale_by_slope(self.channel.phi, self._dH, self._out)
        self.channel.scatter(out_full, self._out)
        self.c_applications += 1

    def apply_D(self, out_full, v_full) -> None:
        self.channel.apply_D_full(out_full, v_full)
        self.d_applications += 1

    def work(self) -> dict:
        return {
            "B_applications": self.b_applications,
            "C_applications": self.c_applications,
            "D_applications": self.d_applications,
        }

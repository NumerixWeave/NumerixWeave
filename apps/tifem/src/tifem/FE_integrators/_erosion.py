"""Phase-field element erosion on the explicit TL VPF route: ``ErosionMixin``.

``eroded`` (NELM, i8) is a permanent latch. The criterion (``erosion_check``) tests the
nodal damage at the element's Gauss points against ``phi_threshold`` (spall, shear, their
maximum or the combined ``1 - (1 - d_t)(1 - d_s)``; at every GP or as the element mean;
``phi_threshold=None`` compiles the damage test out) and, optionally, the smallest GP ``det F``
against ``min_jacobian``. Once eroded, an element is
skipped by ``Calc_Inner_Force``, by the lumped mass and by the phase-field kernels
(``PFIntegratorBase``); ``erosion_zero_state`` keeps its stress, effective stress, PF drive
history and hourglass state at zero.

Per-element work ``W_e = sum 1/2 (f_e^n + f_e^n+1) . du_e`` (trapezoid of the element's
internal force, hourglass and F-bar terms included) is accumulated from an archive
(``*0``, committed once per accepted step), so a repeated mechanical pass in the stagger
loop does not advance it. An eroded element keeps adding the release work of its last force
for one step, after which its ``W_e`` is constant: the sum over eroded elements is the
booked internal energy. Python flags are read by ``ti.static``; ``enable_erosion`` runs
before the first JIT. See docs/apps/tifem/workflows/element-erosion.md.

``mode`` (Python str, read at JIT): ``"delete"`` latches ``eroded = 1`` and the element is gone as
above. ``"compression_only"`` latches ``eroded = 1`` for a pressure-only element: it keeps its
mass and carries ``sigma = -p(J) I`` with ticonstit's ``compression_only_pressure`` (EOS or bulk
law, zero in tension, no deviator, no hourglass force) at its frozen internal energy, through the
same volumetric seam as the live element (GP ``det F``; the element ``J_bar`` under F-bar; the
mean-gradient ``J`` on the one-point HEX8). Its work keeps accruing in ``W_e``. Guard: once a
GP ``det F`` of such an element falls below ``delete_jacobian``, or it has flattened so far that
its bulk wave crosses it in less than ``dt`` (``_erosion_stability_ratio`` < 1), it is deleted
(``eroded = 2``, the ``"delete"`` treatment); ``J`` is clamped at ``delete_jacobian`` in the
pressure until the next check.
"""

import numpy as np
import taichi as ti
import taichi.math as tm

# Corner faces of the hexahedron (VTK / Abaqus order), as the explicit CFL length uses them.
_HEX_FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _distinct_fields(sim, names):
    """The fields ``names`` of ``sim`` that exist, each object once (in-place archives alias)."""
    out = []
    for name in names:
        f = getattr(sim, name, None)
        if f is not None and all(f is not g for g in out):
            out.append(f)
    return out


class ErosionState:
    """Original-element erosion data shared by every owned assembly pass."""

    def __init__(self, n_elements, n_dofs, dtype, *, grouped=False):
        self.eroded = ti.field(ti.i8, shape=n_elements)
        self.reason = ti.field(ti.i8, shape=n_elements)
        self.work = ti.field(dtype, shape=n_elements)
        self.work0 = ti.field(dtype, shape=n_elements)
        self.force = ti.field(dtype, shape=(n_elements, n_dofs))
        self.force0 = ti.field(dtype, shape=(n_elements, n_dofs))
        self.count = ti.field(ti.i32, shape=()) if grouped else None


class GroupedErosion:
    """Run owned criteria and shared erosion operations once per accepted step."""

    _erosion = True

    def __init__(self, integrators, state):
        self.integrators = tuple(integrators)
        self.state = state
        first = self.integrators[0]
        self._ero_pressure_only = first._ero_pressure_only
        self.eroded = state.eroded
        # The following operations address the common fields in original element order.
        self.erosion_mask = first.erosion_mask
        self.erosion_deleted_mask = first.erosion_deleted_mask
        self.erosion_state = first.erosion_state
        self.erosion_new_reasons = first.erosion_new_reasons
        self.erosion_zero_state = first.erosion_zero_state
        self.erosion_element_work = first.erosion_element_work
        self.commit_erosion_state = first.commit_erosion_state

    def erosion_check(self):
        self.state.count.fill(0)
        for integrator in self.integrators:
            integrator._erosion_check_range(integrator._owned_count)
        return int(self.state.count[None])

    def trial_state_fields(self):
        """Include live work and all device state written during acceptance."""
        return {
            "erosion_latch": self.state.eroded,
            "erosion_reason": self.state.reason,
            "erosion_work": self.state.work,
            "erosion_work0": self.state.work0,
            "erosion_force": self.state.force,
            "erosion_force0": self.state.force0,
            "erosion_count": self.state.count,
        }


class ErosionMixin:
    """Erosion latch, criterion, state zeroing and element work; host integrators call ``_erosion_init``."""

    def _erosion_init(self):
        self._erosion = False
        self._eroded = None
        self._ero_pressure_only = False
        self._ero_delete_jacobian = 0.0
        self._ero_use_jacobian = False
        self._ero_min_jacobian = 0.0

    def enable_erosion(
        self,
        *,
        phi_threshold,
        field,
        require,
        min_jacobian,
        coupled,
        mode="delete",
        delete_jacobian=0.1,
        shared_state=None,
    ):
        """Bind per-element erosion state and the criterion before the first JIT."""
        if field == "shear" and not coupled:
            raise ValueError("erosion field 'shear' needs the coupled (spall + shear) phase field")
        if mode not in ("delete", "compression_only"):
            raise ValueError(f"erosion mode must be 'delete' or 'compression_only'; got {mode!r}")
        if mode == "compression_only":
            constit = self._constitutive
            if not callable(getattr(constit, "compression_only_pressure", None)):
                raise ValueError(
                    f"erosion mode 'compression_only' needs a law with compression_only_pressure "
                    f"(bound: {type(constit).__name__})"
                )
            if not 0.0 < float(delete_jacobian) < 1.0:
                raise ValueError(f"delete_jacobian must lie in (0, 1); got {delete_jacobian}")
            if not callable(getattr(constit, "compression_only_bulk_tangent", None)):
                raise ValueError(
                    "erosion mode 'compression_only' needs compression_only_bulk_tangent "
                    f"(bound: {type(constit).__name__})"
                )
        state = shared_state
        if state is None:
            state = ErosionState(self.NELM, self.nverts * self.dim, self.float_ti)
        self._eroded = state.eroded
        self._ero_new = state.reason
        self._ero_w = state.work
        self._ero_w0 = state.work0
        self._ero_f = state.force
        self._ero_f0 = state.force0
        self._ero_count = state.count
        # None: the damage test is compiled out (no element erodes for its damage).
        self._ero_use_damage = phi_threshold is not None
        self._ero_threshold = 0.0 if phi_threshold is None else float(phi_threshold)
        self._ero_field = str(field)
        self._ero_all_gp = require == "all_gp"
        self._ero_use_jacobian = min_jacobian is not None
        self._ero_min_jacobian = 0.0 if min_jacobian is None else float(min_jacobian)
        self._ero_coupled = bool(coupled)
        self._ero_pressure_only = mode == "compression_only"
        self._ero_delete_jacobian = float(delete_jacobian) if self._ero_pressure_only else 0.0
        sim = self.Sim
        # PF drive history zeroed with the stress (per-GP fields the sim allocated), with the
        # committed history copies where they are separate fields.
        self._ero_gp_history = _distinct_fields(
            sim,
            (
                "History",
                "History0",
                "History_shear",
                "History0_shear",
                "W_p_dev",
                "W_p_vol_tensile",
            ),
        )
        # A pressure-only element keeps writing Sim.Stress (-p I); its effective stress is zero.
        # Archive fields absent on this route (route-gated allocation) are skipped.
        # An in-place archive (FieldSet alias) is its current field: zeroed once.
        self._ero_gp_stress = _distinct_fields(sim, ("Stress", "Stress0"))
        self._ero_gp_vectors = _distinct_fields(sim, ("Stress_eff", "Stress_eff0"))
        self._ero_gp_history += [
            f for f in (getattr(sim, "psi_vol_eos_full", None),) if f is not None
        ]
        self._erosion = True

    @property
    def eroded(self):
        """The (NELM,) i8 erosion latch field, or ``None`` when erosion is off."""
        return self._eroded

    def erosion_check(self):
        """Latch the elements meeting the criterion; return how many eroded on this call."""
        return int(self._erosion_check_kernel())

    def erosion_new_reasons(self):
        """(NELM,) i8 of the last ``erosion_check``: 0 not new, 1 damage, 2 distortion only,
        3 deleted by the inversion guard (``compression_only``), 4 collapsed (``erosion_latch``)."""
        return self._ero_new.to_numpy()

    def erosion_latch(self, mask, reason):
        """Delete the live elements of ``mask`` (a host criterion), after this step's ``erosion_check``.

        They get the ``"delete"`` treatment under either mode (``eroded = 2`` under
        ``compression_only``) and ``reason`` in ``erosion_new_reasons``. Returns how many.
        """
        state = self._eroded.to_numpy()
        new = np.asarray(mask, dtype=bool) & (state == 0)
        n = int(np.count_nonzero(new))
        if n:
            state[new] = 2 if self._ero_pressure_only else 1
            self._eroded.from_numpy(state)
            reasons = self._ero_new.to_numpy()
            reasons[new] = reason
            self._ero_new.from_numpy(reasons)
        return n

    def erosion_mask(self):
        """(NELM,) bool: every eroded element."""
        return self._eroded.to_numpy() != 0

    def erosion_deleted_mask(self):
        """(NELM,) bool: the elements without mass or force (every eroded one under ``delete``)."""
        state = self._eroded.to_numpy()
        return state == 2 if self._ero_pressure_only else state != 0

    def erosion_state(self):
        """(NELM,) i8 latch: 0 live, 1 eroded (pressure-only under ``compression_only``), 2 deleted."""
        return self._eroded.to_numpy()

    def erosion_element_work(self):
        """(NELM,) element work ``W_e`` of the last ``Calc_Inner_Force`` [J]."""
        return self._ero_w.to_numpy()

    def commit_erosion_state(self):
        """Archive the element work and force of an accepted step."""
        if self._erosion:
            self._erosion_commit_kernel()

    @ti.func
    def _erosion_damage_at_gp(self, element, GPi):
        """Damage of the criterion field at one GP (``field``: combined, spall, shear, either)."""
        d_t = self.Sim.element.val_at_GP(
            GPi, self.Sim.map_scalar_node_to_elem(element, self.Sim.Phi)
        )
        d = d_t
        if ti.static(self._ero_coupled):
            d_s = self.Sim.element.val_at_GP(
                GPi, self.Sim.map_scalar_node_to_elem(element, self.Sim.Phi_shear)
            )
            if ti.static(self._ero_field == "combined"):
                d = 1.0 - (1.0 - d_t) * (1.0 - d_s)
            elif ti.static(self._ero_field == "shear"):
                d = d_s
            elif ti.static(self._ero_field == "either"):
                d = ti.max(d_t, d_s)
        return d

    @ti.func
    def _erosion_min_detF(self, element):
        """Smallest GP ``det F`` of an element (the mean-gradient one on the one-point HEX8)."""
        Nodes_xyz = self.Sim.get_el_pos(element)
        U = self.Sim.getU(element)
        j_min = 1.0e30
        for GPi in range(self.Sim.element.nGP):
            j_min = ti.min(j_min, self._tl_point_detF(element, GPi, Nodes_xyz, U))
        return j_min

    @ti.func
    def _erosion_rho(self, element):
        """Reference density of an element (per material when the sim carries ``rho_by_mat``)."""
        rho = 0.0
        if ti.static(hasattr(self.Sim, "rho_by_mat") and hasattr(self.Sim, "mat_id_ti")):
            rho = self.Sim.rho_by_mat[self.Sim.mat_id_ti[element]]
        else:
            rho = self._constitutive.StressModel.elastic.rho
        return rho

    @ti.func
    def _erosion_stability_ratio(self, element):
        """``h / (c dt)`` of a pressure-only element in its current shape; below 1 it is unstable.

        ``h = V / A_max`` (current volume over the largest corner face: the face-to-face height,
        as the explicit CFL length; times 0.45 / 2 on HEX20, the CFL's quadratic factor and the
        half length), ``c = sqrt(K_t J / rho0)`` the bulk wave speed of its pressure law
        (ticonstit ``compression_only_bulk_tangent``) at the current density. A pressure-only
        element resists no shear, so it can flatten at constant volume until this wave crosses
        it in less than a step.
        """
        Nodes_xyz = self.Sim.get_el_pos(element)
        U = self.Sim.getU(element)
        x = Nodes_xyz + U
        vol = 0.0 * x[0, 0]
        vol0 = 0.0 * x[0, 0]
        if ti.static(self._hourglass_control):
            vol0 = self._hg_vol[element]
            vol = vol0 * self._hg_mean_F(element, U).determinant()
        else:
            for GPi in range(self.Sim.element.nGP):
                w0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                vol0 += w0
                vol += w0 * self._tl_point_detF(element, GPi, Nodes_xyz, U)
        a_max = 0.0 * vol
        for f in ti.static(_HEX_FACES):
            d1 = tm.vec3(x[f[2], 0] - x[f[0], 0], x[f[2], 1] - x[f[0], 1], x[f[2], 2] - x[f[0], 2])
            d2 = tm.vec3(x[f[3], 0] - x[f[1], 0], x[f[3], 1] - x[f[1], 1], x[f[3], 2] - x[f[1], 2])
            a_max = ti.max(a_max, 0.5 * d1.cross(d2).norm())
        J = ti.max(vol / vol0, ti.static(self._ero_delete_jacobian))
        h = ti.max(vol, 0.0) / ti.max(a_max, 1.0e-300)
        if ti.static(self.nverts == 20):
            h *= 0.5 * 0.45
        k_t = self._constitutive.compression_only_bulk_tangent(
            J, self._erosion_gp_energy(element, 0)
        )
        c = ti.sqrt(ti.max(k_t * J / self._erosion_rho(element), 1.0e-300))
        return h / (c * self.Sim.dt_field[None])

    @ti.func
    def _erosion_must_delete(self, element):
        """Inversion / stability guard of a pressure-only element (``compression_only``)."""
        gone = self._erosion_min_detF(element) < ti.static(self._ero_delete_jacobian)
        if not gone:
            gone = self._erosion_stability_ratio(element) < 1.0
        return gone

    @ti.func
    def _erosion_check_point(self, element):
        count = 0
        thr = ti.static(self._ero_threshold)
        self._ero_new[element] = ti.cast(0, ti.i8)
        if ti.static(self._ero_pressure_only):
            # Inversion guard: a pressure-only element nearing inversion is deleted.
            if self._eroded[element] == 1:
                if self._erosion_must_delete(element):
                    self._eroded[element] = ti.cast(2, ti.i8)
                    self._ero_new[element] = ti.cast(3, ti.i8)
                    count += 1
        if self._eroded[element] == 0:
            hit = False
            reason = 1
            if ti.static(self._ero_use_damage):
                d_min = 1.0e30
                d_sum = 0.0
                for GPi in range(self.Sim.element.nGP):
                    d = self._erosion_damage_at_gp(element, GPi)
                    d_min = ti.min(d_min, d)
                    d_sum += d
                agg = d_min
                if ti.static(not self._ero_all_gp):
                    agg = d_sum / self.Sim.element.nGP
                if agg >= thr:
                    hit = True
            if ti.static(self._ero_use_jacobian):
                Nodes_xyz = self.Sim.get_el_pos(element)
                U = self.Sim.getU(element)
                j_min = 1.0e30
                for GPi in range(self.Sim.element.nGP):
                    j_min = ti.min(j_min, self._tl_point_detF(element, GPi, Nodes_xyz, U))
                if not hit and j_min < ti.static(self._ero_min_jacobian):
                    hit = True
                    reason = 2
            if hit:
                state = 1
                if ti.static(self._ero_pressure_only):
                    if self._erosion_must_delete(element):
                        state = 2
                        reason = 3
                self._eroded[element] = ti.cast(state, ti.i8)
                self._ero_new[element] = ti.cast(reason, ti.i8)
                count += 1
        return count

    @ti.kernel
    def _erosion_check_kernel(self) -> ti.i32:
        count = 0
        for element in range(self.NELM):
            count += self._erosion_check_point(element)
        return count

    @ti.kernel
    def _erosion_check_range(self, stop: ti.i32):
        for index in range(stop):
            self._ero_count[None] += self._erosion_check_point(self._element_from_range(index))

    @ti.kernel
    def erosion_zero_state(self):
        """Zero stress, effective stress (and archives), PF drive history and hourglass state of every eroded element.

        A pressure-only element (``compression_only``, ``eroded == 1``) keeps its ``Stress``
        (the ``-p I`` of its last force pass) and loses the rest.
        """
        for element in range(self.NELM):
            if self._eroded[element] != 0:
                # Assigned, not scaled: an inverted element's NaN would survive ``*= 0``.
                for GPi in range(self.Sim.element.nGP):
                    if ti.static(self._ero_pressure_only):
                        # Zeroed when deleted, and on the latch step (until its first -p I).
                        if self._eroded[element] == 2 or self._ero_new[element] != 0:
                            for f in ti.static(self._ero_gp_stress):
                                for c in ti.static(range(f.n)):
                                    f[element, GPi][c] = 0.0
                    else:
                        for f in ti.static(self._ero_gp_stress):
                            for c in ti.static(range(f.n)):
                                f[element, GPi][c] = 0.0
                    for f in ti.static(self._ero_gp_vectors):
                        for c in ti.static(range(f.n)):
                            f[element, GPi][c] = 0.0
                    for f in ti.static(self._ero_gp_history):
                        f[element, GPi] = 0.0
                if ti.static(self._hourglass_control and self._hg_incremental):
                    for r, c in ti.static(ti.ndrange(4, 3)):
                        self._hg_g[element][r, c] = 0.0
                        self._hg_g0[element][r, c] = 0.0
                    for c in ti.static(range(2)):
                        self._hg_ew[element][c] = 0.0
                        self._hg_ew0[element][c] = 0.0

    @ti.func
    def _erosion_accumulate_work(self, element, Forc_mat, D1, D2):
        """``W_e = W_e^n + 1/2 (f^n + f) . (D2 - D1)``; stores ``f`` (the element force of this pass)."""
        dW = 0.0 * self._ero_w0[element]
        for a, i in ti.ndrange(self.nverts, 3):
            k = 3 * a + i
            dW += 0.5 * (self._ero_f0[element, k] + Forc_mat[k]) * (D2[a, i] - D1[a, i])
            self._ero_f[element, k] = Forc_mat[k]
        self._ero_w[element] = self._ero_w0[element] + dW

    @ti.func
    def _erosion_release_work(self, element):
        """Eroded element: release work ``1/2 f^n . du`` of its last force; its force is zero from now on."""
        D2 = self.Sim.getU(element)
        D1 = self.Sim.getU0(element)
        self._erosion_accumulate_work(element, self.Sim.element.NvecU(0.0), D1, D2)

    @ti.func
    def _erosion_cofactor(self, F):
        """``cof F = det F F^-T``, defined for any ``F`` (no inverse)."""
        C = F * 0.0
        for i, j in ti.static(ti.ndrange(3, 3)):
            i1, i2 = (i + 1) % 3, (i + 2) % 3
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            C[i, j] = F[i1, j1] * F[i2, j2] - F[i1, j2] * F[i2, j1]
        return C

    @ti.func
    def _erosion_gp_energy(self, element, GPi):
        """Frozen EOS internal energy of a GP (0 without an EOS)."""
        E = 0.0
        if ti.static(self._eos_stress):
            E = self.Sim.E_int_eos[element, GPi]
        return E

    @ti.func
    def _erosion_pressure_force(self, element):
        """Pressure-only element: ``f_a = int p(J) cof F grad_X N_a dV0`` scattered, work accrued.

        ``p = Constit.compression_only_pressure(max(J, delete_jacobian), E)`` (>= 0, compression
        positive); ``Sim.Stress = -p I``. F-bar: ``J = J_bar`` and the consistent dilatation
        force ``-(sum_g w J0 J_bar p_g) g_bar``, the F-bar force of a deviator-free stress. The
        one-point HEX8 takes the mean gradient and its volume, with no hourglass force.
        """
        Nodes_xyz = self.Sim.get_el_pos(element)
        D2 = self.Sim.getU(element)
        D1 = self.Sim.getU0(element)
        Forc_mat = self.Sim.element.NvecU(0.0)
        j_floor = ti.static(self._ero_delete_jacobian)
        eye = tm.eye(3)
        if ti.static(self._fbar):
            Jbar, g_bar = self._fbar_element(element, Nodes_xyz, D2)
            Jc = ti.max(Jbar, j_floor)
            p_res = 0.0 * Jbar
            for GPi in range(self.Sim.element.nGP):
                p = self._constitutive.compression_only_pressure(
                    Jc, self._erosion_gp_energy(element, GPi)
                )
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                p_res += vol0 * Jbar * p
                self.Sim.Stress[element, GPi] = self.Sim.element.to_voigt(-p * eye)
            for a, i in ti.ndrange(self.nverts, 3):
                Forc_mat[3 * a + i] -= p_res * g_bar[a, i]
        else:
            for GPi in range(self.Sim.element.nGP):
                F = eye
                dN_dX = ti.Matrix.zero(self.float_ti, self.nverts, 3)
                vol0 = 0.0
                if ti.static(self._hourglass_control):
                    F = self._hg_mean_F(element, D2)
                    dN_dX = self._hg_gbar[element]
                    vol0 = self._hg_vol[element]
                else:
                    _Jd, dN_dX, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
                    vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                p = self._constitutive.compression_only_pressure(
                    ti.max(F.determinant(), j_floor), self._erosion_gp_energy(element, GPi)
                )
                cof = self._erosion_cofactor(F)
                for a, i in ti.ndrange(self.nverts, 3):
                    acc = 0.0
                    for j in ti.static(range(3)):
                        acc += cof[i, j] * dN_dX[a, j]
                    Forc_mat[3 * a + i] -= p * vol0 * acc
                self.Sim.Stress[element, GPi] = self.Sim.element.to_voigt(-p * eye)
        self._erosion_accumulate_work(element, Forc_mat, D1, D2)
        for a in range(self.nverts):
            node = self.Sim.ICON[element, a]
            ti.atomic_add(self.Sim.Force[node].x, Forc_mat[a * 3])
            ti.atomic_add(self.Sim.Force[node].y, Forc_mat[a * 3 + 1])
            ti.atomic_add(self.Sim.Force[node].z, Forc_mat[a * 3 + 2])

    @ti.kernel
    def _erosion_commit_kernel(self):
        for element in range(self.NELM):
            self._ero_w0[element] = self._ero_w[element]
            for k in range(self.nverts * self.dim):
                self._ero_f0[element, k] = self._ero_f[element, k]


def orphan_nodes(conn: np.ndarray, eroded: np.ndarray, nnodes: int) -> np.ndarray:
    """(nnodes,) bool: nodes with no live (non-eroded) element; unreferenced nodes count as live."""
    referenced = np.zeros(nnodes, dtype=bool)
    referenced[conn.reshape(-1)] = True
    live = np.zeros(nnodes, dtype=bool)
    live[conn[~eroded].reshape(-1)] = True
    return referenced & ~live

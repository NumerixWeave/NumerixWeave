"""Mechanical integrator for a law with its own state (``type: Law``): ``UserLawIntegrator``.

Small strain, f64, explicit dynamics and implicit quasi-statics, on the full-integration
HEX8 or on a ``TableElement`` (``mesh.table_element``). Node and point counts come from the
element; a table element's mass rule and its listed values at those points give the lumped
mass, its stiffness rule the force and the tangent.
The integrator owns the committed and trial values of every Gauss point: the law state
(layout of the resolved law), the stress and the total strain. A force evaluation reads
only committed values and writes only trial values, so it can be repeated; ``commit_step``
copies trial to committed once a step is accepted (``commit_law_state``). A point whose
law reports a nonzero status raises the failure flag; the strategy stops before the commit,
or under cut-back repeats the step with a shorter one (status 1 only, on the explicit route).
A checkpoint holds the committed values (``checkpoint_state_fields``) under the law's
identity (``law_checkpoint_identity``); after a load the trial values follow them
(``sync_trial_from_committed``).

On an implicit route (``Sim.Ktangent`` allocated) ``Calc_Element_Stiffness`` assembles the
element tangents from the law's ``C_alg`` at the current displacement and the committed
values: a point kernel evaluates ``update_with_tangent`` and keeps ``C_alg``, an element
kernel contracts ``B^T M C_alg B`` over all ``3 n x 3 n`` entries of an element with ``n``
nodes (no triangle is mirrored, since ``C_alg`` need not be symmetric) and scatters the
diagonal for the Jacobi preconditioner.
The tangent evaluation writes no trial stress, strain or state; a nonzero status there
raises the same failure flag as the force evaluation.

The elastic row ``(K, G)`` and the law row live in fields, so new parameter values with
the same law structure reuse the compiled kernels (``set_rows``).
"""

import numpy as np
import taichi as ti

from tisolvers.utils.reductions import finite

from ._abs_force import AbsForceMixin
from ._block_jacobi_assembly import DiagonalJacobiPreconditionerMixin
from ._tl_assembly import TLAssemblerMixin

# The contract's input struct, bound on first construction: its module needs a live runtime.
_LawInput = None

# Status a point gets when its law reports success with a nonfinite output
# (ticonstit.user_law STATUS_NONFINITE).
_STATUS_NONFINITE = 3


@ti.func
def _finite_all(v):
    """Every entry of ``v`` finite, by the IEEE exponent bits (NaN and +-inf fail; fast math
    cannot fold the test away)."""
    ok = True
    for k in ti.static(range(v.n)):
        ok = ok and finite(v[k])
    return ok


@ti.func
def _finite_matrix(m):
    ok = True
    for r in ti.static(range(m.n)):
        for c in ti.static(range(m.m)):
            ok = ok and finite(m[r, c])
    return ok


@ti.data_oriented
class UserLawIntegrator(AbsForceMixin, TLAssemblerMixin, DiagonalJacobiPreconditionerMixin):
    """Small-strain integrator for one built ``UserLaw_v1`` law on the full-integration HEX8
    or a table element: explicit force, and on an implicit route the consistent element
    tangent, its matvec and the Jacobi preconditioner."""

    ABS_FORCE_SCATTER = True

    def __init__(self, Sim, law=None):
        law = Sim.Constit if law is None else law
        resolved = getattr(law, "resolved", None)
        if resolved is None or not callable(getattr(law, "update", None)):
            raise TypeError(
                f"UserLawIntegrator needs a law built by its spec (got {type(law).__name__})"
            )
        if Sim.default_fp != ti.f64:
            raise ValueError("a Law card runs in f64 only")
        element = Sim.element
        # A table element brings its own rules; the class element must be the full HEX8.
        self._table = getattr(element, "table", None) is not None
        if self._table:
            if Sim.dim != 3 or Sim.nverts != int(element.nverts):
                raise ValueError(
                    f"the table element {element.table.name!r} has {element.nverts} nodes, the "
                    f"mesh {Sim.nverts} (dim={Sim.dim})"
                )
        elif Sim.dim != 3 or Sim.nverts != 8 or int(element.nGP) != 8:
            raise ValueError(
                "a Law card runs on full-integration HEX8 or on a table element "
                f"(mesh.table_element) only (dim={Sim.dim}, nodes={Sim.nverts}, "
                f"points={element.nGP})"
            )
        global _LawInput
        if _LawInput is None:
            from ticonstit.user_law.device import LawInput

            _LawInput = LawInput
        self.Sim = Sim
        self.law = law
        self.resolved = resolved
        self.dim = 3
        self.nverts = int(element.nverts)
        self.ndof = 3 * self.nverts
        self.NELM = int(Sim.NELM)
        self.nGP = int(element.nGP)
        self.float_ti = ti.f64
        self._formulation = "small_strain"
        self._geometric_stiffness = False
        self.nGP_full = int(getattr(element, "nGP_full", element.nGP))
        self.GPs_Full = getattr(element, "GPs_Full", element.GPs)

        S = int(resolved.state_size)
        L = len(resolved.law_row)
        shape = (self.NELM, self.nGP)
        self.state_size = S
        self.state_committed = ti.Vector.field(S, ti.f64, shape=shape)
        self.state_trial = ti.Vector.field(S, ti.f64, shape=shape)
        self.stress_committed = ti.Vector.field(6, ti.f64, shape=shape)
        self.strain_committed = ti.Vector.field(6, ti.f64, shape=shape)
        self.status_trial = ti.field(ti.i32, shape=shape)
        self.iterations_trial = ti.field(ti.i32, shape=shape)
        self.residual_trial = ti.field(ti.f64, shape=shape)
        self.failure_flag = ti.field(ti.i32, shape=())
        self.elastic_row = ti.Vector.field(2, ti.f64, shape=())
        self.law_row = ti.Vector.field(L, ti.f64, shape=())
        self.rho = ti.field(ti.f64, shape=())
        # C_alg per point for the tangent assembly; only on an implicit route, so explicit
        # runs allocate nothing for it.
        self._c_alg = None
        if hasattr(Sim, "Ktangent") and hasattr(Sim, "GlobalDiag"):
            self._c_alg = ti.Matrix.field(6, 6, ti.f64, shape=shape)
            # The tangent evaluation's own status per point: the force evaluation that
            # follows it rewrites status_trial, so a failure seen only by the tangent is
            # reported from these.
            self.tangent_status = ti.field(ti.i32, shape=shape)
            self.tangent_iterations = ti.field(ti.i32, shape=shape)
            self.tangent_residual = ti.field(ti.f64, shape=shape)
        self._implicit = self._c_alg is not None

        # density at mass assembly, wave speed and (K, G) at step selection; None before them
        self._mass_rho = None
        self._step_wave_speed = None
        self._step_moduli = None
        self.set_rows(resolved)
        # The rows the configuration resolves to; a checkpoint is written only with these
        # (``checkpoint_rows_problem``).
        self._configured_rows = self._rows_of(resolved)
        initial = np.asarray(resolved.initial_state(), dtype=np.float64)
        self.state_committed.from_numpy(np.broadcast_to(initial, (*shape, S)).copy())
        self.state_trial.copy_from(self.state_committed)

    # -- rows -----------------------------------------------------------------------------

    def set_rows(self, resolved):
        """Write the elastic and law rows and the density of ``resolved``.

        Its structure must equal the bound law's; the compiled kernels are reused. Once the
        lumped mass is assembled (the strategy's initialization), the density is fixed, and
        neither the wave speed nor ``K`` nor ``G`` may rise above the values the stable step
        was chosen with; the hardening values may change freely. The checks start with the mass
        assembly and with the strategy's step selection (``record_step_wave_speed``).

        The wave speed alone is not enough: at equal wave speed a mesh one element thick is
        stable only up to a smaller step when ``K`` is higher and ``G`` lower. With neither
        higher, no frequency of the mesh rises.
        """
        if resolved.structure != self.resolved.structure or resolved.name != self.resolved.name:
            raise ValueError(
                f"law {resolved.name!r} with structure {resolved.structure} does not match "
                f"the bound law {self.resolved.name!r} with structure {self.resolved.structure}"
            )
        problems = []
        if self._mass_rho is not None and float(resolved.rho) != self._mass_rho:
            problems.append(
                f"the density changes from {self._mass_rho!r} to {float(resolved.rho)!r} "
                "but the lumped mass is assembled"
            )
        step_speed = self._step_wave_speed
        if step_speed is not None and float(resolved.wave_speed_bound) > step_speed:
            problems.append(
                f"the wave speed rises from {step_speed!r} to "
                f"{float(resolved.wave_speed_bound)!r} m/s above the one the stable step "
                "was chosen with"
            )
        if self._step_moduli is not None:
            for name, new, old in zip("KG", resolved.elastic_row, self._step_moduli, strict=True):
                if float(new) > old:
                    problems.append(
                        f"the modulus {name} rises from {old!r} to {float(new)!r} Pa above the "
                        "one the stable step was chosen with"
                    )
        if problems:
            raise ValueError("set_rows after initialization: " + "; ".join(problems))
        self.elastic_row[None] = ti.Vector(list(resolved.elastic_row), dt=ti.f64)
        self.law_row[None] = ti.Vector(list(resolved.law_row), dt=ti.f64)
        self.rho[None] = float(resolved.rho)
        self.law.bind(resolved)
        self.resolved = resolved

    @staticmethod
    def _rows_of(resolved) -> dict:
        return {
            "elastic row": tuple(float(value) for value in resolved.elastic_row),
            "law row": tuple(float(value) for value in resolved.law_row),
            "density": float(resolved.rho),
        }

    @property
    def wave_speed_bound(self) -> float:
        return float(self.resolved.wave_speed_bound)

    # -- mass -----------------------------------------------------------------------------

    def lumped_mass_matrix(self):
        """HRZ-lumped nodal mass over the full rule (a table element's mass rule), written to
        ``Sim.Mass``.

        Records the density it was assembled with (see ``set_rows``).
        """
        self._lumped_mass_kernel()
        self._mass_rho = float(self.resolved.rho)

    def record_step_wave_speed(self):
        """Record the wave speed and moduli of the strategy's stable step (see ``set_rows``)."""
        self._step_wave_speed = float(self.resolved.wave_speed_bound)
        self._step_moduli = tuple(float(value) for value in self.resolved.elastic_row)

    @ti.kernel
    def _lumped_mass_kernel(self):
        self.Sim.Mass.fill(0.0)
        for element in range(self.NELM):
            el_mass = self.Sim.element.Nvec(0.0)
            tot_mass = ti.f64(0.0)
            nodes_xyz = self.Sim.get_el_pos(element)
            rho = self.rho[None]
            if ti.static(self._table):
                # The listed values at the points of the table's mass rule.
                for GPi in range(self.nGP_full):
                    SF = self.Sim.element.mass_SF_at_GP(GPi)
                    J = nodes_xyz.transpose() @ self.Sim.element.mass_dN_at_GP(GPi)
                    gp_vol = self.GPs_Full[GPi][3] * ti.abs(J.determinant())
                    tot_mass += gp_vol * rho
                    for vert in range(self.nverts):
                        el_mass[vert] += SF[vert] * SF[vert] * gp_vol * rho
            else:
                for GPi in range(self.nGP_full):
                    xi = self.GPs_Full[GPi][0]
                    eta = self.GPs_Full[GPi][1]
                    zeta = self.GPs_Full[GPi][2]
                    SF = self.Sim.element.SF(xi, eta, zeta)
                    dN_dxi = self.Sim.element.get_dN(xi, eta, zeta)
                    J = nodes_xyz.transpose() @ dN_dxi
                    gp_vol = self.GPs_Full[GPi][3] * ti.abs(J.determinant())
                    tot_mass += gp_vol * rho
                    for vert in range(self.nverts):
                        el_mass[vert] += SF[vert] * SF[vert] * gp_vol * rho
            alpha = ti.f64(1.0)
            if el_mass.sum() > 0.0:
                alpha = tot_mass / el_mass.sum()
            for vert in range(self.nverts):
                self.Sim.Mass[self.Sim.ICON[element, vert]] += el_mass[vert] * alpha

    # -- force ----------------------------------------------------------------------------

    def Calc_Inner_Force(self):
        """Evaluate the law at every point from committed values and assemble the force.

        Writes the trial state, ``Sim.Stress`` and ``Sim.Strain``; raises ``failure_flag``
        when a point's status is nonzero. Committed values are not touched. The law runs in
        a flat (element, point) kernel, the assembly in an element kernel: inlining the
        return map into the element's point loop compiles several times slower.
        """
        self._point_kernel()
        self._assembly_kernel()

    @ti.kernel
    def _point_kernel(self):
        for element, GPi in ti.ndrange(self.NELM, self.nGP):
            nodes_xyz = self.Sim.get_el_pos(element)
            u = self.Sim.getU(element)
            _B, total_strain = self.Sim.element.get_small_strain(GPi, nodes_xyz, u)
            inp = _LawInput(
                sigma_n=self.stress_committed[element, GPi],
                d_eps=total_strain - self.strain_committed[element, GPi],
                dt=ti.cast(self.Sim.dt_field[None], ti.f64),
            )
            res, state = self.law.update(
                inp,
                self.state_committed[element, GPi],
                self.elastic_row[None],
                self.law_row[None],
            )
            # Implicit route only: compiled into the explicit kernel the check changes the
            # last bits of its results (fast-math code generation).
            if ti.static(self._implicit):
                if res.status == 0 and not (
                    _finite_all(total_strain) and _finite_all(res.sigma) and _finite_all(state)
                ):
                    res.status = _STATUS_NONFINITE
            self.state_trial[element, GPi] = state
            self.status_trial[element, GPi] = res.status
            self.iterations_trial[element, GPi] = res.iterations
            self.residual_trial[element, GPi] = res.residual
            if res.status != 0:
                ti.atomic_max(self.failure_flag[None], 1)
            self.Sim.Strain[element, GPi] = total_strain
            self.Sim.Stress[element, GPi] = res.sigma

    @ti.kernel
    def _assembly_kernel(self):
        ti.loop_config(block_dim=256)
        for element in range(self.NELM):
            nodes_xyz = self.Sim.get_el_pos(element)
            forc = self.Sim.element.NvecU(0.0)
            for GPi in range(self.nGP):
                B = self.Sim.element.get_B(GPi, nodes_xyz)
                forc += self.Sim.element.Domain_B_Tensor_voigt(
                    GPi, B, self.Sim.Stress[element, GPi], self.Sim.Vol0[element, GPi]
                )
            for i in range(self.nverts):
                node = self.Sim.ICON[element, i]
                for c in ti.static(range(3)):
                    ti.atomic_add(self.Sim.Force[node][c], forc[i * 3 + c])
                    if ti.static(self._track_abs_force):
                        ti.atomic_add(self._abs_force[node][c], ti.abs(forc[i * 3 + c]))

    def Calc_Element_Stiffness(self):
        """Assemble every element tangent ``sum_gp B^T M C_alg B vol w`` into ``Sim.Ktangent``
        (all entries) and its diagonal into ``Sim.GlobalDiag``.

        ``C_alg`` comes from ``update_with_tangent`` at the current displacement and the
        committed values, so it is the derivative of the force ``Calc_Inner_Force`` gives at
        the same displacement. No trial stress, strain or state is written; every point's
        status, iterations and residual go to ``tangent_status``, ``tangent_iterations`` and
        ``tangent_residual`` (for the failure report). A nonzero status, or status 0 with a
        nonfinite strain, stress, state or ``C_alg`` (then status 3), raises the failure
        flag.
        """
        if self._c_alg is None:
            raise NotImplementedError(
                "this Law integrator has no tangent storage (Sim.Ktangent is allocated on "
                "implicit routes only)"
            )
        if self.resolved.capabilities.tangent != "consistent" or not callable(
            getattr(self.law, "update_with_tangent", None)
        ):
            raise NotImplementedError(
                f"law {self.resolved.name!r} declares no consistent tangent; an implicit "
                "route needs one"
            )
        self.Sim.GlobalDiag.fill(0.0)
        self._tangent_point_kernel()
        self._stiffness_kernel()

    @ti.kernel
    def _tangent_point_kernel(self):
        for element, GPi in ti.ndrange(self.NELM, self.nGP):
            nodes_xyz = self.Sim.get_el_pos(element)
            u = self.Sim.getU(element)
            _B, total_strain = self.Sim.element.get_small_strain(GPi, nodes_xyz, u)
            inp = _LawInput(
                sigma_n=self.stress_committed[element, GPi],
                d_eps=total_strain - self.strain_committed[element, GPi],
                dt=ti.cast(self.Sim.dt_field[None], ti.f64),
            )
            res, state, C_alg = self.law.update_with_tangent(
                inp,
                self.state_committed[element, GPi],
                self.elastic_row[None],
                self.law_row[None],
            )
            if res.status == 0 and not (
                _finite_all(total_strain)
                and _finite_all(res.sigma)
                and _finite_all(state)
                and _finite_matrix(C_alg)
            ):
                res.status = _STATUS_NONFINITE
            # On a failure the flag stops the solve before this C_alg is used.
            self._c_alg[element, GPi] = C_alg
            self.tangent_status[element, GPi] = res.status
            self.tangent_iterations[element, GPi] = res.iterations
            self.tangent_residual[element, GPi] = res.residual
            if res.status != 0:
                ti.atomic_max(self.failure_flag[None], 1)

    @ti.kernel
    def _stiffness_kernel(self):
        ti.loop_config(block_dim=256)
        for element in range(self.NELM):
            nodes_xyz = self.Sim.get_el_pos(element)
            K = ti.Matrix.zero(ti.f64, self.ndof, self.ndof)
            for GPi in range(self.nGP):
                B = self.Sim.element.get_B(GPi, nodes_xyz)
                weight = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                # M is applied once, inside; mirror=False keeps both triangles.
                self._reference_material_point(K, self._c_alg[element, GPi], B, weight, False)
            for i in range(self.ndof):
                for j in range(self.ndof):
                    self.Sim.Ktangent[element, i, j] = K[i, j]
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(3)):
                    ti.atomic_add(self.Sim.GlobalDiag[node][c], K[v * 3 + c, v * 3 + c])

    def Mat_Vec_Ku(self, x, Ax):
        """``Ax = K x`` with the assembled element tangents, every entry read (no symmetry)."""
        self._mat_vec_kernel(x, Ax)

    @ti.kernel
    def _mat_vec_kernel(self, x: ti.template(), Ax: ti.template()):
        Ax.fill(0.0)
        ti.loop_config(block_dim=256)
        for element, vi in ti.ndrange(self.NELM, self.ndof):
            node_i = self.Sim.ICON[element, vi // 3]
            comp_i = vi % 3
            acc = ti.f64(0.0)
            for vj in range(self.ndof):
                acc += (
                    self.Sim.Ktangent[element, vi, vj] * x[self.Sim.ICON[element, vj // 3]][vj % 3]
                )
            ti.atomic_add(Ax[node_i][comp_i], acc)

    # -- commit and failure ---------------------------------------------------------------

    def commit_law_state(self):
        """Copy the trial state, stress and strain of the accepted step to the committed values."""
        self._commit_kernel()

    @ti.kernel
    def _commit_kernel(self):
        for element, GPi in self.state_committed:
            self.state_committed[element, GPi] = self.state_trial[element, GPi]
            self.stress_committed[element, GPi] = self.Sim.Stress[element, GPi]
            self.strain_committed[element, GPi] = self.Sim.Strain[element, GPi]

    def law_failure_fields(self) -> dict:
        return {"user_law_failure": self.failure_flag}

    def law_live_fields(self) -> dict:
        """The fields an evaluation overwrites, for a rollback to the start of a step: the
        trial state and diagnostics, the point stress and strain, and on an implicit route the
        tangent evaluation's status, iterations and residual."""
        fields = {
            "state_trial": self.state_trial,
            "status_trial": self.status_trial,
            "iterations_trial": self.iterations_trial,
            "residual_trial": self.residual_trial,
            "Stress": self.Sim.Stress,
            "Strain": self.Sim.Strain,
        }
        if self._c_alg is not None:
            fields["tangent_status"] = self.tangent_status
            fields["tangent_iterations"] = self.tangent_iterations
            fields["tangent_residual"] = self.tangent_residual
        return fields

    def law_committed_fields(self) -> tuple:
        """The fields ``commit_law_state`` overwrites."""
        return (self.state_committed, self.stress_committed, self.strain_committed)

    # -- checkpoint -----------------------------------------------------------------------

    def checkpoint_state_fields(self) -> dict:
        """The committed values a checkpoint holds, by their checkpoint names. The trial
        values are not saved; ``sync_trial_from_committed`` rebuilds them after a load."""
        return {
            "user_law_state": self.state_committed,
            "user_law_stress": self.stress_committed,
            "user_law_strain": self.strain_committed,
        }

    def law_checkpoint_identity(self) -> dict:
        """What a restart must find unchanged for the saved state to mean the same thing.

        The contract, the law's name and version, the precision and the state layout (name,
        kind, shape, frame and transport of each variable, in order). For a law from an
        installed package also its distribution name and the SHA-256 of every file the law
        uses, the manifest included. The card's parameters and moduli are not repeated here:
        the checkpoint's constitutive hash covers the material cards.
        """
        resolved = self.resolved
        identity = {
            "contract": str(resolved.contract),
            "name": str(resolved.name),
            "version": str(resolved.version),
            "dtype": str(resolved.dtype_name),
            "state_layout": [
                {
                    "name": var.name,
                    "kind": var.kind,
                    "shape": list(var.shape),
                    "frame": var.frame,
                    "transport": var.transport,
                }
                for var in resolved.layout.variables
            ],
        }
        provenance = resolved.provenance
        if provenance is not None:
            identity["package"] = {
                "distribution": str(provenance.distribution),
                "files": {str(name): str(digest) for name, digest in provenance.files.items()},
            }
        return identity

    def checkpoint_rows_problem(self) -> str | None:
        """Why a checkpoint must not be written or loaded with the current rows, or ``None``.

        A checkpoint identifies the material by the configuration's cards (its constitutive
        hash). Once ``set_rows`` has changed the elastic row, the law row or the density, the
        run no longer has that material, so both are refused until the configured rows are set
        again.
        """
        current = self._rows_of(self.resolved)
        changed = [name for name, rows in self._configured_rows.items() if current[name] != rows]
        if not changed:
            return None
        return (
            f"set_rows changed the {' and '.join(changed)} of law {self.resolved.name!r}, and a "
            "checkpoint identifies the material by the configuration. Set the configured rows "
            "again first"
        )

    def sync_trial_from_committed(self):
        """Make the trial values equal the committed ones and clear the diagnostics, as after
        an accepted step: the trial state, ``Sim.Stress`` and ``Sim.Strain`` take the
        committed values; status, iterations, residual and the failure flag are zero."""
        self.state_trial.copy_from(self.state_committed)
        self.Sim.Stress.copy_from(self.stress_committed)
        self.Sim.Strain.copy_from(self.strain_committed)
        for field in (self.status_trial, self.iterations_trial, self.residual_trial):
            field.fill(0)
        if self._c_alg is not None:
            for field in (self.tangent_status, self.tangent_iterations, self.tangent_residual):
                field.fill(0)
        self.failure_flag[None] = 0

    def failed_statuses(self) -> set[int]:
        """The nonzero statuses of the last force evaluation (one host read)."""
        status = self.status_trial.to_numpy()
        return {int(code) for code in np.unique(status[status != 0])}

    def law_failure_report(self, skip: tuple[int, ...] = ()) -> str:
        """The first failed point (element, then point, ascending) with its status: of the
        last force evaluation, else of the last tangent evaluation. Points whose status is in
        ``skip`` are passed over when another point failed."""
        from ticonstit.user_law import STATUS_NAMES

        sources = [(self.status_trial, self.iterations_trial, self.residual_trial, "")]
        if self._c_alg is not None:
            sources.append(
                (
                    self.tangent_status,
                    self.tangent_iterations,
                    self.tangent_residual,
                    " in the tangent evaluation",
                )
            )
        for status_field, iterations_field, residual_field, where in sources:
            status = status_field.to_numpy()
            failed = np.argwhere(status != 0)
            if failed.size == 0:
                continue
            named = np.argwhere((status != 0) & ~np.isin(status, skip))
            element, point = (int(v) for v in (named if named.size else failed)[0])
            code = int(status[element, point])
            residual = float(residual_field[element, point])
            iterations = int(iterations_field[element, point])
            return (
                f"law {self.resolved.name!r} failed{where} at element {element} (0-based, "
                f"mesh file order), point {point}: status "
                f"{code} ({STATUS_NAMES.get(code, 'unknown')}), {iterations} iterations, "
                f"residual {residual:.3e}; {failed.shape[0]} point(s) failed, nothing committed"
            )
        return f"law {self.resolved.name!r} reported a failure"

    # -- output ---------------------------------------------------------------------------

    def state_output_names(self) -> tuple[str, ...]:
        return tuple(var.name for var in self.resolved.layout.variables)

    def state_output(self, name: str, *, committed: bool = True) -> np.ndarray:
        """Values of the state variable ``name`` at every point: ``(NELM, nGP)`` or
        ``(NELM, nGP, k)``."""
        layout = self.resolved.layout
        start = 0
        for var in layout.variables:
            if var.name == name:
                field = self.state_committed if committed else self.state_trial
                data = field.to_numpy()[..., start : start + var.size]
                return data[..., 0] if var.shape == () else data
            start += var.size
        raise KeyError(f"law {self.resolved.name!r} has no state variable {name!r}")

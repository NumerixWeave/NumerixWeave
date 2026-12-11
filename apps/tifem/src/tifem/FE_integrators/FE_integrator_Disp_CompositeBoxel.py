"""Small-strain integrator of composite boxels with a Chen (2021) cohesive interface.

One integrator owns the elements of one pair of phases. At every Gauss point the stress and the
consistent tangent come from ticonstit's surface-jump laminate
(``ticonstit.CompositeLocalCZM_ti.LocalCZMDeviceSolver``): the plus and minus phase strains, the
displacement jump on the cut plane under the frictionless Chen-2021 law, and the interface
damage ``z``. This module only gathers the strains, launches that solve, and assembles force and
tangent (INV-IMP-4).

Record layout: point ``k = index * nGP + gp`` for the ``index``-th owned element (original
element id ``group_elem[index]``) and its Gauss point ``gp``. The ticonstit record calls points
voxels; its yarn slot holds the plus phase and its matrix slot the minus phase (the local solve
is symmetric in the slots).

State and its transaction: ``z_accepted`` (in the ticonstit input record) and ``q_accepted``
change only in :meth:`commit_step`, after an accepted load step. Every solve starts from them
(the working ``q_cache`` is reloaded from ``q_accepted`` first), so a solve is a pure function of
the displacement and the committed state: a rejected Newton trial leaves nothing behind, and a
retried step reproduces the same iterates. ``failure`` is a 0-D flag raised when the local
Newton of any point fails; the strategy reads it with the residual norm and rolls the step back.

Voigt convention: tifem's small-strain order ``[xx, yy, zz, xy, xz, yz]`` with tensorial shear
is ticonstit's Pattern-2 order, so ``C_alg_p2`` maps the tensorial strain vector to the stress
vector and the element tangent is ``B^T G C_alg_p2 B dV`` with ``G = diag(1, 1, 1, 2, 2, 2)``.
The tangent is unsymmetric once an interface softens and is assembled in full.

The point-Jacobi diagonal gets ``|K_ii|`` from these elements (see ``_stiffness_kernel``).

Units are those of the mesh and the cards (SI in the shipped decks: m, Pa, J/m^2).
"""

# No ``from __future__ import annotations``: it stringifies the ``ti.template()`` arguments.

import numpy as np
import taichi as ti

from ticonstit.CompositeLocalCZM_ti import (
    STATUS_CONVERGED,
    LocalCZMDeviceInputs,
    LocalCZMDeviceSolver,
    allocate_device_inputs,
    allocate_device_state,
    fill_device_input_defaults,
    upload_device_inputs,
)

from .FE_integrator_Disp_Elastic import MechanicalIntegrator as ElasticMechanicalIntegrator


@ti.data_oriented
class CompositeBoxelIntegrator(ElasticMechanicalIntegrator):
    """Force, tangent and interface state of the composite boxels of one pair of phases."""

    # Its own force kernels have no absolute-force scatter.
    ABS_FORCE_SCATTER = False

    def __init__(self, Sim, binding, params):
        """Bind ``binding`` (a ``CompositePairBinding``) with Chen parameters ``params``.

        ``params`` is a resolved ``ticonstit.CohesiveChen2021.Chen2021HostParams``. Every field
        (the tifem record, the ticonstit input and output records, the solver's block scratch
        and its constituent stiffness) is allocated before the first kernel launch of this
        integrator; the default fills and the uploads run after.
        """
        super().__init__(Sim)
        if Sim.default_fp != ti.f64:
            raise ValueError("composite boxels run in f64 only (the local solve is f64)")
        is_eng = getattr(Sim.element, "IS_ENG", 0.5)
        if is_eng != 0.5:
            raise ValueError(
                "composite boxels need the tensorial shear convention (element IS_ENG = 0.5): "
                f"got IS_ENG={is_eng}; the local solve takes tensorial strains (Pattern-2)"
            )
        ids = np.ascontiguousarray(binding.element_ids, dtype=np.int32).reshape(-1)
        if not ids.size:
            raise ValueError("a composite-boxel group must own at least one element")
        self.binding = binding
        self.params = params
        self.nGP = int(Sim.element.nGP)
        n_elem = int(ids.size)
        n_pts = n_elem * self.nGP
        self.n_points = n_pts

        group_elem = ti.field(ti.i32)
        q_accepted = ti.field(ti.f64)
        eps_record = ti.field(ti.f64)
        failure = ti.field(ti.i32)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, n_elem).place(group_elem)
        builder.dense(ti.ij, (n_pts, 6)).place(q_accepted)
        builder.dense(ti.ijk, (n_pts, 3, 3)).place(eps_record)
        builder.place(failure)
        builder.finalize()
        self.inputs: LocalCZMDeviceInputs = allocate_device_inputs(n_pts, fill_defaults=False)
        self.state = allocate_device_state(n_pts, diagnostics=False)
        # The stiffness upload in the constructor is the first kernel launch.
        self.solver = LocalCZMDeviceSolver(
            binding.C_plus, binding.C_minus, params, scratch_voxels=n_pts
        )

        # Elastic parent: grouped iteration over the owned elements (Mat_Vec_Ku, mass, diagonal).
        self._grouped = True
        self._group_elem = group_elem
        self._owned_count = n_elem
        self.q_accepted = q_accepted
        self.eps_record = eps_record
        self.failure = failure
        # Direct handles: kernels resolve ``self.<name>`` to a field, not attribute chains.
        self._stress_bar = self.state.stress_bar
        self._C_alg = self.state.C_alg_p2
        self._status = self.state.status
        self._z = self.state.z
        self._q_l = self.state.q_l
        self._z_accepted = self.inputs.z_accepted

        def per_point(values):
            arr = np.asarray(values, dtype=np.float64)
            return np.repeat(arr, self.nGP, axis=0)

        fill_device_input_defaults(self.inputs)
        group_elem.from_numpy(ids)
        c_plus = np.asarray(binding.c_plus, dtype=np.float64)
        upload_device_inputs(
            self.inputs,
            per_point(binding.normal),
            per_point(binding.a_gamma),
            per_point(c_plus),
            per_point(1.0 - c_plus),
            np.zeros(n_pts, dtype=np.float64),
        )

    # ------------------------------------------------------------------ local solve

    @ti.kernel
    def _gather_kernel(self):
        """Small-strain tensor at every owned Gauss point into ``eps_record``."""
        for index in range(self._owned_count):
            element = self._group_elem[index]
            nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            for gp in ti.ndrange(self.nGP):
                _B, eps_v = self.Sim.element.get_small_strain(gp, nodes_xyz, dU)
                k = index * self.nGP + gp
                for a in ti.static(range(3)):
                    self.eps_record[k, a, a] = eps_v[a]
                self.eps_record[k, 0, 1] = eps_v[3]
                self.eps_record[k, 1, 0] = eps_v[3]
                self.eps_record[k, 0, 2] = eps_v[4]
                self.eps_record[k, 2, 0] = eps_v[4]
                self.eps_record[k, 1, 2] = eps_v[5]
                self.eps_record[k, 2, 1] = eps_v[5]

    @ti.kernel
    def _flag_failures_kernel(self):
        for k in range(self.n_points):
            if self._status[k] != STATUS_CONVERGED:
                ti.atomic_max(self.failure[None], 1)

    def solve_local(self, *, with_tangent: bool) -> None:
        """Gather the strains and solve every point against the committed state (no host sync)."""
        self._gather_kernel()
        self.inputs.q_cache.copy_from(self.q_accepted)
        self.solver.solve(
            self.n_points,
            self.eps_record,
            self.inputs,
            self.state,
            use_q_cache=None,
            return_tangent=bool(with_tangent),
        )
        self._flag_failures_kernel()

    @ti.kernel
    def _commit_kernel(self):
        for k in range(self.n_points):
            self._z_accepted[k] = self._z[k]
            for i in ti.static(range(6)):
                self.q_accepted[k, i] = self._q_l[k, i]

    def commit_step(self) -> None:
        """Accept the state at the current displacement: ``z -> z_accepted``, ``q -> q_accepted``.

        Raises (and commits nothing) when a point's local solve fails at the accepted
        displacement; reading the flag is one scalar sync per accepted step.
        """
        self.solve_local(with_tangent=False)
        if int(self.failure[None]) != 0:
            raise RuntimeError(
                "composite boxels: the local surface-jump solve failed at the accepted "
                f"displacement in pair region {self.binding.region}; the interface state was not "
                "committed"
            )
        self._commit_kernel()

    # ------------------------------------------------------------------ assembly

    @ti.func
    def _stress_voigt(self, k):
        return ti.Vector(
            [
                self._stress_bar[k, 0, 0],
                self._stress_bar[k, 1, 1],
                self._stress_bar[k, 2, 2],
                self._stress_bar[k, 0, 1],
                self._stress_bar[k, 0, 2],
                self._stress_bar[k, 1, 2],
            ],
            dt=ti.f64,
        )

    def Calc_Inner_Force(self):
        """Solve the points at the current displacement, then add their force to ``Sim.Force``.

        Also writes ``Sim.Stress`` and ``Sim.Strain`` of the owned elements.
        """
        self.solve_local(with_tangent=False)
        self._force_kernel()

    @ti.kernel
    def _force_kernel(self):
        for index in range(self._owned_count):
            element = self._group_elem[index]
            nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            force = self.Sim.element.NvecU(0.0)
            for gp in ti.ndrange(self.nGP):
                B, eps_v = self.Sim.element.get_small_strain(gp, nodes_xyz, dU)
                sig = self._stress_voigt(index * self.nGP + gp)
                self.Sim.Strain[element, gp] = eps_v
                self.Sim.Stress[element, gp] = sig
                force += self.Sim.element.Domain_B_Tensor_voigt(
                    gp, B, sig, self.Sim.Vol0[element, gp]
                )
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(self.Sim.Force[node][c], force[v * self.dim + c])

    def Calc_Element_Stiffness(self):
        """Solve with the consistent tangent at the current displacement and fill ``Ktangent``.

        The solve is repeated here rather than reusing the last residual's: the strategy
        assembles the tangent before the first residual of a step. Adds the diagonal to
        ``Sim.GlobalDiag``; the grouped operator zeroes it once.
        """
        self.solve_local(with_tangent=True)
        self._stiffness_kernel()

    @ti.kernel
    def _stiffness_kernel(self):
        ndof = ti.static(self.nverts * self.dim)
        for index in range(self._owned_count):
            element = self._group_elem[index]
            nodes_xyz = self.Sim.get_el_pos(element)
            K_local = ti.Matrix.zero(ti.f64, ndof, ndof)
            for gp in ti.ndrange(self.nGP):
                k = index * self.nGP + gp
                vol = self.Sim.Vol0[element, gp] * self.Sim.element.GPs[gp][3]
                B = self.Sim.element.get_B(gp, nodes_xyz)
                GC = ti.Matrix.zero(ti.f64, 6, 6)
                for a, b in ti.static(ti.ndrange(6, 6)):
                    GC[a, b] = (2.0 if a >= 3 else 1.0) * self._C_alg[k, a, b]
                BTC = ti.Matrix.zero(ti.f64, ndof, 6)
                for i in range(ndof):
                    for a in ti.static(range(6)):
                        for b in ti.static(range(6)):
                            BTC[i, b] += B[a, i] * GC[a, b]
                for i in range(ndof):
                    for j in range(ndof):
                        acc = 0.0
                        for b in ti.static(range(6)):
                            acc += BTC[i, b] * B[b, j]
                        K_local[i, j] += acc * vol
            for i in range(ndof):
                for j in range(ndof):
                    self.Sim.Ktangent[element, i, j] = K_local[i, j]
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    # |K_ii|: a softening interface can make the element diagonal negative, and
                    # the point-Jacobi scaling floors the assembled diagonal at 1e-10. The
                    # nonsymmetric Krylov solvers accept any positive scaling, so the
                    # magnitude is used (elastic contributions are positive anyway).
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        ti.abs(K_local[v * self.dim + c, v * self.dim + c]),
                    )

    # ------------------------------------------------------------------ outputs

    def interface_outputs(self) -> dict[str, np.ndarray]:
        """Per-point ``z``, separation ``s`` and traction ``t`` (global frame) of the last solve.

        Sign convention: the normal ``n`` points out of the plus phase into the minus phase, and
        ``s`` is the displacement of the minus side minus that of the plus side, so ``s . n > 0``
        is opening. ``t`` is the traction the minus side exerts on the plus side's face
        (``sigma_plus n``).

        Arrays are ``(n_elem, nGP)`` / ``(n_elem, nGP, 3)`` in owned-element order; the
        separation is in m and the traction in Pa for SI decks. Device syncs: diagnostics only.
        """
        n_e = self._owned_count
        z = np.asarray(self.state.z.to_numpy(), dtype=np.float64)[: self.n_points]
        s = np.asarray(self.state.s.to_numpy(), dtype=np.float64)[: self.n_points]
        t = np.asarray(self.state.t.to_numpy(), dtype=np.float64)[: self.n_points]
        return {
            "interface_z": z.reshape(n_e, self.nGP),
            "interface_s": s.reshape(n_e, self.nGP, 3),
            "interface_traction": t.reshape(n_e, self.nGP, 3),
        }

    def accepted_damage(self) -> np.ndarray:
        """Committed interface damage ``(n_elem, nGP)`` (a device sync)."""
        z = np.asarray(self.inputs.z_accepted.to_numpy(), dtype=np.float64)[: self.n_points]
        return z.reshape(self._owned_count, self.nGP)

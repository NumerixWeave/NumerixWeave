"""Small-strain integrator of composite boxels with a Chen (2021) cohesive interface.

One integrator owns the pair elements of every pair group (one pair code and one resolved card),
ordered group by group; each group is a parameter slot of one ticonstit solver (its two phase
stiffnesses and its Chen card are table rows, so every group shares the same compiled kernels).
:class:`CompositeBoxelGroup` is the per-group view (binding, card, failure flag, outputs,
committed state) the route and the checkpoints address. With one group the record has no slot
field and the kernels are those of the one-slot solver. At every Gauss point the stress and the
consistent tangent come from ticonstit's surface-jump laminate
(``ticonstit.CompositeLocalCZM_ti.LocalCZMDeviceSolver``): the plus and minus phase strains, the
displacement jump on the cut plane under the frictionless Chen-2021 law, and the interface
damage ``z``. This module only gathers the strains, launches that solve, and assembles force and
tangent (INV-IMP-4).

Record layout: point ``k = index * nGP + gp`` for the ``index``-th owned element (original
element id ``group_elem[index]``) and its Gauss point ``gp``; group ``g`` owns the points
``[start_g, stop_g)``. The ticonstit record calls points
voxels; its yarn slot holds the plus phase and its matrix slot the minus phase (the local solve
is symmetric in the slots).

State and its transaction: ``z_accepted`` (in the ticonstit input record) and ``q_accepted``
change only in :meth:`commit_step`, after an accepted load step. Every solve starts from them
(the working ``q_cache`` is reloaded from ``q_accepted`` first), so a solve is a pure function of
the displacement and the committed state: a rejected Newton trial leaves nothing behind, and a
retried step reproduces the same iterates. ``failure`` is a 0-D flag raised when the local
Newton of any point of its group fails; the strategy reads it with the residual norm and rolls
the step back.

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
    upload_slots,
)

from .FE_integrator_Disp_Elastic import MechanicalIntegrator as ElasticMechanicalIntegrator


@ti.data_oriented
class CompositeBoxelIntegrator(ElasticMechanicalIntegrator):
    """Force, tangent and interface state of the composite boxels of one pair of phases."""

    # Its own force kernels have no absolute-force scatter.
    ABS_FORCE_SCATTER = False

    def __init__(self, Sim, bindings, params):
        """Bind the pair groups ``bindings`` (``CompositePairBinding`` objects, or one) with their
        Chen parameters ``params`` (resolved ``Chen2021HostParams``, one per binding, or one).

        Every field (the tifem record, the ticonstit input and output records, the solver's
        block scratch, its stiffness and card tables, the failure flags) is allocated before the
        first kernel launch of this integrator; the default fills and the uploads run after.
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
        if not isinstance(bindings, (list, tuple)):
            bindings, params = [bindings], [params]
        bindings, params = list(bindings), list(params)
        if not bindings or len(bindings) != len(params):
            raise ValueError("composite boxels need one Chen card per pair group")
        group_ids = [
            np.ascontiguousarray(b.element_ids, dtype=np.int32).reshape(-1) for b in bindings
        ]
        if any(not ids.size for ids in group_ids):
            raise ValueError("a composite-boxel group must own at least one element")
        ids = np.concatenate(group_ids)
        self.bindings = bindings
        self.nGP = int(Sim.element.nGP)
        n_groups = len(bindings)
        self.n_groups = n_groups
        n_elem = int(ids.size)
        n_pts = n_elem * self.nGP
        self.n_points = n_pts
        bounds = np.concatenate([[0], np.cumsum([g.size for g in group_ids])]) * self.nGP
        #: ``[start, stop)`` point range of every group (host ints, static in the flag kernel).
        self.group_points = tuple((int(bounds[g]), int(bounds[g + 1])) for g in range(n_groups))

        group_elem = ti.field(ti.i32)
        q_accepted = ti.field(ti.f64)
        eps_record = ti.field(ti.f64)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, n_elem).place(group_elem)
        builder.dense(ti.ij, (n_pts, 6)).place(q_accepted)
        builder.dense(ti.ijk, (n_pts, 3, 3)).place(eps_record)
        flags = [ti.field(ti.i32) for _ in range(n_groups)]
        for flag in flags:
            builder.place(flag)
        builder.finalize()
        self.inputs: LocalCZMDeviceInputs = allocate_device_inputs(
            n_pts, fill_defaults=False, slots=n_groups > 1
        )
        self.state = allocate_device_state(n_pts, diagnostics=False)
        # The stiffness upload in the constructor is the first kernel launch.
        if n_groups == 1:
            self.solver = LocalCZMDeviceSolver(
                bindings[0].C_plus, bindings[0].C_minus, params[0], scratch_voxels=n_pts
            )
        else:
            self.solver = LocalCZMDeviceSolver(
                np.stack([np.asarray(b.C_plus, dtype=np.float64) for b in bindings]),
                np.stack([np.asarray(b.C_minus, dtype=np.float64) for b in bindings]),
                params,
                scratch_voxels=n_pts,
            )

        # Elastic parent: grouped iteration over the owned elements (Mat_Vec_Ku, mass, diagonal).
        self._grouped = True
        self._group_elem = group_elem
        self._owned_count = n_elem
        self.q_accepted = q_accepted
        self.eps_record = eps_record
        self.failure_flags = tuple(flags)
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
        c_plus = np.concatenate([np.asarray(b.c_plus, dtype=np.float64) for b in bindings])
        upload_device_inputs(
            self.inputs,
            per_point(np.concatenate([np.asarray(b.normal) for b in bindings])),
            per_point(np.concatenate([np.asarray(b.a_gamma) for b in bindings])),
            per_point(c_plus),
            per_point(1.0 - c_plus),
            np.zeros(n_pts, dtype=np.float64),
        )
        if n_groups > 1:
            upload_slots(
                self.inputs,
                np.repeat(np.arange(n_groups, dtype=np.int32), np.diff(bounds)),
            )
        self.groups = tuple(CompositeBoxelGroup(self, g) for g in range(n_groups))

    @property
    def binding(self):
        """The binding of a one-group integrator."""
        if self.n_groups != 1:
            raise AttributeError("an integrator of several pair groups has no single binding")
        return self.bindings[0]

    @property
    def failure(self):
        """The failure flag of a one-group integrator."""
        if self.n_groups != 1:
            raise AttributeError("an integrator of several pair groups has one flag per group")
        return self.failure_flags[0]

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
        for g in ti.static(range(self.n_groups)):
            for k in range(self.group_points[g][0], self.group_points[g][1]):
                if self._status[k] != STATUS_CONVERGED:
                    ti.atomic_max(self.failure_flags[g][None], 1)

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
        for g, flag in enumerate(self.failure_flags):
            if int(flag[None]) != 0:
                raise RuntimeError(
                    "composite boxels: the local surface-jump solve failed at the accepted "
                    f"displacement in {self.bindings[g].description}; the interface state was "
                    "not committed"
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
                if ti.static(self._native_material(ti.f64, self.nverts)):
                    # Engine column or pair form (``_native_material``), accumulated in K_local.
                    B = self.Sim.element.get_B(gp, nodes_xyz)
                    C = ti.Matrix.zero(ti.f64, 6, 6)
                    for a, b in ti.ndrange(6, 6):
                        C[a, b] = self._C_alg[k, a, b]
                    self._small_strain_point(K_local, C, B, vol, False)
                else:
                    B = self.Sim.element.get_B(gp, nodes_xyz)
                    GC = ti.Matrix.zero(ti.f64, 6, 6)
                    # A runtime loop (Taichi warns when a static loop unrolls more than 32 passes).
                    for a, b in ti.ndrange(6, 6):
                        w = ti.f64(1.0)
                        if a >= 3:
                            w = ti.f64(2.0)
                        GC[a, b] = w * self._C_alg[k, a, b]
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

        Arrays are ``(n_elem, nGP)`` / ``(n_elem, nGP, 3)`` in owned-element order (all groups);
        the separation is in m and the traction in Pa for SI decks. Device syncs: diagnostics
        only.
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
        """Committed interface damage ``(n_elem, nGP)`` of all groups (a device sync)."""
        z = np.asarray(self.inputs.z_accepted.to_numpy(), dtype=np.float64)[: self.n_points]
        return z.reshape(self._owned_count, self.nGP)


class _PointRows:
    """Rows ``[start, stop)`` of a point field, with the ``to_numpy``/``from_numpy`` a checkpoint
    registry uses: a group's committed state keeps its own checkpoint array."""

    def __init__(self, field, start: int, stop: int):
        self.field, self.start, self.stop = field, int(start), int(stop)

    def to_numpy(self) -> np.ndarray:
        return np.asarray(self.field.to_numpy())[self.start : self.stop].copy()

    def from_numpy(self, array) -> None:
        full = np.asarray(self.field.to_numpy()).copy()
        rows = np.asarray(array, dtype=full.dtype)
        if rows.shape != full[self.start : self.stop].shape:
            raise ValueError(
                f"checkpoint array of shape {rows.shape} for a group of shape "
                f"{full[self.start : self.stop].shape}"
            )
        full[self.start : self.stop] = rows
        self.field.from_numpy(full)


class CompositeBoxelGroup:
    """One pair group of a :class:`CompositeBoxelIntegrator`: its binding and card, failure
    flag, outputs and committed state (views of the shared record, no copy on device)."""

    def __init__(self, owner: CompositeBoxelIntegrator, index: int):
        self.owner = owner
        self.index = int(index)
        self.binding = owner.bindings[index]
        self.params = owner.solver.slot_params[index]
        self.nGP = owner.nGP
        self.start, self.stop = owner.group_points[index]
        self.n_points = self.stop - self.start
        self.failure = owner.failure_flags[index]
        self.z_accepted = _PointRows(owner.inputs.z_accepted, self.start, self.stop)
        self.q_accepted = _PointRows(owner.q_accepted, self.start, self.stop)

    def status(self) -> np.ndarray:
        """Local-solve status of this group's points (a device sync)."""
        return np.asarray(self.owner.state.status.to_numpy())[self.start : self.stop]

    def interface_outputs(self) -> dict[str, np.ndarray]:
        """:meth:`CompositeBoxelIntegrator.interface_outputs` of this group's elements."""
        e0, e1 = self.start // self.nGP, self.stop // self.nGP
        return {k: v[e0:e1] for k, v in self.owner.interface_outputs().items()}

    def accepted_damage(self) -> np.ndarray:
        """Committed interface damage ``(n_elem, nGP)`` of this group (a device sync)."""
        e0, e1 = self.start // self.nGP, self.stop // self.nGP
        return self.owner.accepted_damage()[e0:e1]

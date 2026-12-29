"""Consistent TL tangent of the corotational closest-point step: ``ConsistentTLTangentMixin``.

``tl_tangent='consistent'`` assembles ``grad(N)^T (dP/dF) grad(N)`` with ``dP/dF`` the
derivative of the discrete Hughes-Winget step at fixed start-of-step state. An integrator
takes part by declaring ``CONSISTENT_TL_TANGENT_REFUSAL`` in its own class body ("" when it
implements the tangent, else the reason it does not), by answering
``consistent_tl_tangent_refusal()`` for its configured instance, and by providing a store
kernel ``_tl_store_pk1_range_kernel(stop)`` that repeats its residual's Gauss-point
step and hands the pieces to ``_tl_store_pk1_directions``. The mixin owns the per-point
``dP/dF`` scratch and its contraction into ``Sim.Ktangent``. With the quadrature-point tangent
the values go to ``_qt_points`` instead, and nothing is contracted.

The declaration is read from the class's own ``__dict__``: a subclass that overrides the
residual does not inherit its parent's claim, so it is refused until it declares one.
"""

import taichi as ti

from ticonstit.utils import native_inverse3


def consistent_tl_tangent_class_refusal(integrator_type) -> str:
    """Why ``integrator_type`` cannot assemble the consistent TL tangent ("" when it can).

    Only the class's own declaration counts (see the module docstring).
    """
    declared = vars(integrator_type).get("CONSISTENT_TL_TANGENT_REFUSAL")
    if declared is None:
        return (
            f"{integrator_type.__name__} does not declare the consistent TL tangent "
            "(its residual is not differentiated)"
        )
    return declared


def _law_refusal(constitutive, method: str, refusal_method: str | None = None) -> str:
    refusal = getattr(constitutive, refusal_method or f"{method}_refusal", None)
    if not callable(refusal) or not callable(getattr(constitutive, method, None)):
        return f"{type(constitutive).__name__} does not provide the stress-update Jacobians"
    return refusal()


def consistent_tl_tangent_law_refusal(constitutive) -> str:
    """Why ``constitutive`` cannot drive the undamaged consistent TL tangent ("" when it can).

    The law must provide ``cpp_update_jacobians`` (the Jacobians of its mid-frame stress
    update in the carried stress and the strain increment) and report it as available.
    """
    return _law_refusal(constitutive, "cpp_update_jacobians")


def consistent_tl_tangent_damaged_law_refusal(constitutive) -> str:
    """Why ``constitutive`` cannot drive the consistent TL tangent at fixed damage ("" when it can).

    The law must provide ``cpp_update_jacobians_eff`` (the Jacobians of the degraded stress
    in the carried effective stress and the strain increment) and report it as available.
    """
    return _law_refusal(constitutive, "cpp_update_jacobians_eff")


def consistent_tl_tangent_porous_law_refusal(constitutive) -> str:
    """Why ``constitutive`` cannot drive the consistent TL tangent of the GTN route ("" when it can).

    The law must provide ``implicit_update_jacobians_elem`` (its implicit porous-plasticity
    update with the Jacobians of the stress in the carried stress and the strain increment,
    at fixed start-of-step porosity and matrix state) and report it as available.
    """
    return _law_refusal(
        constitutive, "implicit_update_jacobians_elem", "implicit_update_jacobians_refusal"
    )


class ConsistentTLTangentMixin:
    """Scratch, per-direction store and contraction of the consistent TL tangent.

    The host sets ``_tl_tangent_consistent`` / ``_tl_Apk1`` through
    ``_init_consistent_tl_tangent`` and carries ``_grouped`` (with ``_group_elem`` when True),
    ``_kinematics`` (``TLCorotated``) and the ``TLAssemblerMixin`` helpers.
    """

    # Hosts with QuadratureTangentMixin switch it on; the others always contract the scratch.
    _quadrature_tangent = False

    def _init_consistent_tl_tangent(self):
        # Pre-JIT bool: assemble the derivative of the discrete Hughes-Winget step. Set by
        # enable_consistent_tl_tangent, which also attaches the dP/dF scratch of the stored form.
        self._tl_tangent_consistent = False
        self._tl_Apk1 = None

    def enable_consistent_tl_tangent(self, scratch=None, *, stored=True):
        """Select the consistent TL tangent before the first JIT, after formulation and grouping.

        ``scratch`` is the per-Gauss-point dP/dF field, shape (NELM, nGP), original element
        order; grouped integrators share one and write only their own rows. Allocated here when
        not given. ``stored=False`` allocates none: ``enable_quadrature_tangent`` then provides
        the values of the integrator's own elements. The workspace of the split assembly is
        requested by ``setup_tangent_workspace``. Raises ``NotImplementedError`` when the route
        or the bound law is not covered.
        """
        reason = self.consistent_tl_tangent_refusal()
        if reason:
            raise NotImplementedError(f"tl_tangent='consistent' is not available: {reason}.")
        if stored:
            shape = (self.NELM, self.Sim.element.nGP)
            if scratch is None:
                scratch = ti.Vector.field(81, self.float_ti, shape=shape)
            if tuple(scratch.shape) != shape or scratch.n != 81 or scratch.dtype != self.float_ti:
                raise ValueError(
                    "consistent TL tangent scratch does not match the GP layout or dtype"
                )
            self._tl_Apk1 = scratch
        self._tl_tangent_consistent = True

    @ti.func
    def _tl_pk1_at(self, element, GPi):
        """dP/dF of one point for the split assembly."""
        return self._tl_Apk1[element, GPi]

    def _tl_contract_pk1_range(self, stop):
        """Pass 2 over range entries ``[0, stop)``, in the split form where the rule selects it."""
        if self._split_selected(pk1=True):
            self._tl_assemble_split(stop, pk1=True)
        else:
            self._tl_contract_pk1_range_kernel(stop)

    @ti.func
    def _tl_store_pk1_directions(
        self,
        index,
        element,
        GPi,
        F,
        H,
        R,
        A_inv,
        Fm_inv,
        sigma_n_mid,
        eig_inc_mid,
        sigma_end,
        dsig_dsig_n,
        dsig_dstrain,
    ):
        """Write ``dP/dF`` of one Gauss point, flat ``[i*27 + j*9 + k*3 + l] = dP_ij/dF_kl``.

        It goes to row ``element`` of ``_tl_Apk1``, or with the quadrature-point tangent to row
        ``index`` of ``_qt_points``, the position of the element in the launch.

        ``H``, ``R``, ``A_inv``, ``Fm_inv`` come from ``hw_increment``. ``sigma_n_mid`` is the
        stress the law carries, rotated to the midpoint frame; ``sigma_end`` the end-frame
        stress that enters ``P``; the two Jacobians are those of the second in the first and
        in the strain increment (``hw_pk1_direction``). The carried and the assembled stress
        need not be the same tensor: a damaged law carries the effective stress and returns
        the degraded one.
        """
        F_inv = F * 0
        J = F[0, 0] * 0
        if ti.static(native_inverse3.use_native(F)):
            F_inv, J, _status = native_inverse3.native_inverse3_det(F)
        else:
            F_inv = F.inverse()
            J = F.determinant()
        # Run-time loop over the dF basis: the direction body appears once in the IR.
        for k, l in ti.ndrange(3, 3):
            dF = ti.Matrix.zero(self.float_ti, 3, 3)
            dF[k, l] = 1.0
            dP = self._kinematics.hw_pk1_direction(
                dF,
                F_inv,
                J,
                H,
                R,
                A_inv,
                Fm_inv,
                sigma_n_mid,
                eig_inc_mid,
                sigma_end,
                dsig_dsig_n,
                dsig_dstrain,
            )
            for i, j in ti.static(ti.ndrange(3, 3)):
                if ti.static(self._quadrature_tangent):
                    self._qt_points[index, GPi][i * 27 + j * 9 + k * 3 + l] = dP[i, j]
                else:
                    self._tl_Apk1[element, GPi][i * 27 + j * 9 + k * 3 + l] = dP[i, j]

    @ti.kernel
    def _tl_contract_pk1_range_kernel(self, stop: ti.i32):
        """Consistent TL tangent pass 2: grad(N)^T (dP/dF) grad(N) vol0 into ``Sim.Ktangent`` and the diagonal."""
        ti.loop_config(block_dim=256)
        for _k in ti.ndrange(stop):
            element = _k
            if ti.static(self._grouped):
                element = self._group_elem[_k]
            Nodes_xyz = self.Sim.get_el_pos(element)
            K_local = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, self.nverts * self.dim)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                _J, dN_dX = self.Sim.element.Jacobian_mat(GPi, Nodes_xyz)
                self._tl_accumulate_pk1(K_local, self._tl_Apk1[element, GPi], dN_dX, vol0)
            self._store_tangent(element, K_local)
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        self.Sim.Ktangent[element, v * self.dim + c, v * self.dim + c],
                    )

"""Nodal diagonal-block scatter kernels and preconditioner mixins for the FE integrators.

``assemble_nodal_diagonal_blocks_3d`` / ``_1d`` atomic-add element diagonal (3x3 or
scalar) blocks into a per-node accumulator that the caller must zero first.
``DiagonalJacobiPreconditionerMixin`` takes its apply from tisolvers (INV-IMP-4).
"""

import taichi as ti


@ti.kernel
def assemble_nodal_diagonal_blocks_3d(
    Ktangent: ti.types.template(),
    ICON: ti.types.template(),
    NELM: int,
    nverts: ti.types.template(),
    D: ti.types.template(),
):
    """Atomic-add the 3x3 diagonal blocks Ktangent[e, 3i:3i+3, 3i:3i+3] into D[ICON[e, i]].

    ``Ktangent`` is (NELM, 3*nverts, 3*nverts); ``D`` is a pre-zeroed (NNODES,) 3x3 matrix field.
    """
    ti.loop_config(block_dim=256)
    for e, i in ti.ndrange(NELM, nverts):
        node = ICON[e, i]
        for c1 in ti.static(range(3)):
            for c2 in ti.static(range(3)):
                ti.atomic_add(D[node][c1, c2], Ktangent[e, 3 * i + c1, 3 * i + c2])


@ti.kernel
def assemble_nodal_diagonal_blocks_1d(
    Kelem: ti.types.template(),
    ICON: ti.types.template(),
    NELM: int,
    nverts: ti.types.template(),
    D: ti.types.template(),
):
    """Atomic-add the diagonal entries Kelem[e, i, i] into the pre-zeroed scalar field D[ICON[e, i]]."""
    ti.loop_config(block_dim=256)
    for e, i in ti.ndrange(NELM, nverts):
        node = ICON[e, i]
        ti.atomic_add(D[node], Kelem[e, i, i])


class BlockJacobiAssemblerMixin:
    """Adds ``assemble_block_jacobi(D)``, the assembler callback of tisolvers' ``BlockJacobiPreconditioner``.

    Requires ``Sim.Ktangent``, ``Sim.ICON``, ``NELM`` and ``nverts`` on the integrator.
    """

    def assemble_block_jacobi(self, D):
        """Scatter the per-element 3x3 diagonal blocks of ``Sim.Ktangent`` into ``D`` (pre-zeroed by the caller)."""
        assemble_nodal_diagonal_blocks_3d(
            self.Sim.Ktangent, self.Sim.ICON, self.NELM, self.nverts, D
        )


class DiagonalJacobiPreconditionerMixin:
    """Adds ``Precon_Ku(r, z)``: z = diag(K_global)^{-1} r via tisolvers ``DiagonalPreconditioner``.

    Uses ``Sim.GlobalDiag`` (vec(dim) per node, filled by ``Calc_Element_Stiffness``). The
    cache attribute ``_tis_precond_ku`` is distinct from PFIntegratorBase's ``_tis_precond``
    so the vec3 and scalar preconditioners do not collide on coupled PF integrators.
    """

    def Precon_Ku(self, r, z):
        """Apply z = diag(K_global)^{-1} r with an ``eps=1e-10`` floor (same as the Newton-Krylov preconditioner)."""
        precond = getattr(self, "_tis_precond_ku", None)
        # Rebuild if Sim.GlobalDiag was reallocated (restart / re-init): the preconditioner
        # holds the field by reference and would otherwise use a dead buffer.
        if precond is None or precond.diag is not self.Sim.GlobalDiag:
            from tisolvers.linear import DiagonalPreconditioner, LayoutSpec

            layout = LayoutSpec(ndim=1, dims=(self.Sim.Nnodes,), kind="vector", vec_dim=self.dim)
            precond = DiagonalPreconditioner(layout, self.Sim.GlobalDiag, eps=1e-10)
            self._tis_precond_ku = precond
        # tisolvers signature is apply(z_out, r_in).
        precond.apply(z, r)

"""``SimManagerBase``: element-gather helpers shared by the simulation managers."""

import taichi as ti

from tifem.Sim_managers.time_step import SimTimeStep


@ti.data_oriented
class SimManagerBase(SimTimeStep):
    """Mixin of element-gather ``@ti.func`` helpers.

    Subclasses provide ``ICON`` (element connectivity), ``nverts`` and ``position``.
    ``dt`` (a property over the 0-d field ``dt_field``) comes from ``SimTimeStep``.
    """

    @ti.func
    def map_Vec_node_to_elem(self, element, field):
        """Gather a nodal vector field to an ``(nverts, dim)`` matrix for an element."""
        return ti.Matrix.rows([field[self.ICON[element, i]] for i in range(self.nverts)])

    @ti.func
    def map_scalar_node_to_elem(self, element, field):
        """Gather a nodal scalar field to a length-``nverts`` vector for an element."""
        return ti.Vector([field[self.ICON[element, i]] for i in range(self.nverts)])

    @ti.func
    def get_el_pos(self, element):
        """Gather reference nodal positions for an element, shape ``(nverts, 3)``."""
        return ti.Matrix.rows([self.position[self.ICON[element, i]] for i in range(self.nverts)])

    @ti.func
    def getU(self, element):
        """Gather displacement vectors for all vertices of an element."""
        return ti.Matrix.rows(
            [self.Displacement[self.ICON[element, i]] for i in range(self.nverts)]
        )

    @ti.func
    def getU0(self, element):
        """Gather converged previous-step displacements (``Displacement0``) for an element."""
        return ti.Matrix.rows(
            [self.Displacement0[self.ICON[element, i]] for i in range(self.nverts)]
        )

    @ti.kernel
    def Fill_Vol0(self):
        """Store raw ``Vol0[element, GPi] = det(J)``; integrators apply the GP weight."""
        for elm in ti.ndrange(self.NELM):
            Nodes_xyz = self.get_el_pos(elm)
            for GPi in ti.ndrange(self.element.nGP):
                J, _ = self.element.Jacobian_mat(GPi, Nodes_xyz)
                self.Vol0[elm, GPi] = J.determinant()

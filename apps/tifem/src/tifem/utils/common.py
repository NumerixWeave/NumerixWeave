"""Element gather helpers (``@ti.func``) shared by the simulation managers."""
# No `from __future__ import annotations`: it breaks Taichi kernel annotations.

import taichi as ti
import taichi.math as tm


@ti.func
def gather_element_vectors(field, icon, element, nverts):
    """Collect nodal vector data for a single element into a matrix."""
    return ti.Matrix.rows([field[icon[element, i]] for i in ti.static(range(nverts))])


@ti.func
def gather_element_scalars(field, icon, element, nverts):
    """Collect nodal scalar data for a single element into a vector."""
    return ti.Vector([field[icon[element, i]] for i in ti.static(range(nverts))])


@ti.func
def get_radius_angle(position, node):
    """Mode-I helper used by multiple simulations."""
    pos = ti.Vector([position[node][0], position[node][1]])
    radius = tm.length(pos)
    angle = tm.atan2(pos[1], pos[0])
    return radius, angle

"""Initialize original-order Gauss-point parameter rows from bulk ownership."""

import taichi as ti


@ti.kernel
def initialize_material_rows(rows: ti.template(), element_rows: ti.template()):
    """Use the owning element's material-list index; see lesson L20261111-knfw."""
    for element, point in rows:
        rows[element, point] = element_rows[element]

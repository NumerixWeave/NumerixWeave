"""Continuum element of a checked ``element/1`` table: ``TableElement``.

The kinematics and integrands are those of :class:`~tifem.Elements.Element` over a
:class:`~tifem.Ref_elements.table.TableReferenceElement`. Beside the stiffness rule
(``nGP``, ``GPs``) it carries the table's mass rule as ``nGP_full`` and ``GPs_Full``, the
names the integrators and the stable-step estimate already read for a separate mass rule,
and its values at those points (``mass_SF_at_GP``, ``mass_dN_at_GP``).

A table element runs only with ``type: Law`` cards; ``ElementFactory.for_config`` builds it.
"""

import taichi as ti

from tifem.Ref_elements.table import TableReferenceElement

from .Element_class_TL import Element


@ti.data_oriented
class TableElement(Element):
    """``Element`` over the reference element of ``table`` (an ``ElementTable``); f64 only."""

    def __init__(self, table, ti_type=ti.f64):
        reference = TableReferenceElement(table, ti_type)
        super().__init__(reference)
        self.table = table
        self.faces = reference.faces
        self.edges = reference.edges
        self.nGP_full = reference.nGP_Full
        self.GPs_Full = reference.GPs_Full
        self.mass_SF_at_GP = reference.SF_at_mass_GP
        self.mass_dN_at_GP = reference.dN_at_mass_GP

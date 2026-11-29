"""``ElementFactory``: map (element_type, formulation) to a reference element wrapped in ``Element``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import taichi as ti

from tifem.Elements import Element
from tifem.Ref_elements import Hex20, Hexahedron8R, Tet4, Tet10

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import MeshConfig, PhysicsConfig

_REF_ELEMENT_REGISTRY: dict[str, type] = {
    "hex8": Hexahedron8R,
    "hex20": Hex20,
    "tet4": Tet4,
    "tet10": Tet10,
}

MESH_ELEMENT_TYPES = {
    "hexahedron": "hex8",
    "tetrahedron": "tet4",
    "hexahedron20": "hex20",
    "tetrahedron10": "tet10",
}

_SUPPORTED_FORMULATIONS = {"total_lagrangian", "updated_lagrangian", "small_strain"}


class ElementFactory:
    """Creates element instances from configuration."""

    @staticmethod
    def create(
        mesh_config: MeshConfig,
        physics_config: PhysicsConfig,
        ti_type: Any = ti.f64,
        *,
        element_type: str | None = None,
    ) -> Any:
        """Wrap the configured reference element in the formulation's ``Element`` class.

        Raises ``ValueError`` for an unknown element type and ``NotImplementedError``
        for an unsupported formulation (``updated_lagrangian`` is a stub).
        """
        element_type = element_type or mesh_config.element_type
        formulation = physics_config.mechanics.formulation

        if formulation not in _SUPPORTED_FORMULATIONS:
            raise NotImplementedError(
                f"Formulation '{formulation}' is not yet implemented. "
                f"Supported: {sorted(_SUPPORTED_FORMULATIONS)}"
            )

        ref_cls = _REF_ELEMENT_REGISTRY.get(element_type)
        if ref_cls is None:
            raise ValueError(
                f"Unknown element type '{element_type}'. "
                f"Available: {sorted(_REF_ELEMENT_REGISTRY.keys())}"
            )

        # HEX8: 'full' = 2x2x2 (MeshConfig default), 'reduced' = 1 GP (unstabilised unless
        # hourglass_control binds the stabilisation, issue #533). A config object without the
        # attribute gets the schema default.
        integration = getattr(mesh_config, "integration", "full")
        if ref_cls is Hexahedron8R:
            ref_element = ref_cls(reducedI=(integration != "full"), ti_type=ti_type)
        elif ref_cls is Hex20:
            ref_element = ref_cls(
                Mfull=True,
                ti_type=ti_type,
                full_stiffness=mesh_config.element_type == "mesh" and integration == "full",
            )
        else:
            ref_element = ref_cls(ti_type=ti_type)

        if formulation == "updated_lagrangian":
            try:
                from tifem.Elements.Element_class_UL import Element as ElementUL
            except (ImportError, AttributeError) as exc:
                raise NotImplementedError(
                    "Updated Lagrangian element class is not yet implemented. "
                    "Element_class_UL.py is a stub."
                ) from exc
            return ElementUL(ref_element)

        # small_strain uses the TL element with F ≈ I.
        return Element(ref_element)

    @staticmethod
    def create_for_mesh(
        mesh_config: MeshConfig, physics_config: PhysicsConfig, mesh: Any, ti_type: Any
    ) -> dict[int, Any]:
        """Create the reference rule for each supported bulk block."""
        elements = {
            mesh._etype_id(name): ElementFactory.create(
                mesh_config, physics_config, ti_type, element_type=MESH_ELEMENT_TYPES[name]
            )
            for name in mesh.el_type_names
        }
        if "hexahedron20" in mesh.El_dict:
            from tifem.Sim_managers.mixed_element import validate_quadratic_reference_geometry

            for name in mesh.el_type_names:
                validate_quadratic_reference_geometry(mesh, name, elements[mesh._etype_id(name)])
        return elements

    @staticmethod
    def available_types() -> list[str]:
        """Return list of available element type names."""
        return sorted(_REF_ELEMENT_REGISTRY.keys())

    @staticmethod
    def available_formulations() -> list[str]:
        """Return list of supported formulations."""
        return sorted(_SUPPORTED_FORMULATIONS)

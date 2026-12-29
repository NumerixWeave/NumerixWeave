"""``FieldAllocator.allocate``: allocate the Taichi fields a ``SimConfig`` needs.

Global, compact, and adaptive modes choose where supported GP and nodal state lives.
Core geometry stays in original mesh order. A partial thermal problem always uses the
active thermal nodes and elements for its assembly and solve fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from tifem.Sim_managers.allocation.execution_storage import CompactGPView
from tifem.Sim_managers.allocation.field_registry import (
    COMPACT_THERMAL_ELEMENT_FIELDS,
    FIELD_REGISTRY,
    FIELD_TYPES,
    GENERALIZED_GTN_STATE,
    FieldDescriptor,
    FieldLevel,
    FieldShape,
    compute_required_fields,
    in_place_aliases,
)
from tifem.Sim_managers.allocation.phase_field_support import PhaseFieldSupport
from tifem.Sim_managers.allocation.scope_support import (
    SCOPE_MASK_NAMES,
    SCOPE_PHYSICS_FLAGS,
    ScopeSupport,
    scope_owner_mask,
)
from tifem.Sim_managers.allocation.thermal_support import ThermalSupport
from tifem.Sim_managers.config.predicates import (
    allocation_route,
    field_registry_flags,
    has_cohesive_interface,
    uses_grouped_generalized_gtn,
)

if TYPE_CHECKING:
    from tifem.Mesh.DomainManager import DofMap
    from tifem.Sim_managers.allocation.dof_maps import CompactElementMap
    from tifem.Sim_managers.config.schema import SimConfig

# Physics bitmask flags (must match DomainManager)
PHYS_PLASTIC = 0x02
PHYS_PFF = 0x20
PHYS_GTN = 0x40


@dataclass
class FieldSetMetadata:
    """Metadata about the allocated field set."""

    nelm: int
    nnodes: int
    ngp: int
    nverts: int
    dim: int
    field_names: frozenset[str]
    mode: str  # "global" or "compact"


class FieldSet:
    """Allocated Taichi fields by attribute name (``fs.Stress``), plus ``has_field`` / ``get``.

    ``aliases`` maps an in-place old-state archive (``Phi0`` on the forward-Euler sweep) to its
    current field; the archive resolves to that field and is not in ``field_names``.
    Mixed types store element-local fields in original order within each type.
    """

    def __init__(
        self,
        fields: dict[str, Any],
        metadata: FieldSetMetadata,
        builders: list[Any],
        compact_elem_maps: dict[str, CompactElementMap] | None = None,
        compact_dof_maps: dict[str, DofMap] | None = None,
        aliases: dict[str, str] | None = None,
        compact_gp_views: dict[str, CompactGPView | ScopeSupport] | None = None,
        thermal_support: ThermalSupport | None = None,
        phase_support: PhaseFieldSupport | None = None,
        element_fields: dict[int, dict[str, Any]] | None = None,
        owner_masks: dict[str, np.ndarray] | None = None,
        outside_values: dict[str, np.ndarray] | None = None,
        live_outside: tuple[str, ...] = (),
    ) -> None:
        self._fields = fields
        self.metadata = metadata
        # Keep storage handles without retaining a program across a Taichi reset.
        # See lesson L20261112-c7s6.
        self._builders = [tree.ptr for tree in builders]
        self.compact_elem_maps = compact_elem_maps or {}
        self.compact_dof_maps = compact_dof_maps or {}
        self.aliases = dict(aliases or {})
        self.compact_gp_views = compact_gp_views or {}
        self.thermal_support = thermal_support
        self.phase_support = phase_support
        self.element_fields = element_fields or {}
        # Element ownership of each scope that some elements do not carry, by output name.
        self.owner_masks = dict(owner_masks or {})
        # Per-element value a field reads on the elements outside its scope, where that is
        # not 0: the Gauss-point temperature of an element without plastic state.
        self.outside_values = dict(outside_values or {})
        # Fields the run keeps current on every element although their scope is partial:
        # the thermal PDE copies the conducted temperature into every Gauss-point row.
        self.live_outside = frozenset(live_outside)
        self._compact_gp_by_name = {
            name: view for view in self.compact_gp_views.values() for name in view.field_names
        }

    def __getattr__(self, name: str) -> Any:
        if "_fields" not in self.__dict__:
            raise AttributeError(name)
        try:
            return self._fields[self.__dict__.get("aliases", {}).get(name, name)]
        except KeyError:
            raise AttributeError(f"FieldSet has no field '{name}'") from None

    def has_field(self, name: str) -> bool:
        """Check if a field was allocated (or is an in-place alias of one)."""
        return self.aliases.get(name, name) in self._fields

    def get(self, name: str, default: Any = None) -> Any:
        """Get a field by name (aliases resolved), returning *default* if absent."""
        return self._fields.get(self.aliases.get(name, name), default)

    def gp_view(self, name: str) -> CompactGPView | ScopeSupport | None:
        """Return the compact row block that stores a field or archive alias."""
        return self._compact_gp_by_name.get(self.aliases.get(name, name))

    def to_original_numpy(self, name: str) -> np.ndarray:
        """Read in mesh order, expanding fields carried on partial supports.

        A field of a scope that only some elements carry reads the same on the other
        elements in every layout: 0, except the Gauss-point temperature ``El_Temp``, which
        reads the initial temperature of the element's card (the temperature an element
        without plastic state sits at). With the thermal PDE the stored ``El_Temp`` is the
        conducted temperature on every element and is returned as stored. ``owner_masks``
        tells filled values from stored ones.
        """
        name = self.aliases.get(name, name)
        data = self._fields[name].to_numpy()
        view = self.gp_view(name)
        if isinstance(view, ScopeSupport):
            return self._fill_outside(name, view.expand(data), view.owner_mask())
        if view is not None:
            return view.to_original(data)
        owners = self.owner_masks.get(SCOPE_MASK_NAMES.get(_field_scope(name), ""))
        if owners is not None and data.shape[:1] == owners.shape:
            if name in self.live_outside:
                return data
            data[owners == 0] = 0
            return self._fill_outside(name, data, owners)
        phase = self.phase_support
        if phase is not None and _FIELD_CATEGORY.get(name) in {
            "phase_field",
            "phase_field_history",
        }:
            return phase.to_original(data, nodal=FIELD_TYPES[name].level == FieldLevel.NODAL)
        support = self.thermal_support
        if support is None or _FIELD_CATEGORY.get(name) != "thermal":
            return data

        level = FIELD_TYPES[name].level
        if level == FieldLevel.NODAL:
            fill = support.retained.initial_kelvin if name in {"Temperature", "Temperature0"} else 0
            original = np.full(self.metadata.nnodes, fill, dtype=data.dtype)
            original[support.dofs.dof2node] = data
            return original
        if level == FieldLevel.ELEMENT:
            original = np.zeros((self.metadata.nelm, *data.shape[1:]), dtype=data.dtype)
            original[support.storage_original_element_ids] = data
            return original
        return data

    def _fill_outside(self, name: str, data: np.ndarray, owners: np.ndarray) -> np.ndarray:
        """Write the per-element outside value of ``name`` on the elements that do not own it."""
        values = self.outside_values.get(name)
        if values is not None:
            outside = owners == 0
            data[outside] = values[outside].reshape((-1,) + (1,) * (data.ndim - 1))
        return data

    @property
    def field_names(self) -> frozenset[str]:
        """Names of all allocated fields."""
        return self.metadata.field_names

    def payload_bytes(self) -> dict[str, int]:
        """Logical payload of the allocated fields in bytes, summed per registry category.

        Counts what each field stores (entries times component size), not allocator
        overhead, and nothing outside the ``FieldSet`` (operator scratch, rollback copies).
        """
        totals: dict[str, int] = {}
        for name, field in self._fields.items():
            category = _FIELD_CATEGORY.get(name, "other")
            totals[category] = totals.get(category, 0) + field_payload_bytes(field)
        return totals


def field_payload_bytes(field: Any) -> int:
    """Logical payload of one Taichi field in bytes: entries times components times scalar size."""
    components = int(getattr(field, "n", 1)) * int(getattr(field, "m", 1))
    entries = int(np.prod(tuple(field.shape), dtype=np.int64))
    return entries * components * int(np.dtype(ti.lang.util.to_numpy_type(field.dtype)).itemsize)


_FIELD_CATEGORY: dict[str, str] = {}
for _cat, _fds in FIELD_REGISTRY.items():
    for _fd in _fds:
        _FIELD_CATEGORY[_fd.name] = _cat

# (category, level) pairs with compact allocation. GP history groups and element-level PF
# fields are deliberately absent: they live on the full element set.
#: GP fields a partial phase-field support stores on its own element rows.
_PHASE_SUPPORT_GP_FIELDS = ("History", "History0")

_COMPACT_RULES: dict[tuple[str, FieldLevel], str] = {
    ("plasticity", FieldLevel.GP): "plasticity",
    ("phase_field", FieldLevel.NODAL): "phase_field",
    # Phi_shear shares the reduced PF node set with Phi.
    ("phase_field_coupled", FieldLevel.NODAL): "phase_field",
    ("gtn_damage", FieldLevel.GP): "gtn_damage",
}

_COMPACT_PHYSICS_FLAGS: dict[str, int] = {
    "plasticity": PHYS_PLASTIC,
    "phase_field": PHYS_PFF,
    "gtn_damage": PHYS_GTN,
}

#: Element-level fields stored on the rows of their scope when that scope is compact.
_SCOPE_ELEMENT_FIELDS: dict[str, str] = {"Frac": "gtn_damage", "Force_snapshot": "gtn_damage"}


def _field_scope(name: str) -> str | None:
    """Scope whose owners carry the element or Gauss-point field ``name``, or None."""
    if name in _SCOPE_ELEMENT_FIELDS:
        return _SCOPE_ELEMENT_FIELDS[name]
    descriptor = FIELD_TYPES.get(name)
    if descriptor is None or descriptor.level != FieldLevel.GP:
        return None
    return _COMPACT_RULES.get((_FIELD_CATEGORY.get(name), FieldLevel.GP))


def _resolve_element_shape(
    name: str, nelm: int, nverts: int, dim: int, ngp: int = 8
) -> tuple[int, ...]:
    """Shape of an element-level field; ``ngp`` matters only for per-GP element fields (``Force_snapshot``)."""
    _shapes: dict[str, tuple[int, ...]] = {
        "ICON": (nelm, nverts),
        # per-GP frozen nodal internal force (#537)
        "Force_snapshot": (nelm, ngp, nverts, dim),
        "Ktangent": (nelm, nverts * dim, nverts * dim),
        "KPF": (nelm, nverts, nverts),
        "KPF_shear": (nelm, nverts, nverts),
        "K_thermal": (nelm, nverts, nverts),
        "M_thermal": (nelm, nverts, nverts),
        "M_tau_thermal": (nelm, nverts, nverts),  # MCV τ-weighted capacitance
        "Thermal_PreC": (nelm, nverts),
        "Frac": (nelm,),
        # dtype i32; filled by component_factory once the DomainManager is wired.
        "orient_id": (nelm,),
    }
    if name not in _shapes:
        raise ValueError(f"Unknown element-level field '{name}'. Known: {sorted(_shapes)}")
    return _shapes[name]


def _resolve_dtype(shape: FieldShape, ti_type: Any) -> Any:
    """Map a FieldShape to a Taichi dtype."""
    if shape in (FieldShape.SCALAR, FieldShape.VECTOR3, FieldShape.VOIGT6, FieldShape.MATRIX3):
        return ti_type
    if shape == FieldShape.I8:
        return ti.i8
    if shape == FieldShape.I32:
        return ti.i32
    msg = f"Unknown FieldShape: {shape}"
    raise ValueError(msg)


def _create_bare_field(shape: FieldShape, ti_type: Any) -> Any:
    """Create a bare Taichi field for placement in a FieldsBuilder."""
    dtype = _resolve_dtype(shape, ti_type)
    if shape == FieldShape.VECTOR3:
        return ti.Vector.field(3, dtype)
    if shape == FieldShape.VOIGT6:
        return ti.Vector.field(6, dtype)
    if shape == FieldShape.MATRIX3:
        return ti.Matrix.field(3, 3, dtype)
    return ti.field(dtype)


def _create_shaped_field(shape: FieldShape, ti_type: Any, size: tuple[int, ...]) -> Any:
    """Create a Taichi field with explicit shape (no FieldsBuilder)."""
    dtype = _resolve_dtype(shape, ti_type)
    if shape == FieldShape.VECTOR3:
        return ti.Vector.field(3, dtype, shape=size)
    if shape == FieldShape.VOIGT6:
        return ti.Vector.field(6, dtype, shape=size)
    if shape == FieldShape.MATRIX3:
        return ti.Matrix.field(3, 3, dtype, shape=size)
    return ti.field(dtype, shape=size)


def _init_bbar_identity(be: Any) -> None:
    """Set a Voigt-6 GP field to b-bar = I, i.e. ``[1, 1, 1, 0, 0, 0]``, for any GP shape.

    Uses a numpy round-trip: a module-level kernel with a ``ti.template()`` field is rejected in Taichi 1.7.x.
    """
    arr = be.to_numpy()
    arr[..., 0] = 1.0
    arr[..., 1] = 1.0
    arr[..., 2] = 1.0
    be.from_numpy(arr)


def _select_mode(config: SimConfig, domain_mgr: Any) -> str:
    """Auto-select global vs compact based on domain ratios."""
    if domain_mgr is None:
        return "global"

    threshold = getattr(config.optimization, "compact_threshold", 0.8)
    total = sum(d.nelem for d in domain_mgr.domains)
    if total == 0:
        return "global"

    for phys_flag in _COMPACT_PHYSICS_FLAGS.values():
        domains = domain_mgr.get_domains_with_physics(phys_flag)
        n_compact = sum(d.nelem for d in domains)
        if 0 < n_compact < total * threshold:
            return "compact"

    return "global"


def resolve_manager_allocation_mode(config: SimConfig, domain_mgr: Any) -> str:
    """Resolve the requested layout before allocating production fields.

    ``global`` keeps every field on every element. When only some elements own a scope (the
    plastic or the GTN state), ``adaptive`` stores each scope on its owners if the route can
    (``partial_scope_storage_limitation``) and otherwise keeps the global layout; ``compact``
    does the same but raises when the route cannot. ``compact_threshold`` plays no part
    there: rows are contiguous per card, so there is no indexing cost to weigh.

    When every element owns its scopes, compact GP fields are available to the route that
    uses their mapped views: an ``adaptive`` request that selects compact on a route without
    that support falls back to the global layout; only an explicit ``compact`` request
    raises. See lesson L20261111-jy43.
    """
    requested = config.optimization.field_allocation
    if requested == "global":
        return "global"
    partial = partial_scopes(domain_mgr)
    if partial:
        limitation = partial_scope_storage_limitation(config, domain_mgr)
        if limitation is None:
            return "compact"
        if requested == "adaptive":
            return "global"
        raise NotImplementedError(
            f"optimization.field_allocation={requested!r} cannot store the "
            f"{' and '.join(partial)} state on part of the mesh: {limitation}. Use "
            "field_allocation='adaptive' or 'global'."
        )
    effective = _select_mode(config, domain_mgr) if requested == "adaptive" else requested
    if effective == "compact" and not _supports_compact_gp_state(config, domain_mgr):
        if requested == "adaptive":
            return "global"
        mechanics = getattr(getattr(config, "physics", None), "mechanics", None)
        route = getattr(mechanics, "analysis_type", None)
        material_ids = [material.id for material in getattr(config, "materials", ())]
        raise NotImplementedError(
            f"optimization.field_allocation={requested!r} resolves to 'compact', "
            f"but route {route!r} with material IDs {material_ids} requires original-order "
            "global state. Compact GP storage requires f64 small-strain mechanics, "
            "full 3D HEX8, and multiple PowerLaw materials with the same isotropic moduli "
            "on all elements. Implicit routes require cutback. Explicit dynamics requires "
            "dead loads and displacement or velocity constraints held after their ramps. "
            "Material overrides, thermal and damage physics, interfaces, stabilization "
            "and element dumps are unsupported."
        )
    return effective


def partial_scopes(domain_mgr: Any) -> tuple[str, ...]:
    """Scopes that some, but not all, elements own (empty without validated element physics)."""
    names = []
    for scope in SCOPE_PHYSICS_FLAGS:
        owners = scope_owner_mask(domain_mgr, scope)
        if owners is not None and owners.any() and not owners.all():
            names.append(scope)
    return tuple(names)


#: Plastic card types whose state the grouped rate-form route stores on part of the mesh.
_PARTIAL_PLASTIC_TYPES = frozenset({"PowerLawModel", "JohnsonCook"})


def is_grouped_hexahedral_mesh(mesh: Any) -> bool:
    """Whether ``mesh`` is one of the hexahedra the grouped per-card routes are verified on.

    HEX8 with the 2x2x2 rule, or the homogeneous HEX20, which integrates stress and state on
    2x2x2 points and the mass on 27; both without hourglass control.
    """
    if mesh.dim != 3 or mesh.hourglass_control != "none":
        return False
    return mesh.element_type == "hex20" or (
        mesh.element_type == "hex8" and mesh.integration == "full"
    )


def partial_scope_storage_limitation(config: SimConfig, domain_mgr: Any) -> str | None:
    """Return why the run cannot store a scope on part of the mesh, or None when it can.

    Partial rows are read by the grouped rate-form route: isotropic ``Elastic`` cards on the
    constant elastic integrator beside PowerLaw and Johnson–Cook cards on the plastic one,
    in small strain or total Lagrangian, on explicit dynamics, quasi-static or implicit
    dynamic analyses. With ``damage.model: gtn`` they are read by the grouped explicit GTN
    route, where classical PowerLaw GTN cards run beside such cards.
    Every consumer of the plastic state must index it by row, which rules out the thermal PDE (its stagger copies the Gauss-point temperature over every element),
    eigenstrains (an Elastic point has no adiabatic temperature row) and the element dump.
    """
    mesh = getattr(config, "mesh", None)
    physics = getattr(config, "physics", None)
    mechanics = getattr(physics, "mechanics", None)
    if mesh is None or mechanics is None or not mechanics.enabled:
        return "mechanics is not active"
    if config.optimization.ti_type != "f64":
        return "partial storage is verified in f64 only"
    if not is_grouped_hexahedral_mesh(mesh):
        return "partial storage is verified on full-integration 3D HEX8 and on 3D HEX20 only"
    if has_cohesive_interface(mesh) or any(card.Cohesive is not None for card in config.materials):
        return "cohesive interfaces are not available on the grouped route"
    if len(domain_mgr.conn_per_type) != 1:
        return "the grouped route binds one element type"
    if len(np.unique(domain_mgr.mat_id_orig)) != len(config.materials):
        return "every configured material must own elements"
    if mechanics.formulation not in ("small_strain", "total_lagrangian"):
        return f"formulation {mechanics.formulation!r} is not implemented"
    if getattr(physics.thermal, "enabled", False):
        return "the thermal PDE reads the Gauss-point temperature of every element"
    if mechanics.eigenstrains:
        return "eigenstrains are not wired for a plastic state stored on part of the mesh"
    if getattr(config.output.element_dump, "enabled", False):
        return "the element dump reads original-order plastic state"
    damage = physics.damage
    gtn_run = bool(getattr(damage, "enabled", False)) and damage.model == "gtn"
    if getattr(damage, "enabled", False) and not gtn_run:
        return "phase-field routes keep their state on every element"
    for card in config.materials:
        if gtn_run and card.GTN is not None:
            # The grouped explicit GTN route checks the GTN cards themselves.
            if card.type != "PowerLawModel" or card.Behaviour is not None:
                return f"material ID {card.id} must be a classical PowerLaw GTN card"
            continue
        if any(
            getattr(card, name) is not None
            for name in ("EOS", "GTN", "PF_model", "HyperElastic", "Behaviour", "Criterion")
        ) or (
            card.orientation is not None or card.yield_scatter_std or card.yield_scatter_halfwidth
        ):
            return (
                f"material ID {card.id} carries an EOS, damage, finite-strain behaviour, "
                "criterion, orientation or yield scatter"
            )
        if getattr(card.Elastic, "model", None) != "isotropic":
            return f"material ID {card.id} needs an isotropic Elastic block"
        if card.type != "Elastic" and card.type not in _PARTIAL_PLASTIC_TYPES:
            return (
                f"material ID {card.id} ({card.type}) is not an Elastic, PowerLawModel or "
                "JohnsonCook card"
            )
    analysis = mechanics.analysis_type
    if gtn_run:
        if analysis not in ("explicit_dynamic", "quasi_static"):
            return "GTN beside other cards runs explicit dynamics or quasi-static steps only"
        return None
    if analysis == "explicit_dynamic":
        return grouped_explicit_rate_form_limitation(config, domain_mgr)
    if analysis not in ("quasi_static", "implicit_dynamic"):
        return f"analysis {analysis!r} has no grouped rate-form route"
    return None


def _supports_grouped_powerlaw_gp_state(config: SimConfig, domain_mgr: Any) -> bool:
    if domain_mgr is None or not getattr(domain_mgr, "_validated", False):
        return False
    mesh = getattr(config, "mesh", None)
    physics = getattr(config, "physics", None)
    mechanics = getattr(physics, "mechanics", None)
    if (
        mesh is None
        or mechanics is None
        or not mechanics.enabled
        or config.optimization.ti_type != "f64"
        or mechanics.formulation != "small_strain"
        or mesh.element_type != "hex8"
        or mesh.dim != 3
        or mesh.integration != "full"
        or has_cohesive_interface(mesh)
        or mesh.hourglass_control != "none"
        or getattr(physics.thermal, "enabled", False)
        or getattr(physics.damage, "enabled", False)
        or getattr(config.output.element_dump, "enabled", False)
    ):
        return False
    if (
        len(domain_mgr.conn_per_type) != 1
        or len(config.materials) < 2
        or len(np.unique(domain_mgr.mat_id_orig)) != len(config.materials)
        or not np.all(domain_mgr.phys_id_orig & PHYS_PLASTIC)
    ):
        return False
    first_elastic = config.materials[0].Elastic
    return all(
        material.type == "PowerLawModel"
        and material.Plastic is not None
        and getattr(material.Elastic, "model", None) == "isotropic"
        and material.Elastic.E == first_elastic.E
        and material.Elastic.nu == first_elastic.nu
        and material.EOS is None
        and material.GTN is None
        and material.PF_model is None
        and material.HyperElastic is None
        and material.Behaviour is None
        and material.Criterion is None
        and material.orientation is None
        and material.yield_scatter_std == material.yield_scatter_halfwidth == 0.0
        for material in config.materials
    )


#: Card types run and checked on the grouped explicit rate-form route. The generated laws
#: reach it only with the parameter sets the schema admits for them.
_VERIFIED_EXPLICIT_RATE_FORM_TYPES = frozenset(
    {"PowerLawModel", "JohnsonCook", "SwiftVoce", "JohnsonCookGenerated", "ZerilliArmstrong"}
)


def grouped_explicit_rate_form_limitation(config: SimConfig, domain_mgr: Any) -> str | None:
    """Return why the grouped explicit rate-form kernels cannot advance ``config``, or None.

    Each plastic owner binds its own EVP block and reports its own return-map flag, so elastic
    moduli, hardening law and kinematics may differ between cards. Elastic cards run the
    constant elastic integrator beside them and are checked by the operator factory with the
    clauses of that integrator, so they are skipped here.
    """
    if domain_mgr is None or not getattr(domain_mgr, "_validated", False):
        return "the material domains are not bound to elements"
    physics, mesh = config.physics, config.mesh
    mechanics = physics.mechanics
    if len(domain_mgr.conn_per_type) != 1:
        return "one constitutive block per material binds one element type"
    if len(np.unique(domain_mgr.mat_id_orig)) != len(config.materials):
        return "every configured material must own elements"
    if config.optimization.ti_type != "f64":
        return "the route is verified in f64 only"
    if not is_grouped_hexahedral_mesh(mesh):
        return "the route is verified on full-integration HEX8 and on HEX20 only"
    if mesh.element_type == "hex20" and any(
        card.type != "Elastic" and card.type not in _PARTIAL_PLASTIC_TYPES
        for card in config.materials
    ):
        return "on HEX20 the route is verified for Elastic, PowerLaw and Johnson–Cook cards only"
    if has_cohesive_interface(mesh) or any(card.Cohesive is not None for card in config.materials):
        return "the grouped operator does not assemble cohesive interface forces"
    if getattr(physics.thermal, "enabled", False):
        return "the thermal PDE is not coupled to grouped explicit mechanics"
    if getattr(physics.damage, "enabled", False):
        return "damage uses the GTN or phase-field routes"
    for card in config.materials:
        if card.type == "Elastic":
            continue
        if card.type not in _VERIFIED_EXPLICIT_RATE_FORM_TYPES or any(
            getattr(card, name) is not None
            for name in ("EOS", "GTN", "PF_model", "HyperElastic", "Behaviour", "Criterion")
        ):
            return (
                f"material ID {card.id} must be a J2 card of type "
                f"{sorted(_VERIFIED_EXPLICIT_RATE_FORM_TYPES)} without "
                "EOS, damage, finite-strain behaviour or a non-J2 criterion"
            )
        if getattr(card.Elastic, "model", None) != "isotropic":
            # The rate-form return map reads the isotropic shear and bulk moduli.
            return (
                f"material ID {card.id}: the explicit return map needs an isotropic Elastic block"
            )
        if card.orientation is not None or card.yield_scatter_std or card.yield_scatter_halfwidth:
            return f"material ID {card.id}: orientation and yield scatter are not verified here"
    bc = config.boundary_conditions
    if any(dbc.field not in ("displacement", "velocity") for dbc in bc.dirichlet):
        # The grouped explicit step applies mechanical constraints only.
        return (
            "only displacement and velocity Dirichlet conditions are applied here; a "
            "temperature or phase_field condition would be ignored"
        )
    if any(dbc.after_ramp != "hold" for dbc in bc.dirichlet):
        return "released and contact constraints are not verified here"
    if mechanics.formulation not in ("small_strain", "total_lagrangian"):
        return f"formulation {mechanics.formulation!r} is not implemented"
    return None


def supports_grouped_explicit_rate_form(config: SimConfig, domain_mgr: Any) -> bool:
    """Whether the explicit grouped kernels can advance every configured domain and load."""
    return grouped_explicit_rate_form_limitation(config, domain_mgr) is None


def _supports_compact_gp_state(config: SimConfig, domain_mgr: Any) -> bool:
    physics = getattr(config, "physics", None)
    analysis = getattr(getattr(physics, "mechanics", None), "analysis_type", None)
    if analysis == "explicit_dynamic":
        return _supports_grouped_powerlaw_gp_state(
            config, domain_mgr
        ) and supports_grouped_explicit_rate_form(config, domain_mgr)
    return (
        analysis in ("quasi_static", "implicit_dynamic")
        and config.solver.time.cutback.enabled
        and _supports_grouped_powerlaw_gp_state(config, domain_mgr)
    )


def allocated_field_names(config: SimConfig) -> tuple[set[str], dict[str, str]]:
    """The registry fields ``FieldAllocator.allocate`` allocates, and its in-place aliases.

    ``aliases`` maps each in-place archive the route drops to the current field it names
    (``FieldSet.aliases``). The material flags are those every archive and rollback set uses
    (``field_registry.config_old_state_pairs``).
    """
    thermal_hyperbolic = (
        config.solver.thermal is not None and config.solver.thermal.type == "implicit_mcv"
    )
    physics_flags = {**field_registry_flags(config), "thermal_hyperbolic": thermal_hyperbolic}
    required = compute_required_fields(
        config.physics, route=allocation_route(config), **physics_flags
    )
    aliases = in_place_aliases(compute_required_fields(config.physics, **physics_flags), required)
    return required, aliases


def _place_gp_fields(fields, descriptors, nelm, ngp, ti_type):
    builder = ti.FieldsBuilder()
    for fd in descriptors:
        fields[fd.name] = _create_bare_field(fd.shape, ti_type)
    builder.dense(ti.ij, (nelm, ngp)).place(*[fields[fd.name] for fd in descriptors])
    return builder.finalize()


class FieldAllocator:
    """Allocate the registry's required fields, grouped by level, with ``ti.FieldsBuilder`` (SoA)."""

    @staticmethod
    def allocate(
        config: SimConfig,
        nelm: int,
        nnodes: int,
        ngp: int,
        nverts: int,
        dim: int = 3,
        ti_type: Any = ti.f64,
        domain_mgr: Any = None,
        mode: str = "global",
        *,
        elements_by_type: dict[int, Any] | None = None,
    ) -> FieldSet:
        """Allocate every field the config requires and return them as a ``FieldSet``.

        ``mode`` is ``"global"``, ``"compact"`` or ``"adaptive"``; the latter two need
        ``domain_mgr`` (``ValueError`` otherwise). ``TypeError`` if ``domain_mgr`` lacks
        the ``DomainManager`` interface (e.g. a raw mesh is passed).
        """
        # Reject raw-mesh objects early rather than failing deep inside FieldsBuilder.
        if domain_mgr is not None:
            required_methods = ("get_domains_with_physics", "build_dof_map")
            missing = [m for m in required_methods if not callable(getattr(domain_mgr, m, None))]
            has_domains_attr = hasattr(domain_mgr, "domains")
            if missing or not has_domains_attr:
                missing_bits: list[str] = []
                if not has_domains_attr:
                    missing_bits.append(".domains")
                missing_bits.extend(missing)
                raise TypeError(
                    "FieldAllocator.allocate: domain_mgr must be a DomainManager "
                    "instance (or DomainManager-shaped object) exposing "
                    ".domains, .get_domains_with_physics(), and .build_dof_map(). "
                    f"Got type {type(domain_mgr).__name__} missing: "
                    f"{missing_bits}. A DomainManager is built via "
                    "mesh.build_domain_manager(mat_id, phys_id); see "
                    "Sim_managers.allocation.mat_phys_id_builder and "
                    "unified_manager.py for the call pattern."
                )

        if mode == "compact" and domain_mgr is None:
            raise ValueError("compact mode requires domain_mgr")

        if mode == "adaptive":
            mode = _select_mode(config, domain_mgr)

        if elements_by_type is not None and (
            mode != "global"
            or domain_mgr is None
            or not domain_mgr._validated
            or elements_by_type.keys() != domain_mgr.conn_per_type.keys()
        ):
            raise ValueError(
                "Per-type allocation requires global fields and validated element types"
            )

        required, aliases = allocated_field_names(config)

        thermal_support = (
            ThermalSupport.from_domains(config, domain_mgr, ti_type)
            if "Temperature" in required and getattr(domain_mgr, "_validated", False) is True
            else None
        )
        from tifem.Sim_managers.config.predicates import uses_partial_spall_history

        phase_support = (
            PhaseFieldSupport.from_domains(domain_mgr, ngp)
            if uses_partial_spall_history(config.physics)
            else None
        )
        phase_nodal: list[FieldDescriptor] = []
        thermal_nodal: list[FieldDescriptor] = []
        global_nodal: list[FieldDescriptor] = []
        global_gp: list[FieldDescriptor] = []
        element_descs: list[FieldDescriptor] = []
        global_scalars: list[FieldDescriptor] = []
        compact_gp: dict[str, list[FieldDescriptor]] = {}
        compact_nodal: dict[str, list[FieldDescriptor]] = {}

        for name in sorted(required):
            fd = FIELD_TYPES[name]
            category = _FIELD_CATEGORY[name]
            compact_key = (category, fd.level)

            if (
                thermal_support is not None
                and category == "thermal"
                and fd.level == FieldLevel.NODAL
            ):
                thermal_nodal.append(fd)
            elif (
                phase_support is not None
                and category == "phase_field"
                and fd.level == FieldLevel.NODAL
            ):
                phase_nodal.append(fd)
            elif phase_support is not None and name in _PHASE_SUPPORT_GP_FIELDS:
                continue
            elif mode == "compact" and compact_key in _COMPACT_RULES:
                scope = _COMPACT_RULES[compact_key]
                if fd.level == FieldLevel.GP:
                    compact_gp.setdefault(scope, []).append(fd)
                else:
                    compact_nodal.setdefault(scope, []).append(fd)
            elif fd.level == FieldLevel.NODAL:
                global_nodal.append(fd)
            elif fd.level == FieldLevel.GP:
                global_gp.append(fd)
            elif fd.level == FieldLevel.ELEMENT:
                element_descs.append(fd)
            elif fd.level == FieldLevel.GLOBAL:
                global_scalars.append(fd)

        fields: dict[str, Any] = {}
        builders: list[Any] = []
        compact_elem_maps: dict[str, Any] = {}
        compact_gp_views: dict[str, CompactGPView] = {}
        compact_dof_maps: dict[str, Any] = {}

        if thermal_support is not None:
            compact_dof_maps["thermal"] = thermal_support.dofs
            builder = ti.FieldsBuilder()
            for fd in thermal_nodal:
                fields[fd.name] = _create_bare_field(fd.shape, ti_type)
            builder.dense(ti.i, thermal_support.dofs.ndof).place(
                *[fields[fd.name] for fd in thermal_nodal]
            )
            builders.append(builder.finalize())

        if phase_support is not None:
            compact_dof_maps["phase_field"] = phase_support.dofs
            builder = ti.FieldsBuilder()
            for fd in phase_nodal:
                fields[fd.name] = _create_bare_field(fd.shape, ti_type)
            builder.dense(ti.i, phase_support.dofs.ndof).place(
                *[fields[fd.name] for fd in phase_nodal]
            )
            # The history and its committed copy live on the supported element rows only.
            history = [name for name in _PHASE_SUPPORT_GP_FIELDS if name in required]
            for name in history:
                fields[name] = ti.field(ti_type)
            builder.dense(ti.ij, (len(phase_support.storage_original_element_ids), ngp)).place(
                *[fields[name] for name in history]
            )
            builders.append(builder.finalize())

        if global_nodal:
            builder = ti.FieldsBuilder()
            for fd in global_nodal:
                fields[fd.name] = _create_bare_field(fd.shape, ti_type)
            builder.dense(ti.i, nnodes).place(*[fields[fd.name] for fd in global_nodal])
            builders.append(builder.finalize())

        element_fields: dict[int, dict[str, Any]] = {}
        if elements_by_type is not None:
            for etype, element in elements_by_type.items():
                count = domain_mgr.conn_per_type[etype].shape[0]
                block = {}
                if global_gp:
                    builders.append(_place_gp_fields(block, global_gp, count, element.nGP, ti_type))
                for fd in element_descs:
                    shape = _resolve_element_shape(fd.name, count, element.nverts, dim, element.nGP)
                    block[fd.name] = ti.field(_resolve_dtype(fd.shape, ti_type), shape=shape)
                for field in block.values():
                    field.fill(0)
                element_fields[etype] = block
        elif global_gp:
            builders.append(_place_gp_fields(fields, global_gp, nelm, ngp, ti_type))

        if uses_grouped_generalized_gtn(config):
            from tifem.Sim_managers.allocation.dof_maps import build_compact_element_map

            if domain_mgr is None or not domain_mgr._validated:
                raise ValueError("Generalized GTN state requires validated owner domains")
            cmap = build_compact_element_map(
                domain_mgr.get_domains_with_physics(PHYS_GTN), nelm, create_ti_field=False
            )
            if cmap.n_compact != nelm:
                raise ValueError(
                    "Grouped generalized GTN requires every bulk element to own a state"
                )
            native = tuple(GENERALIZED_GTN_STATE.values())
            names = tuple(fd.name for fd in native)
            compact_gp_views["generalized_gtn"] = CompactGPView.from_permuted_map(
                names, cmap.global_to_compact, domain_mgr.perm2orig
            )
            builder = ti.FieldsBuilder()
            for fd in native:
                fields[fd.name] = _create_bare_field(fd.shape, ti_type)
            builder.dense(ti.ij, (cmap.n_compact, ngp)).place(*[fields[name] for name in names])
            builders.append(builder.finalize())
            required.update(names)

        scope_elements = {
            fd.name: _SCOPE_ELEMENT_FIELDS[fd.name]
            for fd in element_descs
            if _SCOPE_ELEMENT_FIELDS.get(fd.name) in compact_gp and elements_by_type is None
        }
        for scope, descs in compact_gp.items():
            owners = scope_owner_mask(domain_mgr, scope) if scope in SCOPE_PHYSICS_FLAGS else None
            if owners is not None and owners.any():
                names = tuple(fd.name for fd in descs) + tuple(
                    name for name, owner in scope_elements.items() if owner == scope
                )
                card_ids = np.array([card.id for card in config.materials], dtype=np.int64)
                support = ScopeSupport.from_owners(
                    scope, names, owners, card_ids[domain_mgr.mat_id_orig]
                )
                compact_gp_views[scope] = support
                builder = ti.FieldsBuilder()
                for fd in descs:
                    fields[fd.name] = _create_bare_field(fd.shape, ti_type)
                builder.dense(ti.ij, (support.n_rows, ngp)).place(
                    *[fields[fd.name] for fd in descs]
                )
                builders.append(builder.finalize())
                continue
            if owners is not None:
                for fd in descs:
                    fields[fd.name] = _create_shaped_field(fd.shape, ti_type, (1, ngp))
                continue

            # A manager without per-element physics IDs: rows follow its domain ranges.
            from tifem.Sim_managers.allocation.dof_maps import (
                build_compact_element_map,
            )

            cmap = build_compact_element_map(
                domain_mgr.get_domains_with_physics(_COMPACT_PHYSICS_FLAGS[scope]), nelm
            )
            compact_elem_maps[scope] = cmap

            if cmap.n_compact > 0:
                perm2orig = getattr(domain_mgr, "perm2orig", None)
                if isinstance(perm2orig, np.ndarray):
                    compact_gp_views[scope] = CompactGPView.from_permuted_map(
                        tuple(fd.name for fd in descs), cmap.global_to_compact, perm2orig
                    )
                builder = ti.FieldsBuilder()
                for fd in descs:
                    fields[fd.name] = _create_bare_field(fd.shape, ti_type)
                builder.dense(ti.ij, (cmap.n_compact, ngp)).place(
                    *[fields[fd.name] for fd in descs]
                )
                builders.append(builder.finalize())
            else:
                for fd in descs:
                    fields[fd.name] = _create_shaped_field(fd.shape, ti_type, (1, ngp))

        for scope, descs in compact_nodal.items():
            phys_flag = _COMPACT_PHYSICS_FLAGS[scope]
            dofmap = domain_mgr.build_dof_map(
                scope,
                lambda d, _flag=phys_flag: d.has_physics(_flag),
                create_ti_fields=True,
            )
            compact_dof_maps[scope] = dofmap
            ndof = dofmap.ndof

            size = max(ndof, 1)  # avoid zero-size allocation
            for fd in descs:
                fields[fd.name] = _create_shaped_field(fd.shape, ti_type, (size,))

        for fd in element_descs if elements_by_type is None else ():
            n_rows = (
                len(thermal_support.storage_original_element_ids)
                if thermal_support is not None and fd.name in COMPACT_THERMAL_ELEMENT_FIELDS
                else nelm
            )
            if phase_support is not None and fd.name == "KPF":
                n_rows = len(phase_support.storage_original_element_ids)
            scope_view = compact_gp_views.get(scope_elements.get(fd.name))
            if isinstance(scope_view, ScopeSupport):
                n_rows = scope_view.n_rows
            shape = _resolve_element_shape(fd.name, n_rows, nverts, dim, ngp)
            dtype = _resolve_dtype(fd.shape, ti_type)
            fields[fd.name] = ti.field(dtype, shape=shape)

        for fd in global_scalars:
            dtype = _resolve_dtype(fd.shape, ti_type)
            fields[fd.name] = ti.field(dtype, shape=())

        for f in fields.values():
            f.fill(0)

        # be_t / be_t0 (elastic b-bar) start at I = Voigt [1, 1, 1, 0, 0, 0]; ep_t starts at 0.
        for _be_name in ("be_t", "be_t0"):
            _be = fields.get(_be_name)
            if _be is not None:
                _init_bbar_identity(_be)

        metadata = FieldSetMetadata(
            nelm=nelm,
            nnodes=nnodes,
            ngp=ngp,
            nverts=nverts,
            dim=dim,
            field_names=frozenset(required if elements_by_type is None else fields),
            mode=mode,
        )

        return FieldSet(
            fields=fields,
            metadata=metadata,
            builders=builders,
            compact_elem_maps=compact_elem_maps,
            compact_dof_maps=compact_dof_maps,
            aliases=aliases,
            compact_gp_views=compact_gp_views,
            thermal_support=thermal_support,
            phase_support=phase_support,
            element_fields=element_fields,
            owner_masks=(masks := _scope_owner_masks(domain_mgr, required, elements_by_type)),
            outside_values=_outside_values(config, domain_mgr, masks),
            live_outside=(
                ("El_Temp", "El_Temp0") if getattr(config.physics.thermal, "enabled", False) else ()
            ),
        )


def _outside_values(config: SimConfig, domain_mgr: Any, masks: dict) -> dict[str, np.ndarray]:
    """Per-element values read outside a scope that are not 0.

    An element outside the plastic scope has no adiabatic heating, so its Gauss-point
    temperature is the initial temperature of its card.
    """
    if SCOPE_MASK_NAMES["plasticity"] not in masks:
        return {}
    if getattr(config.physics.thermal, "enabled", False):
        return {}
    from tifem.Sim_managers.config.material_traits import initial_thermal_temperature

    thermal = getattr(config.physics, "thermal", None)
    by_card = np.array(
        [initial_thermal_temperature(card, thermal) for card in config.materials],
        dtype=np.float64,
    )
    values = by_card[domain_mgr.mat_id_orig]
    values.setflags(write=False)
    return {"El_Temp": values, "El_Temp0": values}


def _scope_owner_masks(domain_mgr: Any, required: set[str], elements_by_type: Any) -> dict:
    """Element ownership masks of the allocated scopes that only some elements carry.

    The masks describe the run, not the layout: a global layout also keeps rows for the
    elements outside a scope, and those rows are not state.
    """
    masks: dict[str, np.ndarray] = {}
    if elements_by_type is not None:
        return masks
    for (category, _level), scope in _COMPACT_RULES.items():
        if scope not in SCOPE_MASK_NAMES:
            continue
        if not any(fd.name in required for fd in FIELD_REGISTRY[category]):
            continue
        owners = scope_owner_mask(domain_mgr, scope)
        if owners is not None and owners.any() and not owners.all():
            mask = owners.astype(np.int8)
            mask.setflags(write=False)
            masks[SCOPE_MASK_NAMES[scope]] = mask
    return masks

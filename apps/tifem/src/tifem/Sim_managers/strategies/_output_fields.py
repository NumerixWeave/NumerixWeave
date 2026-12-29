"""Output fields shared by the explicit strategies and the thermo-mechanical stagger.

Every array is read in original mesh order (``mesh_order_numpy``): a field held on compact or
permuted storage (a compact Gauss-point view, a partial thermal or phase-field support) is
mapped back to the original elements and nodes before it is written.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

#: Mechanics state written by the explicit routes, by sim attribute, with its output aliases.
MECHANICS_OUTPUT_NAMES: dict[str, tuple[str, ...]] = {
    "Displacement": ("displacement",),
    "Velocity": ("velocity",),
    "Acceleration": ("acceleration",),
    "Stress": ("stress",),
    "Strain": ("strain",),
    "PEEQ": ("peeq",),
}

#: GTN damage and element-deletion state written by the explicit GTN routes.
GTN_EXPLICIT_OUTPUT_NAMES: tuple[str, ...] = (
    "VolFrc",
    "Frac",
    "Fstar",
    "is_vanished",
    "ramp_counter",
    "Hydro",
    "PEEQ",
)


#: Phase-field drive state, written when allocated (a resolved drive uses it).
PHASE_FIELD_DRIVE_OUTPUT_NAMES: dict[str, tuple[str, ...]] = {
    "W_p_dev": ("w_p_dev",),
    "W_p_vol_tensile": ("w_p_vol_tensile",),
    "psi_vol_eos_full": ("psi_vol_eos_full",),
    "E_int_eos": ("e_int_eos",),
}


#: Every fixed name that some analysis writes. A Law card adds the names of its own state.
KNOWN_OUTPUT_FIELDS: frozenset[str] = frozenset(
    {
        "displacement",
        "velocity",
        "acceleration",
        "stress",
        "strain",
        "peeq",
        "eprate",
        "temperature",
        "temperature_gp",
        "temperature_active",
        "el_temp",
        "phi",
        "phase_field",
        "history",
        "phi_spall",
        "phi_shear",
        "history_spall",
        "history_shear",
        "phase_field_active_node",
        "phase_field_active_gp",
        "w_p_dev",
        "w_p_vol_tensile",
        "psi_vol_eos_full",
        "e_int_eos",
        "eroded",
        "volfrc",
        "frac",
        "fstar",
        "is_vanished",
        "ramp_counter",
        "hydro",
        "snumx",
        "triaxiality",
        "gtn_strength",
        "interface_z",
        "interface_s",
        "interface_traction",
        "interface_body_plus",
        "interface_body_minus",
    }
)


#: Output names whose place is not that of one registry field: ``temperature`` is the nodal
#: ``Temperature`` (one value per row) or the point ``El_Temp`` (a row per element).
_FIXED_LOCATIONS: dict[str, str] = {
    "eroded": "element",
    "temperature_active": "node",
    "phase_field_active_node": "node",
    "phase_field_active_gp": "point",
    "triaxiality": "point",
    "gtn_strength": "point",
    "plastic_state_owner": "element",
    "gtn_state_owner": "element",
}


def _named_locations() -> dict[str, str]:
    """Place of every fixed output name that one registry field gives, by its level."""
    from tifem.Sim_managers.allocation.field_registry import FIELD_TYPES, FieldLevel

    level = {FieldLevel.NODAL: "node", FieldLevel.ELEMENT: "element", FieldLevel.GP: "point"}
    sources = {
        **MECHANICS_OUTPUT_NAMES,
        **PHASE_FIELD_DRIVE_OUTPUT_NAMES,
        **{name: (name.lower(),) for name in GTN_EXPLICIT_OUTPUT_NAMES},
        "EPrate": ("eprate",),
        "El_Temp": ("el_temp",),
        "T_GP": ("temperature_gp",),
        "SNUMX": ("snumx",),
    }
    pairs = [
        *sources.items(),
        # both modes name the same fields, so one dictionary would keep the names of one only
        *phase_field_output_names(False).items(),
        *phase_field_output_names(True).items(),
    ]
    found = {}
    for attr, aliases in pairs:
        descriptor = FIELD_TYPES.get(attr)
        if descriptor is not None and descriptor.level in level:
            found.update(dict.fromkeys(aliases, level[descriptor.level]))
    return {**found, **_FIXED_LOCATIONS}


def _fits(shape: tuple[int, ...], rows: int) -> bool:
    """Whether an array of ``shape`` is one VTK value per row of ``rows`` (scalar, vector,
    Voigt or 3 x 3 tensor), as the converter writes point and cell data."""
    if not shape or shape[0] != rows:
        return False
    rest = tuple(shape[1:])
    if rest[:1] == (1,):
        rest = rest[1:]
    return rest in ((), (1,), (3,), (6,), (9,), (3, 3))


def field_locations(
    fields: Mapping[str, np.ndarray],
    n_nodes: int,
    n_elements: int,
    n_points: int,
    point_fields: Iterable[str] = (),
) -> dict[str, str | None]:
    """Where the values of each field live: ``node``, ``element`` or ``point`` (a row per
    element and integration point), or None when that cannot be told.

    The shape decides when it fits one place only. When it fits several (as many nodes as
    elements, or as many points as tensor components), the name decides: a known output
    name by its registry field, a name of ``point_fields`` (a Law card's state) at the
    points, ``temperature`` by its rank. A field that fits no place gets None as well; the
    converter leaves such a field out in any case.
    """
    named = _named_locations()
    point_fields = frozenset(point_fields)
    found: dict[str, str | None] = {}
    for name, data in fields.items():
        shape = tuple(np.shape(data))
        places = [
            place
            for place, fits in (
                ("node", _fits(shape, n_nodes)),
                ("element", _fits(shape, n_elements)),
                ("point", len(shape) >= 2 and shape[:2] == (n_elements, n_points)),
            )
            if fits
        ]
        if name in point_fields:
            hint = "point"
        elif name == "temperature":
            hint = "node" if len(shape) == 1 else "point"
        else:
            hint = named.get(name)
        if len(places) == 1:
            found[name] = places[0]
        elif hint in places:
            found[name] = hint
        elif set(places) == {"element", "point"} and n_points == 1:
            found[name] = "point"  # one point per element: the two are the same
        else:
            found[name] = None
    return found


def phase_field_output_names(coupled: bool) -> dict[str, tuple[str, ...]]:
    """Phase-field fields and their output aliases, by sim attribute.

    Single mode: ``phi`` / ``phase_field`` and ``history``. Coupled mode (``pf_type:
    coupled``): ``phi_spall``, ``phi_shear``, ``history_spall``, ``history_shear``, with no
    combined alias.
    """
    if coupled:
        return {
            "Phi": ("phi_spall",),
            "Phi_shear": ("phi_shear",),
            "History": ("history_spall",),
            "History_shear": ("history_shear",),
        }
    return {"Phi": ("phi", "phase_field"), "History": ("history",)}


def eroded_output(erosion: Any) -> np.ndarray:
    """Per-element erosion flags of an erosion driver, as ``int8`` in original element order."""
    return erosion.mech.erosion_state().astype(np.int8)


def mesh_order_numpy(sim: Any, name: str) -> np.ndarray | None:
    """``sim.<name>`` as a numpy array in original mesh order, or ``None`` when absent.

    Fields of the simulation's ``FieldSet`` go through ``FieldSet.to_original_numpy``; any
    other array-like field is read as stored.
    """
    from tifem.Sim_managers.allocation.field_allocator import FieldSet

    field = getattr(sim, name, None)
    if not hasattr(field, "to_numpy"):
        return None
    field_set = getattr(sim, "fields", None)
    if isinstance(field_set, FieldSet) and field_set.has_field(name):
        return field_set.to_original_numpy(name)
    return field.to_numpy()

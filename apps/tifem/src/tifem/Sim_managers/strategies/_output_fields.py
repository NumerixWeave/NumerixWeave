"""Output fields shared by the explicit strategies and the thermo-mechanical stagger.

Every array is read in original mesh order (``mesh_order_numpy``): a field held on compact or
permuted storage (a compact Gauss-point view, a partial thermal or phase-field support) is
mapped back to the original elements and nodes before it is written.
"""

from __future__ import annotations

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

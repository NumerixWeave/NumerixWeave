"""GTN output fields shared by the explicit and quasi-static GTN strategies."""

from __future__ import annotations

from typing import Any

import numpy as np


def stress_triaxiality(stress: np.ndarray) -> np.ndarray:
    """Stress triaxiality ``sigma_m / sigma_eq`` per point from Voigt Cauchy stress.

    ``stress[..., 6]`` is in ``tifem.VOIGT_ORDER`` (xx, yy, zz, xy, xz, yz) with
    tensor shear components. ``sigma_m = tr(sigma)/3`` and ``sigma_eq`` is the
    von Mises stress ``sqrt(3/2 s:s)``. A stress-free point gets 0; a purely
    hydrostatic point gets a large but finite value (``sigma_eq`` is floored at
    ``1e-12 * max(|sigma_m|, 1 Pa)``), so the output never trips the NaN guard.
    """
    s = np.asarray(stress, dtype=np.float64)
    sigma_m = (s[..., 0] + s[..., 1] + s[..., 2]) / 3.0
    dev_xx = s[..., 0] - sigma_m
    dev_yy = s[..., 1] - sigma_m
    dev_zz = s[..., 2] - sigma_m
    s_dot_s = (
        dev_xx**2 + dev_yy**2 + dev_zz**2 + 2.0 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2)
    )
    sigma_eq = np.sqrt(1.5 * s_dot_s)
    floor = 1.0e-12 * np.maximum(np.abs(sigma_m), 1.0)
    return sigma_m / np.maximum(sigma_eq, floor)


def stress_nucleation_enabled(config: Any) -> bool:
    """True when any material card enables ``GTN.stress_nucleation``."""
    for material in getattr(config, "materials", ()) or ():
        block = getattr(getattr(material, "GTN", None), "stress_nucleation", None)
        if block is not None and block.enabled:
            return True
    return False


def gtn_history_output_names(config: Any, names: tuple[str, ...]) -> tuple[str, ...]:
    """``names`` plus ``SNUMX`` (the stress-nucleation running maximum) when it is live."""
    return (*names, "SNUMX") if stress_nucleation_enabled(config) else names


def add_gtn_output_fields(sim: Any, fields: dict[str, np.ndarray], names: tuple[str, ...]) -> None:
    """Add the GTN sim fields ``names`` (lower-cased keys, original mesh order) and the derived
    ``triaxiality``."""
    from tifem.Sim_managers.strategies._output_fields import mesh_order_numpy

    for name in names:
        data = mesh_order_numpy(sim, name)
        if data is not None:
            fields[name.lower()] = data
    if "stress" in fields:
        fields["triaxiality"] = stress_triaxiality(fields["stress"])


def gtn_strength(sim: Any, config: Any) -> np.ndarray | None:
    """Remaining share of the matrix strength per point, in original mesh order.

    The factor ``g`` of the law: 1 up to coalescence, then ``1 - e / coalescence_drop_strain``
    with the plastic strain ``e`` since coalescence, down to the rest strength the law keeps
    (1e-5, in single precision 1e-3). None on routes without that strain: the explicit ones, and
    the generalized GTN laws.
    """
    from ticonstit.GTN_Uni import limit_surface_min_strength
    from tifem.Sim_managers.allocation.field_allocator import FieldSet

    field_set = getattr(sim, "fields", None)
    if not isinstance(field_set, FieldSet) or not field_set.has_field("CoalStrain"):
        return None
    strain = field_set.to_original_numpy("CoalStrain")
    by_card = np.array(
        [
            1.0 if material.GTN is None else material.GTN.coalescence_drop_strain
            for material in config.materials
        ]
    )
    drop = by_card[sim.domain_manager.mat_id_orig]
    smallest = limit_surface_min_strength(single=strain.dtype == np.float32)
    return np.maximum(1.0 - strain / drop.reshape(-1, *([1] * (strain.ndim - 1))), smallest)


def add_gtn_strength(sim: Any, config: Any, fields: dict[str, np.ndarray]) -> None:
    """Add ``gtn_strength`` on the routes that have it."""
    strength = gtn_strength(sim, config)
    if strength is not None:
        fields["gtn_strength"] = strength

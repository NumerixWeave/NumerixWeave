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

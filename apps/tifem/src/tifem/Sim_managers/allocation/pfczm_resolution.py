"""Warn when a PF-CZM material's mesh does not resolve its length scale (``h <= b/5``).

The element size is the smallest characteristic length (``V / A_max``, halved on quadratic
elements; the CFL estimate's measure) over the material's elements. A graded mesh can be
coarse where the crack runs while its finest element passes, so the check is necessary, not
sufficient. Element types without a characteristic length (cohesive, wedge) are skipped.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np


def _smallest_lengths_per_material(mesh: Any, mat_id: np.ndarray, n_materials: int) -> np.ndarray:
    """Smallest element characteristic length per material index, ``inf`` where none is known."""
    from tifem.Sim_managers.strategies.explicit_dynamic import (
        GEOMETRIC_LENGTH_NODES,
        _characteristic_lengths,
    )

    smallest = np.full(n_materials, np.inf)
    for et in mesh.el_type_names:
        entry = mesh.El_dict[et]
        connectivity = np.asarray(entry["connectivity"])
        if connectivity.shape[1] not in GEOMETRIC_LENGTH_NODES:
            continue
        lengths = _characteristic_lengths(mesh.XYZnp, connectivity)
        offset = int(entry["global_offset"])
        owners = np.asarray(mat_id[offset : offset + lengths.shape[0]])
        valid = (owners >= 0) & np.isfinite(lengths) & (lengths > 0.0)
        np.minimum.at(smallest, owners[valid], lengths[valid])
    return smallest


def warn_pfczm_resolution(config: Any, mesh: Any, mat_id: np.ndarray) -> None:
    """One :class:`PFCZMLengthScaleWarning` per material whose finest element exceeds ``b/5``."""
    from ticonstit.PFF.normalize_pf_params import (
        PFCZMLengthScaleWarning,
        pfczm_resolution_message,
    )
    from tifem.Sim_managers.config.schema import pfczm_blocks

    blocks = [pfczm_blocks(card) for card in config.materials]
    if not any(blocks):
        return
    smallest = _smallest_lengths_per_material(mesh, mat_id, len(config.materials))
    for index, (card, card_blocks) in enumerate(zip(config.materials, blocks, strict=True)):
        messages = []
        for label, block in card_blocks:
            b_key = "ell" if block.model == "wu_pfczm" else "b"
            message = pfczm_resolution_message(
                f"material id={card.id} {label}",
                b_key=b_key,
                b=float(getattr(block, b_key)),
                h=float(smallest[index]),
                h_text=(
                    "the smallest element size of the material (necessary, not sufficient: a "
                    "graded mesh can be coarse where the crack runs)"
                ),
            )
            if message:
                messages.append(message)
        if messages:
            warnings.warn(" ".join(messages), PFCZMLengthScaleWarning, stacklevel=2)

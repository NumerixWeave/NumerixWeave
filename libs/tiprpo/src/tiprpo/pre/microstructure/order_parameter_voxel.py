"""Reader for continuous order-parameter / concentration ``.npz`` handoff archives.

Entry point: :func:`order_parameter_voxel`, reading files written by
``tipf.Sim_managers.handoff.dump_continuous_handoff``. Fields are spatial-first
(``phis``: ``[nx, ny[, nz], n_phases]``) and returned without any dtype cast.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

_CURRENT_SCHEMA_VERSION: int = 1


def order_parameter_voxel(
    path: str | Path,
    fields: tuple[Literal["phis", "c", "c_i"], ...] = ("phis",),
) -> dict[str, np.ndarray]:
    """Load the requested fields from a continuous-handoff ``.npz``, dtypes preserved.

    Raises:
        ValueError: non-``.npz`` path, missing or unsupported ``schema_version``
            (only 1 is accepted), or a requested field absent from the archive.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"order_parameter_voxel: file not found: {p}")

    if p.suffix.lower() != ".npz":
        raise ValueError(f"order_parameter_voxel expects a .npz path; got: {p}")

    with np.load(p) as archive:
        if "schema_version" not in archive:
            raise ValueError(
                f"schema_version key missing from archive '{p}'. "
                "It may have been written by an older tipf that did not record "
                "schema_version; re-export it with the current handoff dumper. "
                f"Expected schema_version={_CURRENT_SCHEMA_VERSION}."
            )

        raw_version = archive["schema_version"]
        version = int(np.asarray(raw_version).flat[0])

        if version != _CURRENT_SCHEMA_VERSION:
            if version > _CURRENT_SCHEMA_VERSION:
                hint = "The file may have been written by a newer version of tipf."
            elif version < _CURRENT_SCHEMA_VERSION:
                hint = (
                    f"This is an older or invalid schema_version (got {version}, "
                    f"expected schema_version >= 1). Migrate the file or re-export it."
                )
            else:
                hint = ""  # unreachable
            raise ValueError(
                f"Unknown schema_version={version} in '{p}'. "
                f"This reader only supports schema_version={_CURRENT_SCHEMA_VERSION}. "
                f"{hint}".strip()
            )

        result: dict[str, np.ndarray] = {}
        for field_name in fields:
            if field_name not in archive:
                raise ValueError(
                    f"Requested field '{field_name}' not found in archive '{p}'. "
                    f"Available keys: {sorted(archive.keys())}"
                )
            # np.array() materialises the lazy NpzFile entry without casting.
            result[field_name] = np.array(archive[field_name])

    return result


__all__ = ["order_parameter_voxel"]

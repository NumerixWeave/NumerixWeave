"""Write a ``{name: ndarray}`` dict to ``.npz``; the archive keys equal the input names."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class NPZWriter:
    """Stateless ``np.savez_compressed`` wrapper; Taichi fields go through ``.to_numpy()``."""

    @staticmethod
    def write(path: str | Path, fields: dict[str, np.ndarray]) -> Path:
        """Write ``fields`` to ``path`` and return the path with the ``.npz`` suffix numpy adds."""
        path = Path(path)
        materialised: dict[str, np.ndarray] = {}
        for name, value in fields.items():
            if hasattr(value, "to_numpy"):
                materialised[name] = np.asarray(value.to_numpy())
            else:
                materialised[name] = np.asarray(value)
        np.savez_compressed(path, **materialised)
        if path.suffix.lower() != ".npz":
            path = (
                path.with_suffix(path.suffix + ".npz") if path.suffix else path.with_suffix(".npz")
            )
        return path


__all__ = ["NPZWriter"]

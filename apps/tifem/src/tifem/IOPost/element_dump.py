"""Per-step element dump of F, PK2 and C_PK2 (material frame) at chosen steps: ``ElementDumpManager``.

One ``.npy`` per quantity per step plus ``manifest.json``; F, PK2 are (NELM, nGP, 3, 3) and
C_PK2 is (NELM, nGP, 6, 6) tensorial Voigt, all float64. ``load_element_dump`` also
returns PK1 / C_PK1, derived host-side by ``to_PK1`` / ``to_C_PK1``.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import warnings
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import ElementDumpConfig

logger = logging.getLogger(__name__)

#: Allowed names in :attr:`ElementDumpConfig.quantities` (stored on disk).
STORED_QUANTITIES: frozenset[str] = frozenset({"F", "PK2", "C_PK2"})

#: Quantities the loader can synthesize from the stored set.
DERIVED_QUANTITIES: frozenset[str] = frozenset({"PK1", "C_PK1"})

#: Union of names the loader accepts for ``quantities=...``.
LOADER_QUANTITIES: frozenset[str] = STORED_QUANTITIES | DERIVED_QUANTITIES

#: Tensorial Voigt order; shear slots carry the metric factor 2 (diag(1,1,1,2,2,2)).
VOIGT_ORDER: tuple[str, ...] = ("xx", "yy", "zz", "xy", "xz", "yz")

#: Manifest schema version. Bump on any breaking on-disk format change.
MANIFEST_VERSION: int = 1


def _atomic_np_save(path: Path, arr: np.ndarray) -> None:
    """Save via ``<path>.tmp`` + ``os.replace`` so a crash leaves the previous dump intact.

    The temp file is opened by hand because ``np.save(str)`` would append ``.npy`` to it.
    """
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.save(fh, arr, allow_pickle=False)
    os.replace(tmp, path)


def _atomic_json_dump(path: Path, payload: dict) -> None:
    """Atomic JSON dump with stable key ordering for diff-friendliness."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(tmp, path)


# Voigt slot -> (i, j) tensor index pair.
_VOIGT_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 1),
    (2, 2),
    (0, 1),
    (0, 2),
    (1, 2),
)


def _voigt_tensor_from_matrix(C6: np.ndarray) -> np.ndarray:
    """Unflatten a (..., 6, 6) tensorial-Voigt tangent to (..., 3, 3, 3, 3) by index redistribution.

    The shear slots already carry the factor 2, so no rescaling is applied.
    """
    if C6.shape[-2:] != (6, 6):
        raise ValueError(
            f"_voigt_tensor_from_matrix: expected last two axes (6, 6), got {C6.shape[-2:]}"
        )
    shape = (*C6.shape[:-2], 3, 3, 3, 3)
    out = np.zeros(shape, dtype=C6.dtype)
    for A, (i, j) in enumerate(_VOIGT_PAIRS):
        for B, (k, ll) in enumerate(_VOIGT_PAIRS):
            val = C6[..., A, B]
            out[..., i, j, k, ll] = val
            if i != j:
                out[..., j, i, k, ll] = val
            if k != ll:
                out[..., i, j, ll, k] = val
            if i != j and k != ll:
                out[..., j, i, ll, k] = val
    return out


def to_PK1(F: np.ndarray, PK2: np.ndarray) -> np.ndarray:
    r"""First Piola-Kirchhoff stress :math:`P_{iJ} = F_{iK} S_{KJ}`; inputs and output are (..., 3, 3)."""
    if F.shape != PK2.shape or F.shape[-2:] != (3, 3):
        raise ValueError(
            f"to_PK1: F and PK2 must share shape (..., 3, 3); got {F.shape} and {PK2.shape}"
        )
    return np.einsum("...iK,...KJ->...iJ", F, PK2)


def to_C_PK1(
    F: np.ndarray,
    PK2: np.ndarray,
    C_PK2: np.ndarray,
) -> np.ndarray:
    r"""Algorithmic PK1 tangent (..., 3, 3, 3, 3) from F, PK2 and the tensorial-Voigt C_PK2.

    .. math:: \mathcal{A}_{iJkL} = \partial P_{iJ}/\partial F_{kL}
              = \delta_{ik} S_{JL} + F_{iM} F_{kN} C^{PK2}_{MJNL}
    """
    if F.shape[-2:] != (3, 3):
        raise ValueError(f"to_C_PK1: F last two axes must be (3, 3); got {F.shape[-2:]}")
    if PK2.shape != F.shape:
        raise ValueError(
            f"to_C_PK1: PK2 and F must share shape (..., 3, 3); got {PK2.shape} and {F.shape}"
        )
    if C_PK2.shape[-2:] != (6, 6):
        raise ValueError(f"to_C_PK1: C_PK2 last two axes must be (6, 6); got {C_PK2.shape[-2:]}")
    # Geometric term delta_ik S_JL.
    eye3 = np.eye(3, dtype=F.dtype)
    geom = np.einsum("ik,...JL->...iJkL", eye3, PK2)
    C_tensor = _voigt_tensor_from_matrix(C_PK2)
    mat = np.einsum("...iM,...kN,...MJNL->...iJkL", F, F, C_tensor)
    return geom + mat


class ElementDumpManager:
    """Schedules and writes the element dump at explicit steps and/or every N steps.

    The dump root is ``parent_dir / cfg.directory``; the caller collects arrays from the
    integrator when ``should_write(step)`` and calls ``close()`` at the end of the run.
    """

    def __init__(
        self,
        cfg: ElementDumpConfig,
        parent_dir: Path | str,
    ) -> None:
        if not cfg.enabled:
            raise ValueError(
                "ElementDumpManager constructed with a disabled config — "
                "guard at the caller (cfg.output.element_dump.enabled)."
            )
        self._cfg = cfg
        self._quantities: tuple[str, ...] = tuple(cfg.quantities)
        for q in self._quantities:
            if q not in STORED_QUANTITIES:
                raise ValueError(
                    f"ElementDumpManager: quantity {q!r} is not a stored quantity. "
                    f"Allowed: {sorted(STORED_QUANTITIES)}. "
                    "PK1 / C_PK1 are derived by the loader and never stored."
                )
        self._root: Path = Path(parent_dir) / cfg.directory
        self._root.mkdir(parents=True, exist_ok=True)
        self._requested_steps: frozenset[int] = frozenset(cfg.steps)
        self._every: int | None = cfg.every
        self._tangent_kind: str = cfg.tangent_kind
        self._written_steps: set[int] = set()

    @property
    def quantities(self) -> tuple[str, ...]:
        """Names of the quantities this manager writes per step."""
        return self._quantities

    @property
    def root(self) -> Path:
        """Resolved dump root directory."""
        return self._root

    @property
    def requested_steps(self) -> frozenset[int]:
        """Explicit step indices configured for dumping (excludes ``every``)."""
        return self._requested_steps

    @property
    def every(self) -> int | None:
        """Cadence stride if configured, else ``None``."""
        return self._every

    @property
    def tangent_kind(self) -> str:
        """Which tangent variant the integrator was asked to write into ``C_PK2``."""
        return self._tangent_kind

    def _is_scheduled(self, step: int) -> bool:
        """True iff ``step`` is in the explicit list or hits the every-N cadence."""
        if step in self._requested_steps:
            return True
        return self._every is not None and step % self._every == 0

    def should_write(self, step: int) -> bool:
        """True iff ``step`` is scheduled (explicit or cadence) and not yet written."""
        return self._is_scheduled(step) and step not in self._written_steps

    def write_step(
        self,
        step: int,
        *,
        time: float,
        arrays: dict[str, np.ndarray],
        dt: float | None = None,
    ) -> None:
        """Write one scheduled step atomically; ``dt=None`` is stored as NaN in ``meta.npz``.

        Raises:
            ValueError: ``step`` is not on the schedule.
            KeyError: a configured quantity is missing from ``arrays``.
        """
        if not self._is_scheduled(step):
            raise ValueError(
                f"ElementDumpManager.write_step: step={step} is not on the "
                f"configured schedule (explicit steps={sorted(self._requested_steps)}, "
                f"every={self._every})"
            )
        missing = [q for q in self._quantities if q not in arrays]
        if missing:
            raise KeyError(
                f"ElementDumpManager.write_step: missing arrays for {missing}; "
                f"provided keys: {sorted(arrays)}"
            )

        step_dir = self._root / f"step_{step:08d}"
        step_dir.mkdir(parents=True, exist_ok=True)

        shapes: dict[str, list[int]] = {}
        # Unknown extras are dropped; extra stored quantities are written too.
        for name, arr in arrays.items():
            if name not in STORED_QUANTITIES and name not in self._quantities:
                logger.debug(
                    "ElementDumpManager: dropping unknown quantity %r at step %d",
                    name,
                    step,
                )
                continue
            np_arr = np.asarray(arr)
            if np_arr.dtype != np.float64:
                np_arr = np_arr.astype(np.float64, copy=False)
            _atomic_np_save(step_dir / f"{name}.npy", np_arr)
            shapes[name] = list(np_arr.shape)

        meta_path = step_dir / "meta.npz"
        np.savez(
            meta_path,
            step=np.int64(step),
            time=np.float64(time),
            dt=np.float64(np.nan if dt is None else dt),
        )

        self._written_steps.add(step)
        self._update_manifest(shapes=shapes)
        logger.debug(
            "ElementDumpManager wrote step=%d, time=%.6e, quantities=%s",
            step,
            time,
            list(arrays),
        )

    def _update_manifest(self, *, shapes: dict[str, list[int]]) -> None:
        """Rewrite ``manifest.json`` atomically after each dump."""
        payload = {
            "version": MANIFEST_VERSION,
            "schema_uri": f"https://numerixweave/element_dump/v{MANIFEST_VERSION}",
            "steps_requested": sorted(self._requested_steps),
            "every": self._every,
            "tangent_kind": self._tangent_kind,
            "steps_written": sorted(self._written_steps),
            "stored_quantities": list(self._quantities),
            "derived_quantities": {
                "PK1": "F @ PK2",
                "C_PK1": "delta_ik S_JL + F_iM F_kN C_MJNL",
            },
            "shapes": shapes,
            "dtype": "float64",
            "frame": "material",
            "voigt_order": list(VOIGT_ORDER),
            "voigt_metric": "tensorial",
            "step_index_origin": 0,
        }
        _atomic_json_dump(self._root / "manifest.json", payload)

    def close(self) -> None:
        """Warn about explicit configured steps that never fired (the ``every`` cadence is not checked)."""
        missed = sorted(self._requested_steps - self._written_steps)
        if missed:
            warnings.warn(
                f"ElementDumpManager: configured steps {missed} were never reached "
                f"during the run. Dump root: {self._root}",
                RuntimeWarning,
                stacklevel=2,
            )


def _read_manifest(root: Path) -> dict:
    """Read and lightly validate ``manifest.json`` at ``root``."""
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No element_dump manifest at {manifest_path}. "
            "Either no dumps were written or the path is wrong."
        )
    payload = json.loads(manifest_path.read_text())
    v = payload.get("version")
    if v != MANIFEST_VERSION:
        raise ValueError(
            f"element_dump manifest at {manifest_path} has version={v!r}; "
            f"this loader expects version={MANIFEST_VERSION}. Bump the loader "
            "or migrate the dump."
        )
    return payload


def _step_dir_for(root: Path, step: int) -> Path:
    return root / f"step_{step:08d}"


def _available_steps(root: Path) -> list[int]:
    """List on-disk step indices in ascending order (filesystem source of truth)."""
    out: list[int] = []
    for child in root.iterdir():
        name = child.name
        if child.is_dir() and name.startswith("step_"):
            try:
                out.append(int(name.removeprefix("step_")))
            except ValueError:
                continue
    out.sort()
    return out


def _load_stored(step_dir: Path, name: str) -> np.ndarray:
    """Load one stored array; raise a friendly error if missing."""
    p = step_dir / f"{name}.npy"
    if not p.exists():
        raise FileNotFoundError(
            f"element_dump: missing {name}.npy in {step_dir}. "
            "The dump may have been configured with a smaller quantity set."
        )
    return np.load(p, allow_pickle=False)


def load_element_dump(
    path: str | Path,
    *,
    step: int | None = None,
    quantities: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    """Load one dumped step (``step=None``: the latest) as a name -> array dict.

    ``quantities`` may include the derived ``PK1`` / ``C_PK1``; ``None`` returns all stored
    quantities plus both derived ones.
    """
    root = Path(path)
    _read_manifest(root)  # validates the manifest version
    available = _available_steps(root)
    if not available:
        raise FileNotFoundError(f"No step_<N> directories under {root}.")

    if step is None:
        step = available[-1]
    if step not in available:
        raise FileNotFoundError(
            f"element_dump: step={step} not on disk under {root}. Available steps: {available}"
        )
    step_dir = _step_dir_for(root, step)

    if quantities is None:
        want: tuple[str, ...] = tuple(sorted(LOADER_QUANTITIES))
    else:
        want = tuple(quantities)
        bad = [q for q in want if q not in LOADER_QUANTITIES]
        if bad:
            raise ValueError(
                f"load_element_dump: unknown quantity names {bad}. "
                f"Allowed: {sorted(LOADER_QUANTITIES)}."
            )

    needs_F = "F" in want or "PK1" in want or "C_PK1" in want
    needs_PK2 = "PK2" in want or "PK1" in want or "C_PK1" in want
    needs_C2 = "C_PK2" in want or "C_PK1" in want

    cache: dict[str, np.ndarray] = {}
    if needs_F:
        cache["F"] = _load_stored(step_dir, "F")
    if needs_PK2:
        cache["PK2"] = _load_stored(step_dir, "PK2")
    if needs_C2:
        cache["C_PK2"] = _load_stored(step_dir, "C_PK2")

    out: dict[str, np.ndarray] = {}
    for name in want:
        if name in STORED_QUANTITIES:
            out[name] = cache[name]
        elif name == "PK1":
            out["PK1"] = to_PK1(cache["F"], cache["PK2"])
        elif name == "C_PK1":
            out["C_PK1"] = to_C_PK1(cache["F"], cache["PK2"], cache["C_PK2"])
    return out


def iter_dumps(
    path: str | Path,
    *,
    quantities: Iterable[str] | None = None,
) -> Iterator[tuple[int, dict[str, np.ndarray]]]:
    """Yield ``(step, arrays)`` for every dumped step in ascending order."""
    root = Path(path)
    _read_manifest(root)
    for step in _available_steps(root):
        yield step, load_element_dump(root, step=step, quantities=quantities)


def step_metadata(path: str | Path, step: int) -> dict[str, float]:
    """Read the ``meta.npz`` for one step.

    Returns a dict with keys ``step``, ``time``, ``dt`` (``dt`` may be NaN).
    """
    meta_path = _step_dir_for(Path(path), step) / "meta.npz"
    if not meta_path.exists():
        raise FileNotFoundError(meta_path)
    npz = np.load(meta_path, allow_pickle=False)
    return {k: float(npz[k]) if k != "step" else int(npz[k]) for k in npz.files}


def clear_dump_root(path: str | Path) -> None:
    """Remove an existing dump root if present. Used by tests to keep clean."""
    root = Path(path)
    if root.exists():
        shutil.rmtree(root)


__all__ = [
    "DERIVED_QUANTITIES",
    "LOADER_QUANTITIES",
    "MANIFEST_VERSION",
    "STORED_QUANTITIES",
    "VOIGT_ORDER",
    "ElementDumpManager",
    "clear_dump_root",
    "iter_dumps",
    "load_element_dump",
    "step_metadata",
    "to_C_PK1",
    "to_PK1",
]

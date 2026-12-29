"""Summarize the results that one TiFFT run wrote: averages, extremes and elastic moduli.

The reader takes the run folder as the runner leaves it: ``config.yaml`` and the output
directory that it names. It reads the three output layouts (staged ``vti`` chunks, ``npz`` and
``fastdump``) and never loads a whole field when the file can be mapped.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nw_capabilities.contracts import Diagnostic, ResourceFact, ResourceTable, Severity
from nw_capabilities.run_summaries import (
    MAX_STEPS,
    ResultsError,
    RunSummary,
    note,
    number,
    numbers,
    reading,
    spread,
    table,
)
from nw_capabilities.strict_yaml import load_yaml

#: A singular value of the applied strains below this share of the largest one counts as zero.
_RANK_TOLERANCE = 1.0e-9
#: A stiffness explains the steps when its stresses miss the averages by less than this share.
_LINEAR_TOLERANCE = 1.0e-3
_COMPONENTS = ("xx", "yy", "zz", "yz", "zx", "xy")
_INDICES = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))
#: What a linear elastic material card holds.
_ELASTIC_CARD = frozenset({"id", "type", "phase", "Elastic", "orientation"})


@dataclass(frozen=True)
class Snapshot:
    """The fields written at one step. ``read`` returns ``None`` for a field that is absent."""

    step: int
    time: float | None
    read: Callable[[str], np.ndarray | None]


def _mapped(folder: Path, fields: dict[str, Any]) -> Callable[[str], np.ndarray | None]:
    def read(name: str) -> np.ndarray | None:
        if name not in fields:
            return None
        entry = fields[name]
        file = folder / entry.get("file", f"{name}.bin")
        if not file.resolve().is_relative_to(folder.resolve()):
            raise ResultsError("a result file of this run lies outside its folder")
        shape = tuple(int(size) for size in entry["shape"])
        with reading(file):
            return np.memmap(file, dtype=np.dtype(entry["dtype"]), mode="r", shape=shape)

    return read


def _archived(file: Path) -> Callable[[str], np.ndarray | None]:
    def read(name: str) -> np.ndarray | None:
        with reading(file), np.load(file, allow_pickle=False) as archive:
            return np.asarray(archive[name]) if name in archive.files else None

    return read


def _snapshots(output: Path, times: dict[int, float]) -> list[Snapshot]:
    found: dict[int, Snapshot] = {}
    for meta_file in (*output.glob("_chunks/step_*/meta.json"), *output.glob("t*/meta.json")):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("codec"):
            raise ResultsError("the results are compressed; this reader takes raw files only")
        step = int(meta["step"])
        time = meta.get("time")
        found[step] = Snapshot(step, time, _mapped(meta_file.parent, meta["fields"]))
    for file in output.glob("*_t[0-9]*.npz"):
        step = int(file.stem.rpartition("_t")[2])
        found.setdefault(step, Snapshot(step, times.get(step), _archived(file)))
    return [found[step] for step in sorted(found)]


def _slabs(field: np.ndarray) -> Iterator[slice]:
    """Slices along the first axis that hold at most some 100 MB each."""
    per_plane = max(1, field[:1].nbytes)
    step = max(1, 100_000_000 // per_plane)
    for start in range(0, field.shape[0], step):
        yield slice(start, start + step)


def _average(field: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
    """The volume average over the three grid axes, over the voxels of ``where`` if given."""
    total = np.zeros(field.shape[3:], dtype=np.float64)
    count = 0
    for part in _slabs(field):
        values = np.asarray(field[part], dtype=np.float64)
        if where is None:
            total += values.sum(axis=(0, 1, 2))
            count += values.shape[0] * values.shape[1] * values.shape[2]
        else:
            chosen = values[where[part]]
            total += chosen.sum(axis=0)
            count += chosen.shape[0]
    return total / count if count else np.full_like(total, np.nan)


def _range(field: np.ndarray, measure: Callable[[np.ndarray], np.ndarray]) -> tuple[float, float]:
    parts = [measure(np.asarray(field[part], dtype=np.float64)) for part in _slabs(field)]
    return min(float(item.min()) for item in parts), max(float(item.max()) for item in parts)


def von_mises(stress: np.ndarray) -> np.ndarray:
    """The von Mises stress of symmetric 3x3 stresses along the last two axes."""
    mean = np.trace(stress, axis1=-2, axis2=-1)[..., None, None] / 3.0
    deviator = stress - mean * np.eye(3)
    return np.sqrt(1.5 * np.einsum("...ij,...ij->...", deviator, deviator))


def _six(tensor: np.ndarray) -> np.ndarray:
    return np.array([0.5 * (tensor[i, j] + tensor[j, i]) for i, j in _INDICES])


def effective_stiffness(strains: np.ndarray, stresses: np.ndarray) -> dict[str, Any]:
    """Fit ``stress = C strain`` to the averages of several steps.

    ``strains`` and ``stresses`` have one row per step in the order xx, yy, zz, yz, zx, xy, with
    tensor shear strains. ``C`` is for engineering shear strains. A column of ``C`` is known when
    the steps load its strain component independently of the others; an unknown one is ``None``.
    """
    engineering = strains * np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    left, values, right = np.linalg.svd(engineering, full_matrices=False)
    kept = values > _RANK_TOLERANCE * max(values.max(initial=0.0), np.finfo(float).tiny)
    left, values, right = left[:, kept], values[kept], right[kept]
    fitted = (stresses.T @ left / values) @ right
    known = np.linalg.norm(np.eye(6) - right.T @ right, axis=0) < 1.0e-6
    scale = float(np.abs(stresses).max(initial=0.0))
    misfit = float(np.abs(stresses - engineering @ fitted.T).max(initial=0.0))
    return {
        "stiffness": [
            [float(fitted[i, j]) if known[j] else None for j in range(6)] for i in range(6)
        ],
        "relative_misfit": misfit / scale if scale > 0.0 else 0.0,
        "complete": bool(known.all()),
    }


def engineering_constants(stiffness: np.ndarray) -> dict[str, float]:
    """Moduli and Poisson ratios along the grid axes from a full 6x6 stiffness."""
    compliance = np.linalg.inv(0.5 * (stiffness + stiffness.T))
    young = {axis: 1.0 / compliance[i, i] for i, axis in enumerate("xyz")}
    return {
        **{f"E_{axis}": float(value) for axis, value in young.items()},
        "G_yz": float(1.0 / compliance[3, 3]),
        "G_zx": float(1.0 / compliance[4, 4]),
        "G_xy": float(1.0 / compliance[5, 5]),
        "nu_xy": float(-compliance[1, 0] * young["x"]),
        "nu_xz": float(-compliance[2, 0] * young["x"]),
        "nu_yz": float(-compliance[2, 1] * young["y"]),
    }


def _is_linear_elastic(config: dict[str, Any]) -> bool:
    physics = config.get("physics") or {}
    mechanics = physics.get("mechanics") or {}
    damage = physics.get("damage") or {}
    return (
        mechanics.get("formulation", "small_strain") == "small_strain"
        and not damage.get("enabled", False)
        and not config.get("composite_boxel")
        and all(
            {name for name, value in card.items() if value is not None} <= _ELASTIC_CARD
            and card.get("Elastic")
            for card in config.get("materials") or ()
        )
    )


def _moduli(
    strains: np.ndarray, stresses: np.ndarray
) -> tuple[dict[str, Any], list[ResourceTable], list[Diagnostic]]:
    fit = effective_stiffness(strains, stresses)
    if fit["relative_misfit"] > _LINEAR_TOLERANCE:
        text = (
            "No single stiffness explains all steps: the best one misses the average stresses by "
            f"{fit['relative_misfit']:.1%}. No moduli are reported."
        )
        return {}, [], [note("tifft", "not_linear", Severity.WARNING, text)]
    rows = fit["stiffness"]
    if all(value is None for value in rows[0]):
        return {}, [], []
    scale = max(abs(value) for row in rows for value in row if value is not None)
    rows = [[None if value is None else number(value, scale) for value in row] for row in rows]
    tables = [
        table(
            title="Effective stiffness: average stress per average engineering strain",
            labels=("stress", *_COMPONENTS),
            rows=tuple((name, *row) for name, row in zip(_COMPONENTS, rows, strict=True)),
        )
    ]
    if not fit["complete"]:
        missing = [name for name, value in zip(_COMPONENTS, rows[0], strict=True) if value is None]
        text = (
            f"The steps do not load strain {', '.join(missing)} on its own, so those columns "
            "and Young's moduli are unknown. Six steps, each with one strain component, give "
            "all of them in one run."
        )
        return fit, tables, [note("tifft", "stiffness_incomplete", Severity.INFO, text)]
    stiffness = np.array(fit["stiffness"], dtype=np.float64)
    asymmetry = float(np.abs(stiffness - stiffness.T).max() / np.abs(stiffness).max())
    notes = []
    if asymmetry > _LINEAR_TOLERANCE:
        text = f"The effective stiffness is not symmetric: its entries differ by {asymmetry:.1%}."
        notes.append(note("tifft", "not_symmetric", Severity.WARNING, text))
    constants = engineering_constants(stiffness)
    tables.append(
        table(
            title="Effective elastic constants along the grid axes",
            labels=("constant", "value"),
            rows=tuple((name, number(value, 1.0e-3)) for name, value in constants.items()),
        )
    )
    return {**fit, "constants": constants, "relative_asymmetry": asymmetry}, tables, notes


def _phase_rows(last: Snapshot, strain: str, stress: str) -> list[tuple[Any, ...]]:
    phases = last.read("phase_indicator")
    strain_field, stress_field = last.read(strain), last.read(stress)
    if phases is None or stress_field is None:
        return []
    phases = np.asarray(phases)
    rows = []
    for phase, count in zip(*np.unique(phases, return_counts=True), strict=True):
        where = phases == phase
        shown = _six(_average(stress_field, where))
        given = [np.nan] * 6 if strain_field is None else _six(_average(strain_field, where))
        rows.append(
            (int(phase), int(count) / phases.size, *_flat_numbers(shown), *_flat_numbers(given))
        )
    return rows


def _extremes(last: Snapshot, stress: str) -> list[tuple[Any, ...]]:
    rows = []
    field = last.read(stress)
    if field is not None and stress == "stress":
        low, high = _range(field, von_mises)
        mean = sum(
            float(von_mises(np.asarray(field[part], dtype=np.float64)).sum())
            for part in _slabs(field)
        ) / np.prod(field.shape[:3])
        rows.append(("von Mises stress", number(low), number(mean), number(high)))
    for name in ("damage", "peeq"):
        field = last.read(name)
        if field is not None:
            low, high = _range(field, lambda values: values)
            rows.append((name, number(low), number(_average(field)), number(high)))
    return rows


def summarize_run(run_folder: Path) -> RunSummary:
    """Read the results below ``run_folder``. Raises :class:`ResultsError` when there are none."""
    config_file = run_folder / "config.yaml"
    if not config_file.is_file():
        raise ResultsError("the folder has no config.yaml, so it is not a run folder")
    config = load_yaml(config_file.read_text(encoding="utf-8"))
    output = (run_folder / str((config.get("output") or {}).get("directory", "results"))).resolve()
    if not output.is_relative_to(run_folder.resolve()):
        raise ResultsError("the output directory of this run lies outside its folder")
    manifest_file = output / "manifest.json"
    manifest = json.loads(manifest_file.read_text("utf-8")) if manifest_file.is_file() else None
    steps = (manifest or {}).get("steps", [])
    snapshots = _snapshots(output, {int(item["step"]): float(item["time"]) for item in steps})
    if not snapshots:
        raise ResultsError("the run has written no output step")

    finite = (config.get("physics") or {}).get("mechanics", {}).get(
        "formulation"
    ) == "finite_strain"
    strain, stress = ("F", "P") if finite else ("strain", "stress")
    used = spread(snapshots, MAX_STEPS)
    notes = _run_notes(manifest, steps, len(used), len(snapshots), stress in config_fields(config))
    averages = [
        (item, _maybe_average(item.read(strain)), _maybe_average(item.read(stress)))
        for item in used
    ]
    last = used[-1]
    tables = [_average_table(averages, strain, stress)]
    stiffness: dict[str, Any] = {}
    read = [item for pair in averages for item in pair[1:] if item is not None]
    if any(not np.isfinite(item).all() for item in read):
        text = "The results hold NaN or infinite values. The solve failed, whatever else is shown."
        notes.append(note("tifft", "not_finite", Severity.WARNING, text))
    elif _is_linear_elastic(config) and len(read) == 2 * len(averages):
        stiffness, moduli, more = _moduli(
            np.array([_six(e) for _, e, _ in averages]), np.array([_six(s) for _, _, s in averages])
        )
        tables[:0] = reversed(moduli)
        notes.extend(more)
    phase_rows = [] if finite else _phase_rows(last, strain, stress)
    if phase_rows:
        tables.append(
            table(
                title=f"Averages by phase at step {last.step}",
                labels=(
                    "phase",
                    "volume fraction",
                    *(f"stress {name}" for name in _COMPONENTS),
                    *(f"strain {name}" for name in _COMPONENTS),
                ),
                rows=tuple(phase_rows),
            )
        )
    extremes = _extremes(last, stress)
    if extremes:
        tables.append(
            table(
                title=f"Lowest, average and highest value at step {last.step}",
                labels=("field", "lowest", "average", "highest"),
                rows=tuple(extremes),
            )
        )
    dims = (config.get("grid") or {}).get("dims", [])
    facts = (
        ResourceFact(label="Case", value=str(config.get("name", ""))),
        ResourceFact(label="Grid", value=" × ".join(str(size) for size in dims)),
        ResourceFact(label="Steps written", value=len(snapshots)),
        ResourceFact(label="Finished", value=manifest is not None),
        ResourceFact(
            label="Converged", value=bool(steps) and all(item["mech_converged"] for item in steps)
        ),
        ResourceFact(label="Units", value="those of the case; the results carry none"),
    )
    return RunSummary(
        facts=facts,
        tables=tuple(tables),
        diagnostics=tuple(notes),
        output={
            "steps": [item.step for item in used],
            "finished": manifest is not None,
            "converged": facts[4].value,
            "effective_stiffness": stiffness or None,
        },
    )


def config_fields(config: dict[str, Any]) -> tuple[str, ...]:
    return tuple((config.get("output") or {}).get("fields") or ())


def _flat_numbers(values: Any) -> list[float | None]:
    return numbers(np.asarray(values, dtype=np.float64).reshape(-1))


def _maybe_average(field: np.ndarray | None) -> np.ndarray | None:
    return None if field is None else _average(field)


def _average_table(averages: list[Any], strain: str, stress: str) -> ResourceTable:
    if stress == "P":
        names = [f"{i}{j}" for i in "xyz" for j in "xyz"]

        def flat(value: np.ndarray | None) -> list[Any]:
            return [None] * 9 if value is None else _flat_numbers(value)

    else:
        names = list(_COMPONENTS)

        def flat(value: np.ndarray | None) -> list[Any]:
            return [None] * 6 if value is None else _flat_numbers(_six(value))

    return table(
        title="Volume averages of the cell at every step"
        + ("" if stress == "P" else " (tensor shear strains)"),
        labels=(
            "step",
            "time",
            *(f"{strain} {name}" for name in names),
            *(f"{stress} {name}" for name in names),
        ),
        rows=tuple((item.step, item.time, *flat(e), *flat(s)) for item, e, s in averages),
    )


def _run_notes(
    manifest: dict[str, Any] | None, steps: list[Any], used: int, written: int, has_stress: bool
) -> list[Diagnostic]:
    notes = []
    if manifest is None:
        text = "The run did not finish, or is still going. These are the steps written so far."
        notes.append(note("tifft", "unfinished", Severity.WARNING, text))
    failed = [str(item["step"]) for item in steps if not item["mech_converged"]]
    if failed:
        text = f"The solver did not converge at step {', '.join(failed[:20])}. Do not use them."
        notes.append(note("tifft", "not_converged", Severity.WARNING, text))
    if used < written:
        text = f"{used} of {written} written steps were read, evenly spread."
        notes.append(note("tifft", "steps_skipped", Severity.INFO, text))
    if not has_stress:
        text = "The case does not write its stress. Add it to output.fields for averages."
        notes.append(note("tifft", "no_stress", Severity.INFO, text))
    return notes


__all__ = [
    "MAX_STEPS",
    "ResultsError",
    "RunSummary",
    "effective_stiffness",
    "engineering_constants",
    "summarize_run",
    "von_mises",
]

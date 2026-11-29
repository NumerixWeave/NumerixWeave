"""Four-phase pairwise composite-boxel bundle assembler.

Entry point: :func:`assemble_composite_boxel_bundle`. Classification uses fine
labels and integer counts, never pair HDF5 ``vol_frac``. Labels and outputs are
xyz grids; pair HDF5 files are z-y-x.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tiprpo.pre.microstructure.schema import (
    CompositeBoxelBundleParams,
    MicrostructureConfig,
)

# Frozen runtime IDs: unordered pair (i, j) -> runtime phase 4 + pair index.
UNORDERED_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 3),
)
PAIR_RUNTIME: dict[tuple[int, int], int] = {pair: 4 + i for i, pair in enumerate(UNORDERED_PAIRS)}
PAIR_CODE: dict[tuple[int, int], int] = {pair: i for i, pair in enumerate(UNORDERED_PAIRS)}
PAIR_CODE_NONE = 255
MULTIPHASE_RUNTIME = 10
KIND_PURE = 0
KIND_PAIR = 1
KIND_MULTIPHASE = 2

SCHEMA_VERSION = "1"
AXIS_CONVERSION_NOTE = (
    "writer spatial order is z,y,x; runtime order is x,y,z; "
    "arr_xyz = arr_zyx.transpose(2, 1, 0); "
    "normal_xyz_grid = normal_zyx.transpose(2, 1, 0, 3) "
    "(last axis already x,y,z)"
)

_REQUIRED_H5 = (
    "combi/vol_frac",
    "combi/normal",
    "combi/combimat",
)


class BundleAssemblyError(ValueError):
    """Semantic failure of pair-bundle assembly."""


@dataclass(frozen=True)
class _PairFields:
    plus_phase: int
    minus_phase: int
    path: Path
    sha256: str
    vol_frac_xyz: np.ndarray
    normal_xyz: np.ndarray
    combimat_xyz: np.ndarray


@dataclass
class CompositeBoxelBundle:
    """In-memory validated coarse bundle (xyz grids) plus audit."""

    runtime_material_id: np.ndarray
    physical_phase_fractions: np.ndarray
    kind: np.ndarray
    pair_code: np.ndarray
    c_plus: np.ndarray
    normal_xyz: np.ndarray
    phase_counts: np.ndarray
    fine_shape_xyz: tuple[int, int, int]
    coarse_shape_xyz: tuple[int, int, int]
    block_shape: tuple[int, int, int]
    audit: dict[str, Any] = field(default_factory=dict)


def _require_h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "composite_boxel_bundle requires h5py to read/write pair and "
            "validated-bundle HDF5 files. Install h5py in the environment "
            "(it is not a tiprpo runtime dependency)."
        ) from exc
    return h5py


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(path: Path, base: Path | None) -> Path:
    if path.is_absolute():
        return path
    root = base if base is not None else Path.cwd()
    return (root / path).resolve()


def _resolve_params(
    params: CompositeBoxelBundleParams,
    config_dir: Path | None,
) -> CompositeBoxelBundleParams:
    labels = params.fine_phase_labels.model_copy(
        update={"path": _resolve(params.fine_phase_labels.path, config_dir)}
    )
    pairs = [
        entry.model_copy(update={"path": _resolve(entry.path, config_dir)})
        for entry in params.pair_results
    ]
    write_path = (
        _resolve(params.write_validated_bundle, config_dir)
        if params.write_validated_bundle is not None
        else None
    )
    return params.model_copy(
        update={
            "fine_phase_labels": labels,
            "pair_results": pairs,
            "write_validated_bundle": write_path,
        }
    )


def _unordered(plus: int, minus: int) -> tuple[int, int]:
    return (plus, minus) if plus < minus else (minus, plus)


def _pair_key_str(pair: tuple[int, int]) -> str:
    return f"{pair[0]}_{pair[1]}"


def _load_labels(path: Path, dataset: str) -> np.ndarray:
    if not path.is_file():
        raise BundleAssemblyError(f"fine_phase_labels path not found: {path}")
    with np.load(path) as archive:
        if dataset not in archive.files:
            raise BundleAssemblyError(
                f"fine_phase_labels dataset {dataset!r} missing from {path}; "
                f"available: {list(archive.files)}"
            )
        labels = np.asarray(archive[dataset])
    if labels.ndim != 3:
        raise BundleAssemblyError(
            f"fine labels must be 3-D xyz, got shape {labels.shape} from {path}"
        )
    return labels


def _coarse_counts(
    labels: np.ndarray,
    block_shape: tuple[int, int, int],
) -> np.ndarray:
    nx, ny, nz = (int(labels.shape[0]), int(labels.shape[1]), int(labels.shape[2]))
    bx, by, bz = block_shape
    if nx % bx or ny % by or nz % bz:
        raise BundleAssemblyError(
            f"fine shape {(nx, ny, nz)} is not divisible by block_shape {block_shape}"
        )
    nxc, nyc, nzc = nx // bx, ny // by, nz // bz
    blocks = labels.reshape(nxc, bx, nyc, by, nzc, bz)
    counts = np.empty((nxc, nyc, nzc, 4), dtype=np.int64)
    for phase in range(4):
        counts[..., phase] = np.sum(blocks == phase, axis=(1, 3, 5), dtype=np.int64)
    return counts


def _load_pair_hdf5(
    path: Path,
    *,
    plus_phase: int,
    minus_phase: int,
    coarse_shape_xyz: tuple[int, int, int],
) -> _PairFields:
    h5py = _require_h5py()
    if not path.is_file():
        raise BundleAssemblyError(f"pair HDF5 not found: {path}")
    with h5py.File(path, "r") as hdf:
        missing = [key for key in _REQUIRED_H5 if key not in hdf]
        if missing:
            raise BundleAssemblyError(f"{path} missing datasets {missing}")
        vol_frac_zyx = np.asarray(hdf["combi/vol_frac"][...], dtype=np.float64)
        normal_zyx = np.asarray(hdf["combi/normal"][...], dtype=np.float64)
        combimat_zyx = np.asarray(hdf["combi/combimat"][...], dtype=np.uint8)

    nx, ny, nz = coarse_shape_xyz
    expected_zyx = (nz, ny, nx)
    if vol_frac_zyx.shape != expected_zyx:
        raise BundleAssemblyError(
            f"{path} combi/vol_frac shape {vol_frac_zyx.shape} != writer zyx {expected_zyx}"
        )
    if normal_zyx.shape != (*expected_zyx, 3):
        raise BundleAssemblyError(
            f"{path} combi/normal shape {normal_zyx.shape} != {(*expected_zyx, 3)}"
        )
    if combimat_zyx.shape != expected_zyx:
        raise BundleAssemblyError(
            f"{path} combi/combimat shape {combimat_zyx.shape} != {expected_zyx}"
        )

    return _PairFields(
        plus_phase=plus_phase,
        minus_phase=minus_phase,
        path=path,
        sha256=_sha256_file(path),
        vol_frac_xyz=np.ascontiguousarray(vol_frac_zyx.transpose(2, 1, 0)),
        normal_xyz=np.ascontiguousarray(normal_zyx.transpose(2, 1, 0, 3)),
        combimat_xyz=np.ascontiguousarray(combimat_zyx.transpose(2, 1, 0)),
    )


def _first_true_index(mask: np.ndarray) -> tuple[int, int, int]:
    coords = np.argwhere(mask)
    return int(coords[0, 0]), int(coords[0, 1]), int(coords[0, 2])


def _validate_pair_boxels(
    *,
    fields: _PairFields,
    mask: np.ndarray,
    counts: np.ndarray,
    n_block: int,
    pair_fraction_tol: float,
    normal_norm_tol: float,
    invalid_pair_policy: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return (accepted_mask, c_plus, unit_normals, pair_stats)."""
    plus = fields.plus_phase
    minus = fields.minus_phase
    c_plus_exact = counts[..., plus].astype(np.float64) / float(n_block)
    c_minus_exact = counts[..., minus].astype(np.float64) / float(n_block)
    denom = c_plus_exact + c_minus_exact
    c_pair_plus = np.zeros_like(c_plus_exact)
    np.divide(c_plus_exact, denom, out=c_pair_plus, where=denom > 0.0)

    vf = fields.vol_frac_xyz
    mismatch = np.abs(vf - c_pair_plus)
    fraction_bad = mask & (mismatch > pair_fraction_tol)
    combimat_bad = mask & (fields.combimat_xyz != 2)

    norms = np.linalg.norm(fields.normal_xyz, axis=-1)
    finite = np.isfinite(fields.normal_xyz).all(axis=-1)
    zero_n = (~finite) | (norms <= normal_norm_tol)
    gross_n = finite & (norms > normal_norm_tol) & (np.abs(norms - 1.0) > normal_norm_tol)
    normal_bad = mask & (zero_n | gross_n)

    invalid = fraction_bad | combimat_bad | normal_bad
    accepted = mask & ~invalid

    if np.any(invalid) and invalid_pair_policy == "error":
        cx, cy, cz = _first_true_index(invalid)
        reasons: list[str] = []
        if fraction_bad[cx, cy, cz]:
            reasons.append(
                f"|vol_frac={vf[cx, cy, cz]!r} - c_plus={c_pair_plus[cx, cy, cz]!r}| "
                f"> pair_fraction_tol={pair_fraction_tol}"
            )
        if combimat_bad[cx, cy, cz]:
            reasons.append(f"combimat={int(fields.combimat_xyz[cx, cy, cz])} != 2")
        if normal_bad[cx, cy, cz]:
            reasons.append(
                f"normal={fields.normal_xyz[cx, cy, cz].tolist()} "
                f"norm={float(norms[cx, cy, cz])!r} (tol={normal_norm_tol})"
            )
        raise BundleAssemblyError(
            f"invalid pair {{{plus}, {minus}}} at coarse xyz ({cx}, {cy}, {cz}): "
            + "; ".join(reasons)
        )

    unit = np.zeros_like(fields.normal_xyz)
    if np.any(accepted):
        n_acc = fields.normal_xyz[accepted]
        nrm = np.linalg.norm(n_acc, axis=-1, keepdims=True)
        unit[accepted] = n_acc / nrm

    pair_stats = {
        "n_mask": int(mask.sum()),
        "n_accepted": int(accepted.sum()),
        "n_invalid": int(invalid.sum()),
        "max_mismatch": float(mismatch[mask].max()) if np.any(mask) else 0.0,
        "c_plus_min": float(c_pair_plus[accepted].min()) if np.any(accepted) else None,
        "c_plus_max": float(c_pair_plus[accepted].max()) if np.any(accepted) else None,
        "norm_min": float(norms[mask].min()) if np.any(mask) else None,
        "norm_max": float(norms[mask].max()) if np.any(mask) else None,
        "norm_mean": float(norms[mask].mean()) if np.any(mask) else None,
        "n_repaired": int(np.count_nonzero(accepted & (np.abs(norms - 1.0) > 0.0))),
        "c_plus": c_pair_plus,
        "invalid": invalid,
    }
    return accepted, c_pair_plus, unit, pair_stats


def write_validated_bundle(
    path: Path,
    bundle: CompositeBoxelBundle,
    *,
    params: CompositeBoxelBundleParams,
    pair_fields: dict[tuple[int, int], _PairFields],
    labels_path: Path,
    labels_sha256: str,
) -> None:
    """Write the bundle HDF5 datasets (xyz coarse grids) and source attributes."""
    h5py = _require_h5py()
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hdf:
        schema = hdf.create_group("schema")
        schema.create_dataset(
            "version",
            data=SCHEMA_VERSION,
            dtype=h5py.string_dtype(encoding="utf-8"),
        )

        coarse = hdf.create_group("coarse")
        coarse.create_dataset(
            "runtime_material_id",
            data=np.ascontiguousarray(bundle.runtime_material_id, dtype=np.int32),
        )
        coarse.create_dataset(
            "physical_phase_fractions",
            data=np.ascontiguousarray(bundle.physical_phase_fractions, dtype=np.float64),
        )
        coarse.create_dataset(
            "kind",
            data=np.ascontiguousarray(bundle.kind, dtype=np.uint8),
        )
        coarse.create_dataset(
            "pair_code",
            data=np.ascontiguousarray(bundle.pair_code, dtype=np.uint8),
        )
        coarse.create_dataset(
            "c_plus",
            data=np.ascontiguousarray(bundle.c_plus, dtype=np.float64),
        )
        coarse.create_dataset(
            "normal_xyz",
            data=np.ascontiguousarray(bundle.normal_xyz, dtype=np.float64),
        )

        diagnostics = hdf.create_group("diagnostics")
        audit = bundle.audit
        diagnostics.create_dataset("count_pure", data=np.int64(audit["count_pure"]))
        diagnostics.create_dataset("count_pair", data=np.int64(audit["count_pair"]))
        diagnostics.create_dataset("count_multiphase", data=np.int64(audit["count_multiphase"]))
        diagnostics.create_dataset(
            "count_invalid_pair_fallback",
            data=np.int64(audit["count_invalid_pair_fallback"]),
        )

        hdf.attrs["axis_conversion"] = AXIS_CONVERSION_NOTE
        hdf.attrs["fine_shape_xyz"] = np.asarray(bundle.fine_shape_xyz, dtype=np.int64)
        hdf.attrs["coarse_shape_xyz"] = np.asarray(bundle.coarse_shape_xyz, dtype=np.int64)
        hdf.attrs["block_shape_xyz"] = np.asarray(bundle.block_shape, dtype=np.int64)
        hdf.attrs["labels_path"] = str(labels_path)
        hdf.attrs["labels_sha256"] = labels_sha256
        hdf.attrs["labels_dataset"] = params.fine_phase_labels.dataset
        hdf.attrs["labels_axis_order"] = params.fine_phase_labels.axis_order
        hdf.attrs["invalid_pair_policy"] = params.invalid_pair_policy
        hdf.attrs["multiphase_policy"] = params.multiphase_policy

        sources = hdf.create_group("sources")
        for pair, fields in pair_fields.items():
            name = f"pair_{_pair_key_str(pair)}"
            grp = sources.create_group(name)
            grp.attrs["plus_phase"] = np.int32(fields.plus_phase)
            grp.attrs["minus_phase"] = np.int32(fields.minus_phase)
            grp.attrs["path"] = str(fields.path)
            grp.attrs["sha256"] = fields.sha256


def assemble_composite_boxel_bundle(
    params: CompositeBoxelBundleParams,
    *,
    config_dir: Path | None = None,
) -> CompositeBoxelBundle:
    """Assemble a validated four-phase pairwise bundle from labels + pair files."""
    params = _resolve_params(params, config_dir)
    labels_path = params.fine_phase_labels.path
    labels = _load_labels(labels_path, params.fine_phase_labels.dataset)
    labels_sha256 = _sha256_file(labels_path)

    counts = _coarse_counts(labels, params.block_shape)
    n_block = int(np.prod(params.block_shape))
    if np.any(counts.sum(axis=-1) != n_block):
        raise BundleAssemblyError(
            "fine labels contain values outside phase_ids {0,1,2,3}, or a coarse boxel is empty"
        )

    fractions = counts.astype(np.float64) / float(n_block)
    frac_err = np.abs(fractions.sum(axis=-1) - 1.0)
    if np.any(frac_err > params.phase_fraction_tol):
        cx, cy, cz = _first_true_index(frac_err > params.phase_fraction_tol)
        raise BundleAssemblyError(
            f"sum_p c_p != 1 at coarse xyz ({cx}, {cy}, {cz}): "
            f"{float(fractions[cx, cy, cz].sum())!r} "
            f"(phase_fraction_tol={params.phase_fraction_tol})"
        )

    n_active = (counts > 0).sum(axis=-1)

    coarse_shape = tuple(int(s) for s in counts.shape[:3])
    runtime = np.zeros(coarse_shape, dtype=np.int32)
    kind = np.zeros(coarse_shape, dtype=np.uint8)
    pair_code = np.full(coarse_shape, PAIR_CODE_NONE, dtype=np.uint8)
    c_plus = np.zeros(coarse_shape, dtype=np.float64)
    normal_xyz = np.zeros((*coarse_shape, 3), dtype=np.float64)

    pure = n_active == 1
    kind[pure] = KIND_PURE
    runtime[pure] = np.argmax(counts, axis=-1)[pure]

    multi = n_active >= 3
    kind[multi] = KIND_MULTIPHASE
    runtime[multi] = MULTIPHASE_RUNTIME

    listed: dict[tuple[int, int], Any] = {}
    for entry in params.pair_results:
        key = _unordered(entry.plus_phase, entry.minus_phase)
        listed[key] = entry

    occurring: dict[tuple[int, int], np.ndarray] = {}
    for pair in UNORDERED_PAIRS:
        i, j = pair
        mask = (n_active == 2) & (counts[..., i] > 0) & (counts[..., j] > 0)
        if np.any(mask):
            occurring[pair] = mask

    missing = [pair for pair in occurring if pair not in listed]
    if missing:
        raise BundleAssemblyError(
            "occurring pair(s) have no pair_results entry: "
            + ", ".join(f"{{{i}, {j}}}" for i, j in missing)
        )

    pair_fields: dict[tuple[int, int], _PairFields] = {}
    for pair, entry in listed.items():
        pair_fields[pair] = _load_pair_hdf5(
            entry.path,
            plus_phase=entry.plus_phase,
            minus_phase=entry.minus_phase,
            coarse_shape_xyz=coarse_shape,
        )

    count_invalid = 0
    counts_by_pair: dict[str, int] = {_pair_key_str(p): 0 for p in UNORDERED_PAIRS}
    c_plus_vals: list[float] = []
    mismatch_vals: list[float] = []
    norm_vals: list[float] = []

    for pair, mask in occurring.items():
        fields = pair_fields[pair]
        accepted, c_pair_plus, unit, stats = _validate_pair_boxels(
            fields=fields,
            mask=mask,
            counts=counts,
            n_block=n_block,
            pair_fraction_tol=params.pair_fraction_tol,
            normal_norm_tol=params.normal_norm_tol,
            invalid_pair_policy=params.invalid_pair_policy,
        )
        fallback = mask & ~accepted
        count_invalid += int(fallback.sum())

        kind[accepted] = KIND_PAIR
        runtime[accepted] = PAIR_RUNTIME[pair]
        pair_code[accepted] = PAIR_CODE[pair]
        c_plus[accepted] = c_pair_plus[accepted]
        normal_xyz[accepted] = unit[accepted]

        kind[fallback] = KIND_MULTIPHASE
        runtime[fallback] = MULTIPHASE_RUNTIME
        pair_code[fallback] = PAIR_CODE_NONE

        counts_by_pair[_pair_key_str(pair)] = int(accepted.sum())
        if np.any(accepted):
            c_plus_vals.extend(c_pair_plus[accepted].tolist())
        if stats["max_mismatch"] is not None and np.any(mask):
            mismatch_vals.append(stats["max_mismatch"])
        if stats["norm_min"] is not None:
            norms = np.linalg.norm(fields.normal_xyz, axis=-1)
            norm_vals.extend(norms[mask].tolist())

    leftover_pairs = (n_active == 2) & (kind == KIND_PURE)
    if np.any(leftover_pairs):  # pragma: no cover
        raise BundleAssemblyError("internal error: unclassified pair boxel")

    audit = {
        "count_pure": int((kind == KIND_PURE).sum()),
        "count_pair": int((kind == KIND_PAIR).sum()),
        "count_multiphase": int((kind == KIND_MULTIPHASE).sum()),
        "count_invalid_pair_fallback": count_invalid,
        "counts_by_pair": counts_by_pair,
        "pair_fraction_min": min(c_plus_vals) if c_plus_vals else None,
        "pair_fraction_max": max(c_plus_vals) if c_plus_vals else None,
        "max_fraction_mismatch": max(mismatch_vals) if mismatch_vals else 0.0,
        "normal_norm_min": min(norm_vals) if norm_vals else None,
        "normal_norm_max": max(norm_vals) if norm_vals else None,
        "normal_norm_mean": (sum(norm_vals) / len(norm_vals)) if norm_vals else None,
        "source_hashes": {
            "labels": labels_sha256,
            **{fields.path.name: fields.sha256 for fields in pair_fields.values()},
        },
        "axis_conversion": AXIS_CONVERSION_NOTE,
        "fine_shape_xyz": [int(s) for s in labels.shape],
        "coarse_shape_xyz": list(coarse_shape),
        "block_shape": list(params.block_shape),
        "labels_path": str(labels_path),
        "pair_paths": {
            _pair_key_str(pair): str(fields.path) for pair, fields in pair_fields.items()
        },
        "plus_minus": {
            _pair_key_str(pair): {
                "plus_phase": fields.plus_phase,
                "minus_phase": fields.minus_phase,
            }
            for pair, fields in pair_fields.items()
        },
    }

    bundle = CompositeBoxelBundle(
        runtime_material_id=runtime,
        physical_phase_fractions=fractions,
        kind=kind,
        pair_code=pair_code,
        c_plus=c_plus,
        normal_xyz=normal_xyz,
        phase_counts=counts,
        fine_shape_xyz=tuple(int(s) for s in labels.shape),
        coarse_shape_xyz=coarse_shape,
        block_shape=params.block_shape,
        audit=audit,
    )

    if params.write_validated_bundle is not None:
        write_validated_bundle(
            params.write_validated_bundle,
            bundle,
            params=params,
            pair_fields=pair_fields,
            labels_path=labels_path,
            labels_sha256=labels_sha256,
        )
        audit["validated_bundle"] = str(params.write_validated_bundle)

    return bundle


def _coerce_config_mapping(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise BundleAssemblyError("config YAML must be a mapping")
    if "microstructure" in raw and isinstance(raw["microstructure"], dict):
        raw = raw["microstructure"]
    if "type" not in raw and "params" not in raw and "fine_phase_labels" in raw:
        raw = {"type": "composite_boxel_bundle", "params": raw}
    elif "type" not in raw and "params" in raw:
        raw = {"type": "composite_boxel_bundle", **raw}
    return raw


def load_bundle_params(config_path: Path) -> CompositeBoxelBundleParams:
    """Load :class:`CompositeBoxelBundleParams` from a YAML config file."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise ImportError("composite_boxel_bundle CLI requires PyYAML to read --config") from exc
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = MicrostructureConfig.model_validate(_coerce_config_mapping(raw))
    if not isinstance(cfg.params, CompositeBoxelBundleParams):
        raise BundleAssemblyError(f"config type is {cfg.type!r}; expected composite_boxel_bundle")
    return cfg.params


def assemble_from_config(config_path: str | Path) -> CompositeBoxelBundle:
    path = Path(config_path)
    params = load_bundle_params(path)
    return assemble_composite_boxel_bundle(params, config_dir=path.parent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tiprpo.pre.microstructure.composite_boxel_bundle",
        description="Assemble a validated four-phase pairwise composite-boxel bundle.",
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="YAML config (microstructure.type: composite_boxel_bundle).",
    )
    args = parser.parse_args(argv)
    bundle = assemble_from_config(args.config)
    json.dump(bundle.audit, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

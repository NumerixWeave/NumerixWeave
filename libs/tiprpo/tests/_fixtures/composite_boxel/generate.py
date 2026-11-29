#!/usr/bin/env python3
"""Deterministic regenerator for composite-boxel L0.2 geometry fixtures.

Running this script must rewrite every artifact under this directory so that
SHA256 hashes of binary outputs (labels.npz, pair HDF5) match SHA256SUMS.

No torch. No call into combo_normal_torch.py. Hand-constructed exact fields
via numpy + h5py, matching the dataset names / combimat coding of the
unchanged ComBoNormal writer (see combo_normal_torch.write_hdf5_result).

Spatial conventions
-------------------
* Fine labels in labels.npz are stored with axis_order **xyz**
  (shape ``(nx, ny, nz)``), matching plan §6.2.
* Pair HDF5 spatial arrays stay **z,y,x** (shape ``(nz_c, ny_c, nx_c)``),
  matching combo_normal_torch.py. Normal last axis is already **x,y,z**.
* ``expected.json`` arrays (runtime ids, kind, …) are in **xyz** order
  (shape ``(nx_c, ny_c, nz_c)``).

Pair / sign convention (plan §5.2)
---------------------------------
Manifest ``plus_phase: i``, ``minus_phase: j`` means the binary image maps
phase i → 1, phase j → 0. ``vol_frac`` is c⁺. ``normal`` points from i to j.

combimat coding (combo_normal_torch.py)
---------------------------------------
* 0 — empty / pure minus (default)
* 1 — pure plus  (vol_frac > 1 - 0.5/s), s = product(block)
* 2 — composite  (1e-6 ≤ vol_frac ≤ 1 - 1e-6)
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    import h5py
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "h5py is required to regenerate composite_boxel fixtures.\n"
        "Install via workspace extras (tifft/tipf) or:\n"
        "  uv run --with h5py --with pyyaml python "
        "libs/tiprpo/tests/_fixtures/composite_boxel/generate.py"
    ) from exc

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "PyYAML is required to regenerate composite_boxel fixtures.\n"
        "  uv run --with h5py --with pyyaml python "
        "libs/tiprpo/tests/_fixtures/composite_boxel/generate.py"
    ) from exc

ROOT = Path(__file__).resolve().parent

# Frozen runtime IDs (plan §7.6)
PAIR_RUNTIME: dict[tuple[int, int], int] = {
    (0, 1): 4,
    (0, 2): 5,
    (0, 3): 6,
    (1, 2): 7,
    (1, 3): 8,
    (2, 3): 9,
}
MULTIPHASE_RUNTIME = 10

# Fixed ZIP timestamp for deterministic npz
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


# ---------------------------------------------------------------------------
# Deterministic I/O helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def save_npz_deterministic(path: Path, **arrays: np.ndarray) -> None:
    """Write an uncompressed .npz with fixed ZIP timestamps (byte-stable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays):
            arr = np.ascontiguousarray(arrays[key])
            buf = io.BytesIO()
            # allow_pickle=False keeps the npy header simple/stable
            np.save(buf, arr, allow_pickle=False)
            info = zipfile.ZipInfo(filename=f"{key}.npy", date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_STORED
            # external_attr: regular file mode 0644 for Unix zip tools
            info.external_attr = 0o644 << 16
            zf.writestr(info, buf.getvalue())


def write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        data,
        default_flow_style=False,
        sort_keys=True,
        allow_unicode=True,
        width=88,
    )
    path.write_text(text, encoding="utf-8", newline="\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def write_pair_hdf5(
    path: Path,
    *,
    vol_frac: np.ndarray,
    normal: np.ndarray,
    normal_classic: np.ndarray | None = None,
    combimat: np.ndarray,
    raw_img: np.ndarray | None = None,
) -> None:
    """Write ComBoNormal-compatible pair HDF5 (spatial z,y,x; normal last = x,y,z).

    Uses track_times=False and no compression so consecutive runs are
    byte-identical on the same h5py/HDF5 stack.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    vf = np.ascontiguousarray(vol_frac, dtype=np.float64)
    nrm = np.ascontiguousarray(normal, dtype=np.float64)
    ncl = (
        np.ascontiguousarray(normal_classic, dtype=np.float64)
        if normal_classic is not None
        else nrm.copy()
    )
    cm = np.ascontiguousarray(combimat, dtype=np.uint8)

    if vf.ndim != 3:
        raise ValueError(f"vol_frac must be 3-D zyx, got shape {vf.shape}")
    if nrm.shape != (*vf.shape, 3):
        raise ValueError(f"normal shape {nrm.shape} != {(*vf.shape, 3)}")
    if cm.shape != vf.shape:
        raise ValueError(f"combimat shape {cm.shape} != {vf.shape}")

    with h5py.File(path, "w", libver="earliest", track_order=True) as hdf:
        # Root group: do not track object times
        hdf.attrs.create("_fixture", np.bytes_(b"composite_boxel_l0"))
        combi = hdf.create_group("combi", track_order=True, track_times=False)
        combi.create_dataset("vol_frac", data=vf, track_times=False)
        combi.create_dataset("normal", data=nrm, track_times=False)
        combi.create_dataset("normal_classic", data=ncl, track_times=False)
        combi.create_dataset("combimat", data=cm, track_times=False)
        if raw_img is not None:
            raw = hdf.create_group("raw", track_order=True, track_times=False)
            raw.create_dataset(
                "img",
                data=np.ascontiguousarray(raw_img, dtype=np.uint8),
                track_times=False,
            )


def combimat_from_vol_frac(vol_frac: np.ndarray, block_voxels: int) -> np.ndarray:
    """Reproduce combo_normal_torch combimat coding."""
    s = float(block_voxels)
    cm = np.zeros(vol_frac.shape, dtype=np.uint8)
    pure_plus = vol_frac > (1.0 - 0.5 / s)
    combo = (vol_frac >= 1.0e-6) & (vol_frac <= (1.0 - 1.0e-6))
    cm[pure_plus] = 1
    cm[combo] = 2
    return cm


def xyz_to_zyx(arr_xyz: np.ndarray) -> np.ndarray:
    """Transpose spatial array from (nx,ny,nz[,...]) to (nz,ny,nx[,...])."""
    if arr_xyz.ndim == 3:
        return np.transpose(arr_xyz, (2, 1, 0))
    if arr_xyz.ndim == 4:
        return np.transpose(arr_xyz, (2, 1, 0, 3))
    raise ValueError(f"expected 3-D or 4-D, got {arr_xyz.ndim}D")


def zyx_to_xyz(arr_zyx: np.ndarray) -> np.ndarray:
    if arr_zyx.ndim == 3:
        return np.transpose(arr_zyx, (2, 1, 0))
    if arr_zyx.ndim == 4:
        return np.transpose(arr_zyx, (2, 1, 0, 3))
    raise ValueError(f"expected 3-D or 4-D, got {arr_zyx.ndim}D")


def coarse_counts(
    labels_xyz: np.ndarray,
    block_xyz: tuple[int, int, int],
    n_phases: int = 4,
) -> np.ndarray:
    """Integer fine-voxel counts per coarse boxel and phase.

    Returns shape (nx_c, ny_c, nz_c, n_phases), dtype int64.
    """
    bx, by, bz = block_xyz
    nx, ny, nz = labels_xyz.shape
    if nx % bx or ny % by or nz % bz:
        raise ValueError(f"fine shape {labels_xyz.shape} not divisible by block {block_xyz}")
    nxc, nyc, nzc = nx // bx, ny // by, nz // bz
    counts = np.zeros((nxc, nyc, nzc, n_phases), dtype=np.int64)
    for cx in range(nxc):
        for cy in range(nyc):
            for cz in range(nzc):
                block = labels_xyz[
                    cx * bx : (cx + 1) * bx,
                    cy * by : (cy + 1) * by,
                    cz * bz : (cz + 1) * bz,
                ]
                for p in range(n_phases):
                    counts[cx, cy, cz, p] = int(np.sum(block == p))
    return counts


def classify_from_counts(
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Return kind (0=pure,1=pair,2=multi), runtime_id, pair_code, kind_counts.

    pair_code: 0..5 for pairs in PAIR_RUNTIME order, 255 if not a pair.
    """
    nxc, nyc, nzc, _ = counts.shape
    kind = np.zeros((nxc, nyc, nzc), dtype=np.uint8)
    runtime = np.zeros((nxc, nyc, nzc), dtype=np.int32)
    pair_code = np.full((nxc, nyc, nzc), 255, dtype=np.uint8)
    pair_list = list(PAIR_RUNTIME.keys())
    kind_counts = {"pure": 0, "pair": 0, "multiphase": 0}

    for cx in range(nxc):
        for cy in range(nyc):
            for cz in range(nzc):
                active = [p for p in range(4) if counts[cx, cy, cz, p] > 0]
                n_act = len(active)
                if n_act == 1:
                    kind[cx, cy, cz] = 0
                    runtime[cx, cy, cz] = active[0]
                    kind_counts["pure"] += 1
                elif n_act == 2:
                    i, j = sorted(active)
                    kind[cx, cy, cz] = 1
                    runtime[cx, cy, cz] = PAIR_RUNTIME[(i, j)]
                    pair_code[cx, cy, cz] = pair_list.index((i, j))
                    kind_counts["pair"] += 1
                else:
                    kind[cx, cy, cz] = 2
                    runtime[cx, cy, cz] = MULTIPHASE_RUNTIME
                    kind_counts["multiphase"] += 1
    return kind, runtime, pair_code, kind_counts


def pair_file_fields_from_labels(
    labels_xyz: np.ndarray,
    block_xyz: tuple[int, int, int],
    plus: int,
    minus: int,
    *,
    normal_on_composite: np.ndarray,
    force_composite_at: list[tuple[int, int, int]] | None = None,
    force_vol_frac_at: dict[tuple[int, int, int], float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build zyx vol_frac / normal / combimat / raw binary img for one pair.

    Binary image: plus → 1, minus → 0; all other phases → 0 (minus-like).
    vol_frac is the block mean of that binary image (c⁺).
    """
    bx, by, bz = block_xyz
    binary_xyz = (labels_xyz == plus).astype(np.float64)
    # Other phases and minus are 0 in the binary image (plan §5.2).
    _ = minus  # documented; minus maps to 0 by construction

    nx, ny, nz = labels_xyz.shape
    nxc, nyc, nzc = nx // bx, ny // by, nz // bz
    s = bx * by * bz

    vol_frac_xyz = np.zeros((nxc, nyc, nzc), dtype=np.float64)
    normal_xyz = np.zeros((nxc, nyc, nzc, 3), dtype=np.float64)

    for cx in range(nxc):
        for cy in range(nyc):
            for cz in range(nzc):
                block = binary_xyz[
                    cx * bx : (cx + 1) * bx,
                    cy * by : (cy + 1) * by,
                    cz * bz : (cz + 1) * bz,
                ]
                # integer count then one divide
                n_plus = int(np.sum(block))
                vf = n_plus / float(s)
                vol_frac_xyz[cx, cy, cz] = vf

    if force_vol_frac_at:
        for (cx, cy, cz), vf in force_vol_frac_at.items():
            vol_frac_xyz[cx, cy, cz] = float(vf)

    combimat_xyz = combimat_from_vol_frac(vol_frac_xyz, s)

    if force_composite_at:
        for cx, cy, cz in force_composite_at:
            combimat_xyz[cx, cy, cz] = 2
            # ensure combo_mask-compatible fraction if not forced
            if (force_vol_frac_at is None or (cx, cy, cz) not in force_vol_frac_at) and not (
                1.0e-6 <= vol_frac_xyz[cx, cy, cz] <= 1.0 - 1.0e-6
            ):
                vol_frac_xyz[cx, cy, cz] = 0.5
            normal_xyz[cx, cy, cz] = normal_on_composite

    # Analytical normal on true composite cells
    combo = combimat_xyz == 2
    normal_xyz[combo] = normal_on_composite

    return (
        xyz_to_zyx(vol_frac_xyz),
        xyz_to_zyx(normal_xyz),
        xyz_to_zyx(combimat_xyz),
        xyz_to_zyx(binary_xyz.astype(np.uint8)),
    )


def array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes()).hexdigest()


def pair_indices(runtime: np.ndarray, pair: tuple[int, int]) -> list[list[int]]:
    rid = PAIR_RUNTIME[pair]
    coords = np.argwhere(runtime == rid)
    return [[int(x), int(y), int(z)] for x, y, z in coords.tolist()]


# ---------------------------------------------------------------------------
# Fixture: planar_x
# ---------------------------------------------------------------------------


def build_planar_x(out: Path) -> list[Path]:
    """0|1 interface normal to +x; pure 0, pair 0-1, pure 1 slabs along x."""
    # fine (12,4,4), block (4,2,2), coarse (3,2,2)
    # phase 0 for ix < 6, phase 1 for ix >= 6
    # cx=0 (ix 0-3): pure 0
    # cx=1 (ix 4-7): ix4,5 → 0; ix6,7 → 1 → pair c0=c1=0.5
    # cx=2 (ix 8-11): pure 1
    block = (4, 2, 2)
    fine = (12, 4, 4)
    labels = np.zeros(fine, dtype=np.uint8)
    labels[6:, :, :] = 1

    counts = coarse_counts(labels, block)
    kind, runtime, pair_code, kind_counts = classify_from_counts(counts)
    s = float(np.prod(block))

    # plus=0, minus=1; normal from 0→1 is +x
    n_exact = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    vf_zyx, n_zyx, cm_zyx, img_zyx = pair_file_fields_from_labels(
        labels, block, plus=0, minus=1, normal_on_composite=n_exact
    )

    # Exact pair fractions from integer counts
    pair_boxels = []
    for cx, cy, cz in np.argwhere(runtime == 4):
        cx, cy, cz = int(cx), int(cy), int(cz)
        c0 = int(counts[cx, cy, cz, 0])
        c1 = int(counts[cx, cy, cz, 1])
        c_plus = c0 / (c0 + c1)  # plus is phase 0
        # vol_frac in pair file at this boxel (zyx index)
        vf = float(vf_zyx[cz, cy, cx])
        pair_boxels.append(
            {
                "coarse_xyz": [cx, cy, cz],
                "counts": {"0": c0, "1": c1},
                "c_plus_exact": c_plus,
                "vol_frac_file": vf,
                "normal_xyz": n_exact.tolist(),
                "runtime_material_id": 4,
            }
        )

    artifacts: list[Path] = []
    labels_path = out / "labels.npz"
    save_npz_deterministic(labels_path, phases=labels)
    artifacts.append(labels_path)

    h5_path = out / "combo_0_to_1.h5"
    write_pair_hdf5(
        h5_path,
        vol_frac=vf_zyx,
        normal=n_zyx,
        combimat=cm_zyx,
        raw_img=img_zyx,
    )
    artifacts.append(h5_path)

    meta = {
        "name": "planar_x",
        "description": (
            "Planar 0|1 interface with normal along +x. "
            "Interface cuts mid-block at coarse cx=1; cx=0 pure 0, cx=2 pure 1."
        ),
        "axis_order": "xyz",
        "labels_dataset": "phases",
        "fine_shape_xyz": list(fine),
        "block_shape_xyz": list(block),
        "coarse_shape_xyz": [fine[i] // block[i] for i in range(3)],
        "phase_ids": [0, 1],
        "domain_lengths_xyz": [1.0, 1.0, 1.0],
        "pairs_present": [[0, 1]],
        "pairs_omitted_reason": (
            "Only phases 0 and 1 occur; pairs involving 2 or 3 are omitted "
            "under plan §6.1 (pair never occurs in any coarse boxel)."
        ),
        "hdf5_spatial_order": "zyx",
        "normal_component_order": "xyz",
        "exact_normal_plus_to_minus": n_exact.tolist(),
        "block_voxels": int(s),
    }
    write_yaml(out / "meta.yaml", meta)

    manifest = {
        "pairs": [
            {
                "plus_phase": 0,
                "minus_phase": 1,
                "path": "combo_0_to_1.h5",
            }
        ]
    }
    write_yaml(out / "manifest.yaml", manifest)

    expected = {
        "fixture": "planar_x",
        "kind_counts": kind_counts,
        "kind_codes": {"pure": 0, "pair": 1, "multiphase": 2},
        "kind_xyz": kind.tolist(),
        "runtime_material_id_xyz": runtime.tolist(),
        "runtime_material_id_sha256": array_sha256(runtime),
        "pair_code_xyz": pair_code.tolist(),
        "phase_counts_xyz": counts.tolist(),
        "pair_boxels": pair_boxels,
        "plus_minus": {"plus_phase": 0, "minus_phase": 1},
        "normal_plus_to_minus_xyz": n_exact.tolist(),
        "note": (
            "runtime_material_id and kind are stored in xyz order "
            "(nx_c, ny_c, nz_c). Pair HDF5 fields are zyx."
        ),
    }
    write_json(out / "expected.json", expected)
    return artifacts


# ---------------------------------------------------------------------------
# Fixture: planar_oblique
# ---------------------------------------------------------------------------


def build_planar_oblique(out: Path) -> list[Path]:
    """0|1 interface on plane x+y = const; unit normal (1,1,0)/sqrt(2)."""
    # fine (8,8,4), block (2,2,2), coarse (4,4,2)
    # phase 0 if ix + iy < 8 else 1  → diagonal through the domain
    block = (2, 2, 2)
    fine = (8, 8, 4)
    ix = np.arange(fine[0], dtype=np.int32)[:, None, None]
    iy = np.arange(fine[1], dtype=np.int32)[None, :, None]
    # Broadcast over z so the boolean mask matches labels.shape (nx,ny,nz)
    plane = np.broadcast_to(ix + iy, fine)
    labels = np.zeros(fine, dtype=np.uint8)
    labels[plane >= 8] = 1

    counts = coarse_counts(labels, block)
    kind, runtime, pair_code, kind_counts = classify_from_counts(counts)
    s = float(np.prod(block))

    inv_sqrt2 = float(1.0 / np.sqrt(2.0))
    n_exact = np.array([inv_sqrt2, inv_sqrt2, 0.0], dtype=np.float64)
    # Plane f=x+y increases toward phase 1; plus=0 is the low side, so
    # normal from plus→minus points toward increasing f: +(1,1,0)/sqrt(2).

    vf_zyx, n_zyx, cm_zyx, img_zyx = pair_file_fields_from_labels(
        labels, block, plus=0, minus=1, normal_on_composite=n_exact
    )

    pair_boxels = []
    for cx, cy, cz in np.argwhere(runtime == 4):
        cx, cy, cz = int(cx), int(cy), int(cz)
        c0 = int(counts[cx, cy, cz, 0])
        c1 = int(counts[cx, cy, cz, 1])
        c_plus = c0 / float(c0 + c1)
        pair_boxels.append(
            {
                "coarse_xyz": [cx, cy, cz],
                "counts": {"0": c0, "1": c1},
                "c_plus_exact": c_plus,
                "vol_frac_file": float(vf_zyx[cz, cy, cx]),
                "normal_xyz": n_exact.tolist(),
                "runtime_material_id": 4,
            }
        )

    artifacts: list[Path] = []
    labels_path = out / "labels.npz"
    save_npz_deterministic(labels_path, phases=labels)
    artifacts.append(labels_path)

    h5_path = out / "combo_0_to_1.h5"
    write_pair_hdf5(
        h5_path,
        vol_frac=vf_zyx,
        normal=n_zyx,
        combimat=cm_zyx,
        raw_img=img_zyx,
    )
    artifacts.append(h5_path)

    meta = {
        "name": "planar_oblique",
        "description": (
            "Planar 0|1 interface on the plane x+y=8 (fine voxel index units). "
            "Unit normal from plus(0) to minus(1) is (1,1,0)/sqrt(2)."
        ),
        "axis_order": "xyz",
        "labels_dataset": "phases",
        "fine_shape_xyz": list(fine),
        "block_shape_xyz": list(block),
        "coarse_shape_xyz": [fine[i] // block[i] for i in range(3)],
        "phase_ids": [0, 1],
        "domain_lengths_xyz": [1.0, 1.0, 1.0],
        "pairs_present": [[0, 1]],
        "pairs_omitted_reason": ("Only phases 0 and 1 occur; other pair files omitted (§6.1)."),
        "hdf5_spatial_order": "zyx",
        "normal_component_order": "xyz",
        "interface_plane": "x + y = 8 (fine index units, phase0 when x+y < 8)",
        "exact_normal_plus_to_minus": n_exact.tolist(),
        "block_voxels": int(s),
    }
    write_yaml(out / "meta.yaml", meta)
    write_yaml(
        out / "manifest.yaml",
        {"pairs": [{"plus_phase": 0, "minus_phase": 1, "path": "combo_0_to_1.h5"}]},
    )
    write_json(
        out / "expected.json",
        {
            "fixture": "planar_oblique",
            "kind_counts": kind_counts,
            "kind_codes": {"pure": 0, "pair": 1, "multiphase": 2},
            "kind_xyz": kind.tolist(),
            "runtime_material_id_xyz": runtime.tolist(),
            "runtime_material_id_sha256": array_sha256(runtime),
            "pair_code_xyz": pair_code.tolist(),
            "phase_counts_xyz": counts.tolist(),
            "pair_boxels": pair_boxels,
            "plus_minus": {"plus_phase": 0, "minus_phase": 1},
            "normal_plus_to_minus_xyz": n_exact.tolist(),
            "interface_plane": "x + y = 8 (fine index; phase 0 when x+y < 8)",
        },
    )
    return artifacts


# ---------------------------------------------------------------------------
# Fixture: four_phase_slabs
# ---------------------------------------------------------------------------


def _fill_pair_block(
    labels: np.ndarray,
    cx: int,
    cy: int,
    cz: int,
    block: tuple[int, int, int],
    p_plus: int,
    p_minus: int,
) -> None:
    """Fill one coarse block: low-x half = plus, high-x half = minus."""
    bx, by, bz = block
    x0, y0, z0 = cx * bx, cy * by, cz * bz
    mid = bx // 2
    labels[x0 : x0 + mid, y0 : y0 + by, z0 : z0 + bz] = p_plus
    labels[x0 + mid : x0 + bx, y0 : y0 + by, z0 : z0 + bz] = p_minus


def _fill_pure_block(
    labels: np.ndarray,
    cx: int,
    cy: int,
    cz: int,
    block: tuple[int, int, int],
    phase: int,
) -> None:
    bx, by, bz = block
    x0, y0, z0 = cx * bx, cy * by, cz * bz
    labels[x0 : x0 + bx, y0 : y0 + by, z0 : z0 + bz] = phase


def build_four_phase_slabs(out: Path) -> list[Path]:
    """All six unordered pairs appear as some exact binary coarse boxel."""
    # coarse (4, 3, 2), block (2, 2, 2), fine (8, 6, 4)
    block = (2, 2, 2)
    coarse = (4, 3, 2)
    fine = (coarse[0] * block[0], coarse[1] * block[1], coarse[2] * block[2])
    labels = np.zeros(fine, dtype=np.uint8)

    # z=0 plane: six pairs + two pures
    # (cx,cy,cz) -> pair or pure
    pair_placements: dict[tuple[int, int], tuple[int, int, int]] = {
        # pair (i,j) -> coarse xyz where it lives (equal split along +x)
        (0, 1): (0, 0, 0),
        (0, 2): (1, 0, 0),
        (0, 3): (2, 0, 0),
        (1, 2): (3, 0, 0),
        (1, 3): (0, 1, 0),
        (2, 3): (1, 1, 0),
    }
    pure_placements = {
        (2, 1, 0): 0,
        (3, 1, 0): 1,
        (0, 2, 0): 2,
        (1, 2, 0): 3,
        (2, 2, 0): 0,
        (3, 2, 0): 1,
    }
    # z=1 plane: more pure / confirm pairs also work in another slice
    pure_placements.update(
        {
            (0, 0, 1): 0,
            (1, 0, 1): 1,
            (2, 0, 1): 2,
            (3, 0, 1): 3,
            (0, 1, 1): 0,
            (1, 1, 1): 1,
            (2, 1, 1): 2,
            (3, 1, 1): 3,
            (0, 2, 1): 0,
            (1, 2, 1): 1,
            (2, 2, 1): 2,
            (3, 2, 1): 3,
        }
    )

    for (i, j), (cx, cy, cz) in pair_placements.items():
        _fill_pair_block(labels, cx, cy, cz, block, p_plus=i, p_minus=j)
    for (cx, cy, cz), p in pure_placements.items():
        _fill_pure_block(labels, cx, cy, cz, block, p)

    counts = coarse_counts(labels, block)
    kind, runtime, pair_code, kind_counts = classify_from_counts(counts)

    # Verify all six pairs present
    for pair, rid in PAIR_RUNTIME.items():
        if not np.any(runtime == rid):
            raise RuntimeError(f"four_phase_slabs missing pair {pair} (id {rid})")

    n_exact = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    artifacts: list[Path] = []
    labels_path = out / "labels.npz"
    save_npz_deterministic(labels_path, phases=labels)
    artifacts.append(labels_path)

    manifest_pairs = []
    example_per_pair = {}
    for (i, j), rid in PAIR_RUNTIME.items():
        fname = f"combo_{i}_to_{j}.h5"
        vf_zyx, n_zyx, cm_zyx, img_zyx = pair_file_fields_from_labels(
            labels, block, plus=i, minus=j, normal_on_composite=n_exact
        )
        h5_path = out / fname
        write_pair_hdf5(
            h5_path,
            vol_frac=vf_zyx,
            normal=n_zyx,
            combimat=cm_zyx,
            raw_img=img_zyx,
        )
        artifacts.append(h5_path)
        manifest_pairs.append({"plus_phase": i, "minus_phase": j, "path": fname})
        coords = pair_indices(runtime, (i, j))
        # one representative with exact counts
        cx, cy, cz = coords[0]
        c_i = int(counts[cx, cy, cz, i])
        c_j = int(counts[cx, cy, cz, j])
        example_per_pair[f"{i}_{j}"] = {
            "runtime_material_id": rid,
            "coarse_xyz": [cx, cy, cz],
            "all_coarse_xyz": coords,
            "counts": {str(i): c_i, str(j): c_j},
            "c_plus_exact": c_i / float(c_i + c_j),
            "vol_frac_file": float(vf_zyx[cz, cy, cx]),
            "normal_xyz": n_exact.tolist(),
            "plus_phase": i,
            "minus_phase": j,
        }

    write_yaml(
        out / "meta.yaml",
        {
            "name": "four_phase_slabs",
            "description": (
                "Deliberate coarse-block layout: each of the six unordered pairs "
                "occupies at least one coarse boxel with equal plus/minus split "
                "along +x; remaining boxels are pure phases 0–3."
            ),
            "axis_order": "xyz",
            "labels_dataset": "phases",
            "fine_shape_xyz": list(fine),
            "block_shape_xyz": list(block),
            "coarse_shape_xyz": list(coarse),
            "phase_ids": [0, 1, 2, 3],
            "domain_lengths_xyz": [1.0, 1.0, 1.0],
            "pairs_present": [list(p) for p in PAIR_RUNTIME],
            "pair_coarse_xyz": {
                f"{i}_{j}": list(pair_placements[(i, j)]) for (i, j) in PAIR_RUNTIME
            },
            "hdf5_spatial_order": "zyx",
            "normal_component_order": "xyz",
            "exact_normal_plus_to_minus": n_exact.tolist(),
            "block_voxels": int(np.prod(block)),
        },
    )
    write_yaml(out / "manifest.yaml", {"pairs": manifest_pairs})
    write_json(
        out / "expected.json",
        {
            "fixture": "four_phase_slabs",
            "kind_counts": kind_counts,
            "kind_codes": {"pure": 0, "pair": 1, "multiphase": 2},
            "kind_xyz": kind.tolist(),
            "runtime_material_id_xyz": runtime.tolist(),
            "runtime_material_id_sha256": array_sha256(runtime),
            "pair_code_xyz": pair_code.tolist(),
            "phase_counts_xyz": counts.tolist(),
            "runtime_id_map": {
                "pure_0": 0,
                "pure_1": 1,
                "pure_2": 2,
                "pure_3": 3,
                "pair_0_1": 4,
                "pair_0_2": 5,
                "pair_0_3": 6,
                "pair_1_2": 7,
                "pair_1_3": 8,
                "pair_2_3": 9,
                "multiphase": 10,
            },
            "example_per_pair": example_per_pair,
        },
    )
    return artifacts


# ---------------------------------------------------------------------------
# Fixture: multiphase_junction
# ---------------------------------------------------------------------------


def build_multiphase_junction(out: Path) -> list[Path]:
    """Deliberate triple + quadruple boxels, plus pure/pair and pair contamination."""
    # coarse (3, 3, 2), block (2, 2, 2), fine (6, 6, 4)
    block = (2, 2, 2)
    coarse = (3, 3, 2)
    fine = (coarse[0] * block[0], coarse[1] * block[1], coarse[2] * block[2])
    labels = np.zeros(fine, dtype=np.uint8)
    bx, by, bz = block

    def set_block_phases(cx, cy, cz, phase_map_xyz: np.ndarray) -> None:
        x0, y0, z0 = cx * bx, cy * by, cz * bz
        labels[x0 : x0 + bx, y0 : y0 + by, z0 : z0 + bz] = phase_map_xyz

    # --- z=0 ---
    # (0,0,0): pure 0
    set_block_phases(0, 0, 0, np.zeros((bx, by, bz), dtype=np.uint8))
    # (1,0,0): pure 1
    set_block_phases(1, 0, 0, np.ones((bx, by, bz), dtype=np.uint8))
    # (2,0,0): pair 0|1 equal split along x
    blk = np.zeros((bx, by, bz), dtype=np.uint8)
    blk[bx // 2 :, :, :] = 1
    set_block_phases(2, 0, 0, blk)

    # (0,1,0): pair 2|3
    blk = np.full((bx, by, bz), 2, dtype=np.uint8)
    blk[bx // 2 :, :, :] = 3
    set_block_phases(0, 1, 0, blk)

    # (1,1,0): TRIPLE {0,1,2} — two voxels each of 0 and 1, four of 2?
    # 8 fine voxels: put 0,0,1,1,2,2,2,2 → |A|=3
    blk = np.array(
        [
            [[0, 0], [1, 1]],
            [[2, 2], [2, 2]],
        ],
        dtype=np.uint8,
    )  # shape (2,2,2) in (x,y,z)
    set_block_phases(1, 1, 0, blk)

    # (2,1,0): QUADRUPLE {0,1,2,3} — two voxels each
    blk = np.array(
        [
            [[0, 1], [2, 3]],
            [[0, 1], [2, 3]],
        ],
        dtype=np.uint8,
    )
    set_block_phases(2, 1, 0, blk)

    # (0,2,0): pure 2
    set_block_phases(0, 2, 0, np.full((bx, by, bz), 2, dtype=np.uint8))
    # (1,2,0): pure 3
    set_block_phases(1, 2, 0, np.full((bx, by, bz), 3, dtype=np.uint8))
    # (2,2,0): pair 0|2
    blk = np.zeros((bx, by, bz), dtype=np.uint8)
    blk[bx // 2 :, :, :] = 2
    set_block_phases(2, 2, 0, blk)

    # --- z=1: mostly pure for variety ---
    for cx in range(3):
        for cy in range(3):
            set_block_phases(cx, cy, 1, np.full((bx, by, bz), (cx + cy) % 4, dtype=np.uint8))

    counts = coarse_counts(labels, block)
    kind, runtime, pair_code, kind_counts = classify_from_counts(counts)

    if not np.any(runtime == MULTIPHASE_RUNTIME):
        raise RuntimeError("multiphase_junction has no multiphase boxels")
    triple_coords = []
    quad_coords = []
    for cx, cy, cz in np.argwhere(runtime == MULTIPHASE_RUNTIME):
        cx, cy, cz = int(cx), int(cy), int(cz)
        n_act = int(np.sum(counts[cx, cy, cz] > 0))
        if n_act == 3:
            triple_coords.append([cx, cy, cz])
        elif n_act == 4:
            quad_coords.append([cx, cy, cz])
    if not triple_coords or not quad_coords:
        raise RuntimeError(
            f"expected both triple and quadruple boxels; got triples={triple_coords}, "
            f"quads={quad_coords}"
        )

    # Contamination: at the triple and quadruple boxels, force pair 0-1
    # file to look like a composite (nonzero vf, combimat=2). Assembler
    # must ignore these because |A(v)| != 2 (plan §6.3).
    contaminate = [tuple(c) for c in triple_coords + quad_coords]
    force_vf = dict.fromkeys(contaminate, 0.5)
    n_pair01 = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    artifacts: list[Path] = []
    labels_path = out / "labels.npz"
    save_npz_deterministic(labels_path, phases=labels)
    artifacts.append(labels_path)

    # Which pairs actually occur as binary boxels?
    occurring = []
    for pair, rid in PAIR_RUNTIME.items():
        if np.any(runtime == rid):
            occurring.append(pair)

    manifest_pairs = []
    example_per_pair = {}
    for i, j in PAIR_RUNTIME:
        fname = f"combo_{i}_to_{j}.h5"
        force_at = contaminate if (i, j) == (0, 1) else None
        force_vf_at = force_vf if (i, j) == (0, 1) else None
        n_use = n_pair01 if (i, j) == (0, 1) else np.array([1.0, 0.0, 0.0])
        vf_zyx, n_zyx, cm_zyx, img_zyx = pair_file_fields_from_labels(
            labels,
            block,
            plus=i,
            minus=j,
            normal_on_composite=n_use,
            force_composite_at=force_at,
            force_vol_frac_at=force_vf_at,
        )
        h5_path = out / fname
        write_pair_hdf5(
            h5_path,
            vol_frac=vf_zyx,
            normal=n_zyx,
            combimat=cm_zyx,
            raw_img=img_zyx,
        )
        artifacts.append(h5_path)
        # Include all six files so later tests can load a full manifest;
        # document that only `occurring` pairs have true binary boxels.
        manifest_pairs.append({"plus_phase": i, "minus_phase": j, "path": fname})
        if (i, j) in occurring:
            coords = pair_indices(runtime, (i, j))
            cx, cy, cz = coords[0]
            c_i = int(counts[cx, cy, cz, i])
            c_j = int(counts[cx, cy, cz, j])
            example_per_pair[f"{i}_{j}"] = {
                "runtime_material_id": PAIR_RUNTIME[(i, j)],
                "coarse_xyz": [cx, cy, cz],
                "all_coarse_xyz": coords,
                "counts": {str(i): c_i, str(j): c_j},
                "c_plus_exact": c_i / float(c_i + c_j),
                "vol_frac_file": float(vf_zyx[cz, cy, cx]),
            }

    # Record contamination values from the 0-1 file
    contamination = []
    vf01, _n01, cm01, _ = pair_file_fields_from_labels(
        labels,
        block,
        plus=0,
        minus=1,
        normal_on_composite=n_pair01,
        force_composite_at=contaminate,
        force_vol_frac_at=force_vf,
    )
    for cx, cy, cz in contaminate:
        contamination.append(
            {
                "coarse_xyz": [cx, cy, cz],
                "pair_file": "combo_0_to_1.h5",
                "vol_frac": float(vf01[cz, cy, cx]),
                "combimat": int(cm01[cz, cy, cx]),
                "runtime_material_id_expected": MULTIPHASE_RUNTIME,
                "note": (
                    "Pair-file composite contamination at a multiphase boxel; "
                    "assembler must ignore pair outputs here (§6.3)."
                ),
            }
        )

    write_yaml(
        out / "meta.yaml",
        {
            "name": "multiphase_junction",
            "description": (
                "Four-phase junction fixture with deliberate triple and "
                "quadruple coarse boxels (runtime id 10), genuine binary and "
                "pure boxels, and intentional pair-file contamination at "
                "junctions in combo_0_to_1.h5."
            ),
            "axis_order": "xyz",
            "labels_dataset": "phases",
            "fine_shape_xyz": list(fine),
            "block_shape_xyz": list(block),
            "coarse_shape_xyz": list(coarse),
            "phase_ids": [0, 1, 2, 3],
            "domain_lengths_xyz": [1.0, 1.0, 1.0],
            "pairs_present": [list(p) for p in occurring],
            "triple_coarse_xyz": triple_coords,
            "quadruple_coarse_xyz": quad_coords,
            "hdf5_spatial_order": "zyx",
            "normal_component_order": "xyz",
            "block_voxels": int(np.prod(block)),
            "contamination": (
                "combo_0_to_1.h5 has combimat==2 and vol_frac==0.5 at every "
                "triple/quadruple boxel; those cells remain runtime id 10."
            ),
        },
    )
    write_yaml(out / "manifest.yaml", {"pairs": manifest_pairs})
    write_json(
        out / "expected.json",
        {
            "fixture": "multiphase_junction",
            "kind_counts": kind_counts,
            "kind_codes": {"pure": 0, "pair": 1, "multiphase": 2},
            "kind_xyz": kind.tolist(),
            "runtime_material_id_xyz": runtime.tolist(),
            "runtime_material_id_sha256": array_sha256(runtime),
            "pair_code_xyz": pair_code.tolist(),
            "phase_counts_xyz": counts.tolist(),
            "triple_coarse_xyz": triple_coords,
            "quadruple_coarse_xyz": quad_coords,
            "example_per_pair": example_per_pair,
            "pair_contamination": contamination,
            "note": (
                "All multiphase boxels must receive runtime_material_id 10, "
                "never a pair laminate, even when a pair file is contaminated."
            ),
        },
    )
    return artifacts


# ---------------------------------------------------------------------------
# Fixture: axis_order_sentinel
# ---------------------------------------------------------------------------


def build_axis_order_sentinel(out: Path) -> list[Path]:
    """Tiny non-cubic grid with digit-coded fields for zyx→xyz inspection."""
    # Coarse zyx shape (nz, ny, nx) = (2, 3, 4) → xyz (4, 3, 2)
    nz_c, ny_c, nx_c = 2, 3, 4
    # block (1,1,1) so fine == coarse for labels simplicity
    block = (1, 1, 1)
    fine_xyz = (nx_c, ny_c, nz_c)

    # labels: pure phase 0 everywhere (classification not the point here)
    labels = np.zeros(fine_xyz, dtype=np.uint8)

    # Digit code: vol_frac_zyx[z, y, x] = 100*z + 10*y + x
    # Values are NOT physical fractions; this fixture only tests axis order.
    vol_frac_zyx = np.zeros((nz_c, ny_c, nx_c), dtype=np.float64)
    normal_zyx = np.zeros((nz_c, ny_c, nx_c, 3), dtype=np.float64)
    for z in range(nz_c):
        for y in range(ny_c):
            for x in range(nx_c):
                code = 100.0 * z + 10.0 * y + float(x)
                vol_frac_zyx[z, y, x] = code
                # encode into normal[...,0] the same way; other components 0
                normal_zyx[z, y, x, 0] = code
                normal_zyx[z, y, x, 1] = 0.0
                normal_zyx[z, y, x, 2] = 0.0

    combimat_zyx = np.full((nz_c, ny_c, nx_c), 2, dtype=np.uint8)

    vol_frac_xyz = zyx_to_xyz(vol_frac_zyx)
    normal_x_xyz = zyx_to_xyz(normal_zyx[..., 0])

    # Human-checkable table
    # zyx layout printed as list of z-slices (each slice rows=y, cols=x)
    zyx_table = vol_frac_zyx.tolist()
    xyz_table = vol_frac_xyz.tolist()

    artifacts: list[Path] = []
    labels_path = out / "labels.npz"
    save_npz_deterministic(labels_path, phases=labels)
    artifacts.append(labels_path)

    h5_path = out / "combo_0_to_1.h5"
    write_pair_hdf5(
        h5_path,
        vol_frac=vol_frac_zyx,
        normal=normal_zyx,
        combimat=combimat_zyx,
    )
    artifacts.append(h5_path)

    write_yaml(
        out / "meta.yaml",
        {
            "name": "axis_order_sentinel",
            "description": (
                "Tiny non-cubic axis-order sentinel. Stored HDF5 vol_frac is "
                "zyx with vol_frac[z,y,x] = 100*z + 10*y + x. Expected xyz is "
                "exactly transpose(2,1,0). Values are digit codes, not physical "
                "volume fractions."
            ),
            "axis_order": "xyz",
            "labels_dataset": "phases",
            "fine_shape_xyz": list(fine_xyz),
            "block_shape_xyz": list(block),
            "coarse_shape_xyz": [nx_c, ny_c, nz_c],
            "coarse_shape_zyx": [nz_c, ny_c, nx_c],
            "phase_ids": [0],
            "domain_lengths_xyz": [1.0, 1.0, 1.0],
            "pairs_present": [[0, 1]],
            "pairs_omitted_reason": (
                "Sentinel is not a multi-pair geometry; only one dummy pair "
                "file is provided for axis-order checks."
            ),
            "hdf5_spatial_order": "zyx",
            "normal_component_order": "xyz",
            "digit_code": "vol_frac[z,y,x] = 100*z + 10*y + x",
            "block_voxels": 1,
        },
    )
    write_yaml(
        out / "manifest.yaml",
        {"pairs": [{"plus_phase": 0, "minus_phase": 1, "path": "combo_0_to_1.h5"}]},
    )

    # Full arrays are small — print both orders for human verification
    write_json(
        out / "expected.json",
        {
            "fixture": "axis_order_sentinel",
            "digit_code": "value(z,y,x) = 100*z + 10*y + x",
            "coarse_shape_zyx": [nz_c, ny_c, nx_c],
            "coarse_shape_xyz": [nx_c, ny_c, nz_c],
            "vol_frac_zyx": zyx_table,
            "vol_frac_xyz_expected": xyz_table,
            "vol_frac_xyz_via_transpose_2_1_0": ("np.transpose(vol_frac_zyx, (2, 1, 0))"),
            "normal_x_zyx": normal_zyx[..., 0].tolist(),
            "normal_x_xyz_expected": normal_x_xyz.tolist(),
            "inspection_notes": [
                "zyx[z=0,y=0,:] = [0, 1, 2, 3]  (x varies fastest in the code's units place)",
                "zyx[z=0,y=1,:] = [10, 11, 12, 13]",
                "zyx[z=1,y=0,:] = [100, 101, 102, 103]",
                "After transpose(2,1,0) → xyz[x,y,z]:",
                "xyz[x=0,y=0,:] = [0, 100]   (z varies)",
                "xyz[x=1,y=0,:] = [1, 101]",
                "xyz[x=0,y=1,:] = [10, 110]",
                "xyz[x=3,y=2,:] = [23, 123]",
            ],
            "kind_counts": {"pure": int(nx_c * ny_c * nz_c), "pair": 0, "multiphase": 0},
            "runtime_material_id_xyz": np.zeros((nx_c, ny_c, nz_c), dtype=np.int32).tolist(),
            "runtime_material_id_sha256": array_sha256(
                np.zeros((nx_c, ny_c, nz_c), dtype=np.int32)
            ),
        },
    )
    return artifacts


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------

FIXTURES = {
    "planar_x": build_planar_x,
    "planar_oblique": build_planar_oblique,
    "four_phase_slabs": build_four_phase_slabs,
    "multiphase_junction": build_multiphase_junction,
    "axis_order_sentinel": build_axis_order_sentinel,
}


def generate_all(root: Path | None = None) -> list[Path]:
    root = root or ROOT
    root.mkdir(parents=True, exist_ok=True)
    all_artifacts: list[Path] = []
    for name in sorted(FIXTURES):
        out = root / name
        out.mkdir(parents=True, exist_ok=True)
        arts = FIXTURES[name](out)
        all_artifacts.extend(arts)

    # SHA256SUMS for every binary artifact, paths relative to root
    lines = []
    for path in sorted(all_artifacts, key=lambda p: str(p.relative_to(root))):
        rel = path.relative_to(root).as_posix()
        digest = _sha256_file(path)
        lines.append(f"{digest}  {rel}")
    sums_path = root / "SHA256SUMS"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return all_artifacts


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    target = Path(argv[0]).resolve() if argv else ROOT
    arts = generate_all(target)
    print(f"Wrote {len(arts)} binary artifacts under {target}")
    print(f"SHA256SUMS → {target / 'SHA256SUMS'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

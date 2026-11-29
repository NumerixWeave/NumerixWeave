"""Render slice plots from each example's ``damage.vti``.

Produces one PNG per example with three orthogonal mid-slices of the
damage field. Output paths:

* ``01_gaussian_blobs/slices.png``
* ``02_pf_czm_penny_crack/slices.png``
* ``03_pf_czm_curved_band/slices.png``

Used by the docs (DOCS.md + DOCS.html) — the HTML embeds these as
base64 so it stays self-contained, the markdown references them by
relative path.
"""

from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import vtk
from vtk.util import numpy_support as vtk_np


def load_vti_damage(path: Path) -> tuple[np.ndarray, tuple[int, int, int]]:
    reader = vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    img = reader.GetOutput()
    nx, ny, nz = img.GetDimensions()
    # cell data: shape (nx-1, ny-1, nz-1) in Fortran order
    cell_arr = img.GetCellData().GetArray("damage")
    if cell_arr is None:
        raise RuntimeError(f"{path} has no 'damage' cell array")
    raw = vtk_np.vtk_to_numpy(cell_arr)
    cx, cy, cz = nx - 1, ny - 1, nz - 1
    damage = raw.reshape((cz, cy, cx)).transpose(2, 1, 0)
    return damage, (cx, cy, cz)


def render_slices(damage: np.ndarray, title: str, mode: str = "slice") -> bytes:
    """Render 3 orthogonal mid-slices or max-intensity projections.

    mode='slice' takes the central plane along each axis (best for shapes
    centred on the box, e.g. penny / ring). mode='mip' takes the
    max-intensity projection (best for sparse / off-centre defect clouds).
    """
    cx, cy, cz = damage.shape
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    vmin, vmax = 0.0, float(max(damage.max(), 0.05))

    if mode == "mip":
        sl_xy = damage.max(axis=2)
        sl_xz = damage.max(axis=1)
        sl_yz = damage.max(axis=0)
        labels = (
            "xy max-projection (over z)",
            "xz max-projection (over y)",
            "yz max-projection (over x)",
        )
    else:
        sl_xy = damage[:, :, cz // 2]
        sl_xz = damage[:, cy // 2, :]
        sl_yz = damage[cx // 2, :, :]
        labels = ("xy slice (z = mid)", "xz slice (y = mid)", "yz slice (x = mid)")

    for ax, sl, label in zip(axes, (sl_xy, sl_xz, sl_yz), labels):
        im = ax.imshow(sl.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
        ax.set_title(label, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    cbar = fig.colorbar(im, ax=axes, shrink=0.85, label="damage  d")
    cbar.ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=11)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()


def main() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    cases = [
        ("01_gaussian_blobs", "Gaussian blobs (stochastic defect population)", "mip"),
        ("02_pf_czm_penny_crack", "PF-CZM penny crack (radius 6 ell0)", "slice"),
        ("03_pf_czm_curved_band", "PF-CZM curved band (full ring, radius 10 ell0)", "slice"),
    ]
    summary = {}
    for folder, title, mode in cases:
        vti = root / folder / "damage.vti"
        if not vti.exists():
            print(f"skip {folder}: {vti} missing (run the example first)")
            continue
        damage, dims = load_vti_damage(vti)
        png_bytes = render_slices(damage, title, mode=mode)
        png_path = root / folder / "assets" / "slices.png"
        png_path.parent.mkdir(parents=True, exist_ok=True)
        png_path.write_bytes(png_bytes)
        b64 = base64.b64encode(png_bytes).decode("ascii")
        summary[folder] = {
            "title": title,
            "dims": dims,
            "max_damage": float(damage.max()),
            "frac_gt_0p1": float((damage > 0.1).mean()),
            "frac_gt_0p5": float((damage > 0.5).mean()),
            "png_path": str(png_path.relative_to(root.parent.parent)),
            "png_b64": b64,
        }
        print(
            f"{folder}: dims={dims}  max d={damage.max():.3f}  "
            f"frac>0.1={(damage > 0.1).mean():.4f}  frac>0.5={(damage > 0.5).mean():.4f}  "
            f"-> {png_path.relative_to(root.parent.parent)}"
        )

    bundle = root / "_slice_bundle.json"
    bundle.write_text(json.dumps(summary, indent=2))
    print(f"bundle -> {bundle}")
    return summary


if __name__ == "__main__":
    main()

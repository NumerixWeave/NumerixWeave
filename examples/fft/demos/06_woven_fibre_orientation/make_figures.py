"""Render the woven-fibre-orientation anisotropy figures for demo 06.

Loads the committed demo output (the ``.vti`` snapshot written by ``run.py``)
and renders three off-screen, publication-quality PyVista PNGs that make the
per-tow (warp vs weft) anisotropy *visible*:

    1. microstructure  — the 3D plain weave coloured by phase (matrix / warp /
       weft), clipped so the interleaved tow architecture shows.
    2. von Mises stress — Cauchy ``σ = J⁻¹ P Fᵀ`` (``J = det F``) reduced to
       ``σ_vm = √(3/2 s:s)`` with ``s = σ − (tr σ/3) I``; a slice through the
       weave where the warp-vs-weft stress asymmetry is plain.
    3. strain          — Green–Lagrange ``E = ½(FᵀF − I)``, the shear component
       ``E_xy`` on a slice, again revealing warp ≠ weft.

The dumped fields are the finite-strain PK1 stress ``P`` and deformation
gradient ``F`` (both non-symmetric 3×3, stored as 9 cell-data components on a
24³ ``ImageData``). The orientation/physics design is documented in
``README.md``: warp tows (+25°) and weft tows (−25°) are the *same* HGO fibre
material differing only by their local orientation, and the off-axis ``F_xy``
shear loads the warp family along its fibre while leaving the weft relatively
unloaded — so the two tow families carry different stress.

Run (off-screen, no display needed on macOS):

    uv run python examples/fft/demos/06_woven_fibre_orientation/make_figures.py

Writes ``figures/{microstructure,von_mises,strain}.png`` next to this script
and prints the per-phase mean stress/strain numbers used in the deck captions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv

pv.OFF_SCREEN = True

HERE = Path(__file__).parent
VTI = (
    HERE
    / ".."
    / ".."
    / ".."
    / ".."
    / "results"
    / "sim06_woven_fibre_orientation"
    / "sim06_woven_fibre_orientation_t000000.vti"
).resolve()
FIG_DIR = HERE / "figures"

GRID = (24, 24, 24)

# --- warm "paper" palette, matched to the FEM demo deck -------------------
BG = "#f5efe0"  # --bg paper
C_MATRIX = "#d9cdb0"  # muted sand (soft Neo-Hookean background)
C_WARP = "#a72929"  # --brick: warp (+25°), in fibre tension -> hot
C_WEFT = "#1e3a5f"  # --accent navy: weft (-25°), relatively unloaded -> cool
TEXT = "#1a1814"
# Sequential field colormap that reads well on the paper background.
FIELD_CMAP = "inferno"


def load_fields() -> tuple[np.ndarray, np.ndarray, np.ndarray, pv.ImageData]:
    """Read the demo ``.vti`` and return ``(P, F, phase)`` as voxel arrays.

    ``P`` / ``F`` come back shaped ``(24, 24, 24, 3, 3)`` and ``phase`` shaped
    ``(24, 24, 24)``, matching the canonical chunk-dump (C-order) convention.
    The vti cell data is flattened Fortran-order over the voxel grid, so we
    reshape with ``order="F"`` to recover that layout.
    """
    if not VTI.exists():
        raise FileNotFoundError(
            f"demo output not found: {VTI}\n"
            "Run the demo first:\n"
            "  TI_BACKEND=cpu uv run python "
            "examples/fft/demos/06_woven_fibre_orientation/run.py"
        )
    grid = pv.read(VTI)
    phase = grid.cell_data["phase_indicator"].reshape(GRID, order="F")
    p_flat = grid.cell_data["P"].reshape(*GRID, 3, 3, order="F")
    f_flat = grid.cell_data["F"].reshape(*GRID, 3, 3, order="F")
    return p_flat, f_flat, phase, grid


def cauchy_von_mises(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Per-voxel von Mises of the Cauchy stress ``σ = J⁻¹ P Fᵀ``."""
    j = np.linalg.det(f)  # (24,24,24)
    sigma = np.einsum("...ij,...kj->...ik", p, f) / j[..., None, None]
    tr = np.trace(sigma, axis1=-2, axis2=-1)
    s = sigma - (tr / 3.0)[..., None, None] * np.eye(3)
    return np.sqrt(1.5 * np.einsum("...ij,...ij->...", s, s))


def green_lagrange(f: np.ndarray) -> np.ndarray:
    """Per-voxel Green–Lagrange strain ``E = ½(FᵀF − I)`` (full 3×3)."""
    c = np.einsum("...ki,...kj->...ij", f, f)
    return 0.5 * (c - np.eye(3))


def _voxel_grid_with_scalar(phase: np.ndarray, scalar: np.ndarray | None = None) -> pv.ImageData:
    """Build a fresh 24³ ImageData carrying ``phase`` (+ optional scalar) on cells."""
    grid = pv.ImageData(dimensions=(GRID[0] + 1, GRID[1] + 1, GRID[2] + 1))
    grid.cell_data["phase"] = phase.flatten(order="F").astype(np.int32)
    if scalar is not None:
        grid.cell_data["field"] = scalar.flatten(order="F")
    return grid


def _phase_legend(plotter: pv.Plotter) -> None:
    """Matrix/warp/weft colour legend, placed bottom-left."""
    plotter.add_legend(
        [
            ["matrix (Neo-Hookean)", C_MATRIX],
            ["warp tow  (+25deg)", C_WARP],
            ["weft tow  (-25deg)", C_WEFT],
        ],
        bcolor=BG,
        border=True,
        size=(0.32, 0.16),
        loc="lower left",
        face="rectangle",
    )


def fig_microstructure(phase: np.ndarray) -> np.ndarray:
    """3D weave coloured by phase, clipped to reveal the interleaved tows."""
    grid = _voxel_grid_with_scalar(phase)
    # Keep only the tow voxels (drop the matrix) so the interlace is visible,
    # then clip away a back corner so we look *into* the weave.
    tows = grid.threshold([0.5, 2.5], scalars="phase")
    clipped = tows.clip_box([12, 24, 12, 24, 0, 24], invert=True)

    p = pv.Plotter(off_screen=True, window_size=(1400, 1000))
    p.set_background(BG)
    p.add_mesh(
        clipped,
        scalars="phase",
        categories=True,
        clim=[1, 2],
        cmap=[C_WARP, C_WEFT],
        show_scalar_bar=False,
        show_edges=True,
        edge_color="#3a342a",
        line_width=0.4,
        ambient=0.35,
        diffuse=0.7,
        specular=0.1,
    )
    # Faint matrix shell for context (the surrounding Neo-Hookean block).
    shell = grid.threshold([-0.5, 0.5], scalars="phase").clip_box(
        [12, 24, 12, 24, 0, 24], invert=True
    )
    p.add_mesh(shell, color=C_MATRIX, opacity=0.10, show_scalar_bar=False)
    _phase_legend(p)
    p.add_text(
        "Plain-weave architecture: interleaved warp (+25deg) and weft (-25deg) tows",
        position="upper_left",
        font_size=12,
        color=TEXT,
    )
    p.camera_position = "iso"
    p.camera.azimuth = 35
    p.camera.elevation = 18
    p.camera.zoom(1.25)
    img = p.screenshot(str(FIG_DIR / "microstructure.png"), return_img=True)
    p.close()
    return img


def _scalar_bar_args(bar_title: str) -> dict:
    """Vertical scalar bar styled for the paper palette, with non-overlapping labels."""
    return {
        "title": bar_title,
        "color": TEXT,
        "title_font_size": 26,
        "label_font_size": 20,
        "n_labels": 4,
        "fmt": "%.3f",
        "vertical": True,
        "position_x": 0.88,
        "position_y": 0.18,
        "width": 0.06,
        "height": 0.62,
    }


def _field_tow_plot(
    phase: np.ndarray,
    scalar: np.ndarray,
    *,
    title: str,
    bar_title: str,
    out: str,
    clim: tuple[float, float] | None = None,
    cmap: str = FIELD_CMAP,
    symmetric: bool = False,
) -> np.ndarray:
    """Render the 3D tow volumes coloured by ``scalar`` (warp vs weft side by side).

    Colouring the tow *bodies* (not a flat slice through mostly-matrix) puts the
    two fibre families next to each other so the warp-vs-weft contrast in the
    field is read directly. The faint matrix shell gives spatial context.
    """
    grid = _voxel_grid_with_scalar(phase, scalar)
    tows = grid.threshold([0.5, 2.5], scalars="phase")  # warp + weft only
    clipped = tows.clip_box([12, 24, 12, 24, 0, 24], invert=True)

    if clim is None:
        tow_vals = scalar[phase > 0]
        if symmetric:
            m = float(np.nanpercentile(np.abs(tow_vals), 99))
            clim = (-m, m)
        else:
            clim = (float(np.nanmin(tow_vals)), float(np.nanpercentile(tow_vals, 99)))

    p = pv.Plotter(off_screen=True, window_size=(1400, 1000))
    p.set_background(BG)
    p.add_mesh(
        clipped,
        scalars="field",
        cmap=cmap,
        clim=clim,
        show_edges=True,
        edge_color="#3a342a",
        line_width=0.3,
        ambient=0.4,
        diffuse=0.65,
        specular=0.08,
        scalar_bar_args=_scalar_bar_args(bar_title),
    )
    # Faint matrix shell for spatial context.
    shell = grid.threshold([-0.5, 0.5], scalars="phase").clip_box(
        [12, 24, 12, 24, 0, 24], invert=True
    )
    p.add_mesh(shell, color=C_MATRIX, opacity=0.08, show_scalar_bar=False)
    # Outline the warp / weft tow families so colour -> tow mapping is explicit.
    for pid, col in ((1, C_WARP), (2, C_WEFT)):
        fam = grid.threshold([pid - 0.5, pid + 0.5], scalars="phase").clip_box(
            [12, 24, 12, 24, 0, 24], invert=True
        )
        if fam.n_cells:
            edges = fam.extract_feature_edges(
                boundary_edges=True, feature_edges=False, manifold_edges=False
            )
            if edges.n_points:
                p.add_mesh(edges, color=col, line_width=2.5)
    p.add_text(title, position="upper_left", font_size=12, color=TEXT)
    p.add_legend(
        [["warp tow  (+25deg)", C_WARP], ["weft tow  (-25deg)", C_WEFT]],
        bcolor=BG,
        border=True,
        size=(0.30, 0.11),
        loc="lower left",
        face="line",
    )
    p.camera_position = "iso"
    p.camera.azimuth = 35
    p.camera.elevation = 18
    p.camera.zoom(1.2)
    img = p.screenshot(str(FIG_DIR / out), return_img=True)
    p.close()
    return img


def per_phase_stats(scalar: np.ndarray, phase: np.ndarray) -> dict[str, float]:
    """Mean (and max) of ``scalar`` over each phase, for the deck captions."""
    out: dict[str, float] = {}
    for pid, name in ((0, "matrix"), (1, "warp"), (2, "weft")):
        m = phase == pid
        out[f"{name}_mean"] = float(scalar[m].mean())
        out[f"{name}_max"] = float(scalar[m].max())
    return out


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    p, f, phase, _ = load_fields()

    vm = cauchy_von_mises(p, f)
    e = green_lagrange(f)
    exy = e[..., 0, 1]

    fig_microstructure(phase)
    _field_tow_plot(
        phase,
        vm,
        title="Cauchy von Mises stress on the tows (warp light up, weft stay soft)",
        bar_title="sigma_vM",
        out="von_mises.png",
    )
    _field_tow_plot(
        phase,
        exy,
        title="Green-Lagrange shear strain E_xy on the tows (warp vs weft differ)",
        bar_title="E_xy",
        out="strain.png",
        cmap="RdBu_r",
        symmetric=True,
    )

    vm_stats = per_phase_stats(vm, phase)
    exy_stats = per_phase_stats(exy, phase)
    pxx_stats = per_phase_stats(p[..., 0, 0], phase)

    print(f"vti source : {VTI}")
    print(f"figures    : {FIG_DIR}")
    print(
        "phase volume fractions  "
        f"matrix={float((phase == 0).mean()):.3f}  "
        f"warp={float((phase == 1).mean()):.3f}  "
        f"weft={float((phase == 2).mean()):.3f}"
    )
    print("\n-- per-phase means (the anisotropy) --")
    print(
        "von Mises sigma_vM   "
        f"matrix={vm_stats['matrix_mean']:.4f}  "
        f"warp={vm_stats['warp_mean']:.4f}  "
        f"weft={vm_stats['weft_mean']:.4f}  "
        f"(warp/weft = {vm_stats['warp_mean'] / vm_stats['weft_mean']:.2f}x)"
    )
    print(
        "PK1 P_xx             "
        f"matrix={pxx_stats['matrix_mean']:+.4f}  "
        f"warp={pxx_stats['warp_mean']:+.4f}  "
        f"weft={pxx_stats['weft_mean']:+.4f}  "
        f"(warp/weft = {pxx_stats['warp_mean'] / pxx_stats['weft_mean']:.2f}x)"
    )
    print(
        "Green-Lagrange E_xy  "
        f"matrix={exy_stats['matrix_mean']:.4f}  "
        f"warp={exy_stats['warp_mean']:.4f}  "
        f"weft={exy_stats['weft_mean']:.4f}"
    )


if __name__ == "__main__":
    main()

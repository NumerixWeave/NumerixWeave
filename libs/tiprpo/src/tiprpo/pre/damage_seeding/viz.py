"""Optional Plotly diagnostics for damage seeding; Plotly (``nw-tiprpo[viz]``) is imported lazily."""

from __future__ import annotations

from typing import Any

import numpy as np

from .spectral import _make_xyz_mesh, _normalize_spacing

Spacing = float | tuple[float, float, float]


def _require_plotly() -> tuple[Any, Any]:
    """Return Plotly helpers or explain how to install the visualization extra."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError(
            "PF-CZM visualization requires the optional 'viz' extra; "
            "install it with `pip install nw-tiprpo[viz]`."
        ) from exc
    return go, make_subplots


def visualize_damage_pre_post(
    *,
    d_pre: np.ndarray,
    d_post: np.ndarray,
    origin: np.ndarray,
    h: Spacing,
    ds: int = 2,
    iso_min: float = 0.2,
    iso_max: float = 0.98,
    surface_count: int = 3,
    opacity: float = 0.15,
    show_slices: bool = False,
    slice_axis: str = "z",
    slice_index: int | None = None,
    title: str = "Damage field: pre vs post relaxation",
) -> Any:
    """Plot pre/post damage isosurfaces with optional value histograms."""
    go, make_subplots = _require_plotly()
    d_pre = np.asarray(d_pre, dtype=float)
    d_post = np.asarray(d_post, dtype=float)
    if d_pre.shape != d_post.shape:
        raise ValueError("d_pre and d_post must have the same shape.")
    if d_pre.ndim != 3:
        raise ValueError("d_pre/d_post must be 3D arrays.")
    if ds < 1:
        raise ValueError("ds must be >= 1.")

    d0 = d_pre[::ds, ::ds, ::ds]
    d1 = d_post[::ds, ::ds, ::ds]
    Xg, Yg, Zg = _make_xyz_mesh(origin=np.asarray(origin, float), h=h, shape=d_pre.shape, ds=ds)
    xf, yf, zf = Xg.ravel(), Yg.ravel(), Zg.ravel()
    v0, v1 = d0.ravel(), d1.ravel()

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "scene"}, {"type": "scene"}]],
        subplot_titles=("Pre-relaxation", "Post-relaxation"),
    )
    for column, values in ((1, v0), (2, v1)):
        fig.add_trace(
            go.Isosurface(
                x=xf,
                y=yf,
                z=zf,
                value=values,
                isomin=iso_min,
                isomax=iso_max,
                surface_count=surface_count,
                opacity=opacity,
                caps={"x_show": False, "y_show": False, "z_show": False},
            ),
            row=1,
            col=column,
        )

    if show_slices:
        axis = slice_axis.lower()
        if axis not in ("x", "y", "z"):
            raise ValueError("slice_axis must be 'x', 'y', or 'z'.")
        nx, ny, nz = d0.shape
        if slice_index is None:
            slice_index = {"x": nx // 2, "y": ny // 2, "z": nz // 2}[axis]
        fig2 = make_subplots(rows=1, cols=2, subplot_titles=("Pre histogram", "Post histogram"))
        fig2.add_trace(go.Histogram(x=v0, nbinsx=60), row=1, col=1)
        fig2.add_trace(go.Histogram(x=v1, nbinsx=60), row=1, col=2)
        fig2.update_layout(title="Damage value histograms (downsampled)")
        fig2.show()

    fig.update_layout(title=title, height=600, margin={"l": 0, "r": 0, "t": 50, "b": 0})
    for scene_id in ("scene", "scene2"):
        fig.layout[scene_id].aspectmode = "data"
    fig.show()
    return fig


def plot_damage_slices_pre_post(
    *,
    d_pre: np.ndarray,
    d_post: np.ndarray,
    origin: np.ndarray,
    h: Spacing,
    axis: str = "z",
    index: int | None = None,
    ds: int = 1,
    show_diff: bool = True,
    show_contours: bool = False,
    contour_count: int = 12,
    zmin: float = 0.0,
    zmax: float = 1.0,
    diff_range: float | None = None,
    title: str = "Damage slices: pre vs post",
) -> Any:
    """Plot aligned pre/post 2D damage slices and optionally their difference."""
    go, make_subplots = _require_plotly()
    d_pre = np.asarray(d_pre, dtype=float)
    d_post = np.asarray(d_post, dtype=float)
    if d_pre.shape != d_post.shape:
        raise ValueError("d_pre and d_post must have the same shape.")
    if d_pre.ndim != 3:
        raise ValueError("d_pre/d_post must be 3D arrays.")
    if ds < 1:
        raise ValueError("ds must be >= 1.")
    axis = axis.lower()
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be 'x', 'y', or 'z'.")

    d0 = d_pre[::ds, ::ds, ::ds]
    d1 = d_post[::ds, ::ds, ::ds]
    nx, ny, nz = d0.shape
    if index is None:
        index = {"x": nx // 2, "y": ny // 2, "z": nz // 2}[axis]
    if axis == "x" and not 0 <= index < nx:
        raise ValueError(f"index must be in [0,{nx - 1}] for axis='x'")
    if axis == "y" and not 0 <= index < ny:
        raise ValueError(f"index must be in [0,{ny - 1}] for axis='y'")
    if axis == "z" and not 0 <= index < nz:
        raise ValueError(f"index must be in [0,{nz - 1}] for axis='z'")

    origin = np.asarray(origin, dtype=float).reshape(3)
    hx, hy, hz = _normalize_spacing(h)
    if axis == "z":
        s0, s1 = d0[:, :, index], d1[:, :, index]
        x, y = origin[0] + np.arange(nx) * ds * hx, origin[1] + np.arange(ny) * ds * hy
        xlab, ylab, plane_label = "x", "y", f"z = {origin[2] + index * ds * hz:.6g}"
    elif axis == "y":
        s0, s1 = d0[:, index, :], d1[:, index, :]
        x, y = origin[0] + np.arange(nx) * ds * hx, origin[2] + np.arange(nz) * ds * hz
        xlab, ylab, plane_label = "x", "z", f"y = {origin[1] + index * ds * hy:.6g}"
    else:
        s0, s1 = d0[index, :, :], d1[index, :, :]
        x, y = origin[1] + np.arange(ny) * ds * hy, origin[2] + np.arange(nz) * ds * hz
        xlab, ylab, plane_label = "y", "z", f"x = {origin[0] + index * ds * hx:.6g}"

    diff = s1 - s0
    ncols = 3 if show_diff else 2
    fig = make_subplots(
        rows=1,
        cols=ncols,
        subplot_titles=("Pre", "Post", "Post - Pre") if show_diff else ("Pre", "Post"),
        horizontal_spacing=0.06,
    )

    def add_heatmap(
        column: int, data: np.ndarray, vmin: float, vmax: float, colorbar_title: str
    ) -> None:
        fig.add_trace(
            go.Heatmap(
                x=x,
                y=y,
                z=data.T,
                zmin=vmin,
                zmax=vmax,
                colorbar={"title": colorbar_title} if column == ncols else None,
            ),
            row=1,
            col=column,
        )
        if show_contours:
            fig.add_trace(
                go.Contour(
                    x=x,
                    y=y,
                    z=data.T,
                    showscale=False,
                    contours={"start": vmin, "end": vmax, "size": (vmax - vmin) / contour_count},
                    line={"width": 1},
                ),
                row=1,
                col=column,
            )

    add_heatmap(1, s0, zmin, zmax, "d")
    add_heatmap(2, s1, zmin, zmax, "d")
    if show_diff:
        if diff_range is None:
            magnitude = float(np.max(np.abs(diff)))
            diff_range = magnitude if magnitude > 0 else 1e-12
        add_heatmap(3, diff, -diff_range, diff_range, "Δd")
    for column in range(1, ncols + 1):
        fig.update_xaxes(title_text=xlab, row=1, col=column)
        fig.update_yaxes(title_text=ylab, row=1, col=column)
    fig.update_layout(
        title=f"{title} ({plane_label}, ds={ds})",
        height=520,
        margin={"l": 40, "r": 40, "t": 70, "b": 40},
    )
    fig.show()
    return fig

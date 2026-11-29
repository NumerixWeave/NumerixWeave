"""Matplotlib slice views: :func:`plot_slice` and :func:`plot_phase_indicator`.

Per-phase arrays put the phase axis FIRST here: ``(n_phases, nx, ny[, nz])``. Both return
a ``Figure`` without calling ``plt.show()``.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from matplotlib.figure import Figure


def _resolve_index(size: int, index: int | Literal["middle"]) -> int:
    """Return an integer slice index, resolving the ``'middle'`` sentinel."""
    if index == "middle":
        return size // 2
    if not isinstance(index, int):
        raise TypeError(f"index must be int or 'middle', got {type(index).__name__!r}")
    if not (0 <= index < size):
        raise IndexError(f"index {index} is out of bounds for axis of size {size}")
    return index


def _slice_3d(field: np.ndarray, axis: int, index: int | Literal["middle"]) -> np.ndarray:
    """Take the 2-D slice of a 3-D array along ``axis`` at ``index``."""
    idx = _resolve_index(field.shape[axis], index)
    return np.take(field, idx, axis=axis)


def plot_slice(
    field: np.ndarray,
    axis: int,
    index: int | Literal["middle"] = "middle",
    **kwargs: object,
) -> Figure:
    """Plot a 2-D slice of a 3-D field or of each phase of a 4-D ``(n_phases, nx, ny, nz)`` field.

    ``index`` may be ``'middle'``; ``kwargs`` go to ``imshow``. A 2-D field is shown whole
    with a ``UserWarning``.
    """
    import matplotlib.pyplot as plt

    ndim = field.ndim

    if ndim == 2:
        if axis >= 2:
            warnings.warn(
                f"plot_slice: field is 2-D but axis={axis} >= 2; returning the "
                "full 2-D array as the slice.",
                UserWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                "plot_slice: field is 2-D; returning it as-is (no slice taken).",
                UserWarning,
                stacklevel=2,
            )
        fig, ax = plt.subplots()
        ax.imshow(field.T, aspect="auto", **kwargs)  # type: ignore[arg-type]
        ax.set_title("slice (2-D field)")
        return fig

    if ndim == 3:
        sliced = _slice_3d(field, axis, index)
        fig, ax = plt.subplots()
        ax.imshow(sliced.T, aspect="auto", **kwargs)  # type: ignore[arg-type]
        ax.set_title(f"axis={axis}, index={_resolve_index(field.shape[axis], index)}")
        return fig

    if ndim == 4:
        n_phases = field.shape[0]
        ncols = min(n_phases, 4)
        nrows = (n_phases + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, squeeze=False)
        for ph in range(n_phases):
            row, col = divmod(ph, ncols)
            sliced = _slice_3d(field[ph], axis, index)
            axes[row, col].imshow(sliced.T, aspect="auto", **kwargs)  # type: ignore[arg-type]
            axes[row, col].set_title(
                f"phase {ph} | axis={axis}, idx={_resolve_index(field[ph].shape[axis], index)}"
            )
        for ph in range(n_phases, nrows * ncols):
            row, col = divmod(ph, ncols)
            axes[row, col].set_visible(False)
        fig.tight_layout()
        return fig

    raise ValueError(f"plot_slice expects a 2-D, 3-D, or 4-D array; got ndim={ndim}")


def plot_phase_indicator(
    phis: np.ndarray,
    **kwargs: object,
) -> Figure:
    """Plot the argmax phase label of ``(n_phases, nx, ny[, nz])`` (middle z-slice in 3-D).

    ``kwargs`` go to ``imshow``; ``cmap`` defaults to a discrete tab10 colormap.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    if phis.ndim < 3:
        raise ValueError(
            f"plot_phase_indicator expects at least 3-D input (n_phases, nx, ny[, nz]); "
            f"got ndim={phis.ndim}"
        )

    if phis.ndim == 4:
        mid_z = phis.shape[-1] // 2
        phis_2d = phis[..., mid_z]
    else:
        phis_2d = phis

    labels = np.argmax(phis_2d, axis=0)

    n_phases = phis_2d.shape[0]

    if "cmap" not in kwargs:
        tab_colors = plt.cm.tab10.colors  # type: ignore[attr-defined]
        cmap = ListedColormap(list(tab_colors[:n_phases]))
        kwargs = {**kwargs, "cmap": cmap}

    fig, ax = plt.subplots()
    im = ax.imshow(labels.T, aspect="auto", vmin=-0.5, vmax=n_phases - 0.5, **kwargs)  # type: ignore[arg-type]
    cbar = fig.colorbar(im, ax=ax, ticks=list(range(n_phases)))
    cbar.set_label("phase index")
    ax.set_title("phase indicator (argmax)")
    return fig

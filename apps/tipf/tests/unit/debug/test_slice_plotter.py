"""Slice and phase-indicator plots render matplotlib figures from numpy fields."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")


@pytest.mark.unit
def test_plot_slice_on_3d_array_returns_figure():
    from matplotlib.figure import Figure

    from tipf.debug.slice_plotter import plot_slice

    field_3d = np.random.default_rng(42).standard_normal((8, 10, 12))
    assert isinstance(plot_slice(field_3d, axis=2, index="middle"), Figure)


@pytest.mark.unit
def test_plot_phase_indicator_on_per_phase_simplex_returns_figure():
    """Input layout is ``(n_phases, nx, ny)``; the helper argmaxes over axis 0."""
    from matplotlib.figure import Figure

    from tipf.debug.slice_plotter import plot_phase_indicator

    n_phases, nx, ny = 3, 8, 6
    flat = np.random.default_rng(7).dirichlet(alpha=(1.0,) * n_phases, size=nx * ny)
    phis = flat.T.reshape(n_phases, nx, ny)
    assert isinstance(plot_phase_indicator(phis), Figure)

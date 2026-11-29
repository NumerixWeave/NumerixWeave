"""Strategy-comparison harness (tipf.compare): boundary-aware free energy, report-row
assembly and the CSV schema, on stubbed models and trajectories. Taichi-free."""

from __future__ import annotations

import csv
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


def test_free_energy_distinguishes_periodic_wrap_from_neumann_zero_flux():
    from tipf.compare import _free_energy

    phi = np.zeros((4, 3), dtype=np.float64)
    phi[-1, :] = 1.0
    common = {"dx": 1.0, "W": 0.0, "kappa": 2.0, "delta_f": 0.0}

    periodic = _free_energy(SimpleNamespace(**common, bc="periodic"), phi)
    neumann = _free_energy(SimpleNamespace(**common, bc="neumann"), phi)

    assert periodic == pytest.approx(6.0)
    assert neumann == pytest.approx(3.0)
    assert periodic > neumann


def test_free_energy_rejects_unknown_model_bc():
    from tipf.compare import _free_energy

    model = SimpleNamespace(dx=1.0, W=0.0, kappa=1.0, delta_f=0.0, bc="mixed")
    with pytest.raises(ValueError, match="model BC"):
        _free_energy(model, np.zeros((3, 3), dtype=np.float64))


def _fake_plan(codes: tuple[str, ...]) -> SimpleNamespace:
    """Stand-in for a compiled BoundaryPlan exposing only ``face_codes``."""
    return SimpleNamespace(face_codes=lambda field_name: tuple(codes))


def test_free_energy_mixed_axes_wrap_only_for_periodic_pairs():
    """Only periodic face pairs add wrap edges in a mixed configuration."""
    from tipf.compare import _free_energy

    phi = np.zeros((4, 3), dtype=np.float64)
    phi[-1, :] = 1.0
    common = {"dx": 1.0, "W": 0.0, "kappa": 2.0, "delta_f": 0.0}

    x_periodic = SimpleNamespace(
        **common,
        compiled_boundary_plan=_fake_plan(("periodic", "periodic", "neumann", "neumann")),
    )
    y_periodic = SimpleNamespace(
        **common,
        compiled_boundary_plan=_fake_plan(("neumann", "neumann", "periodic", "periodic")),
    )
    # x wraps: 3 in-domain x-edges of weight 1 (jump at row 2->3) + 3 wrap
    # x-edges (row 3->0) = 6; y is uniform, so the y policy adds nothing.
    assert _free_energy(x_periodic, phi) == pytest.approx(6.0)
    # y wraps instead: only the 3 in-domain x-edges remain.
    assert _free_energy(y_periodic, phi) == pytest.approx(3.0)


def test_free_energy_dirichlet_faces_add_no_exterior_edge():
    """Dirichlet faces count like Neumann: in-domain edges only, no wrap."""
    from tipf.compare import _free_energy

    phi = np.zeros((4, 3), dtype=np.float64)
    phi[-1, :] = 1.0
    common = {"dx": 1.0, "W": 0.0, "kappa": 2.0, "delta_f": 0.0}

    dirichlet_x = SimpleNamespace(
        **common,
        compiled_boundary_plan=_fake_plan(("dirichlet", "dirichlet", "neumann", "neumann")),
    )
    uniform_dirichlet = SimpleNamespace(**common, bc="dirichlet")
    assert _free_energy(dirichlet_x, phi) == pytest.approx(3.0)
    assert _free_energy(uniform_dirichlet, phi) == pytest.approx(3.0)


def test_free_energy_resolves_codes_through_bound_runtime_fallback():
    """A model exposing only the bound runtime (``boundary.plan``) resolves too."""
    from tipf.compare import _free_energy

    phi = np.zeros((4, 3), dtype=np.float64)
    phi[-1, :] = 1.0
    model = SimpleNamespace(
        dx=1.0,
        W=0.0,
        kappa=2.0,
        delta_f=0.0,
        boundary=SimpleNamespace(plan=_fake_plan(("periodic", "periodic", "neumann", "neumann"))),
    )
    assert _free_energy(model, phi) == pytest.approx(6.0)


def test_free_energy_density_fallback_uses_rank_generic_volume_element():
    """The ``energy_density`` fallback integrates with dV = dx**ndim."""
    from tipf.compare import _free_energy

    density = np.ones((2, 2, 2), dtype=np.float64)
    model = SimpleNamespace(
        dx=0.5,
        energy_density=SimpleNamespace(to_numpy=lambda: density),
    )
    # 8 unit-density cells x (0.5)^3 volume each = 1.0.
    assert _free_energy(model, np.zeros((2, 2, 2))) == pytest.approx(1.0)


def test_free_energy_3d_volume_element_and_wrap():
    """The rank-generic path uses dV = dx**ndim and per-axis wrap edges."""
    from tipf.compare import _free_energy

    dx = 0.5
    phi = np.zeros((3, 3, 3), dtype=np.float64)
    phi[-1, :, :] = 1.0
    model = SimpleNamespace(
        dx=dx,
        W=0.0,
        kappa=2.0,
        delta_f=0.0,
        compiled_boundary_plan=_fake_plan(("periodic",) * 6),
    )
    # x-edges: 9 in-domain jumps (row 1->2) + 9 wrap jumps (row 2->0), each
    # (1/dx)^2 = 4 -> grad_sq sums to 72; E = (kappa/2) * 72 * dx^3 = 9.0.
    assert _free_energy(model, phi) == pytest.approx(9.0)


def test_report_rows_and_csv_schema(tmp_path: Any) -> None:
    """Rows carry dt/cfl, iteration means and dphi vs the reference; absent
    diagnostics are blank CSV cells; an unknown reference raises."""
    from tipf.compare import CSV_COLUMNS, StrategyRun, assemble_rows, energy_is_monotone, write_csv

    phi_ref = np.zeros((4, 4))
    phi_ref[1, 1] = 1.0
    phi_other = phi_ref.copy()
    phi_other[2, 2] = 0.5
    runs = [
        StrategyRun(
            kind="explicit_fd",
            n_steps=10,
            dt=1.0,
            cfl=2.0,
            wall_s=0.10,
            lin_iters=None,
            nonlin_iters=None,
            energy_trace=[3.0, 2.0, 1.0],
            phi_final=phi_ref,
        ),
        StrategyRun(
            kind="imex_fd",
            n_steps=5,
            dt=2.0,
            cfl=2.0,
            wall_s=0.20,
            lin_iters=[8, 8, 9, 7, 8],
            nonlin_iters=None,
            energy_trace=[3.0, 2.0, 2.5],
            phi_final=phi_other,
        ),
    ]

    ref_row, other_row = assemble_rows(runs, reference="explicit_fd")
    assert ref_row.strategy == "explicit_fd"
    assert ref_row.dphi_inf_vs_ref == 0.0
    assert ref_row.dt_over_cfl == pytest.approx(0.5)
    assert ref_row.lin_iters_per_step is None
    assert ref_row.nonlin_iters_per_step is None
    assert ref_row.energy_monotone is True
    assert other_row.strategy == "imex_fd"
    assert other_row.dphi_inf_vs_ref == pytest.approx(0.5)
    assert other_row.dt_over_cfl == pytest.approx(1.0)
    assert other_row.lin_iters_per_step == pytest.approx(8.0)
    assert other_row.energy_monotone is False

    out_csv = tmp_path / "report.csv"
    write_csv([ref_row, other_row], out_csv)
    with out_csv.open() as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        data = list(reader)
    assert [d["strategy"] for d in data] == ["explicit_fd", "imex_fd"]
    assert data[0]["lin_iters_per_step"] == "" and data[0]["nonlin_iters_per_step"] == ""
    assert data[0]["dphi_inf_vs_ref"] == "0.000e+00"
    assert data[1]["lin_iters_per_step"] == "8.00"
    assert data[1]["energy_monotone"] == "false"

    assert energy_is_monotone([3.0, 2.0, 1.0]) is True
    assert energy_is_monotone([1.0, 2.0]) is False
    assert energy_is_monotone([1.0, float("nan")]) is False

    with pytest.raises(ValueError, match="reference"):
        assemble_rows(runs, reference="implicit_fd")

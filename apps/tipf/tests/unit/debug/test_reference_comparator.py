"""Reference comparison localises the worst voxel; dihedral angles recover Young's equation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from tipf.debug.reference_comparator import (
    compare_dihedral_angle,
    compare_to_reference,
)
from tipf.Sim_managers.handoff import dump_continuous_handoff


def _make_snapshot(nx: int = 8, ny: int = 6, n_phases: int = 3, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed=seed)
    raw = rng.random((nx, ny, n_phases), dtype=np.float64)
    raw /= raw.sum(axis=-1, keepdims=True)
    xs = np.linspace(-1, 1, nx)
    ys = np.linspace(-1, 1, ny)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    c = np.exp(-(X**2 + Y**2)).reshape(nx, ny, 1)
    return {"phis": raw, "c": c}


def _build_symmetric_three_phase(nx: int = 128, ny: int = 128, sigma: float = 4.0) -> np.ndarray:
    """2-D 3-phase phis with a symmetric 120°-wedge triple junction at centre."""
    xs = np.arange(nx) - nx / 2 + 0.5
    ys = np.arange(ny) - ny / 2 + 0.5
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    deg = np.degrees(np.arctan2(Y, X))

    phase0 = ((deg > 30) & (deg <= 150)).astype(np.float64)
    phase1 = ((deg > 150) | (deg <= -90)).astype(np.float64)
    phase2 = ((deg > -90) & (deg <= 30)).astype(np.float64)
    phis = np.stack([phase0, phase1, phase2], axis=-1)

    smoothed = np.stack(
        [gaussian_filter(phis[..., k], sigma=sigma) for k in range(3)],
        axis=-1,
    )
    s = smoothed.sum(axis=-1, keepdims=True)
    s = np.where(s > 0, s, 1.0)
    return smoothed / s


class TestCompareToReference:
    @pytest.mark.unit
    def test_identical_trajectories_pass(self):
        actual = _make_snapshot(seed=0)
        reference = {"phis": actual["phis"].copy(), "c": actual["c"].copy()}

        report = compare_to_reference(actual, reference)

        assert report.aggregate_verdict is True
        assert set(report.fields.keys()) == {"phis", "c"}
        for name, stats in report.fields.items():
            assert stats.passed, f"field {name} failed: {stats}"
            assert stats.max_abs_error == 0.0
            assert stats.max_rel_error == 0.0

    @pytest.mark.unit
    def test_diverging_trajectory_reports_correct_worst_voxel(self):
        actual = _make_snapshot(seed=1)
        reference = {"phis": actual["phis"].copy(), "c": actual["c"].copy()}

        offset_voxel = (3, 2, 1)
        injected_delta = 0.5
        actual["phis"][offset_voxel] += injected_delta

        report = compare_to_reference(actual, reference)

        assert report.aggregate_verdict is False
        assert report.fields["phis"].passed is False
        assert report.fields["c"].passed is True
        assert report.fields["phis"].worst_voxel == offset_voxel
        assert report.fields["phis"].max_abs_error == pytest.approx(injected_delta, rel=1e-12)


class TestDihedralAngle:
    @pytest.mark.unit
    def test_dihedral_angle_recovers_youngs_eq_on_grooved_field(self, tmp_path):
        """gamma_12 = gamma_13 = gamma_23 = 1 → all openings 60° within 2°."""
        phis = _build_symmetric_three_phase(nx=128, ny=128, sigma=4.0)

        archive = tmp_path / "handoff_continuous.npz"
        dump_continuous_handoff(archive, phis, step=0, t=0.0, dt=0.0)

        report = compare_dihedral_angle(
            archive,
            gamma_12=1.0,
            gamma_13=1.0,
            gamma_23=1.0,
            atol_degrees=2.0,
            fit_radius=8,
        )

        assert report.aggregate_verdict is True
        assert len(report.junctions) == 1
        junction = report.junctions[0]
        for expected, measured, dev in zip(
            junction.expected_degrees,
            junction.measured_degrees,
            junction.deviation_degrees,
        ):
            assert expected == pytest.approx(60.0, abs=1e-9)
            assert dev < 2.0, (
                f"deviation {dev:.3f}° exceeds 2° tolerance "
                f"(measured={measured:.3f}°, expected={expected:.3f}°)"
            )
        assert junction.passed is True

"""Invariant checkers pass on conforming data and localise violations; StepWalker steps and enforces them."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tipf.debug.invariants import (
    check_concentration_conservation,
    check_energy_monotonicity,
    check_simplex_invariant,
)


class TestSimplexInvariant:
    @pytest.mark.unit
    def test_passes_on_exact_simplex(self):
        phis = np.zeros((3, 4, 2))
        phis[..., 0] = 0.3
        phis[..., 1] = 0.7

        report = check_simplex_invariant(phis, atol=1e-10)

        assert report.name == "simplex"
        assert report.passed is True
        assert report.max_deviation < 1e-10
        assert report.worst_voxel is None

    @pytest.mark.unit
    def test_fails_and_localises_worst_voxel(self):
        rng = np.random.default_rng(42)
        raw = rng.random((5, 6, 3))
        phis = raw / raw.sum(axis=-1, keepdims=True)
        perturbation = 0.05
        phis[2, 3, 0] += perturbation

        report = check_simplex_invariant(phis, atol=1e-10)

        assert report.passed is False
        assert report.max_deviation >= perturbation - 1e-14
        assert report.worst_voxel == (2, 3)


class TestConcentrationConservation:
    @pytest.mark.unit
    def test_passes_on_mass_conserving_history(self):
        """Periodic rolls of one field redistribute but conserve mass."""
        rng = np.random.default_rng(0)
        c0 = rng.random((16, 16))
        c_history = [np.roll(c0, shift=i, axis=0) for i in range(5)]

        report = check_concentration_conservation(c_history, dx=1.0e-9, rtol=1e-12)

        assert report.name == "mass_conservation"
        assert report.passed is True, report.details
        assert report.max_deviation < 1e-12
        assert report.worst_voxel is None

    @pytest.mark.unit
    def test_fails_with_sink(self):
        rng = np.random.default_rng(1)
        c0 = rng.random((16, 16)) + 1.0
        c_history = [c0 - 1.0e-3 * i for i in range(5)]

        report = check_concentration_conservation(c_history, dx=1.0e-9, rtol=1e-6)

        assert report.passed is False, report.details
        assert report.max_deviation > 1e-6


class TestEnergyMonotonicity:
    @pytest.mark.unit
    def test_passes_on_decreasing_history(self):
        report = check_energy_monotonicity([10.0, 9.5, 9.1, 8.8, 8.6, 8.5], rtol=1e-6)

        assert report.name == "energy_monotonicity"
        assert report.passed is True, report.details
        assert report.max_deviation == 0.0

    @pytest.mark.unit
    def test_fails_on_injected_uptick(self):
        energies = [10.0, 9.5, 9.1, 9.6, 8.8]
        rtol = 1e-6

        report = check_energy_monotonicity(energies, rtol=rtol)

        assert report.passed is False, report.details
        assert report.max_deviation > rtol * abs(energies[0])
        assert "worst_step=3" in report.details


class TestStepWalker:
    @pytest.mark.taichi
    def test_step_once_advances_one_step_and_snapshot_tracks_it(
        self, live_manager: Any, taichi_initialized: Any
    ) -> None:
        if taichi_initialized is None:
            pytest.skip("taichi not installed")

        from tipf.debug.field_dumper import DebugSnapshot
        from tipf.debug.step_walker import StepWalker

        walker = StepWalker(live_manager)
        assert walker._step == 0
        walker.step_once()
        assert walker._step == 1
        walker.step_once()
        assert walker._step == 2

        snap = walker.snapshot()
        assert isinstance(snap, DebugSnapshot)
        assert snap.step == 2
        assert isinstance(snap.phis, np.ndarray)
        assert snap.phis.size > 0

    @pytest.mark.taichi
    def test_step_until_stops_at_predicate_or_max_steps(
        self, live_manager: Any, taichi_initialized: Any
    ) -> None:
        if taichi_initialized is None:
            pytest.skip("taichi not installed")

        from tipf.debug.step_walker import StepWalker

        walker = StepWalker(live_manager)
        walker.step_until(lambda w: True)
        assert walker._step == 0
        walker.step_until(lambda w: w._step >= 3, max_steps=10)
        assert walker._step == 3

        walker.step_until(lambda w: False, max_steps=4)
        assert walker._step == 7

    @pytest.mark.taichi
    def test_assert_invariants_passes_on_trajectory_and_raises_on_violation(
        self, live_manager: Any, taichi_initialized: Any
    ) -> None:
        """A clean trajectory passes; an off-simplex voxel raises with the simplex report's details."""
        if taichi_initialized is None:
            pytest.skip("taichi not installed")

        from tipf.debug.step_walker import StepWalker

        walker = StepWalker(live_manager)
        for _ in range(3):
            walker.step_once()
        assert len(walker._history.c) >= 2
        assert len(walker._history.energy) >= 2
        walker.assert_invariants()

        model = live_manager._legacy_model
        phis_arr = model.phis.to_numpy()
        phis_arr[(0,) * (phis_arr.ndim - 1)] = 5.0
        model.phis.from_numpy(phis_arr)
        expected = check_simplex_invariant(phis_arr)
        assert not expected.passed

        with pytest.raises(AssertionError) as exc_info:
            walker.assert_invariants()
        assert str(exc_info.value) == expected.details

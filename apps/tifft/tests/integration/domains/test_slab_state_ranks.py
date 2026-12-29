"""Symbols, voxel state and the spectral actions on x slabs against the serial ones.

The ranks are loopback processes on the CPU. The serial action is the full complex transform of
the nine components, so it shares neither the half spectrum nor the row batches with the slabs.
"""

from __future__ import annotations

import pytest
import taichi as ti
import tifft_slab_state_programs as prog

from tidist.testing import RankFailure, RankTimeout, run_ranks

RTOL = 1e-10
RUN = {
    "timeout": 900,
    "transport_timeout": 600,
    "ti_init_kwargs": {"default_fp": ti.f64, "fast_math": False},
}

SCHEMES = [
    ("Standard", "Standard", "component"),
    ("Standard", "Standard", "plane"),
    ("Central", "Central", "component"),
    ("Rotated", "Rotated", "component"),
    ("Rotated", "Standard", "plane"),
    ("Rotated", "Standard", "native"),
    ("FD", "FD", "plane"),
    ("FD", "Standard", "native"),
]


@pytest.mark.parametrize(
    ("ranks", "dims"),
    [(3, (7, 5, 6)), (3, (8, 6, 4)), (3, (5, 7, 9)), (4, (4, 4, 4))],
)
def test_symbols_equal_the_serial_slices(ranks, dims):
    results = run_ranks(ranks, prog.symbols, dims, SCHEMES, **RUN)
    for rank, by_scheme in enumerate(results):
        for scheme, (error, null, dc, _) in by_scheme.items():
            assert error < 1e-12, (rank, scheme)
            assert null == 0, (rank, scheme)
            # The mode (0, 0, 0) is on rank 0; at (0, y0, 0) every symbol here is nonzero, except
            # where y0 is a pinned Nyquist mode.
            if rank == 0:
                assert dc, scheme
            elif dims[1] % 2:
                assert not dc, (rank, scheme)
    for scheme in SCHEMES:
        # Taking the storage index for the mode must be far outside the tolerance.
        assert max(r[scheme][3] for r in results) > 1e-3


def test_state_is_sharded_and_its_means_are_global(tmp_path):
    dims = (7, 5, 6)
    results = run_ranks(3, prog.state, dims, str(tmp_path), **RUN)
    for rank, (errors, facts, present, _, refused) in enumerate(results):
        assert max(errors.values()) < RTOL, (rank, errors)
        assert facts[0] == facts[1]
        assert facts[0].mat_ids == (0, 1, 2)
        assert facts[0].pf_assembly == "het"
        assert present == ([0, 1, 2] if rank == 2 else [0, 1])
        assert "a DistributedFFT is needed on x slabs" in refused.pop("no transform")
        for name, message in refused.items():
            assert message == f"{name} is not available on x slabs"
    serial = results[0][3][1]
    voxel_fields = set(serial) - {"Xis", "Xis_imag"}
    for name in voxel_fields:
        assert sum(r[3][0][name] for r in results) == serial[name], name
    half = (dims[2] // 2 + 1) / dims[2]
    for name in ("Xis", "Xis_imag"):
        assert sum(r[3][0][name] for r in results) == pytest.approx(half * serial[name])


SMALL, FINITE = "small_strain", "finite_strain"


@pytest.mark.parametrize(
    ("ranks", "dims", "formulation", "freq", "nyquist"),
    [
        (3, (7, 5, 9), SMALL, "Standard", "component"),
        (3, (8, 6, 4), SMALL, "Standard", "component"),
        (3, (8, 6, 4), SMALL, "Standard", "plane"),
        (3, (8, 6, 4), SMALL, "Rotated", "native"),
        (3, (7, 5, 6), SMALL, "FD", "native"),
        (4, (4, 4, 4), SMALL, "Central", "component"),
        (3, (7, 5, 9), FINITE, "Standard", "component"),
        (3, (8, 6, 4), FINITE, "Rotated", "component"),
        (3, (7, 5, 6), FINITE, "Standard", "plane"),
        (3, (8, 6, 4), FINITE, "Rotated", "native"),
        (3, (8, 6, 4), FINITE, "FD", "component"),
        (3, (7, 5, 6), FINITE, "FD", "native"),
        (3, (7, 5, 9), FINITE, "Central", "component"),
        (3, (8, 6, 4), FINITE, "Central", "plane"),
    ],
)
def test_mechanical_actions_equal_the_serial_ones(
    tmp_path, ranks, dims, formulation, freq, nyquist
):
    options = {"formulation": formulation, "freq": freq, "nyquist": nyquist}
    results = run_ranks(ranks, prog.projection, dims, str(tmp_path), options, **RUN)
    for rank, (errors, transposed, transforms, refused) in enumerate(results):
        assert ("matched" in errors) == (formulation == SMALL)
        assert max(errors.values()) < RTOL, (rank, errors)
        assert transposed > 1e-3
        assert transforms == (12, 12)  # four actions of three rows
        assert refused == ["the tangent probe is not available on x slabs"]


@pytest.mark.parametrize(
    ("backend", "dtype", "tolerance"),
    [("numpy", "float32", 1e-4), ("stand-in", "float64", RTOL)],
)
def test_mechanical_actions_in_single_precision_and_behind_cufft(
    tmp_path, backend, dtype, tolerance
):
    options = {"formulation": SMALL, "freq": "Rotated", "nyquist": "component"}
    results = run_ranks(
        3, prog.projection, (7, 5, 6), str(tmp_path), options, backend, dtype, **RUN
    )
    for rank, (errors, transposed, *_) in enumerate(results):
        assert max(errors.values()) < tolerance, (rank, errors)
        assert transposed > 1e-3


def _check_mixed_rows(results, tolerance):
    for rank, (errors, coupling, _, lame, calls) in enumerate(results):
        assert max(errors.values()) < tolerance, (rank, errors)
        # The wave enters row 0 only; what it leaves in the others comes from the coupling.
        assert min(coupling.values()) > 0.05, coupling
        assert lame == results[0][3]
        assert calls == (4, 3 * 10)
    # The mean tangent of a slab differs, so a local mean would not pass.
    assert max(own for _, _, own, _, _ in results) > 1e-2


@pytest.mark.parametrize(
    ("ranks", "dims", "freq", "nyquist"),
    [
        (3, (7, 5, 9), "Standard", "component"),
        (3, (8, 6, 4), "Standard", "plane"),
        (3, (8, 6, 4), "Rotated", "native"),
        (3, (7, 5, 6), "FD", "native"),
        (4, (4, 4, 5), "FD", "component"),
        (3, (8, 6, 5), "Central", "component"),
    ],
)
def test_the_projections_that_mix_rows_equal_the_serial_ones(tmp_path, ranks, dims, freq, nyquist):
    options = {"freq": freq, "nyquist": nyquist}
    _check_mixed_rows(run_ranks(ranks, prog.mixed_rows, dims, str(tmp_path), options, **RUN), RTOL)


@pytest.mark.parametrize(
    ("backend", "dtype", "tolerance"),
    [("numpy", "float32", 1e-4), ("stand-in", "float64", RTOL)],
)
def test_the_projections_that_mix_rows_in_single_precision_and_behind_cufft(
    tmp_path, backend, dtype, tolerance
):
    options = {"freq": "FD", "nyquist": "component"}
    results = run_ranks(
        3, prog.mixed_rows, (7, 5, 6), str(tmp_path), options, backend, dtype, **RUN
    )
    _check_mixed_rows(results, tolerance)


def _check_phase(results, dims, tolerance):
    for rank, (errors, _, (mass, held)) in enumerate(results):
        assert max(errors.values()) < tolerance, (rank, errors)
        assert ("probed diagonal" in errors) == (dims[0] * dims[1] * dims[2] <= 100)
        assert mass == results[0][2][0]
        assert held == (1.0 if rank == 0 else 0.0)  # the voxel (0, 0, 0) of the grid
    # Each of these is a mistake that the comparison has to see.
    for name in results[0][1]:
        assert max(wrong[name] for _, wrong, _ in results) > 1e-2, name


@pytest.mark.parametrize("assembly", ["het", "hom"])
@pytest.mark.parametrize(
    ("ranks", "dims", "options"),
    [
        (3, (4, 5, 4), {}),
        (3, (7, 5, 9), {}),
        (4, (8, 6, 4), {"nyquist": "plane"}),
        (3, (8, 6, 4), {"freq": "Rotated", "nyquist": "native"}),
        (3, (8, 6, 4), {"freq": "FD", "Lap_freq": "FD"}),
        (3, (4, 6, 4), {"freq": "Rotated", "Lap_freq": "Rotated", "nyquist": "plane"}),
        (3, (7, 6, 5), {"freq": "Central", "Lap_freq": "Central"}),
    ],
)
def test_the_phase_operators_equal_the_serial_ones(tmp_path, ranks, dims, options, assembly):
    results = run_ranks(ranks, prog.phase, dims, str(tmp_path), options, assembly, **RUN)
    _check_phase(results, dims, RTOL)


@pytest.mark.parametrize(
    ("backend", "dtype", "tolerance"),
    [("numpy", "float32", 1e-4), ("stand-in", "float64", RTOL)],
)
def test_the_phase_operators_in_single_precision_and_behind_cufft(
    tmp_path, backend, dtype, tolerance
):
    dims = (7, 6, 4)
    results = run_ranks(3, prog.phase, dims, str(tmp_path), {}, "het", backend, dtype, **RUN)
    _check_phase(results, dims, tolerance)


@pytest.mark.parametrize(
    ("ranks", "dims", "backend", "dtype", "tolerance"),
    [
        (3, (8, 6, 4), "numpy", "float64", RTOL),
        (3, (7, 5, 9), "numpy", "float64", RTOL),
        (4, (4, 4, 4), "numpy", "float64", RTOL),
        (3, (8, 6, 4), "numpy", "float32", 1e-4),
        (3, (8, 6, 4), "stand-in", "float64", RTOL),
    ],
)
def test_the_displacement_preconditioners_equal_the_serial_ones(
    ranks, dims, backend, dtype, tolerance
):
    results = run_ranks(ranks, prog.displacement, dims, backend, dtype, **RUN)
    even = all(n % 2 == 0 for n in dims)
    for rank, (errors, _, own_mean) in enumerate(results):
        assert ("jacobi" in errors) == even
        assert max(errors.values()) < tolerance, (rank, errors)
        assert (own_mean is not None) == even
    # A reference or a mean of one slab alone would be far off.
    assert max(own_reference for _, own_reference, _ in results) > 1e-2
    if even:
        assert max(own_mean for *_, own_mean in results) > 1e-3


def test_the_displacement_preconditioners_refuse_on_every_rank_alike():
    results = run_ranks(3, prog.displacement_refusals, (8, 6, 4), **RUN)
    expected = {
        "rebuild with own reference": "the input of ranks [1, 2] differs from that of rank 0",
        "rebuild fails on one rank": "rank 1: ",
        "own reference": "the input of ranks [1, 2] differs from that of rank 0",
        "not positive definite": "not SPD",
        "channels": "needs 3 channels",
        "no diagonal": "its diagonal before applying it",
        "nan": "contains NaN/Inf",
        "negative": "is not positive: min=-1.0",
        "shape": "the diagonal has the shape",
    }
    for outcomes, kept, changed in results:
        assert outcomes == results[0][0]
        for name, message in expected.items():
            assert message in outcomes[name], (name, outcomes[name])
        assert len(kept) == 2 and all(kept.values()), kept
        assert changed == [True, True]


def test_a_residual_of_the_whole_grid_on_one_rank_ends_the_job(tmp_path):
    with pytest.raises(RankFailure) as caught:
        run_ranks(3, prog.whole_grid_on_one_rank, (8, 6, 4), str(tmp_path), **RUN)
    failure = caught.value
    assert not isinstance(failure, RankTimeout), str(failure)
    assert failure.exitcodes[1] == 1
    for rank in range(3):
        assert (tmp_path / f"rank{rank}-good").exists()
        assert not (tmp_path / f"rank{rank}-whole").exists()
        assert rank not in failure.stacks, f"rank {rank} hung and was stopped: {failure}"


def test_a_problem_on_one_rank_is_raised_on_every_rank(tmp_path):
    results = run_ranks(3, prog.one_rank_differs, (7, 5, 6), str(tmp_path), **RUN)
    for messages, usable in results:
        assert messages == results[0][0]
        phases, memory, channels, arrays, ranks = messages
        assert "the input of ranks [1] differs from that of rank 0" in phases
        assert "rank 1: MemoryError: no room for the state" in memory
        assert "needs 3 channels" in channels
        assert "needs Taichi fields" in arrays
        assert "3 ranks need at least as many x planes" in ranks
        assert usable

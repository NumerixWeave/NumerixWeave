"""Whole x-slab runs on the code path of the ``nccl`` transport, without a GPU.

``TorchTensorTransport(device="cpu")`` is that transport with CPU tensors and gloo in place of CUDA
tensors and NCCL. The blocks of the transform are only copied, and every reduction is the same fold
in rank order, so each number of a run has the bits of the loopback run. What the CPU cannot show
is the order of CUDA streams; that needs a run on two GPUs.
"""

from __future__ import annotations

import numpy as np
import pytest
import tifft_slab_run_programs as prog
from tifft_restart_programs import launch_each

pytest.importorskip("torch.distributed")

FAMILIES = {
    # fence of the transport, grid, changes of the config
    "elastic": ("stream", (7, 6, 5), {"parallel": {"check_exchanges": True}}),
    "reference": ("sync", (5, 4, 6), {"mechanical": {"preconditioner": "reference_green"}}),
    "damage": ("stream", (6, 5, 4), {
        "damage": "het", "mechanical": {"rtol": 1e-6}, "phi_solver": {"rtol": 1e-6},
        "stagger": {"stagger_phi_tol": 1e-3, "stagger_strain_tol": 1e-3}}),
    "bounded-damage": ("sync", (6, 5, 4), {
        "damage": "het", "stagger": {"kkt_tol": 1e-4, "line_search": "armijo"},
        "phi_solver": {"type": "fista", "stop_units": "gradient"}}),
    "bounded-newton": ("stream", (6, 5, 4), {
        "damage": "het", "stagger": {"kkt_tol": 1e-4, "line_search": "armijo", "pff_lhs_mode": "newton"},
        "phi_solver": {"type": "fista", "stop_units": "gradient", "maxiter": 4000,
                       "lipschitz_mode": "analytic", "diagonal_preconditioner": True}}),
    "plastic": ("sync", (5, 4, 6), {"law": "j2"}),
    "finite-plastic": ("stream", (3, 3, 3), {"law": "finite-j2"}),
}  # fmt: skip
"""The runs are compared bit for bit, so the damaged ones may stop early."""
NUMBERS = ("residual", "threshold", "scale", "iterations", "newton", "phase", "reference")


@pytest.fixture(scope="module")
def runs(kernels, tmp_path_factory):
    """Per family what each of two ranks returns, on tensors and over loopback."""
    root = tmp_path_factory.mktemp("families")
    loopback, tensors = [], []
    for name, (fence, dims, changes) in FAMILIES.items():
        folder = root / name
        folder.mkdir()
        loopback.append((prog.deck(folder, "loopback", dims, **changes),))
        deck = prog.deck(folder, "tensors", dims, **changes)
        tensors.append((deck, str(folder / "store"), fence))
    want = launch_each(kernels, 2, prog.simulate, loopback)
    got = launch_each(kernels, 2, prog.simulate_on_tensors, tensors)
    return dict(zip(FAMILIES, zip(got, want, strict=True), strict=True))


@pytest.mark.parametrize("family", FAMILIES)
def test_a_run_on_tensors_has_the_bits_of_the_loopback_run(runs, family):
    got, want = runs[family]
    for (history, modes, used), (reference, reference_modes) in zip(got, want, strict=True):
        assert modes == reference_modes
        assert len(history) == len(reference) == 3
        for step, expected in zip(history, reference, strict=True):
            for name in ("strain", "stress", "damage"):
                np.testing.assert_array_equal(step[name], expected[name])
            np.testing.assert_array_equal(step["average"], expected["average"])
            for name, value in expected["history"].items():
                np.testing.assert_array_equal(step["history"][name], value)
            assert {k: step[k] for k in NUMBERS} == {k: expected[k] for k in NUMBERS}
        # The blocks of the transform are messages in buffers of the transport, and the sums of the
        # Krylov solver are reductions of such buffers: at least two per iteration. The gathers of
        # host values are those of the steps.
        assert used["name"] == "torch_gloo"
        assert used["buffers"] == {"Tensor"}
        assert used["posts"] > 0 and used["gathers"] > 0
        assert used["route"] == "device"
        iterations = sum(np.sum(step["iterations"]) for step in history)
        assert used["device reductions"] >= 2 * iterations > 0
        if family.startswith("bounded"):
            # Over the host goes only the agreement on the options of each bounded solve, and once
            # per run that on the space of the solver, the residual scale and the largest symbol:
            # nothing that a kernel sums or maximises in an iteration.
            first, *later = used["phase solves"]
            assert first[1] <= first[0] + 3
            assert sum(solves for solves, _ in later) > 0
            assert all(over_host == solves for solves, over_host in later)

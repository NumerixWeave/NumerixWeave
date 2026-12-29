"""An x-slab run behind cuFFT on one GPU against the serial run on the same GPU."""

from __future__ import annotations

import gc
import json

import numpy as np
import pytest
import taichi as ti
import tifft_slab_run_programs as prog

import tidist
from tifft.Math import cufft_fields

DIMS = (9, 8, 10)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"fft": {"mechanical_scheme": "rotated", "nyquist": "native"}},
        {"mechanical": {"preconditioner": "reference_green"}},
        {"damage": "het"},
        {
            "damage": "hom",
            "phi_solver": {"preconditioner": "history_spectral"},
            "stagger": {"max_stagger": 200},
        },
        {"law": "j2"},
        {"law": "stvk"},
        {"law": "finite-j2-inclusion"},
    ],
    ids=["standard", "rotated", "reference", "damage-jacobi", "damage-spectral",
         "plastic", "finite", "finite-plastic"],
)  # fmt: skip
def test_one_rank_behind_cufft_reproduces_the_serial_run(require_cufft, tmp_path, changes):
    histories = {}
    for name in ("serial", "slabs"):
        gc.collect()  # the objects of the last program go before the program
        ti.reset()
        ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
        if cufft_fields._engine_device_buffer() is None:
            pytest.skip("this Taichi build does not report field addresses")
        deck = prog.deck(tmp_path, name, DIMS, ranks=name == "slabs", **changes)
        histories[name], _ = prog.simulate(tidist.serial_context(), deck)
    for got, want in zip(histories["slabs"], histories["serial"], strict=True):
        damaged = "damage" in changes
        for name in ("strain", "stress", "damage") if damaged else ("strain", "stress"):
            error = np.abs(got[name] - want[name]).max()
            loose = damaged or "law" in changes
            assert error <= (1e-7 if loose else 1e-8) * np.abs(want[name]).max()
        if damaged:
            assert want["damage"].max() > 0.01
            assert got["phase"]["stagger_converged"]
            assert got["phase"]["stagger_iterations"] == want["phase"]["stagger_iterations"]
        elif "law" in changes:
            assert got["newton"] == want["newton"]
            for name, value in want["history"].items():
                assert np.abs(got["history"][name] - value).max() <= 1e-7 * np.abs(value).max()
        else:  # the last phase solve moves the damage after the last mechanical one
            assert got["certificate"]["converged"]
        if "mechanical" in changes:
            assert got["reference"] == pytest.approx(want["reference"], rel=1e-10)
            assert got["applications"] > 0
    manifest = json.loads((tmp_path / "slabs/manifest.json").read_text())
    assert manifest["fft_backend"] == "x_slab_cufft"
    assert manifest["cufft_fields"]["fence_mode"]

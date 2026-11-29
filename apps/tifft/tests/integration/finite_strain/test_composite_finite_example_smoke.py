"""The documented four-phase finite-strain example (``examples/fft/composite_boxel_4phase_finite``), end to end.

Every load step converges, Krylov actions replay the cached 9×9 tangents
without local solves, the frozen ``combo_*`` diagnostics are written, and no
accepted pair state has ``J^± ≤ 0`` in any emitted step.
"""

# NOTE: no ``from __future__ import annotations`` — ti.template() modules.

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tifft.domains.composite_boxel_finite_output import (
    FINITE_COMBO_DIAGNOSTIC_FIELDS,
    FINITE_COMBO_INT_SENTINEL,
    PHYSICAL_PHASE_IDS,
)

EXAMPLE_DIR = (
    Path(__file__).resolve().parents[5] / "examples" / "fft" / "composite_boxel_4phase_finite"
)
RUN_PATH = EXAMPLE_DIR / "run.py"

#: One pair boxel in f64: ``c⁺`` 8 + normal 24 + ``a`` 24 +
#: ``P_cache`` 72 + ``K4_cache`` 648 + four ``i32`` diagnostics 16.
PAIR_BOXEL_BYTES = 8 + 24 + 24 + 72 + 648 + 16


def _load_example_module():
    spec = importlib.util.spec_from_file_location("composite_boxel_4phase_finite_run", RUN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestFourPhaseFiniteExampleRun:
    def test_documented_example_runs_with_cached_tangents_and_admissible_states(
        self, tmp_path, monkeypatch
    ) -> None:
        """Runs, uses cached tangents, reports diagnostics, keeps every accepted J^± > 0."""
        monkeypatch.chdir(tmp_path)
        module = _load_example_module()
        out_path = tmp_path / "report.json"
        assert module.main(["--out", str(out_path)]) == 0
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        print("[finite-example]", json.dumps(payload["cached_tangent"], indent=2))
        print("[finite-example]", json.dumps(payload["diagnostics"], indent=2))
        print("[finite-example] performance:", payload["performance"])

        # --- (1) it runs -------------------------------------------------
        assert payload["formulation"] == "finite_strain"
        assert payload["n_steps"] >= 3
        assert payload["converged_per_step"] == [True] * payload["n_steps"]
        assert all(1 <= n <= 20 for n in payload["newton_iterations_per_step"]), payload[
            "newton_iterations_per_step"
        ]

        # --- (2) cached condensed tangents -------------------------------
        counters = payload["cached_tangent"]
        assert counters["krylov_only_solve_launches"] == 0, (
            "a pure Krylov action triggered a composite local solve — the "
            "cached-tangent invariant is broken"
        )
        assert counters["krylov_only_tangent_applications"] > 0, (
            "the Krylov probe never reached the cached tangent, so the "
            "zero-solve result above is vacuous"
        )
        assert counters["cached_k4_tangent_applications"] > counters["local_pair_solve_launches"], (
            counters
        )
        assert counters["local_pair_solve_launches"] > 0

        # --- (3) projection diagnostics ----------------------------------
        diagnostics = payload["diagnostics"]
        n_pair = diagnostics["populations"]["pair"]
        assert n_pair > 0
        assert diagnostics["failure_reasons"] == {"none": n_pair}
        assert sum(diagnostics["backprojection_counts"].values()) == n_pair
        assert sum(diagnostics["local_iterations"].values()) == n_pair
        assert diagnostics["taylor_failed_reason"] == "none"
        assert set(payload["output_fields"]) >= set(FINITE_COMBO_DIAGNOSTIC_FIELDS)

        # Four physical phase averages, all present, all finite.
        for p in PHYSICAL_PHASE_IDS:
            pk1 = payload["phase_pk1_averages"][str(p)]
            sigma = payload["phase_cauchy_averages"][str(p)]
            assert pk1 is not None and sigma is not None, f"phase {p} is absent"
            assert np.all(np.isfinite(np.asarray(pk1)))
            assert np.all(np.isfinite(np.asarray(sigma)))
        assert payload["pair_mixture_error"] < 1e-11
        assert payload["taylor_mixture_error"] < 1e-11
        total_mass = sum(payload["phase_reference_mass"][str(p)] for p in PHYSICAL_PHASE_IDS)
        assert total_mass == pytest.approx(float(np.prod(payload["grid_dims"])))

        # --- (4) no inadmissible accepted phase state, over the WHOLE run -
        assert diagnostics["J_plus_min"] > 0.0
        assert diagnostics["J_minus_min"] > 0.0

        results_dir = tmp_path / "results" / "composite_boxel_4phase_finite"
        steps = sorted(results_dir.glob("*.npz"))
        assert len(steps) == payload["n_steps"], [p.name for p in steps]
        j_plus_min = np.inf
        j_minus_min = np.inf
        for step_path in steps:
            with np.load(step_path) as archive:
                names = set(archive.files)
                assert set(FINITE_COMBO_DIAGNOSTIC_FIELDS) <= names, names
                assert {"P", "F"} <= names
                converged = archive["combo_local_converged"]
                pair_mask = converged != FINITE_COMBO_INT_SENTINEL
                assert int(np.count_nonzero(pair_mask)) == n_pair
                assert np.all(converged[pair_mask] == 1)
                assert np.all(archive["combo_failure_reason"][pair_mask] == 0)
                assert np.all(np.isfinite(archive["P"]))
                assert np.all(np.isfinite(archive["F"]))
                assert np.all(np.linalg.det(archive["F"].reshape(-1, 3, 3)) > 0.0)
                j_plus_min = min(j_plus_min, float(archive["combo_J_plus"][pair_mask].min()))
                j_minus_min = min(j_minus_min, float(archive["combo_J_minus"][pair_mask].min()))
        assert j_plus_min > 0.0, j_plus_min
        assert j_minus_min > 0.0, j_minus_min

        # --- compact memory per pair boxel, measured ------------------------
        # Per pair boxel in f64: c⁺ 8 + normal 24 + a 24 + P_cache 72 +
        # K4_cache 648 + four i32 diagnostics 16 = 792 bytes. Asserting the product
        # rather than a magnitude is what makes it a check of the layout
        # instead of a check that something was allocated.
        assert payload["performance"]["compact_composite_bytes"] == n_pair * (PAIR_BOXEL_BYTES), (
            f"{n_pair} pair boxels at {PAIR_BOXEL_BYTES} B each is "
            f"{n_pair * PAIR_BOXEL_BYTES} B; measured "
            f"{payload['performance']['compact_composite_bytes']} B"
        )
        print(
            f"[finite-example] over {len(steps)} emitted steps: "
            f"min J+ = {j_plus_min:.9f}, min J- = {j_minus_min:.9f}"
        )

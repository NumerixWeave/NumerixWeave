"""Output, run records and timers of an x-slab KKS ``implicit_fd`` run through the entry point."""

from __future__ import annotations

import json

import numpy as np
import pytest
from tipf_kks_implicit_programs import KKS_IMPLICIT_STEPS, rank_kks_implicit_run
from tipf_kks_slab_programs import violation
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

MODEL_FIELDS = {"phis", "D_phi_i", "c_i", "antitrapping_current"}


@pytest.mark.parametrize("update", ["subcycled", "linearly_implicit"])
def test_dumps_handoff_records_and_timers(update, tmp_path, monkeypatch) -> None:
    from tipf.parallel.export import export_field_dumps

    monkeypatch.setenv("NW_TIPF_TIMING", "1")
    name, ranks = "reservoir_2d", 2
    results = run_ranks(
        ranks,
        rank_kks_implicit_run,
        name,
        update,
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=900,
    )
    assert {r["checks"] for r in results} == {KKS_IMPLICIT_STEPS}
    out, serial = tmp_path / "x_slab" / name, tmp_path / "serial" / name
    (tmp_path / "export").mkdir()
    export_field_dumps(out, out_dir=tmp_path / "export")
    last = f"{name}_t{KKS_IMPLICIT_STEPS - 1:06d}.npz"
    for path, reference in (
        (tmp_path / "export" / last, serial / last),
        (out / "handoff_continuous.npz", serial / "handoff_continuous.npz"),
    ):
        with np.load(path) as got, np.load(reference) as expected:
            assert sorted(got.files) == sorted(expected.files)
            for key in ("phis", "c"):
                assert violation(got[key], expected[key], 1.0e-6) <= 1.0, (path.name, key)

    metadata = json.loads((out / "run_metadata.json").read_text())
    linear = update == "linearly_implicit"
    assert "parallel.decomposition" in metadata["experimental_options"]
    assert len(metadata["experimental_options"]) == (2 if linear else 1)
    run_record = json.loads((out / "parallel.json").read_text())
    assert len(run_record["kks_diagnostics"]) == KKS_IMPLICIT_STEPS

    exchanged = MODEL_FIELDS | ({"implicit_c_operand", "D_eff"} if linear else set())
    for rank in range(ranks):
        record = json.loads((out / f"parallel_rank{rank:04d}.json").read_text())
        assert set(record["exchange_bytes_per_refresh"]) == exchanged
        fields = {a["field"]: a for a in record["allocations"] if a["kind"] == "field"}
        storage = results[rank]["storage"]
        assert fields["implicit.gmres.V"]["shape"] == [61, storage[0] - 2, storage[1]]
        assert fields["implicit.gmres.V"]["components"] == 3
        assert {"implicit.phi_old", "implicit.c_i_old", "implicit.T_old"} <= set(fields)
        timers = record["timings"]["implicit"]
        assert timers["solve"]["count"] == KKS_IMPLICIT_STEPS
        if linear:
            assert {"implicit.c.b", "implicit.c.x", "implicit.c.cg.p"} <= set(fields)
            assert fields["implicit.c.operand"]["shape"] == storage
            # The lift of c is allocated for the solve on its free cells.
            assert "c.free_mask" in fields
            concentration = timers["concentration"]
            assert concentration["applications"] == concentration["matvec"]["count"] > 0
            assert concentration["exchange"]["refresh"]["count"] == concentration["applications"]
            coefficient = concentration["coefficient_exchange"]["refresh"]["count"]
            assert coefficient == KKS_IMPLICIT_STEPS
        else:
            assert "implicit.subcycle.c_i_old" in fields
            assert "concentration" not in timers

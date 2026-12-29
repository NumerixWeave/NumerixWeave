"""Output, run records and timers of an x-slab ``implicit_fd`` run through the entry point."""

from __future__ import annotations

import json

import numpy as np
import pytest
from tipf_implicit_slab_programs import IMPLICIT_SCENARIOS, IMPLICIT_STEPS, rank_implicit_run
from tipf_slab_programs import ti_init_kwargs, violation

from tidist.testing import run_ranks

RTOL = 1.0e-9


def _load(path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


@pytest.mark.parametrize(
    ("name", "krylov", "file_format"),
    [("implicit_2d_dirichlet_x", "gmres", "npz"), ("implicit_3d_mixed", "fgmres", "vti")],
)
def test_dumps_handoff_records_and_timers(name, krylov, file_format, tmp_path, monkeypatch) -> None:
    from tipf.parallel.export import export_field_dumps

    monkeypatch.setenv("NW_TIPF_TIMING", "1")
    ranks = 2
    results = run_ranks(
        ranks,
        rank_implicit_run,
        name,
        str(tmp_path),
        krylov,
        file_format,
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    assert {r["checks"] for r in results} == {IMPLICIT_STEPS}
    final = np.concatenate([r["phis"] for r in results], axis=0)
    assert violation(final, results[0]["serial_phis"], RTOL) <= 1.0

    out, serial_out = tmp_path / "x_slab" / name, tmp_path / "serial" / name
    if file_format == "npz":
        (tmp_path / "export").mkdir()
        export_field_dumps(out, out_dir=tmp_path / "export")
        for step in (0, 2, 4):
            dumped = _load(tmp_path / "export" / f"{name}_t{step:06d}.npz")
            reference = _load(serial_out / f"{name}_t{step:06d}.npz")
            assert sorted(dumped) == sorted(reference)
            assert violation(dumped["phis"], reference["phis"], RTOL) <= 1.0
    else:
        assert (out / f"{name}.pvd").is_file()
        assert len(list(out.glob("*.pvti"))) == 3
        assert len(list((out / "shards").glob("*.vti"))) == 3 * ranks
    handoff = _load(out / "handoff_continuous.npz")
    reference = _load(serial_out / "handoff_continuous.npz")
    assert sorted(handoff) == sorted(reference)
    assert violation(handoff["phis"], reference["phis"], RTOL) <= 1.0

    metadata = json.loads((out / "run_metadata.json").read_text())
    assert metadata["experimental_options"] == ["parallel.decomposition"]

    shape = IMPLICIT_SCENARIOS[name][0]
    owned = [-(-shape[0] // ranks), *shape[1:]]
    records = [
        json.loads((out / f"parallel_rank{rank:04d}.json").read_text()) for rank in range(ranks)
    ]
    for record in records:
        assert set(record["exchange_bytes_per_refresh"]) == {"phis"}
        fields = {a["field"]: a for a in record["allocations"] if a["kind"] == "field"}
        assert fields["implicit.x"]["shape"] == fields["implicit.F"]["shape"] == owned
        assert fields["implicit.phi_old"]["shape"] == [owned[0] + 2, *owned[1:]]
        # The basis is allocated for the longest restart, 60, plus one vector.
        basis = fields[f"implicit.{krylov}.V"]
        assert basis["shape"] == [61, *owned]
        assert basis["bytes"] == 61 * int(np.prod(owned)) * 8
        assert "implicit.newton.delta" in fields
        assert {"phis.dirichlet_values", "phis.free_mask"} <= set(fields)
        timers = record["timings"]["implicit"]
        assert timers["solve"]["count"] == IMPLICIT_STEPS
        assert timers["solve"]["seconds"] > 0.0 and timers["reductions"]["count"] > 0
        assert timers["newton_iterations"] >= IMPLICIT_STEPS
        # Every residual evaluation refreshes, and so does the accepted state of each step.
        refreshes = record["timings"]["exchange"]["refresh"]["count"]
        assert refreshes == timers["residual_evaluations"] + IMPLICIT_STEPS
    counts = [
        {k: v for k, v in r["timings"]["implicit"].items() if isinstance(v, int)} for r in records
    ]
    assert counts[0] == counts[1]

"""Global KKS diagnostics and run records of an x-slab run.

- Mass: on the shrunk 01a fixture (2-D, Neumann phis and c, antitrapping on) the global
  species inventory, summed over the owned cells of three ranks, keeps its initial value to
  1e-11 relative over the steps, as the serial conservation checks require, and matches the
  serial inventory to the same bound. The global simplex error and energy match the serial
  values.
- Records: through the distributed entry point, every rank's allocation records list the
  KKS fields at the storage shape (``D_phi_i`` with its phase axis), the exchanged fields
  report their bytes per refresh, and the partition Newton's unconverged count is a global
  sum, the same on every rank.
- Time step: ``dt`` and ``dt_c`` of an f64 model do not depend on Taichi's ``default_fp``;
  models built on ranks started with ``default_fp=f32`` get the f64 values exactly. The
  manager refuses that setup on every rank: its working dtype is not ``default_fp``.
- Diagnostics at output cadence: a run through the entry point records the global
  inventory, energy and simplex error of every dump in the run log, the shard manifest and
  ``parallel.json``, equal to the serial values.
"""

from __future__ import annotations

import numpy as np
from tipf_kks_slab_programs import rank_mass, rank_records, rank_timestep

from tidist.testing import run_ranks

MASS_RTOL = 1.0e-11


def _ti_f64() -> dict:
    import taichi as ti

    return {"default_fp": ti.f64}


def test_global_inventory_is_conserved_and_matches_serial(tmp_path) -> None:
    steps = 6
    results = run_ranks(
        3, rank_mass, "01a_case2_2d", str(tmp_path), steps, ti_init_kwargs=_ti_f64()
    )
    history = results[0]["history"]
    # Global reductions give the same bits on every rank.
    assert all(r["history"] == history for r in results)
    inventory = np.array([h["inventory"] for h in history])
    drift = np.max(np.abs(inventory - inventory[0]) / np.abs(inventory[0]))
    assert drift <= MASS_RTOL, drift
    serial = results[0]["serial_inventory"]
    assert np.max(np.abs(inventory - serial) / np.abs(serial)) <= MASS_RTOL
    final = results[0]["serial_diagnostics"]
    assert abs(history[-1]["simplex_error"] - final["simplex_error"]) <= 1.0e-14
    assert abs(history[-1]["energy"] - final["energy"]) <= 1.0e-10 * abs(final["energy"])


def test_records_list_the_kks_fields_and_the_global_newton_count(tmp_path) -> None:
    results = run_ranks(2, rank_records, "01a_case2_2d", str(tmp_path), ti_init_kwargs=_ti_f64())
    assert [r["steps"] for r in results] == [2, 2]
    assert len({r["newton"] for r in results}) == 1
    for r in results:
        record = r["record"]
        allocations = {entry["field"]: entry for entry in record["allocations"]}
        for name in ("phis", "c", "c_i", "antitrapping_current", "T", "M_field", "D_phi_i"):
            assert allocations[name]["storage_shape"] == r["storage"], name
        points = int(np.prod(r["storage"]))
        d_phi_i = allocations["D_phi_i"]
        assert d_phi_i["extra_axes"] == [3]
        assert d_phi_i["elements"] == points * 3 and d_phi_i["bytes"] == points * 3 * 8
        assert allocations["c_i"]["components"] == 3
        exchanged = record["exchange_bytes_per_refresh"]
        assert set(exchanged) == {"phis", "D_phi_i", "c_i", "antitrapping_current"}
        # One 13-point plane per neighbour: 3 phases, 3 D_phi_i, 3 c_i, 2 current components.
        plane = r["storage"][1]
        assert exchanged["D_phi_i"]["sent"] == plane * 3 * 8
        assert exchanged["antitrapping_current"]["sent"] == plane * 2 * 8


def test_dumps_record_the_global_kks_diagnostics(tmp_path) -> None:
    results = run_ranks(2, rank_records, "01a_case2_2d", str(tmp_path), ti_init_kwargs=_ti_f64())
    root = results[0]
    recorded = root["run_record"]["kks_diagnostics"]
    assert [(d["step"], d["epoch"]) for d in recorded] == [(0, 1), (1, 2)]
    entries = root["manifest"]["steps"]
    assert [e["diagnostics"] for e in entries] == [
        {k: d[k] for k in ("inventory", "energy", "simplex_error")} for d in recorded
    ]
    for d, serial in zip(recorded, root["serial_diagnostics"], strict=True):
        np.testing.assert_allclose(d["inventory"], serial["inventory"], rtol=MASS_RTOL)
        assert abs(d["energy"] - serial["energy"]) <= 1.0e-10 * abs(serial["energy"])
        assert abs(d["simplex_error"] - serial["simplex_error"]) <= 1.0e-14
    # One log line per dump, on rank 0 only.
    assert len(root["log"]) == 2 and "species inventory" in root["log"][0]
    assert results[1]["log"] == []


def test_f64_step_limits_do_not_depend_on_default_fp(tmp_path) -> None:
    import taichi as ti

    results = run_ranks(
        2, rank_timestep, "01a_case2_2d", str(tmp_path), ti_init_kwargs={"default_fp": ti.f32}
    )
    # time_step / t_f = 1e-9 / 1e-5 and dt_c = dx**2 / (2 dims D_max), D_max = 1e-10 * 1e13.
    expected = {"dt": 1.0e-9 / 1.0e-5, "dt_c": 1.0 / (2 * 2 * (1.0e-10 * (1.0e-5 / 1.0e-18)))}
    for r in results:
        assert {"dt": r["dt"], "dt_c": r["dt_c"]} == expected
    assert results[0]["serial_dt"] == expected["dt"]
    assert results[0]["serial_dt_c"] == expected["dt_c"]
    refusals = [r["refusal"] for r in results]
    assert all(r is not None and r["type"] == "ValueError" for r in refusals), refusals
    assert len({r["message"] for r in refusals}) == 1
    message = refusals[0]["message"]
    assert "ti_type='f64'" in message and "default_fp=f32" in message
    assert "init_taichi_from_env" in message

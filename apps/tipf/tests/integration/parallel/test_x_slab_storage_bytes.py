"""Device bytes per storage point of binary Allen-Cahn with Dirichlet faces (the bin1280 case).

An explicit run holds the neighbor map (36 B per point in 3-D) and the model fields
(``phis``, ``phis_rates``, ``energy_density``: 24 B in f64), nothing else at the grid size:
60 B per storage point, serial and on R = 2 loopback x-slabs. The Dirichlet faces are written
from their face values, so the lifting state (``g``, the free mask and the lift scratch,
20 B) is not allocated, and the rank records list none of it. A lifted IMEX run of the same
case does allocate it and records it.
"""

from __future__ import annotations

from tipf_storage_bytes_programs import rank_storage_bytes

from tidist.testing import run_ranks

#: Neighbor map (3 axes x 3 int32) plus phis, phis_rates and energy_density in f64.
EXPLICIT_BYTES_PER_POINT = 36 + 24
#: The 0-D model fields (dt and the like): a few scalars, whatever the grid size.
SCALAR_SLACK_BYTES = 64
#: Per storage point of an x-slab IMEX run, the dense fields: the 60 B of an explicit run, the
#: 20 B lifting state (``g`` 8 B, the int32 free mask 4 B, the lift scratch 8 B), the IMEX
#: state and rate (16 B) and the strategy's operand, right-hand side, solution, Helmholtz
#: scratch and the 13 MINRES vectors (8 B each, on the solver extent of the owned planes
#: rounded up, except the operand, which has the ghost planes). That is 206.4 B on the
#: 15 x 12 x 10 case at R = 2; the integer is the floor on every backend.
IMEX_SLAB_DENSE_BYTES_PER_POINT = 206
#: The fraction of a byte per point that the solver extent adds over the floor above.
IMEX_DENSE_FRACTION_PER_POINT = 0.5
#: The solvers' partial-sum bank: 2 lanes x 64 slots (up to 65536 elements) of f64 plus the two
#: f64 reduction scalars. A slot is one 128 B line on CPU (16 f64) and one f64 elsewhere.
PARTIAL_LANES, PARTIAL_SLOTS = 2, 64
CPU_SLOT_STRIDE, DEVICE_SLOT_STRIDE = 16, 1
REDUCTION_SCALAR_BYTES = 16
#: Scalar fields of the model and the strategy, whatever the grid size.
IMEX_SCALAR_SLACK_BYTES = 256
LIFT_RECORDS = {"phis.dirichlet_values", "phis.free_mask", "phis.lift_scratch"}


def _ti_f64() -> dict:
    import taichi as ti

    return {"default_fp": ti.f64}


def _runs(results: list[dict]) -> list[tuple[str, dict]]:
    runs = [(f"x_slab rank {r['rank']}", r["slab"]) for r in results]
    return [*runs, ("serial", results[0]["serial"])]


def test_explicit_dirichlet_run_holds_60_bytes_per_storage_point(tmp_path) -> None:
    results = run_ranks(
        2, rank_storage_bytes, str(tmp_path), "explicit_fd", timeout=600, ti_init_kwargs=_ti_f64()
    )
    for label, run in _runs(results):
        floor = EXPLICIT_BYTES_PER_POINT * run["points"]
        assert floor <= run["bytes"] <= floor + SCALAR_SLACK_BYTES, (
            label,
            run["bytes"] / run["points"],
        )
        assert not run["lift_allocated"], label
    for r in results:
        assert not LIFT_RECORDS & set(r["records"]), r["records"]


def test_lifted_imex_run_allocates_and_records_the_lifting_state(tmp_path) -> None:
    results = run_ranks(
        2, rank_storage_bytes, str(tmp_path), "imex_fd", timeout=600, ti_init_kwargs=_ti_f64()
    )
    for label, run in _runs(results):
        assert run["lift_allocated"], label
        # Operand, solver vectors and the lifting state on top of the explicit 60 B, plus the
        # partial-sum bank, whose padding differs between CPU and a device. The serial
        # strategy holds more per point than a slab, so it only gets the floor.
        stride = CPU_SLOT_STRIDE if run["cpu"] else DEVICE_SLOT_STRIDE
        bank = PARTIAL_LANES * PARTIAL_SLOTS * stride * 8 + REDUCTION_SCALAR_BYTES
        floor = IMEX_SLAB_DENSE_BYTES_PER_POINT * run["points"] + bank
        assert run["bytes"] >= floor, (label, run["bytes"] / run["points"])
        if label != "serial":
            ceiling = floor + IMEX_DENSE_FRACTION_PER_POINT * run["points"]
            assert run["bytes"] <= ceiling + IMEX_SCALAR_SLACK_BYTES, (
                label,
                run["bytes"] / run["points"],
            )
    for r in results:
        assert LIFT_RECORDS.issubset(r["records"]), r["records"]

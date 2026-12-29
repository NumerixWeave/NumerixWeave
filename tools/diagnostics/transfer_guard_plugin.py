"""Print per-test GUARD counts and optionally append iteration and solve JSON lines.

Use --transfer-guard-jsonl PATH or TRANSFER_GUARD_JSONL. Only the test body is
observed. Iterations are one-based and include attempted breakdown steps.
Restart work belongs to the preceding Arnoldi step. Standalone mixer proposals
and L-BFGS steps are grouped by instance for the duration of the test.
Section metrics are subsets of iteration totals. A summary averages over all
observed iterations, including ones in which the section did no work. Scalar, vector and matrix
argument bytes and seconds cover staging values in Taichi's launch context.
Host-wait statistics exclude staging seconds and setup (iteration zero).
Wall times may include first-use compilation. Steady-state means omit iterations
with a first observed field/component read, copy direction per field, or returning
kernel during the guard. Section steady-state means use the same qualifying rows.
With --transfer-guard-split or TRANSFER_GUARD_SPLIT=1, backlog_seconds times a
diagnostic sync immediately before each blocking crossing. This changes queue scheduling.
Compound field lookups can return a reference. Its subsequent component reads
carry the transferred bytes and wait. The test record includes whole-test
counts, unmeasured kinds within open rows (including setup), and outside-run counts.

Backlog belongs to the crossing that drains it. A child's setup may therefore
include work queued by its parent. For inclusive totals, follow parent_solve_id
and parent_iteration and include child setup. Standalone mixer sequences inside
a parent are grouped separately per parent iteration and summarized at guard exit.
Argument instrumentation locks and walks the Python stack, and each launch
rebuilds its argument-size tuple. Extra time between launches can shorten the
observed unsplit GPU wait.
"""

import json
import os
import time
from contextlib import ExitStack

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--transfer-guard-split",
        action="store_true",
        default=os.environ.get("TRANSFER_GUARD_SPLIT") == "1",
        help="Synchronize before each blocking crossing and report backlog separately.",
    )
    parser.addoption(
        "--transfer-guard-jsonl",
        default=os.environ.get("TRANSFER_GUARD_JSONL"),
        help="Append per-iteration measurements and solve summaries to PATH.",
        metavar="PATH",
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    from tisolvers.utils.transfer_guard import CATEGORIES, TransferGuard

    with ExitStack() as stack:
        path = item.config.getoption("--transfer-guard-jsonl")
        emit = None
        if path:
            output = stack.enter_context(open(path, "a", encoding="utf-8"))

            def emit(record):
                output.write(json.dumps({"test_id": item.nodeid, **record}) + "\n")

        guard = TransferGuard(on_record=emit, split=item.config.getoption("--transfer-guard-split"))
        start = time.perf_counter()
        with guard:
            yield
        if emit is not None:
            emit(
                {
                    "type": "test",
                    "counts": dict(guard.counts),
                    "unmeasured_in_iteration": dict(guard.unmeasured_in_iteration),
                    "outside_run": dict(guard.outside_run),
                }
            )
    wall = time.perf_counter() - start
    # The legacy GUARD line includes compound lookups in field_read.
    legacy = guard.counts.copy()
    legacy["field_read"] += guard.counts["component_lookup"]
    counts = " ".join(f"{c}={legacy[c]}" for c in CATEGORIES)
    print(f"\nGUARD {item.nodeid} wall={wall:.3f} {counts}", flush=True)


if __name__ == "__main__":
    print("A pytest plugin: run pytest with tools/diagnostics on PYTHONPATH and")
    print("-p transfer_guard_plugin [--transfer-guard-jsonl PATH] [--transfer-guard-split].")
    print(__doc__)

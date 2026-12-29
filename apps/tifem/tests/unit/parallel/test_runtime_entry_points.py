"""ParallelRun's exchange entry points on two loopback ranks.

A host array refused on one rank, or a nodal field one rank does not hold, must fail every
rank with the same ParallelFailure before any exchange or binding, within the run's timeout
rather than the transport's. Assemblies follow packing wrappers replaced before the run was
built and between a promise and its assembly, and leave the schedules as they were once the
wrapper is restored. The schedule argument of the base signature is accepted when it is the
field's schedule and refused otherwise.
"""

import pytest
import taichi as ti
from _helpers import parallel_runtime_programs as prog

from tidist.testing import run_ranks

RUN = {"ti_init_kwargs": {"default_fp": ti.f64}, "timeout": 300, "transport_timeout": 60}


@pytest.mark.parametrize("operation", ["assemble", "refresh"])
def test_a_host_array_refused_on_one_rank_fails_every_rank(operation):
    results = run_ranks(2, prog.host_buffer_on_one_rank, operation, **RUN)
    assert results[0] == results[1], results
    assert results[0].startswith("rank 1: ") and "writeable" in results[0], results


def test_a_field_missing_on_one_rank_fails_every_rank_before_binding():
    results = run_ranks(2, prog.field_missing_on_one_rank, **RUN)
    assert results[0] == results[1], results
    assert results[0].startswith("ranks bind different nodal fields"), results
    assert "Force_phi" in results[0]


def test_assemblies_follow_replacements_and_check_the_schedule():
    for rank, checks in enumerate(run_ranks(2, prog.replacements, **RUN)):
        failed = [name for name, ok in checks.items() if not ok]
        assert not failed, (rank, failed)

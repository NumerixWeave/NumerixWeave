"""The schedule factory's collective reads: a piece label that cannot be read, or layouts of
different kinds, on one rank fail every rank with the same error instead of leaving the
peers waiting in a gather."""

from __future__ import annotations

import pytest
from _helpers import tidist_guard_programs as prog

from tidist.testing import run_ranks

RUN = {"timeout": 60, "init_taichi": False, "transport_timeout": 30}


@pytest.mark.parametrize("via", ["nodes", "layout"])
def test_an_unreadable_label_on_one_rank_fails_every_rank(via):
    results = run_ranks(3, prog.unreadable_label, via, **RUN)
    errors = {r["error"] for r in results}
    assert len(errors) == 1, results
    (error,) = errors
    assert error is not None and "rank 1" in error and "no label" in error, error
    assert all(r["built"] == 0 for r in results)


def test_layouts_of_different_kinds_fail_every_rank():
    results = run_ranks(3, prog.mixed_kinds, **RUN)
    assert len(set(results)) == 1 and "different layout kinds" in results[0], results

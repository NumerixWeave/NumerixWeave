"""Collective admission on loopback ranks: two different stencil implementations with the same
requirements are admitted together, and any disagreement between peers (footprint,
ownership, capability, exchange order, an invalid or unsupported declaration) fails on every
rank with the same message before a schedule or field is allocated."""

from __future__ import annotations

import pytest
from _helpers import tidist_admission_programs as prog

from tidist.testing import run_ranks

RUN = {"timeout": 120}


def test_two_stencil_implementations_with_the_same_requirements_are_admitted():
    results = run_ranks(3, prog.two_stencils, **RUN)
    assert [r["implementation"] for r in results] == [
        "laplacian-5pt",
        "laplacian-split",
        "laplacian-5pt",
    ]
    # Each rank's interior Laplacian matches the serial one on the global grid within the
    # parity rule, and the stale-ghost case misses it by at least a thousand times.
    for result in results:
        assert result["honest"] <= 1.0, result
    assert max(r["broken"] for r in results) >= 1e3, results


@pytest.mark.parametrize(
    ("what", "phrase"),
    [
        ("footprint", "footprint"),
        ("ownership", "ownership"),
        ("capability", "capabilities"),
        ("order", "exchange order"),
        ("invalid", "rank 1"),
        ("unknown_capability", "teleport"),
        ("device_staging", "device_staging"),
        ("dtype", "dtype"),
        ("count", "rank 1 declares 2"),
        ("ownership_only", "ownership"),
    ],
)
def test_a_peer_mismatch_fails_on_every_rank_before_allocation(what, phrase):
    results = run_ranks(3, prog.peer_mismatch, what, init_taichi=False, **RUN)
    messages = {r["message"] for r in results}
    assert len(messages) == 1, results
    (message,) = messages
    assert message is not None and phrase in message, message
    assert all(r["built"] == 0 for r in results)


def test_matching_declarations_pass_without_allocation():
    results = run_ranks(2, prog.peer_mismatch, "none", init_taichi=False, **RUN)
    assert results == [{"message": None, "built": 0}] * 2


@pytest.mark.parametrize(
    ("case", "phrase"),
    [
        ("two_owners", "owned by both"),
        ("wrong_ghost_owner", "ghosts node 7"),
        ("duplicate_label", "both hold mesh piece 0"),
        ("consistent", None),
    ],
)
def test_mesh_ownership_is_checked_across_ranks(case, phrase):
    results = run_ranks(2, prog.ownership_mismatch, case, init_taichi=False, **RUN)
    messages = {r["message"] for r in results}
    assert len(messages) == 1, results
    (message,) = messages
    if phrase is None:
        assert message is None
    else:
        assert message is not None and phrase in message, message
    assert all(r["built"] == 0 for r in results)

"""The SNode-tree count and the per-program tree budget of ``tisolvers.utils.snode_trees``.

The conftest gives every test a fresh Taichi program. Budget tests lower the
module's limit instead of creating hundreds of trees, so a wrong guard can
never take this process past Taichi's real limit.
"""

import warnings

import pytest
import taichi as ti

from tisolvers.utils import snode_trees as st


def _tree(n=2):
    fb = ti.FieldsBuilder()
    f = ti.field(ti.f64)
    fb.dense(ti.i, n).place(f)
    return fb, f


@pytest.fixture
def budget(monkeypatch):
    """A clean measurement table and a 20-tree limit."""
    monkeypatch.setattr(st, "_MEASURED", {})
    monkeypatch.setattr(st, "SNODE_TREE_LIMIT", 20)
    return st


def _build(n_trees, kind="demo", phase="build"):
    keep = []

    @st.snode_tree_budget(kind, phase=phase)
    def build():
        for _ in range(n_trees):
            fb, f = _tree()
            keep.append((fb.finalize(), f))

    build()
    return keep


def test_count_matches_the_ids_taichi_assigns():
    assert st.snode_trees_in_use() == 0
    ids = []
    for expected in range(1, 5):
        fb, _ = _tree()
        ids.append(fb.finalize().id)
        assert st.snode_trees_in_use() == expected
    assert ids == [0, 1, 2, 3]
    x = ti.field(ti.f64, shape=3)
    assert st.snode_trees_in_use() == 4  # pending ti.root fields are not a tree yet
    x[0] = 1.0
    assert st.snode_trees_in_use() == 5


def test_count_is_zero_after_reset():
    for _ in range(3):
        _tree()[0].finalize()
    assert st.snode_trees_in_use() == 3
    ti.reset()
    assert st.snode_trees_in_use() == 0
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    assert st.snode_trees_in_use() == 0


def test_trees_freed_through_the_handles_are_free_until_reused():
    handles = [st.finalize_tree(_tree()[0]) for _ in range(3)]
    owned = st.OwnedFields()
    owned.scalar(ti.f64, 4)
    owned.finalize()
    assert st.snode_trees_in_use() == 4

    handles[1].destroy()
    owned.release()
    assert st.snode_trees_in_use() == 2

    reused = _tree()[0].finalize()
    assert reused.id in (1, 3)  # Taichi hands out the freed ids before new ones
    assert st.snode_trees_in_use() == 3
    _tree()[0].finalize()
    _tree()[0].finalize()
    assert st.snode_trees_in_use() == 5
    assert ti.lang.impl.get_runtime().prog.get_snode_tree_size() == 5


def test_tree_freed_by_taichi_itself_still_counts():
    fb, _ = _tree()
    fb.finalize().destroy()
    assert st.snode_trees_in_use() == 1  # not seen by the ledger: stricter, never looser


def test_budget_refuses_a_build_that_would_pass_the_limit(budget):
    _build(6)  # measured: one "demo" build takes 6 trees
    keep = [_tree()[0].finalize() for _ in range(9)]
    assert budget.snode_trees_in_use() == 15
    with pytest.raises(budget.SNodeTreeLimitError) as err:
        _build(6)
    message = str(err.value)
    assert "demo: the Taichi program already uses 15 of its 20 SNode trees" in message
    assert "needs about 6 more" in message
    assert "ti.reset()" in message and "ti.init(...)" in message
    assert "its own process" in message
    assert budget.snode_trees_in_use() == 15  # refused before allocating
    assert keep


def test_build_bound_includes_the_measured_run(budget):
    _build(5)
    _build(3, phase="run")
    assert budget.snode_trees_in_use() == 8
    for _ in range(5):
        _tree()[0].finalize()
    # 13 in use: a build alone (5) would fit, build plus its run (8) would not.
    with pytest.raises(budget.SNodeTreeLimitError, match="needs about 8 more"):
        _build(5)


def test_unmeasured_kind_falls_back_to_the_largest_measured(budget):
    _build(7, kind="big")
    for _ in range(7):
        _tree()[0].finalize()
    with pytest.raises(budget.SNodeTreeLimitError, match="measured on the last big build"):
        _build(1, kind="other")


def test_warns_once_the_next_build_cannot_fit(budget):
    with warnings.catch_warnings():
        warnings.simplefilter("error", budget.SNodeTreeBudgetWarning)
        _build(6)  # 6 in use, another 6 fits
        _build(6)  # 12 in use, another 6 fits
    with pytest.warns(budget.SNodeTreeBudgetWarning, match="the next one will be refused"):
        _build(6)  # 18 in use


def test_single_large_build_is_not_refused(budget):
    """Nothing measured yet: the budget has no bound to apply, so it only checks the result."""
    _build(2, kind="small")
    with pytest.warns(budget.SNodeTreeBudgetWarning, match="takes about 15"):
        _build(15, kind="large")  # 17 of 20 in use: built, with a warning for the next one
    assert budget.snode_trees_in_use() == 17


def test_build_that_itself_passes_the_limit_raises(budget):
    with pytest.raises(budget.SNodeTreeLimitError, match="past Taichi's limit of 20"):
        _build(21, kind="huge")

"""``get_snode_structure_and_count`` walks the Taichi SNode tree and prints its depth and size."""

import gc

import taichi as ti

from tifem.utils.misc import get_snode_structure_and_count


def test_snode_structure_lists_materialized_fields(capsys):
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    _, _, count_empty = get_snode_structure_and_count()

    x = ti.field(ti.f64, shape=10)
    y = ti.Vector.field(3, ti.f64, shape=20)
    x[0] = 0.0
    y[0] = [0.0, 0.0, 0.0]
    ti.sync()
    structure, max_depth, total = get_snode_structure_and_count()

    assert total >= max(count_empty, 1)
    assert len(structure) == total
    for depth, _node, path in structure:
        assert 0 <= depth <= max_depth
        assert isinstance(path, list)
    for _depth, _node, path in (s for s in structure if s[0] == 0):
        assert len(path) == 1

    out = capsys.readouterr().out
    assert f"Maximum depth: {max_depth}" in out
    assert f"Total number of SNodes: {total}" in out

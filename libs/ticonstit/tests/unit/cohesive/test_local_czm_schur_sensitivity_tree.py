"""The Schur sensitivity record owns its SNode tree through a handle, not an ``SNodeTree``."""

import taichi as ti

from ticonstit.CompositeLocalCZM_ti import allocate_schur_sensitivity


def _program_holders(snode) -> bool:
    """True when the stored tree object keeps a reference to the Taichi ``Program``."""
    program = ti.lang.impl.get_runtime().prog
    return any(getattr(snode, name, None) is program for name in getattr(snode, "__slots__", ()))


def test_tree_handle_has_snode_tree_surface_and_no_program_reference():
    record = allocate_schur_sensitivity(4)
    handle = record.snode
    assert handle is not None
    assert handle.destroyed is False
    assert isinstance(handle.id, int)
    assert not _program_holders(handle)
    assert not hasattr(handle, "prog")


def test_tree_handle_destroy_is_single_shot():
    record = allocate_schur_sensitivity(4)
    handle = record.snode
    handle.destroy()
    assert handle.destroyed is True
    try:
        handle.destroy()
    except ti.lang.exception.TaichiRuntimeError:
        pass
    else:
        raise AssertionError("a second destroy() must raise like SNodeTree.destroy()")

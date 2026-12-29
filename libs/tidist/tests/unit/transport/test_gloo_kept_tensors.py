"""The tensors of a gloo collective stay referenced until gloo has released them.

A gloo worker that frees a Python-owned tensor needs the GIL while it holds the mutex that the
closing thread waits for (see the class docstring of ``TorchDistributedTransport``).
"""

import pytest

torch = pytest.importorskip("torch")

from tidist.transport import GlooTransport


def test_a_tensor_is_dropped_only_after_its_last_other_user():
    transport = object.__new__(GlooTransport)  # no process group is needed
    transport._collective_tensors = []
    in_use, released = torch.zeros(3), torch.zeros(3)
    # A view holds the C++ tensor of its base, as a gloo worker holds that of a collective.
    view = in_use[1:]
    transport._keep(in_use, released)
    assert len(transport._collective_tensors) == 2

    for _ in range(3):  # later collectives
        transport._keep()
        assert [t is in_use for t in transport._collective_tensors] == [True]

    del view
    transport._keep()
    assert transport._collective_tensors == []

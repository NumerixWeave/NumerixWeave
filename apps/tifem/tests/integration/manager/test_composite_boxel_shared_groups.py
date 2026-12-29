"""All pair groups of a composite-boxel run share one integrator and one set of kernels.

Column of test_composite_boxel_restart.py: interfaces (0, 1) and (1, 2) with different cards,
two pair groups. The groups are parameter slots of one ``CompositeBoxelIntegrator``; each keeps
its failure flag, its outputs and its checkpoint arrays (names and shapes of the per-group
integrators, so their checkpoints load unchanged).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from _helpers.composite_boxel_column import column_labels, write_specimen

pytest.importorskip("torch")

# The restart test's deck and manager builders (tests import in importlib mode: load by path).
_SPEC = importlib.util.spec_from_file_location(
    "_composite_boxel_restart_deck", Path(__file__).with_name("test_composite_boxel_restart.py")
)
R = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(R)

from tifem.Sim_managers.strategies._composite_checkpoint import (
    checkpoint_state_fields,
    state_field_names,
)


def test_groups_share_one_integrator_and_keep_their_state(
    tmp_path, fresh_taichi_cpu_runtime_per_test
):
    labels = column_labels(6, 2.75)
    labels[18:] = 2
    write_specimen(tmp_path, labels)
    cfg = R._deck(tmp_path, "out", {})
    manager = R._manager(cfg)
    manager.run()

    op = manager.strategy._mech_op
    shared = op.composite
    groups = op.composite_integrators
    assert len(groups) == 2 and shared.n_groups == 2
    assert all(g.owner is shared for g in groups)
    assert shared.solver.n_slots == 2 and shared.inputs.slot is not None
    np.testing.assert_array_equal(
        shared.inputs.slot.to_numpy(),
        np.repeat([0, 1], [groups[0].n_points, groups[1].n_points]),
    )
    assert [g.params.t0n for g in groups] == [R.WEAK["t0n"], R.MID["t0n"]]
    # One failure flag per group, distinct fields.
    assert groups[0].failure is not groups[1].failure

    # Checkpoint arrays: per group, its rows of the shared record, under the per-group names.
    fields = checkpoint_state_fields(groups)
    for group in groups:
        z_name, q_name = state_field_names(group.binding)
        z, q = fields[z_name].to_numpy(), fields[q_name].to_numpy()
        assert z.shape == (group.n_points,) and q.shape == (group.n_points, 6)
        np.testing.assert_array_equal(z, group.accepted_damage().reshape(-1))
    # Writing one group's rows leaves the other group's untouched.
    z0, q1 = state_field_names(groups[0].binding)[0], state_field_names(groups[1].binding)[1]
    before = fields[q1].to_numpy()
    fields[z0].from_numpy(np.full(groups[0].n_points, 0.25))
    np.testing.assert_array_equal(groups[0].accepted_damage(), 0.25)
    np.testing.assert_array_equal(fields[q1].to_numpy(), before)
    with pytest.raises(ValueError, match="checkpoint array of shape"):
        fields[z0].from_numpy(np.zeros(groups[0].n_points + 1))

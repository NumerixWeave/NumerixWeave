"""The copies that several ranks hold of one node, compared at every recorded step.

Each rank advances its own copy of a shared node from the published force sums and nothing
overwrites it afterwards, so a sum that one rank did not get shows up as copies that differ.
"""

import numpy as np

EPS = np.finfo(np.float64).eps
# Eps of the field's largest value that one update may put between two copies. An update of the
# displacement, the velocity or the damage is a sum of at most three products. Two evaluations of
# it differ by up to 4 eps, and the difference of the velocities adds the like to the displacement.
UPDATE_EPS = 8.0
ADVANCED = ("Displacement", "Velocity", "Acceleration", "Phi", "Phi_shear")


def assert_copies_agree(reference, pieces, sweeps=None):
    """Every rank has the same value at a shared node: ``Force`` bit for bit, the fields it
    advances itself (``ADVANCED``) to the round-off of the updates made so far.

    ``reference`` is the history of the serial run, which gives the scale of each field: its
    largest value in the steps recorded so far. ``pieces`` holds per rank the node numbers, the
    element numbers, the history and the largest ghost difference in ulps that the run measured
    itself, in every step. ``sweeps`` maps each damage field to its number of sweeps in each step;
    without it ``Phi`` takes them from ``control/sweeps`` of the history.
    """
    if sweeps is None:
        sweeps = {"Phi": reference.get("control/sweeps", np.zeros(0, dtype=np.int64))}
    recorded = {int(key.split("/")[0]) for key in reference if key.endswith("/Force")}
    steps = range(1, max(recorded) + 1)
    equal = True
    for name in ("Force", *ADVANCED):
        scale = 0.0
        for step in steps:
            key = f"{step}/{name}"
            if key not in reference:
                continue
            low = np.full(reference[key].shape, np.inf)
            high = np.full(reference[key].shape, -np.inf)
            for nodes, _, fields, *_ in pieces:
                low[nodes] = np.minimum(low[nodes], fields[key])
                high[nodes] = np.maximum(high[nodes], fields[key])
            spread = float(np.max(high - low))
            if name == "Force":
                assert spread == 0.0, (key, spread)
                continue
            # Not equality: where a node sits in a rank's loop decides whether the compiler
            # updates it in a vector or in the remainder, and the two round differently.
            scale = max(scale, float(np.max(np.abs(reference[key]))))
            updates = max(step, int(sweeps[name][:step].sum())) if name in sweeps else step
            limit = UPDATE_EPS * updates * EPS * scale
            assert spread <= limit, (key, spread, limit)
            equal = equal and spread == 0.0
    ulps = {piece[3] for piece in pieces}
    assert len(ulps) == 1, ulps
    if recorded.issuperset(steps):
        assert (ulps == {0}) == equal, (ulps, equal)
    else:  # copies may have differed in a step that is not recorded
        assert equal or ulps != {0}, ulps

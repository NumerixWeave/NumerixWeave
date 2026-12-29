"""Exchange bookkeeping of distributed explicit dynamics on the two-element cut.

The nodal fields are bound to the run's two node schedules; every call is counted per field.
One steady step assembles and publishes the force once (two directional exchanges on the
vector schedule); the spall route adds one assembly and publication of the damage residual
per sweep. The start adds one force assembly per product of the frequency bound of the mesh.
The host arrays (lumped mass, start vector of that bound, start residual, start acceleration,
ghost check) go through the two host-only fields. No schedule is built beyond the run's two.
"""

import pytest
import taichi as ti
from _helpers.parallel_exchanges import declarations, exchange_counts
from _helpers.parallel_explicit import STEPS, config, mesh

from tidist.testing import run_ranks

NO_CALLS = {
    "refresh": 0,
    "begin_refresh": 0,
    "assemble": 0,
    "publish": 0,
    "refresh_host": 0,
    "assemble_host": 0,
}


def _calls(**counts):
    return {**NO_CALLS, **counts}


@pytest.mark.parametrize("damage", [False, True])
def test_each_step_assembles_and_publishes_once_per_sweep(tmp_path, damage):
    config(tmp_path, *mesh(2), damage, False)
    results = run_ranks(
        2,
        exchange_counts,
        tmp_path,
        damage,
        ti_init_kwargs={"default_fp": ti.f64},
        timeout=600,
    )
    expected = {
        "Displacement": _calls(refresh=1),
        "Displacement0": _calls(refresh=1),
        "Velocity": _calls(refresh=1),
        "Velocity0": _calls(refresh=1),
        "Acceleration": _calls(),
        # Lumped mass and start residual; the start vector of the frequency bound, the start
        # acceleration and three fields per ghost check.
        "host vector": _calls(assemble_host=2, publish=2, refresh_host=2 + 3 * STEPS),
        "host scalar": _calls(refresh_host=STEPS if damage else 0),
    }
    if damage:
        expected.update(
            {
                "Phi": _calls(refresh=1),
                "Phi0": _calls(refresh=1),
                "Mass_phi": _calls(assemble=1, publish=1),
                "Force_phi": _calls(assemble=STEPS, publish=STEPS),
            }
        )
    vector_names = {"Force", "Displacement", "Displacement0", "Velocity", "Velocity0"}
    vector_names |= {"Acceleration", "host vector"}
    # Every rank takes the same number of force products in the frequency bound of the mesh.
    (products,) = {result[-1] for result in results}
    assert 0 < products <= 64
    expected["Force"] = _calls(assemble=products + STEPS, publish=products + STEPS)
    for fields, schedules, steps, built, aliases, bound_as, ordered, distinct, _ in results:
        assert steps == STEPS
        assert built == 2 and distinct
        want = dict(expected)
        for name, shared in aliases.items():
            if len(shared) > 1:
                # An archive kept in place: one field refreshed once under each name.
                want[name] = _calls(refresh=sum(expected[n]["refresh"] for n in shared))
        assert fields == want
        for name, (on_vector, on_scalar) in schedules.items():
            assert (on_vector, on_scalar) == (name in vector_names, name not in vector_names), name
        assert ordered == _ordered(damage, bound_as, products)


def _ordered(damage, bound_as, products):
    """The exchange passes of the run in order, each field under the name it was bound as."""

    def first(name):
        return bound_as.get(name, name)

    start = ["Displacement", "Displacement0", "Velocity", "Velocity0"]
    if damage:
        start += ["Phi", "Phi0"]
    passes = [("host vector", "assemble_host"), ("host vector", "refresh_host")]
    passes += [("Force", "assemble"), ("Force", "refresh")] * products
    passes += [(first(name), "refresh") for name in start]
    passes += [("host vector", "assemble_host"), ("host vector", "refresh_host")]
    if damage:
        passes += [("Mass_phi", "assemble"), ("Mass_phi", "refresh")]
    for _ in range(STEPS):
        # One force assembly: the reverse sum, then the publication of the sums.
        passes += [("Force", "assemble"), ("Force", "refresh")]
        if damage:
            passes += [("Force_phi", "assemble"), ("Force_phi", "refresh")]
        passes += [("host vector", "refresh_host")] * 3
        if damage:
            passes += [("host scalar", "refresh_host")]
    return passes


def test_ranks_declaring_different_routes_are_refused_before_allocation():
    agree = run_ranks(2, declarations, ("powerlaw_spall", "powerlaw_spall"), timeout=120)
    assert agree == [None, None]
    differ = run_ranks(2, declarations, ("elastic", "powerlaw_spall"), timeout=120)
    assert differ[0] == differ[1]
    assert differ[0].startswith("AdmissionError: collective admission failed")

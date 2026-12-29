"""``ExplicitFDStepPlan.halo_depths``: the ghost depth each exchanged field is bound with."""

from __future__ import annotations

import pytest

from tipf.Models.contracts import ExplicitFDStepPlan


def _plan(**kwargs):
    return ExplicitFDStepPlan(
        pre_advance=(print, print),
        advance=print,
        post_advance=(print,),
        pre_advance_halos=((), ("phis",)),
        pre_advance_sends=(("c_i",), ()),
        post_advance_halos=(("c_i",),),
        **kwargs,
    )


def test_depths_of_every_exchanged_field_are_accepted() -> None:
    plan = _plan(halo_depths={"phis": 1, "c_i": 1})
    assert dict(plan.halo_depths) == {"phis": 1, "c_i": 1}
    assert _plan().halo_depths == {}


@pytest.mark.parametrize(
    ("depths", "match"),
    [
        ({"phis": 1}, r"missing \['c_i'\]"),
        ({"phis": 1, "c_i": 1, "T": 1}, r"not exchanged \['T'\]"),
        ({"phis": 0, "c_i": 1}, "positive ints"),
        ({"phis": True, "c_i": 1}, "positive ints"),
        ({"phis": 1.0, "c_i": 1}, "positive ints"),
    ],
)
def test_depths_must_name_every_exchanged_field_once_with_a_positive_int(depths, match) -> None:
    with pytest.raises(ValueError, match=match):
        _plan(halo_depths=depths)

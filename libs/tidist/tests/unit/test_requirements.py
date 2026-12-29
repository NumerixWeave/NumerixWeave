"""Operator declarations of ``tidist.requirements`` on one rank: what makes a declaration
inconsistent, what is compared, and which capabilities a context offers."""

from __future__ import annotations

import numpy as np
import pytest

import tidist
from tidist.field import Footprint
from tidist.partition import NodePartition, SlabPartition
from tidist.requirements import (
    AdmissionError,
    CapabilityRequirements,
    context_capabilities,
    ownership_of,
)


def _slab():
    return SlabPartition((8, 3), 2, halo=1).layout("point", (), np.float64, topology=None, rank=0)


def _declaration(**changes):
    args = {
        "footprints": {"u": Footprint(depth=1), "f": Footprint(depth=1, assemble=True)},
        "ownership": {"u": ownership_of(_slab()), "f": "rows(one owner per node)"},
        "capabilities": {"refresh", "reverse_sum", "publish"},
        "exchanges": (("u", "refresh"), ("f", "assemble"), ("f", "publish")),
        "name": "a",
    }
    args.update(changes)
    return CapabilityRequirements(**args)


def test_the_name_is_not_part_of_the_comparison():
    assert _declaration(name="a").description() == _declaration(name="b").description()


@pytest.mark.parametrize(
    ("changes", "phrase"),
    [
        ({"capabilities": {"refresh", "publish"}}, "needs capability 'reverse_sum'"),
        (
            {"footprints": {"u": Footprint(depth=0), "f": Footprint(depth=1, assemble=True)}},
            "reads ghosts its footprint does not",
        ),
        (
            {"footprints": {"u": Footprint(depth=1), "f": Footprint(depth=1)}},
            "needs an assembling footprint",
        ),
        ({"exchanges": (("w", "refresh"),)}, "has no footprint"),
        ({"exchanges": (("u", "teleport"),)}, "unknown exchange operation"),
        ({"capabilities": {"refresh", "reverse_sum", "publish", "fax"}}, "unknown capabilities"),
        ({"ownership": {"u": "x"}}, "no ownership declared"),
    ],
)
def test_inconsistent_declarations_are_refused(changes, phrase):
    declaration = _declaration(**changes)
    assert any(phrase in p for p in declaration.problems()), declaration.problems()
    with pytest.raises(ValueError, match=phrase):
        declaration.description()
    with pytest.raises(AdmissionError, match=phrase):
        CapabilityRequirements.check(tidist.serial_context(), [declaration])


def test_one_rank_admits_a_consistent_declaration():
    CapabilityRequirements.check(tidist.serial_context(), [_declaration(), _declaration()])


def test_a_host_context_offers_no_device_staging():
    offered = context_capabilities(tidist.serial_context())
    assert "device_staging" not in offered and "reverse_sum" in offered
    with pytest.raises(AdmissionError, match="device_staging"):
        CapabilityRequirements.check(
            tidist.serial_context(),
            [_declaration(capabilities={"refresh", "reverse_sum", "publish", "device_staging"})],
        )


class _Named:
    """A transport stand-in with a name and an allreduce route per (op, order)."""

    def __init__(self, name, route):
        self._name, self._route = name, route

    def name(self):
        return self._name

    def allreduce_route(self, op, order="rank"):
        return self._route(op, order)


@pytest.mark.parametrize(
    ("name", "route", "offered"),
    [
        ("nccl", lambda op, order: "device", True),
        ("nccl_native", "engine without the rank fold", False),
        ("nccl_native", "engine with the rank fold", True),
        ("torch_gloo", lambda op, order: "device", False),
        ("gloo", lambda op, order: "host", False),
    ],
)
def test_device_allreduce_is_offered_only_where_every_op_stays_on_the_gpu(name, route, offered):
    if isinstance(route, str):  # the real nccl_native routing, with or without the fold
        from tidist.transport.native_nccl import NativeNcclTransport

        native = object.__new__(NativeNcclTransport)
        native._fold_ranks = object() if route.endswith("with the rank fold") else None
        route = native.allreduce_route
    context = type("Ctx", (), {"transport": _Named(name, route)})()
    capabilities = context_capabilities(context)
    assert ("device_allreduce" in capabilities) is offered
    assert ("device_staging" in capabilities) is (name in ("nccl", "nccl_native"))


def test_ownership_names_the_scheme_not_the_rank():
    partition = SlabPartition((8, 3), 2, halo=1)
    a, b = (partition.layout("point", (), np.float64, rank=r) for r in (0, 1))
    assert ownership_of(a) == ownership_of(b)
    assert ownership_of(partition.layout("point", (), np.float64, rank=0, topology="periodic")) != (
        ownership_of(a)
    )
    pieces = NodePartition.from_element_labels(np.array([[0, 1], [1, 2]]), np.array([3, 1]))
    assert len({ownership_of(p.layout("node", (3,), np.float64)) for p in pieces.values()}) == 1


@pytest.mark.parametrize(
    ("exchanges", "phrase"),
    [
        ((("u", "finish_refresh"),), "finished without being begun"),
        ((("u", "begin_refresh"), ("u", "begin_refresh")), "begun twice"),
        ((("u", "begin_refresh"),), "never finished"),
        ((("u", "refresh"), ("f", "publish")), "does not follow its assembly"),
        ((("f", "assemble"), ("u", "refresh"), ("f", "publish")), "does not follow"),
    ],
)
def test_exchange_sequences_are_checked(exchanges, phrase):
    caps = {"refresh", "split_refresh", "reverse_sum", "publish"}
    declaration = _declaration(exchanges=exchanges, capabilities=caps)
    assert any(phrase in p for p in declaration.problems()), declaration.problems()


@pytest.mark.parametrize(
    ("footprint", "operation", "phrase"),
    [
        (Footprint(depth=0), "refresh_host", "reads ghosts its footprint does not"),
        (Footprint(depth=1), "assemble_host", "needs an assembling footprint"),
        (Footprint(depth=1), "publish", "needs an assembling footprint"),
    ],
)
def test_host_operations_and_publication_need_the_right_footprint(footprint, operation, phrase):
    declaration = _declaration(
        footprints={"u": footprint, "f": Footprint(depth=1, assemble=True)},
        capabilities={"host_exchange", "publish", "reverse_sum"},
        exchanges=(("u", operation),),
    )
    assert any(phrase in p for p in declaration.problems()), declaration.problems()


def test_a_footprint_that_is_not_one_is_a_problem_not_a_crash():
    declaration = _declaration(footprints={"u": "deep", "f": Footprint(depth=1, assemble=True)})
    problems = declaration.problems()
    assert any("is not a Footprint" in p for p in problems), problems


def test_ownership_must_be_a_string_and_match_a_given_layout():
    assert any(
        "must be a string" in p for p in _declaration(ownership={"u": 3, "f": "x"}).problems()
    )
    periodic = SlabPartition((8, 3), 2, halo=1, periodic=True).layout("point", (), "f8", rank=0)
    declaration = _declaration(layouts={"u": periodic})
    assert any("differs from its layout" in p for p in declaration.problems())


def test_an_unknown_layout_kind_is_refused():
    class Odd:
        kind = "cells"

    with pytest.raises(ValueError, match="unknown layout kind"):
        ownership_of(Odd())
    assert any("unknown layout kind" in p for p in _declaration(layouts={"u": Odd()}).problems())


def test_a_layout_gives_dtype_and_components_to_the_comparison():
    a = _declaration(ownership={"f": "rows(one owner per node)"}, layouts={"u": _slab()})
    b = _declaration(
        ownership={"f": "rows(one owner per node)"},
        layouts={"u": SlabPartition((8, 3), 2, halo=1).layout("point", (), "f4", rank=0)},
    )
    assert a.description() != b.description()


def test_a_context_that_fails_while_preparing_fails_through_the_gather():
    class Transport:
        def __init__(self):
            self.inner = tidist.serial_context().transport

        def name(self):
            raise RuntimeError("no name")

        def allgather_object(self, obj, timeout=None):
            return self.inner.allgather_object(obj, timeout)

    class Context:
        transport = Transport()

    with pytest.raises(AdmissionError, match="no name"):
        CapabilityRequirements.check(Context(), [_declaration()])


def test_an_ownership_only_entry_is_compared():
    a = _declaration(ownership={**_declaration().ownership, "w": "rows(one owner per node)"})
    b = _declaration(ownership={**_declaration().ownership, "w": ownership_of(_slab())})
    assert a.description() != b.description()
    assert a.description() != _declaration().description()


@pytest.mark.parametrize(
    "footprint",
    [Footprint(depth=2), Footprint(depth=1, assemble=True)],
    ids=["deeper_than_the_halo", "slab_assembly"],
)
def test_a_footprint_must_fit_its_layout(footprint):
    declaration = _declaration(
        footprints={"u": footprint, "f": Footprint(depth=1, assemble=True)},
        layouts={"u": _slab()},
        exchanges=(),
    )
    problems = declaration.problems()
    assert any("does not fit its layout" in p for p in problems), problems


def test_no_assembly_while_a_split_refresh_is_open():
    caps = {"refresh", "split_refresh", "reverse_sum", "publish"}
    declaration = _declaration(
        exchanges=(("u", "begin_refresh"), ("f", "assemble"), ("u", "finish_refresh")),
        capabilities=caps,
    )
    problems = declaration.problems()
    assert any("while the refresh of ['u'] is open" in p for p in problems), problems
    fine = _declaration(
        exchanges=(("u", "begin_refresh"), ("u", "finish_refresh"), ("f", "assemble")),
        capabilities=caps,
    )
    assert fine.problems() == []


def _quad_pieces():
    quads = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
    return NodePartition.from_element_labels(quads, np.array([7, 2, 5, 2]))


def test_every_declarations_piece_is_checked_not_only_the_first():
    pieces = _quad_pieces()
    ownership = {"u": ownership_of(_slab())}
    first = _declaration(ownership=ownership, layouts={"f": pieces[7].layout("node", (), "f8")})
    second = _declaration(ownership=ownership, layouts={"f": pieces[2].layout("node", (), "f8")})
    with pytest.raises(AdmissionError, match="different mesh pieces"):
        CapabilityRequirements.check(tidist.serial_context(), [first, second])

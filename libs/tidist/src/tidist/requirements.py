"""Collective admission: what each operator needs from the distributed layer, compared on
every rank before anything is allocated.

An operator declares its :class:`CapabilityRequirements`: per field, the
:class:`~tidist.field.Footprint` it reads and adds across ranks, the ownership scheme of the
field's layout (:func:`ownership_of`) and, when the layout is given, its dtype and component
shape; the capabilities it uses from the transport and its services; and the order of its
exchanges. The declaration names no implementation, so two different kernels with the same
access pattern declare the same requirements and are admitted together.

:meth:`CapabilityRequirements.check` gathers every rank's declarations in one
``allgather_object`` and checks, from the gathered list alone, that

- every declaration is consistent in itself: each footprint is a
  :class:`~tidist.field.Footprint` that fits the field's layout when one is given, each
  ownership a string, each exchanged field has a footprint that allows the exchange (a
  refresh or host refresh reads ghosts; an assembly, host assembly or publication sums
  partials), a split refresh is begun before it is finished and finished before the end, no
  assembly runs while a split refresh is open, a publication follows an assembly of the same
  field, and every capability is a known name;
- every rank declares the same operators with the same requirements, ownership-only
  entries included;
- the mesh pieces of the node layouts given are the same in every declaration that names
  the field, are held by distinct ranks (one piece label per rank), give every node exactly
  one owner across the ranks, and each rank's ghost of a node names that owner;
- the context offers every declared capability on every rank.

Whatever could fail while one rank prepares its part (an invalid declaration, an object that
cannot be sent) is sent as an error instead, and each check is a pure function of the
gathered list, so every rank raises the same :class:`AdmissionError`, or none does. Call it
before building schedules or allocating fields: a mismatch then costs one gather and no
memory. Physics refusals (a model or a boundary condition the distributed route does not
support) stay with the application.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .field import Footprint, _check_footprint
from .redistribution import REDISTRIBUTION_TRANSPORTS

__all__ = [
    "CAPABILITIES",
    "EXCHANGE_OPERATIONS",
    "AdmissionError",
    "CapabilityRequirements",
    "context_capabilities",
    "ownership_of",
]

CAPABILITIES = frozenset(
    {
        "refresh",
        "split_refresh",
        "reverse_sum",
        "publish",
        "host_exchange",
        "collective_status",
        "scalar_reductions",
        "device_staging",
        "device_allreduce",
        "redistribution",
    }
)
"""Capability names a declaration may use. ``redistribution`` (moving a grid between two box
decompositions, :mod:`tidist.redistribution`) is offered on the transports of
:data:`tidist.redistribution.REDISTRIBUTION_TRANSPORTS`. ``device_staging`` (staging buffers on the GPU) is
offered by the ``nccl`` and ``nccl_native`` transports only. ``device_allreduce`` (every op of
the lane allreduce runs on the GPU in rank order, see :mod:`tidist.transport.allreduce`) is
offered by ``nccl``, and by ``nccl_native`` when the engine has the rank fold
(:func:`tidist.transport.native_nccl.engine_fold`). Every context offers the rest."""

_LANE_OPS = ("sum", "min", "max", "or")

_DEVICE_TRANSPORTS = ("nccl", "nccl_native")

EXCHANGE_OPERATIONS = {
    "refresh": "refresh",
    "begin_refresh": "split_refresh",
    "finish_refresh": "split_refresh",
    "assemble": "reverse_sum",
    "publish": "publish",
    "refresh_host": "host_exchange",
    "assemble_host": "host_exchange",
}
"""Exchange operations a declaration may list, with the capability each one needs."""

_READS_GHOSTS = ("refresh", "begin_refresh", "finish_refresh", "refresh_host")
_SUMS_PARTIALS = ("assemble", "assemble_host", "publish")


class AdmissionError(RuntimeError):
    """The ranks' declarations disagree, are inconsistent, or need what the context lacks.

    Raised with the same message on every rank.
    """


def ownership_of(layout: Any) -> str:
    """The ownership scheme of a :class:`~tidist.layout.FieldLayout`, as a comparable string.

    Slab layouts name the cut axis, halo, storage and global shape, and topology; node
    layouts name the one-owner-per-node rule (the owners themselves are checked by
    :meth:`CapabilityRequirements.check` from the pieces). Rank-local details (the owned
    range, the piece's rows) are not part of it.

    Raises:
        ValueError: an unknown layout kind.
    """
    kind = getattr(layout, "kind", None)
    if kind == "planes":
        p = layout.partition
        return (
            f"planes(axis={p.axis}, halo={p.halo}, shape={p.shape}, ranks={p.size}, "
            f"topology={layout.topology})"
        )
    if kind == "rows":
        return "rows(one owner per node)"
    raise ValueError(f"unknown layout kind {kind!r}")


def context_capabilities(context: Any) -> frozenset[str]:
    """The capabilities ``context`` offers on this rank."""
    offered = set(CAPABILITIES)
    transport = context.transport
    if transport.name() not in REDISTRIBUTION_TRANSPORTS:
        offered.discard("redistribution")
    if transport.name() not in _DEVICE_TRANSPORTS:
        offered.discard("device_staging")
        offered.discard("device_allreduce")
    else:
        route = getattr(transport, "allreduce_route", None)
        if route is None or any(route(op, "rank") != "device" for op in _LANE_OPS):
            offered.discard("device_allreduce")
    return frozenset(offered)


@dataclass(frozen=True, eq=False)
class CapabilityRequirements:
    """What one operator needs from the distributed layer.

    Attributes:
        footprints: field name -> :class:`~tidist.field.Footprint`.
        ownership: field name -> ownership scheme (:func:`ownership_of` of its layout). A
            field whose layout is given may leave it out.
        capabilities: the capability names the operator uses, from :data:`CAPABILITIES`.
        exchanges: ``(field, operation)`` pairs in the order the operator runs them, with
            operations from :data:`EXCHANGE_OPERATIONS`.
        layouts: field name -> :class:`~tidist.layout.FieldLayout`, optional. A given layout
            supplies the field's ownership, dtype and component shape, and the mesh piece
            whose owners are checked across ranks.
        name: the implementation's name, for messages only; it is not compared.
    """

    footprints: Mapping[str, Any]
    ownership: Mapping[str, Any] = field(default_factory=dict)
    capabilities: Iterable[str] = ()
    exchanges: Sequence[tuple[str, str]] = ()
    layouts: Mapping[str, Any] = field(default_factory=dict)
    name: str = field(default="")

    def __post_init__(self) -> None:
        object.__setattr__(self, "footprints", dict(self.footprints))
        object.__setattr__(self, "ownership", dict(self.ownership))
        object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        object.__setattr__(self, "exchanges", tuple((str(f), str(op)) for f, op in self.exchanges))
        object.__setattr__(self, "layouts", dict(self.layouts))

    def description(self) -> dict[str, Any]:
        """The comparable, picklable content of the declaration (without its name).

        Raises:
            ValueError: the declaration is inconsistent in itself.
        """
        problems = self.problems()
        if problems:
            raise ValueError("; ".join(problems))
        fields = []
        for name in sorted(set(self.footprints) | set(self.layouts) | set(self.ownership)):
            fp = self.footprints.get(name)
            layout = self.layouts.get(name)
            fields.append(
                (
                    name,
                    None if fp is None else (fp.depth, fp.assemble),
                    self._ownership(name),
                    None if layout is None else layout.dtype.str,
                    None if layout is None else tuple(layout.components),
                )
            )
        return {
            "fields": fields,
            "capabilities": sorted(self.capabilities),
            "exchanges": list(self.exchanges),
        }

    def _ownership(self, name: str) -> str | None:
        layout = self.layouts.get(name)
        return ownership_of(layout) if layout is not None else self.ownership.get(name)

    def problems(self) -> list[str]:
        """What makes the declaration inconsistent in itself; empty when it is consistent."""
        label = self.name or "operator"
        found = []
        footprints = {}
        for name, fp in self.footprints.items():
            if isinstance(fp, Footprint):
                footprints[name] = fp
            else:
                found.append(f"{label}: footprint of {name!r} is not a Footprint")
        for name, value in self.ownership.items():
            if not isinstance(value, str):
                found.append(f"{label}: ownership of {name!r} must be a string")
        for name, layout in self.layouts.items():
            try:
                derived = ownership_of(layout)
            except ValueError as exc:
                found.append(f"{label}: layout of {name!r}: {exc}")
                continue
            given = self.ownership.get(name)
            if given is not None and given != derived:
                found.append(f"{label}: ownership of {name!r} differs from its layout's")
            fp = footprints.get(name)
            if fp is not None:
                try:
                    _check_footprint(layout, fp)
                except (ValueError, TypeError) as exc:
                    found.append(f"{label}: footprint of {name!r} does not fit its layout: {exc}")
        unknown = sorted(self.capabilities - CAPABILITIES)
        if unknown:
            found.append(f"{label}: unknown capabilities {unknown}")
        missing = sorted(
            n for n in self.footprints if n not in self.ownership and n not in self.layouts
        )
        if missing:
            found.append(f"{label}: no ownership declared for {missing}")
        found.extend(self._sequence_problems(label, footprints))
        return found

    def _sequence_problems(self, label: str, footprints: Mapping[str, Footprint]) -> list[str]:
        found = []
        open_refresh: set[str] = set()
        previous: tuple[str, str] | None = None
        for field_name, operation in self.exchanges:
            needed = EXCHANGE_OPERATIONS.get(operation)
            if needed is None:
                found.append(f"{label}: unknown exchange operation {operation!r}")
                previous = (field_name, operation)
                continue
            if needed not in self.capabilities:
                found.append(f"{label}: {operation} of {field_name!r} needs capability {needed!r}")
            fp = footprints.get(field_name)
            if fp is None:
                if field_name not in self.footprints:
                    found.append(f"{label}: {field_name!r} is exchanged but has no footprint")
            elif operation in _READS_GHOSTS and fp.depth == 0:
                found.append(
                    f"{label}: {operation} of {field_name!r} reads ghosts its footprint does not"
                )
            elif operation in _SUMS_PARTIALS and not fp.assemble:
                found.append(
                    f"{label}: {operation} of {field_name!r} needs an assembling footprint"
                )
            if operation in _SUMS_PARTIALS and open_refresh:
                found.append(
                    f"{label}: {operation} of {field_name!r} runs while the refresh of "
                    f"{sorted(open_refresh)} is open; finish the refresh first"
                )
            if operation == "begin_refresh":
                if field_name in open_refresh:
                    found.append(f"{label}: {field_name!r} is begun twice before it is finished")
                open_refresh.add(field_name)
            elif operation == "finish_refresh":
                if field_name not in open_refresh:
                    found.append(f"{label}: {field_name!r} is finished without being begun")
                open_refresh.discard(field_name)
            elif operation == "publish" and previous not in (
                (field_name, "assemble"),
                (field_name, "assemble_host"),
            ):
                found.append(f"{label}: publish of {field_name!r} does not follow its assembly")
            previous = (field_name, operation)
        for field_name in sorted(open_refresh):
            found.append(f"{label}: {field_name!r} is begun and never finished")
        return found

    def _pieces(self) -> dict[str, dict[str, Any]]:
        """The ownership of the mesh piece of every field with a node layout, by field."""
        pieces = {}
        for name, layout in self.layouts.items():
            if getattr(layout, "kind", None) != "rows":
                continue
            piece = layout.piece
            owned = piece.owned_mask
            pieces[name] = {
                "label": int(piece.label),
                "owned": np.asarray(piece.node_ids[owned], dtype=np.int64),
                "ghosts": np.asarray(piece.node_ids[~owned], dtype=np.int64),
                "ghost_owners": np.asarray(piece.node_owners[~owned], dtype=np.int64),
            }
        return pieces

    @classmethod
    def check(
        cls,
        context: Any,
        declarations: Sequence[CapabilityRequirements],
        *,
        timeout: float | None = None,
    ) -> None:
        """Compare every rank's ``declarations`` and the context's capabilities (collective).

        Args:
            context: the :class:`~tidist.context.DistributedContext`.
            declarations: this rank's operator declarations, in the order the operators run.
            timeout: timeout of the gather; ``None`` uses the transport default.

        Raises:
            AdmissionError: on every rank alike, see the module docstring.
        """
        try:
            mine: dict[str, Any] = {
                "error": None,
                "operators": [d.description() for d in declarations],
                "pieces": _merge_pieces(declarations),
                "offered": sorted(context_capabilities(context)),
            }
            pickle.dumps(mine)
        except Exception as exc:
            mine = {"error": f"{type(exc).__name__}: {exc}"}
        gathered = context.transport.allgather_object(mine, timeout)
        problem = _first_problem(gathered)
        if problem is not None:
            raise AdmissionError(f"collective admission failed: {problem}")


_KEYS = (
    ("fields", "footprint, ownership, dtype or components"),
    ("capabilities", "capabilities"),
    ("exchanges", "exchange order"),
)


def _first_problem(gathered: Sequence[Mapping[str, Any]]) -> str | None:
    """The first admission problem in the gathered descriptions, or ``None``."""
    errors = [f"rank {r}: {d['error']}" for r, d in enumerate(gathered) if d["error"]]
    if errors:
        return "invalid declarations on " + "; ".join(errors)
    first = gathered[0]["operators"]
    for rank, entry in enumerate(gathered[1:], start=1):
        theirs = entry["operators"]
        if len(theirs) != len(first):
            return f"rank 0 declares {len(first)} operators, rank {rank} declares {len(theirs)}"
        for index, (a, b) in enumerate(zip(first, theirs, strict=True)):
            for key, what in _KEYS:
                if a[key] != b[key]:
                    return (
                        f"operator {index}: ranks 0 and {rank} differ in the {what} "
                        f"({a[key]!r} against {b[key]!r})"
                    )
    problem = _ownership_problem(gathered)
    if problem is not None:
        return problem
    for rank, entry in enumerate(gathered):
        offered = set(entry["offered"])
        for index, operator in enumerate(entry["operators"]):
            lacking = sorted(set(operator["capabilities"]) - offered)
            if lacking:
                return f"operator {index} needs {lacking}, which rank {rank} does not offer"
    return None


def _merge_pieces(declarations: Sequence[CapabilityRequirements]) -> dict[str, Any]:
    """The pieces of all declarations by field name.

    Every declaration's piece is kept: declarations that name the same field must give the
    same piece, which is then checked across ranks once.

    Raises:
        ValueError: two declarations give different pieces for one field name.
    """
    merged: dict[str, Any] = {}
    for declaration in declarations:
        for name, piece in declaration._pieces().items():
            earlier = merged.get(name)
            if earlier is None:
                merged[name] = piece
            elif not _same_piece(earlier, piece):
                raise ValueError(
                    f"field {name!r} is declared with different mesh pieces (labels "
                    f"{earlier['label']} and {piece['label']}) by two operators"
                )
    return merged


def _same_piece(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return a["label"] == b["label"] and all(
        np.array_equal(a[key], b[key]) for key in ("owned", "ghosts", "ghost_owners")
    )


def _ownership_problem(gathered: Sequence[Mapping[str, Any]]) -> str | None:
    """Check the gathered mesh pieces of each field: every node owned by exactly one piece,
    and every ghost naming that piece as its owner."""
    names = sorted({name for entry in gathered for name in entry["pieces"]})
    for name in names:
        held = [(r, e["pieces"][name]) for r, e in enumerate(gathered) if name in e["pieces"]]
        if len(held) != len(gathered):
            return f"field {name!r} has a mesh piece on some ranks only"
        by_label: dict[int, int] = {}
        for rank, piece in held:
            other = by_label.setdefault(piece["label"], rank)
            if other != rank:
                return (
                    f"field {name!r}: ranks {other} and {rank} both hold mesh piece "
                    f"{piece['label']}"
                )
        ids = np.concatenate([p["owned"] for _, p in held])
        labels = np.concatenate([np.full(len(p["owned"]), p["label"]) for _, p in held])
        order = np.argsort(ids, kind="stable")
        ids, labels = ids[order], labels[order]
        twice = np.flatnonzero(np.diff(ids) == 0)
        if twice.size:
            k = int(twice[0])
            return (
                f"field {name!r}: node {int(ids[k])} is owned by both piece "
                f"{int(labels[k])} and piece {int(labels[k + 1])}"
            )
        for rank, piece in held:
            ghosts, owners = piece["ghosts"], piece["ghost_owners"]
            if not ghosts.size:
                continue
            at = np.minimum(np.searchsorted(ids, ghosts), max(len(ids) - 1, 0))
            found = (ids[at] == ghosts) if ids.size else np.zeros(len(ghosts), dtype=bool)
            if not found.all():
                gid = int(ghosts[np.flatnonzero(~found)[0]])
                return f"field {name!r}: node {gid}, a ghost on rank {rank}, is owned by no piece"
            wrong = np.flatnonzero(labels[at] != owners)
            if wrong.size:
                k = int(wrong[0])
                return (
                    f"field {name!r}: rank {rank} ghosts node {int(ghosts[k])} as owned by "
                    f"piece {int(owners[k])}, but piece {int(labels[at[k]])} owns it"
                )
    return None

"""Abaqus input files (``.inp``) read for tifem: nodes, elements, node sets and element sets.

:func:`read_abaqus` returns a ``meshio.Mesh`` in the layout of meshio's own Abaqus reader, so
the code that takes the mesh is the same for every format: ``points`` ``[n][3]`` in file order,
``cells`` with one block per ``*ELEMENT`` keyword in file order and the nodes of each element
in the order of the file, ``point_sets`` ``{name: node rows}`` and ``cell_sets``
``{name: [element rows of each block]}``. Nothing here imports Taichi.

What is read:

* ``*NODE`` (``NSET=``, ``SYSTEM=R``, ``INPUT=``); a coordinate left out is 0, and a Fortran
  exponent (``1.D+00``) is read.
* ``*ELEMENT`` (``TYPE=``, ``ELSET=``, ``INPUT=``); an element may continue over several data
  lines but ends at the end of a line. ``ELEMENT_TYPES`` lists the types.
* ``*NSET`` and ``*ELSET`` (numbers, names of sets defined before, ``GENERATE``,
  ``UNSORTED``, ``INTERNAL``, ``INSTANCE=``, ``INPUT=``).
* ``*INCLUDE, INPUT=``, nested; a cycle is refused. A relative name is looked up in the folder
  of the file given to tifem, as Abaqus looks it up in the folder it runs in, and else beside
  the including file; two different files there are refused. ``INPUT=`` of data lines alike.
* At most one ``*INSTANCE`` that neither moves nor turns its part, read as a flat mesh with
  the sets of the part, of the instance and of the assembly. The nodes and elements are those
  of the part, or those inside the instance when the part has none (an instance meshed on its
  own). A part that no instance uses is left out with a warning; a file of one part and no
  instance is read as that part. Nodes of the assembly outside the instance (reference points) have
  numbers of their own; no element may use them, and they are left out with one warning.
* Comments (``**``) and blank lines anywhere, any case of keywords and parameters, spaces
  around commas and ``=``, quoted names, keyword lines continued after a trailing comma,
  node and element numbers in any order and with gaps. The file is read as Latin-1, so a
  comment in any 8-bit encoding cannot stop the reading; a UTF-8 byte-order mark is skipped.

Names are compared as Abaqus compares them (:class:`_Name`): a name in double quotes exactly,
any other in upper case without its blanks, so ``"Mat"`` and ``"mat"`` are two sets, ``Mat A``
and ``MATA`` one, and ``"MAT"`` and ``mat`` one. A set keeps the spelling of its first
definition, without quotes; two sets that would be kept under one name are refused. A repeated
definition adds to the set. A set may name only sets defined before it in the file, as in
Abaqus, which reads the model data in order, and it takes their members at that line. Numbers
may refer to nodes and elements defined anywhere in the file. A set whose definitions are all
``UNSORTED`` keeps its members as listed, repeats included. A set with ``UNSORTED`` and other
definitions (``*NODE, NSET=`` and ``*ELEMENT, ELSET=`` count as the latter) is sorted by number
without repeats, as Abaqus makes it. Any other set keeps each member once, at its first place:
Abaqus sorts it, but tifem keeps the order of the file (the order meshio gave), so that two
face sets paired row by row stay paired; membership is the same. The mesh keeps the members of
an element set block by block, so an element set of either of the first two kinds that takes
an element of an earlier ``*ELEMENT`` block after one of a later block is refused.

The part (with its instance) and the assembly each have their own sets. In the assembly a set
of the instance is ``<instance>.<name>``, or a plain name on a line of ``INSTANCE=``; any other
plain name is a set of the assembly only. A set of the part may not be defined again inside its
instance, as in Abaqus. Nodes of the assembly leave every set: a set of such nodes only is left out, a set
with nodes of the mesh too keeps those, with a warning. A set of the part and a set of the
assembly of one name are one set when their members are equal, at the place of the first
``*NSET`` or ``*ELSET`` of either; else the assembly's keeps the name and the other is kept as
``<instance>.<name>``, with a warning, unless it is an element set whose name carries a region
number (``region_1``), which is refused, since the new name would change its region ID.

Every node and element numbered twice, element with the wrong number of nodes or an unknown
node, set member that does not exist, number of ``LABEL_LIMIT`` or more, ``GENERATE`` step that
does not reach the last number and element type outside ``ELEMENT_TYPES`` is refused by file
and line (:class:`AbaqusInputError`), and so are the keywords of ``REFUSED_KEYWORDS``, which
make, move or add to nodes and elements in ways this reader does not follow, the keywords of
``ADJUSTING_KEYWORDS`` with a parameter that moves nodes (``*TIE`` unless ``ADJUST=NO``), and
every abbreviation of a keyword read or refused here (Abaqus takes abbreviations). Every other
keyword (materials, sections, steps, boundary conditions, surfaces, output) leaves the mesh as
it is and is skipped with its data lines: Abaqus has several hundred keywords and only these
few build the mesh, so a list of the keywords to skip would refuse ordinary files and make no mesh safer.

Large files: data lines are gathered in chunks of ``CHUNK_LINES`` lines and each chunk is
parsed by numpy in one call (``np.fromstring``). The work per line in Python is a strip, a
look at the first character and an append; the values themselves are never converted one by
one. Besides one chunk of text, the reader keeps the node and element numbers and the line of
each (for the messages) until the connectivity and the sets are resolved, and resolving needs
about as much again for a moment: at the peak some three times the size of the final arrays.
A set that names another shares that set's members instead of copying them, so a set costs
its own members however deep sets are nested; an ``UNSORTED`` set holds what the file lists.
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tifem.Mesh.mesh_files import region_number

logger = logging.getLogger(__name__)

#: Data lines parsed by numpy at a time.
CHUNK_LINES = 65536

#: Nodes per meshio cell type.
CELL_NODES = {
    "line": 2,
    "line3": 3,
    "triangle": 3,
    "triangle6": 6,
    "quad": 4,
    "quad8": 8,
    "quad9": 9,
    "tetra": 4,
    "tetra10": 10,
    "hexahedron": 8,
    "hexahedron20": 20,
    "wedge": 6,
}

# meshio 5.3.5's own table, so that every file it read is still read. Its entry C3D4H ->
# "tetra4" names no meshio cell and C3D15 -> "wedge15" a cell that meshio.CellBlock does not
# take, so meshio fails on both: C3D4H reads as "tetra" here, and C3D15 is left out, so that
# a 15-node wedge is refused by its type name. meshio makes B33 and B33H 3-node lines, but
# they are cubic beams on two nodes, read here as "line"; a third node on their line is the
# optional orientation node of a beam, not a node of the cell, and is refused, as it is for
# B21 and B31.
_MESHIO_TYPES = {
    "T2D2": "line", "T2D2H": "line", "T2D3": "line3", "T2D3H": "line3",
    "T3D2": "line", "T3D2H": "line", "T3D3": "line3", "T3D3H": "line3",
    "B21": "line", "B21H": "line", "B22": "line3", "B22H": "line3",
    "B31": "line", "B31H": "line", "B32": "line3", "B32H": "line3", "B33": "line",
    "B33H": "line",
    "CPS4": "quad", "CPS4R": "quad", "S4": "quad", "S4R": "quad", "S4RS": "quad",
    "S4RSW": "quad", "S4R5": "quad", "S8R": "quad8", "S8R5": "quad8", "S9R5": "quad9",
    "CPS3": "triangle", "STRI3": "triangle", "S3": "triangle", "S3R": "triangle",
    "S3RS": "triangle", "R3D3": "triangle", "STRI65": "triangle6",
    "C3D8": "hexahedron", "C3D8H": "hexahedron", "C3D8I": "hexahedron", "C3D8IH": "hexahedron",
    "C3D8R": "hexahedron", "C3D8RH": "hexahedron",
    "C3D20": "hexahedron20", "C3D20H": "hexahedron20", "C3D20R": "hexahedron20",
    "C3D20RH": "hexahedron20",
    "C3D4": "tetra", "C3D4H": "tetra",
    "C3D10": "tetra10", "C3D10H": "tetra10", "C3D10I": "tetra10", "C3D10M": "tetra10",
    "C3D10MH": "tetra10",
    "C3D6": "wedge",
    "CAX4P": "quad", "CPE6": "triangle6",
}  # fmt: skip

# Variants meshio lacks: the same cell with reduced (R), hybrid (H), incompatible-mode (I),
# modified (M), temperature (T) or pore-pressure (P) degrees of freedom, the heat-transfer
# (DC) elements, and the plane, axisymmetric, membrane and surface elements of the face cells.
_MORE_TYPES = {
    "hexahedron": "C3D8S C3D8HS C3D8T C3D8HT C3D8RT C3D8RHT C3D8P C3D8PH C3D8RP C3D8RPH DC3D8",
    "hexahedron20": "C3D20T C3D20HT C3D20RT C3D20RHT C3D20P C3D20PH C3D20RP C3D20RPH DC3D20",
    "tetra": "C3D4T DC3D4",
    "tetra10": "C3D10HS C3D10T C3D10HT C3D10MT C3D10MHT C3D10MP C3D10MPH DC3D10",
    "wedge": "C3D6H C3D6T C3D6HT DC3D6",
    "quad": "CPS4I CPE4 CPE4R CPE4H CPE4I CPE4RH CAX4 CAX4R CAX4H CAX4I M3D4 M3D4R SFM3D4 "
    "SFM3D4R R3D4 DC2D4 DS4",
    "quad8": "CPS8 CPS8R CPE8 CPE8R CPE8H CPE8RH CAX8 CAX8R S8 M3D8 M3D8R SFM3D8 SFM3D8R DC2D8 DS8",
    "quad9": "M3D9 M3D9R",
    "triangle": "CPE3 CPE3H CAX3 CAX3H M3D3 SFM3D3 DC2D3 DS3",
    "triangle6": "CPS6 CPS6M CPE6M CPE6H CAX6 CAX6M M3D6 SFM3D6 DC2D6 DS6",
}

#: Abaqus element type -> meshio cell type. Nodes stay in the order of the file, as in meshio:
#: the Abaqus order of every cell here is meshio's (C3D20, C3D10, C3D6, S8R, STRI65).
ELEMENT_TYPES: dict[str, str] = dict(_MESHIO_TYPES)
for _cell, _names in _MORE_TYPES.items():
    ELEMENT_TYPES.update(dict.fromkeys(_names.split(), _cell))

#: Keywords that make, move or add to nodes or elements in ways this reader does not follow,
#: as the manual spells them.
REFUSED_KEYWORDS = {
    "NGEN": "generates nodes",
    "NFILL": "generates nodes",
    "NCOPY": "copies nodes",
    "NMAP": "maps node coordinates",
    "ELGEN": "generates elements",
    "ELCOPY": "copies elements",
    "SYSTEM": "moves the coordinates of the nodes that follow",
    "PARAMETER": "puts parameter values into the data lines",
    "IMPORT": "imports a mesh from results",
    "SYMMETRIC MODEL GENERATION": "generates a model from another",
    "ADJUST": "moves nodes onto a surface",
    "IMPERFECTION": "moves nodes by an imperfection",
    "CONTACT INITIALIZATION DATA": "moves contact nodes to close gaps or overlaps",
    "MATRIX ASSEMBLE": "adds elements given by their matrices",
}
_REFUSED = {k.replace(" ", ""): k for k in REFUSED_KEYWORDS}

#: Keywords that move nodes when a parameter says so: (parameter, the values that do not move
#: them, the value when it is left out). *TIE moves tied nodes onto the main surface unless
#: ADJUST=NO, *CONTACT PAIR moves nodes with any ADJUST=, *CLEARANCE with ADJUST=YES, and
#: *INITIAL CONDITIONS, TYPE=NODE REF COORDINATE gives the nodes another stress-free place.
ADJUSTING_KEYWORDS = {
    "TIE": ("ADJUST", {"NO"}, "YES"),
    "CONTACT PAIR": ("ADJUST", set(), None),
    "CLEARANCE": ("ADJUST", {"NO"}, "NO"),
    "INITIAL CONDITIONS": ("TYPE", None, None),
}
_ADJUSTING = {k.replace(" ", ""): k for k in ADJUSTING_KEYWORDS}

# Keywords of the manual, skipped here, that begin a keyword refused here: not abbreviations.
_NOT_ABBREVIATIONS = {"CONTACT"}

#: Keywords this reader reads, as written in the manual.
READ_KEYWORDS = (
    "NODE", "ELEMENT", "NSET", "ELSET", "INCLUDE", "PART", "END PART", "ASSEMBLY",
    "END ASSEMBLY", "INSTANCE", "END INSTANCE",
)  # fmt: skip

# Every keyword read or refused, by its name without blanks.
_FULL_NAMES = {k.replace(" ", ""): k for k in (*READ_KEYWORDS, *REFUSED_KEYWORDS)}

_NODE_PARAMS = {"NSET", "SYSTEM", "INPUT"}
_ELEMENT_PARAMS = {"TYPE", "ELSET", "INPUT"}
_SET_PARAMS = {"INSTANCE", "GENERATE", "UNSORTED", "INTERNAL", "INPUT"}
_INSTANCE_PARAMS = {"NAME", "PART"}

_INTEGER = re.compile(r"\+?\d+")

#: Node and element numbers from here on are refused: a float64 holds every whole number below
#: it exactly, and the coordinates of a node line are parsed together with its number.
LABEL_LIMIT = 2**53

# A Fortran exponent, 1.5D+03: Abaqus reads it as 1.5E+03.
_D_EXPONENT = re.compile(r"(?<=[0-9.])[dD](?=[+-]?[0-9])")

# The UTF-8 byte-order mark as Latin-1 text: an editor may put it before the first line.
_BOM = "\xef\xbb\xbf"


class AbaqusInputError(ValueError):
    """An Abaqus input file that tifem refuses, with the file and line that decide it."""


@dataclass
class _Keyword:
    name: str  # upper case, blanks removed: "ENDPART"
    params: dict[str, str | None]
    loc: int


#: Members a set may hold, repeats of an UNSORTED set counted: the rows of a set are int32.
SET_LIMIT = 2**31 - 1


@dataclass(eq=False)
class _Run:
    """Numbers of a set from data lines: ``counts[k]`` of them come from the line ``locs[k]``.
    ``rows`` are their rows in the mesh, found once every node and element is read. The lines of
    ``GENERATE`` give ``ranges`` (first, last, step) instead, one per line, and ``labels`` are
    made from them only after each range is checked against the numbers defined."""

    owner: _Set
    labels: np.ndarray | None
    locs: np.ndarray
    counts: np.ndarray
    space: str  # "node", "element" or "assembly node": where the numbers are looked up
    rows: np.ndarray | None = None
    ranges: np.ndarray | None = None


@dataclass(eq=False)
class _Ref:
    """The members ``target`` has at a line that names it: those of its first ``upto`` items,
    sorted or not as its first ``defs`` definitions say. ``rows`` are resolved once and shared
    by every set that names it there, so a set of sets costs its own members, however deep the
    sets are nested."""

    target: _Set
    upto: int
    defs: int
    rows: np.ndarray | None = None
    size: int = 0  # at most this many rows


@dataclass(eq=False)
class _Set:
    name: str  # the spelling of the first definition
    scope: str  # "model", "part <k>" (sets of part k or its instance) or "assembly"
    kind: str  # "node" or "element"
    loc: int  # the line of the first definition
    in_instance: bool  # first defined inside *INSTANCE
    items: list[_Run | _Ref] = field(default_factory=list)
    order: tuple[int, int] = (1, 0)  # (0, k): k-th set of a *NSET or *ELSET keyword
    defs: list[bool] = field(default_factory=list)  # each definition: UNSORTED or not

    def mode(self, defs: int | None = None) -> str:
        """How the members of the first ``defs`` definitions are kept: "unsorted" when all are
        UNSORTED (as listed, repeats included), "sorted" when some are and some are not (sorted
        by number without repeats, as Abaqus makes such a set), else "first" (each member once,
        at its first place in the file)."""
        flags = self.defs[:defs]
        if all(flags):
            return "unsorted"
        return "sorted" if any(flags) else "first"


def _split(text: str) -> list[str]:
    """Fields of a line, separated by commas outside double quotes."""
    if '"' not in text:
        return text.split(",")
    fields, current, quoted = [], [], False
    for ch in text:
        if ch == '"':
            quoted = not quoted
        if ch == "," and not quoted:
            fields.append("".join(current))
            current = []
        else:
            current.append(ch)
    fields.append("".join(current))
    return fields


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1]
    return value


@dataclass(frozen=True)
class _Name:
    """A name of the file. Abaqus compares a name in double quotes exactly, case and blanks
    included, and any other name without case and without its blanks; it keeps a name without
    quotes in upper case, so ``"MAT"`` and ``mat`` are one name, while ``"mat"`` and ``mat``
    are two. ``key`` is the name as compared, ``text`` the name as kept, without the quotes."""

    key: str
    text: str


def _name(raw: str) -> _Name:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        return _Name(raw[1:-1], raw[1:-1])
    return _Name(re.sub(r"\s+", "", raw).upper(), raw)


def _qualified(raw: str) -> tuple[str, str] | None:
    """``<instance>.<name>`` split at its last dot outside double quotes, or None."""
    quoted, dot = False, -1
    for k, ch in enumerate(raw):
        if ch == '"':
            quoted = not quoted
        elif ch == "." and not quoted:
            dot = k
    if dot <= 0 or dot == len(raw) - 1:
        return None
    return raw[:dot], raw[dot + 1 :]


# A field of blanks between commas: np.fromstring reads it as -1.0 or 0 without a word.
_BLANK_FIELD = re.compile(r"(?:^|,)[ \t]*(?:,|$)")


def _fast(text: str, dtype) -> np.ndarray | None:
    if _BLANK_FIELD.search(text):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            return np.fromstring(text, dtype=dtype, sep=",")
        except (ValueError, DeprecationWarning):
            return None


def _numbers(text: str) -> np.ndarray | None:
    """The numbers of comma-separated ``text``, Fortran exponents (``1.D+00``) included; None
    when a field is blank or not a number, and the caller reads the lines one by one to find
    it."""
    if "d" in text or "D" in text:
        text = _D_EXPONENT.sub("e", text)
    return _fast(text, np.float64)


def _labels(text: str) -> np.ndarray | None:
    """The node or element numbers of comma-separated ``text``; None when a field is blank,
    not a positive whole number (np.fromstring reads a lone sign as 0) or not below
    ``LABEL_LIMIT`` (np.fromstring gives the largest int64 for a larger number)."""
    values = _fast(text, np.int64)
    if values is None or (values.size and (values.min() < 1 or values.max() >= LABEL_LIMIT)):
        return None
    return values


def _counts(texts: list[str]) -> np.ndarray:
    """Fields on each line."""
    return np.fromiter((t.count(",") for t in texts), dtype=np.int64, count=len(texts)) + 1


class _Labels:
    """Rows of numbered nodes or elements, found by their numbers."""

    def __init__(self, labels: np.ndarray):
        self.labels = labels
        n = len(labels)
        self.dense = (
            bool(n) and labels[0] == 1 and labels[-1] == n and bool(np.all(np.diff(labels) == 1))
        )
        if not self.dense:
            self.order = np.argsort(labels, kind="stable")
            self.sorted = labels[self.order]

    def count_between(self, first: np.ndarray, last: np.ndarray) -> np.ndarray:
        """How many of the numbers lie from ``first`` to ``last``, for each pair."""
        if self.dense:
            n = len(self.labels)
            return np.maximum(np.minimum(last, n) - np.maximum(first, 1) + 1, 0)
        if not len(self.labels):
            return np.zeros(len(first), np.int64)
        return np.searchsorted(self.sorted, last, "right") - np.searchsorted(self.sorted, first)

    def repeated(self) -> tuple[int, int] | None:
        """Rows ``(first, second)`` of a number given twice, or None."""
        if self.dense or len(self.labels) < 2:
            return None
        same = np.flatnonzero(self.sorted[1:] == self.sorted[:-1])
        if not same.size:
            return None
        return int(self.order[same[0]]), int(self.order[same[0] + 1])

    def rows(self, wanted: np.ndarray) -> np.ndarray:
        """The row of each number of ``wanted``, -1 for a number not found."""
        n = len(self.labels)
        if self.dense:
            rows = np.array(wanted, dtype=np.int64)
            rows -= 1
            rows[(rows < 0) | (rows >= n)] = -1
            return rows
        wanted = np.asarray(wanted, dtype=np.int64)
        if n == 0:
            return np.full(wanted.shape, -1, dtype=np.int64)
        at = np.clip(np.searchsorted(self.sorted, wanted), 0, n - 1)
        rows = self.order[at]
        rows[self.sorted[at] != wanted] = -1
        return rows


class _Skip:
    """The block of a keyword that is skipped with its data lines."""


_SKIP = _Skip()


class _Reader:
    def __init__(self, path: Path):
        self.files: list[Path] = []
        self.open_files: list[Path] = []
        self.block = None  # the block taking data lines, or _SKIP
        self.pending: list[str] | None = None  # a keyword line continued on the next line
        self.pending_loc = 0
        self.in_data_file = 0  # > 0 while reading the file of an INPUT= parameter
        self.node_labels: list[np.ndarray] = []
        self.node_coords: list[np.ndarray] = []
        self.node_locs: list[np.ndarray] = []
        self.element_blocks: list[_ElementBlock] = []
        # sets by (scope, name key): the part and the assembly may each have a set of a name
        self.node_sets: dict[tuple[str, str], _Set] = {}
        self.element_sets: dict[tuple[str, str], _Set] = {}
        self.runs: dict[str, list[_Run]] = {"node": [], "element": [], "assembly node": []}
        # nodes of the assembly outside the instance (reference points), numbered on their own
        self.assembly_labels: list[np.ndarray] = []
        self.assembly_locs: list[np.ndarray] = []
        self.part_mesh: dict[int, int] = {}  # the first line of nodes or elements of each part
        self.instance_mesh = False
        self.refs: list[_Ref] = []  # in the order of the lines that name a set
        self.set_keywords = 0
        self.parts: list[tuple[_Name, int]] = []
        self.part = -1  # the part being read, or the part of the instance
        self.node_scopes: list[str] = []  # the scope of each block of nodes
        self.instances: list[tuple[str, int]] = []
        self.in_part = self.in_assembly = self.in_instance = False
        self.mesh_outside_parts: int | None = None
        self.skipped: set[str] = set()
        self.read_file(path, None)

    def where(self, loc: int) -> str:
        return f"{self.files[loc >> 32]}, line {loc & 0xFFFFFFFF}"

    def fail(self, loc: int, message: str) -> AbaqusInputError:
        return AbaqusInputError(f"{self.where(loc)}: {message}")

    # -- lines -------------------------------------------------------------------------------

    def read_file(self, path: Path, loc: int | None, data_only: bool = False) -> None:
        """Read the lines of ``path`` in place of the keyword at ``loc`` that names it."""
        resolved = path.resolve()
        if resolved in self.open_files:
            chain = " -> ".join(str(p) for p in [*self.open_files, resolved])
            raise self.fail(loc, f"the files include each other: {chain}")
        if not path.is_file():
            if loc is None:
                raise FileNotFoundError(f"no Abaqus input file {str(path)!r}")
            raise self.fail(loc, f"the file {str(path)!r} does not exist")
        self.files.append(path)
        base = (len(self.files) - 1) << 32
        self.open_files.append(resolved)
        self.in_data_file += data_only
        try:
            with open(path, encoding="latin-1") as f:
                for n, raw in enumerate(f, 1):
                    if n == 1 and raw.startswith(_BOM):
                        raw = raw[len(_BOM) :]
                    s = raw.strip()
                    if not s or s.startswith("**"):
                        continue
                    if self.pending is not None:
                        self.continue_keyword(s, base | n)
                    elif s[0] == "*":
                        if data_only:
                            raise self.fail(
                                base | n, "a file named by INPUT= holds data lines only"
                            )
                        self.pending, self.pending_loc = [s], base | n
                        if not s.endswith(","):
                            self.end_keyword()
                    else:
                        block = self.block
                        if block is _SKIP:
                            continue
                        if block is None:
                            raise self.fail(base | n, "a data line that follows no keyword")
                        if block.from_file and not self.in_data_file:
                            raise self.fail(
                                base | n, "a data line after a keyword that takes its data lines"
                                " from the file named by INPUT="
                            )  # fmt: skip
                        block.add(s, base | n)
            if self.pending is not None:
                self.end_keyword()
        finally:
            self.open_files.pop()
            self.in_data_file -= data_only

    def continue_keyword(self, s: str, loc: int) -> None:
        if s[0] == "*":
            raise self.fail(
                loc, "the keyword line before ends with a comma, but this line is a keyword"
            )
        self.pending.append(s)
        if not s.endswith(","):
            self.end_keyword()

    def end_keyword(self) -> None:
        lines, loc = self.pending, self.pending_loc
        self.pending = None
        fields = _split(",".join(line.rstrip(", \t") for line in lines))
        name = re.sub(r"\s+", "", fields[0].lstrip("*")).upper()
        if not name:
            raise self.fail(loc, "a keyword line without a keyword")
        params: dict[str, str | None] = {}
        for item in fields[1:]:
            item = item.strip()
            if not item:
                continue
            key, eq, value = item.partition("=")
            key = re.sub(r"\s+", "", key).upper()
            if key in params:
                raise self.fail(loc, f"the parameter {key} is given twice")
            params[key] = value.strip() if eq else None  # quotes kept: they rule names
        self.keyword(_Keyword(name, params, loc))

    def finish_block(self) -> None:
        if self.block is not None and self.block is not _SKIP:
            self.block.finish()
        self.block = None

    # -- keywords ----------------------------------------------------------------------------

    def keyword(self, kw: _Keyword) -> None:
        if kw.name not in _FULL_NAMES:
            self.refuse_abbreviation(kw)
        if kw.name == "INCLUDE":
            # the lines of the file take the place of this line: a block goes on through them
            self.check_params(kw, {"INPUT"})
            self.read_file(self.file_named(kw), kw.loc)
            return
        self.finish_block()
        if kw.name in _REFUSED:
            full = _REFUSED[kw.name]
            raise self.fail(
                kw.loc, f"*{full} {REFUSED_KEYWORDS[full]}, which tifem does not read; list the "
                "nodes and elements as they are with *NODE and *ELEMENT"
            )  # fmt: skip
        if kw.name in _ADJUSTING:
            self.refuse_adjusting(kw, _ADJUSTING[kw.name])
        handler = {
            "NODE": self.node_keyword,
            "ELEMENT": self.element_keyword,
            "NSET": self.set_keyword,
            "ELSET": self.set_keyword,
            "PART": self.part_keyword,
            "ENDPART": self.end_part_keyword,
            "ASSEMBLY": self.assembly_keyword,
            "ENDASSEMBLY": self.end_assembly_keyword,
            "INSTANCE": self.instance_keyword,
            "ENDINSTANCE": self.end_instance_keyword,
        }.get(kw.name)
        if handler is None:
            self.skipped.add(kw.name)
            self.block = _SKIP
        else:
            handler(kw)

    def refuse_adjusting(self, kw: _Keyword, full: str) -> None:
        """Refuse a keyword of ``ADJUSTING_KEYWORDS`` whose parameter moves nodes."""
        param, still, default = ADJUSTING_KEYWORDS[full]
        given = [k for k in kw.params if k and param.startswith(k)]  # abbreviations too
        if param == "TYPE":
            value = _unquote(kw.params.get(given[0]) or "") if given else ""
            if re.sub(r"\s+", "", value).upper() != "NODEREFCOORDINATE":
                return
            raise self.fail(
                kw.loc, f"*{full}, TYPE=NODE REF COORDINATE gives the nodes a stress-free place "
                "other than their coordinates, which tifem does not read"
            )  # fmt: skip
        value = (_unquote(kw.params.get(given[0]) or "") if given else default) or None
        if value is None or value.upper() in still:
            return
        raise self.fail(
            kw.loc, f"*{full}, {param}={value} moves nodes from their coordinates, which tifem "
            f"does not follow; {'set ' + param + '=NO' if still else 'leave out ' + param + '='}"
            " and place the nodes as they should be"
        )  # fmt: skip

    def refuse_abbreviation(self, kw: _Keyword) -> None:
        """Refuse a keyword that is not one this reader knows but begins one: Abaqus takes an
        abbreviation of a keyword, and a skipped abbreviation of ``*INCLUDE`` or ``*SYSTEM``
        would change the mesh without a word. No keyword of the manual is the beginning of one
        of these, so a keyword to skip is never refused here."""
        if kw.name in _NOT_ABBREVIATIONS:
            return
        full = [name for key, name in _FULL_NAMES.items() if key.startswith(kw.name)]
        if full:
            raise self.fail(
                kw.loc, f"*{kw.name} is an abbreviation of *{' or *'.join(full)}; write the "
                "keyword in full"
            )  # fmt: skip

    def check_params(self, kw: _Keyword, allowed: set[str]) -> None:
        for key in kw.params:
            if key not in allowed:
                full = sorted(a for a in allowed if a.startswith(key))
                if full:
                    raise self.fail(
                        kw.loc, f"*{kw.name}: the parameter {key} is an abbreviation of "
                        f"{' or '.join(full)}; write the parameter in full"
                    )  # fmt: skip
                raise self.fail(
                    kw.loc, f"*{kw.name} with the parameter {key} is not read (read: "
                    f"{', '.join(sorted(allowed))})"
                )  # fmt: skip

    def value(self, kw: _Keyword, key: str) -> str:
        value = _unquote(kw.params.get(key) or "")
        if not value:
            raise self.fail(kw.loc, f"*{kw.name} needs {key}=")
        return value

    def name(self, kw: _Keyword, key: str) -> _Name:
        self.value(kw, key)
        return _name(kw.params[key])

    def file_named(self, kw: _Keyword) -> Path:
        """The file of ``INPUT=``. Abaqus looks a relative name up in the folder it runs in, the
        folder of the file given to tifem here; a file only beside the including file is taken
        too, and two different files of that name in the two places are refused."""
        name = Path(self.value(kw, "INPUT"))
        root = self.files[0].parent / name
        beside = self.files[kw.loc >> 32].parent / name
        if name.is_absolute() or root == beside or not beside.is_file():
            return root
        if not root.is_file():
            return beside
        if not root.samefile(beside):
            raise self.fail(
                kw.loc, f"{str(name)!r} is both {str(root)!r}, beside the file given to tifem, "
                f"and {str(beside)!r}, beside this file, and they are different files; Abaqus "
                "takes the first. Keep one of them, or name it by a path from the first file"
            )  # fmt: skip
        return root

    def take_data(self, kw: _Keyword, block) -> None:
        self.block = block
        if "INPUT" in kw.params:
            block.from_file = True
            self.read_file(self.file_named(kw), kw.loc, data_only=True)

    def part_scope(self) -> str:
        """The scope of the sets of the part being read, or of the part of the instance."""
        return f"part {self.part}"

    def mesh_place(self, kw: _Keyword) -> str:
        """The scope of nodes and elements here: "model" in a file without parts, the part's in
        the part or in the instance of a part without nodes and elements (an instance meshed on
        its own), "assembly" for nodes of the assembly outside the instance. Refused elsewhere."""
        if self.in_instance:
            if self.part in self.part_mesh:
                raise self.fail(
                    kw.loc, f"*{kw.name} in an instance of a part with nodes and elements of its "
                    f"own (at {self.where(self.part_mesh[self.part])})"
                )  # fmt: skip
            self.instance_mesh = True
            return self.part_scope()
        if self.in_assembly:
            if kw.name == "NODE":
                return "assembly"
            raise self.fail(
                kw.loc, "*ELEMENT in the assembly outside the instance: its elements use nodes of "
                "the assembly, which tifem leaves out; tifem reads the elements of the part or of "
                "the instance"
            )  # fmt: skip
        if self.in_part:
            self.part_mesh.setdefault(self.part, kw.loc)
            return self.part_scope()
        if self.parts:
            raise self.fail(kw.loc, f"*{kw.name} outside the part of a file with *PART")
        if self.mesh_outside_parts is None:
            self.mesh_outside_parts = kw.loc
        return "model"

    def node_keyword(self, kw: _Keyword) -> None:
        self.check_params(kw, _NODE_PARAMS)
        scope = self.mesh_place(kw)
        system = _unquote(kw.params.get("SYSTEM") or "R").upper()
        if system != "R":
            raise self.fail(
                kw.loc, f"*NODE, SYSTEM={system} gives coordinates that are not rectangular; tifem"
                " reads SYSTEM=R only"
            )  # fmt: skip
        target = None
        if "NSET" in kw.params:
            target = self.named_set(self.node_sets, self.name(kw, "NSET"), scope, kw, False, False)
        self.take_data(kw, _NodeBlock(self, target, scope))

    def element_keyword(self, kw: _Keyword) -> None:
        self.check_params(kw, _ELEMENT_PARAMS)
        scope = self.mesh_place(kw)
        abaqus_type = self.value(kw, "TYPE").upper()
        cell = ELEMENT_TYPES.get(abaqus_type)
        if cell is None:
            raise self.fail(
                kw.loc, f"the element type {abaqus_type} has no cell in tifem (the types read are"
                " listed in tifem.Mesh.abaqus.ELEMENT_TYPES)"
            )  # fmt: skip
        target = None
        if "ELSET" in kw.params:
            target = self.named_set(
                self.element_sets, self.name(kw, "ELSET"), scope, kw, False, False
            )
        block = _ElementBlock(self, abaqus_type, cell, target, scope)
        self.element_blocks.append(block)
        self.take_data(kw, block)

    def set_scope(self, kw: _Keyword) -> str:
        instance = kw.params.get("INSTANCE")
        if "INSTANCE" in kw.params and not _unquote(instance or ""):
            raise self.fail(kw.loc, f"*{kw.name}, INSTANCE= names no instance")
        if self.in_part or self.in_instance:
            if instance is not None:
                raise self.fail(kw.loc, f"*{kw.name} with INSTANCE= inside a part or an instance")
            return self.part_scope()
        if self.in_assembly:
            if instance is not None and not self.is_the_instance(instance):
                raise self.fail(
                    kw.loc, f"*{kw.name}: no instance {_name(instance).text!r} before this line"
                )
            return "assembly"
        if self.parts:
            raise self.fail(kw.loc, f"*{kw.name} outside the part and the assembly")
        if instance is not None:
            raise self.fail(kw.loc, f"*{kw.name} with INSTANCE= in a file without *INSTANCE")
        return "model"

    def is_the_instance(self, raw: str) -> bool:
        return bool(self.instances) and self.instances[0][0].key == _name(raw).key

    def named_set(
        self, sets, name: _Name, scope: str, kw: _Keyword, by_set_keyword: bool, unsorted: bool
    ) -> _Set:
        """The set ``name`` of ``scope``, made at its first definition, with one more definition,
        ``UNSORTED`` or not (a ``*NODE, NSET=`` or ``*ELEMENT, ELSET=`` is not)."""
        found = sets.get((scope, name.key))
        kind = "node" if sets is self.node_sets else "element"
        if found is None:
            found = sets[scope, name.key] = _Set(name.text, scope, kind, kw.loc, self.in_instance)
        elif self.in_instance and not found.in_instance:
            raise self.fail(
                kw.loc, f"the {kind} set {name.text!r} of the part (at {self.where(found.loc)}) is "
                "defined again inside its instance, which Abaqus does not allow"
            )  # fmt: skip
        if by_set_keyword and found.order[0] == 1:
            found.order = (0, self.set_keywords)
            self.set_keywords += 1
        found.defs.append(unsorted)
        return found

    def set_keyword(self, kw: _Keyword) -> None:
        self.check_params(kw, _SET_PARAMS | {kw.name})
        sets = self.node_sets if kw.name == "NSET" else self.element_sets
        scope = self.set_scope(kw)
        name = self.name(kw, kw.name)
        existed = (scope, name.key) in sets
        target = self.named_set(sets, name, scope, kw, True, "UNSORTED" in kw.params)
        self.take_data(kw, _SetBlock(self, kw, sets, target, existed))

    def add_run(
        self, owner: _Set, labels, locs, counts=None, space: str | None = None, ranges=None
    ) -> None:
        labels = None if labels is None else np.asarray(labels, np.int64)
        locs = np.asarray(locs, np.int64)
        counts = np.ones(len(locs), np.int64) if counts is None else np.asarray(counts, np.int64)
        run = _Run(owner, labels, locs, counts, space or owner.kind, ranges=ranges)
        owner.items.append(run)
        self.runs[run.space].append(run)

    def part_keyword(self, kw: _Keyword) -> None:
        self.check_params(kw, {"NAME"})
        if self.in_part or self.in_assembly:
            raise self.fail(kw.loc, "*PART inside a part or the assembly")
        name = self.name(kw, "NAME")
        if self.mesh_outside_parts is not None:
            raise self.fail(
                kw.loc, "*PART in a file with nodes or elements outside any part (at "
                f"{self.where(self.mesh_outside_parts)})"
            )  # fmt: skip
        for other, loc in self.parts:
            if other.key == name.key:
                raise self.fail(
                    kw.loc, f"a second *PART {name.text!r} (the first at {self.where(loc)})"
                )
        self.part = len(self.parts)
        self.parts.append((name, kw.loc))
        self.in_part = True
        self.block = _SKIP

    def end_part_keyword(self, kw: _Keyword) -> None:
        if not self.in_part:
            raise self.fail(kw.loc, "*END PART without *PART")
        self.in_part = False
        self.block = _SKIP

    def assembly_keyword(self, kw: _Keyword) -> None:
        self.check_params(kw, {"NAME"})
        if self.in_part or self.in_assembly:
            raise self.fail(kw.loc, "*ASSEMBLY inside a part or another assembly")
        self.in_assembly = True
        self.block = _SKIP

    def end_assembly_keyword(self, kw: _Keyword) -> None:
        if not self.in_assembly or self.in_instance:
            raise self.fail(kw.loc, "*END ASSEMBLY without *ASSEMBLY, or inside an instance")
        self.in_assembly = False
        self.block = _SKIP

    def instance_keyword(self, kw: _Keyword) -> None:
        self.check_params(kw, _INSTANCE_PARAMS)
        if not self.in_assembly or self.in_instance:
            raise self.fail(kw.loc, "*INSTANCE outside the assembly or inside another instance")
        name, part = self.name(kw, "NAME"), self.name(kw, "PART")
        if self.instances:
            raise self.fail(
                kw.loc, f"a second *INSTANCE (the first at {self.where(self.instances[0][1])}); "
                "tifem reads one instance of one part"
            )  # fmt: skip
        found = [k for k, (other, _) in enumerate(self.parts) if other.key == part.key]
        if not found:
            raise self.fail(
                kw.loc, f"*INSTANCE of the part {part.text!r}, which is not defined before"
            )
        self.part = found[0]
        self.instances.append((name, kw.loc))
        self.in_instance = True
        self.block = _InstanceBlock(self)

    def end_instance_keyword(self, kw: _Keyword) -> None:
        if not self.in_instance:
            raise self.fail(kw.loc, "*END INSTANCE without *INSTANCE")
        self.in_instance = False
        self.block = _SKIP

    # -- the mesh ----------------------------------------------------------------------------

    def mesh(self):
        import meshio

        self.finish_block()
        if self.in_part or self.in_assembly or self.in_instance:
            raise AbaqusInputError(f"{self.files[0]}: a *PART, *ASSEMBLY or *INSTANCE is not ended")
        self.leave_out_unused_parts()
        if self.node_labels:
            labels = np.concatenate(self.node_labels)
            coords = np.concatenate(self.node_coords)
            locs = np.concatenate(self.node_locs)
            self.node_labels, self.node_coords, self.node_locs = [], [], []
        else:
            labels, coords, locs = np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0, np.int64)
        nodes = _Labels(labels)
        self.refuse_repeated(nodes, locs, "node")
        cells, element_labels, element_locs, starts = [], [], [], [0]
        for block in self.element_blocks:
            block_labels, node_labels, block_locs = block.arrays()
            if not len(block_labels):  # an *ELEMENT without data lines adds no block
                starts.append(starts[-1])
                cells.append(None)
                continue
            rows = nodes.rows(node_labels.reshape(-1)).reshape(node_labels.shape)
            missing = np.flatnonzero((rows < 0).any(axis=1))
            if missing.size:
                e = missing[0]
                raise self.fail(
                    int(block_locs[e]), f"the element {block_labels[e]} names the node "
                    f"{node_labels[e][rows[e] < 0][0]}, which is not defined"
                )  # fmt: skip
            cells.append(meshio.CellBlock(block.cell, rows))
            element_labels.append(block_labels)
            element_locs.append(block_locs)
            starts.append(starts[-1] + len(block_labels))
        all_labels = np.concatenate(element_labels) if element_labels else np.zeros(0, np.int64)
        all_locs = np.concatenate(element_locs) if element_locs else np.zeros(0, np.int64)
        elements = _Labels(all_labels)
        self.refuse_repeated(elements, all_locs, "element")
        assembly_locs = np.concatenate(self.assembly_locs or [np.zeros(0, np.int64)])
        assembly = _Labels(np.concatenate(self.assembly_labels or [np.zeros(0, np.int64)]))
        self.refuse_repeated(assembly, assembly_locs, "node of the assembly")

        self.find_rows("node", nodes)
        self.find_rows("element", elements)
        self.find_rows("assembly node", assembly)
        counts = {"node": len(nodes.labels) + len(assembly.labels), "element": len(all_labels)}
        for ref in self.refs:
            ref.size = self.size(ref.target, ref.upto, ref.defs, counts)
        for s in [*self.node_sets.values(), *self.element_sets.values()]:
            self.size(s, None, None, counts)
        # numbers to sort the sets of "sorted" by: those of the assembly after those of the mesh
        self.numbers = {
            "node": np.concatenate([nodes.labels, assembly.labels[::-1] + LABEL_LIMIT]),
            "element": all_labels,
        }
        for ref in self.refs:  # a line names only sets defined before it: refs come in order
            ref.rows = self.members(ref.target, ref.upto, ref.defs)
        point_sets = {
            name: rows.astype(np.int32)
            for name, rows, _ in self.final_sets(self.node_sets, len(assembly.labels))
        }
        kept = [k for k, c in enumerate(cells) if c is not None]
        bounds = np.asarray(starts, dtype=np.int64)
        cell_sets = {}
        for name, rows, s in self.final_sets(self.element_sets, 0):
            block = np.searchsorted(bounds, rows, side="right") - 1
            back = np.flatnonzero(np.diff(block) < 0)
            if back.size and any(s.defs):
                k = int(back[0])
                raise self.fail(
                    s.loc, f"the element set {name!r} is UNSORTED (or sorted by number, having "
                    f"UNSORTED and other definitions) and takes the element {all_labels[rows[k + 1]]}"
                    f" of an earlier *ELEMENT block after the element {all_labels[rows[k]]}; tifem "
                    "keeps the members of a set block by block, so it cannot keep this order. "
                    "List the members in the order of the blocks, or put them in one block"
                )  # fmt: skip
            cell_sets[name] = [(rows[block == k] - bounds[k]).astype(np.int32) for k in kept]
        if self.skipped:
            logger.debug("skipped keywords: %s", ", ".join(sorted(self.skipped)))
        return meshio.Mesh(
            coords, [cells[k] for k in kept], point_sets=point_sets, cell_sets=cell_sets
        )

    def leave_out_unused_parts(self) -> None:
        """Leave out the nodes, elements and sets of every part that no instance uses, with a
        warning: Abaqus builds the model from the instances only. A file of one part and no
        instance is read as that part; several parts and no instance are refused."""
        if not self.instances:
            if len(self.parts) > 1:
                raise self.fail(
                    self.parts[1][1], f"{len(self.parts)} parts and no *INSTANCE: tifem cannot "
                    "tell which part is the mesh"
                )  # fmt: skip
            self.part = 0
        unused = {f"part {k}" for k in range(len(self.parts)) if k != self.part}
        if not unused:
            return
        logger.warning(
            "%s: no instance uses the part(s) %s; their nodes, elements and sets are left out",
            self.files[0],
            ", ".join(repr(name.text) for k, (name, _) in enumerate(self.parts) if k != self.part),
        )  # fmt: skip
        kept = [k for k, scope in enumerate(self.node_scopes) if scope not in unused]
        for attr in ("node_labels", "node_coords", "node_locs", "node_scopes"):
            setattr(self, attr, [getattr(self, attr)[k] for k in kept])
        self.element_blocks = [b for b in self.element_blocks if b.scope not in unused]
        for sets in (self.node_sets, self.element_sets):
            for key in [key for key in sets if key[0] in unused]:
                del sets[key]
        for space, runs in self.runs.items():
            self.runs[space] = [run for run in runs if run.owner.scope not in unused]
        self.refs = [ref for ref in self.refs if ref.target.scope not in unused]

    def refuse_repeated(self, found: _Labels, locs: np.ndarray, kind: str) -> None:
        twice = found.repeated()
        if twice:
            first, second = twice
            raise self.fail(
                int(locs[second]), f"the {kind} {found.labels[second]} is defined twice (first at"
                f" {self.where(int(locs[first]))})"
            )  # fmt: skip

    def final_sets(self, sets: dict, assembly_nodes: int) -> list[tuple[str, np.ndarray, _Set]]:
        """The sets of the mesh, ``(name, rows, set)`` in the order of the mesh.

        Nodes of the assembly (rows below 0) are left out: a set of such nodes only is left
        out, and a set that holds nodes of the mesh too keeps those, with a warning by name.
        A set of the part (or the instance) and a set of the assembly of one name are one set
        when their members are equal, at the place of the first ``*NSET`` or ``*ELSET`` of
        either, as meshio places it; else the assembly's keeps the name and the other is kept
        as ``<instance>.<name>``, as Abaqus names it from the assembly, with a warning. An
        element set whose name carries a region number (``region_1``) is refused instead:
        renamed, it would get another region ID. Two sets kept under one name are refused, as
        ``"mat"`` and ``mat`` would be, which Abaqus holds apart.
        """
        final: dict[tuple[str, str], tuple[_Set, np.ndarray]] = {}
        only_assembly = []
        for (scope, key), s in sets.items():
            rows = self.members(s)
            outside = rows < 0
            if outside.any():
                if outside.all():
                    only_assembly.append(s.name)
                    continue
                logger.warning(
                    "%s: the node set %r holds nodes of the assembly outside the instance "
                    "(reference points) and nodes of the mesh; it keeps those of the mesh",
                    self.where(s.loc), s.name,
                )  # fmt: skip
                rows = rows[~outside]
            final[scope, key] = (s, rows)
        if assembly_nodes:
            logger.warning(
                "%s: %d node(s) of the assembly outside the instance (reference points) are left "
                "out of the mesh%s",
                self.files[0], assembly_nodes,
                f", and so are the node sets that hold only such nodes: {', '.join(only_assembly)}"
                if only_assembly else "",
            )  # fmt: skip
        names, order = {}, {}
        for (scope, key), (s, rows) in final.items():
            names[s], order[s] = s.name, s.order
            if scope != "assembly" or (self.part_scope(), key) not in final:
                continue
            p, p_rows = final[self.part_scope(), key]
            if self.same_members(p, p_rows, s, rows):
                names[s] = None  # one set: the part's, first in the file
                order[p] = min(order[p], s.order)
                continue
            owner = (self.instances[0] if self.instances else self.parts[self.part])[0].text
            names[p] = f"{owner}.{p.name}"
            if p.kind == "element" and len(p_rows) and region_number(p.name) is not None:
                raise self.fail(
                    s.loc, f"the element set {s.name!r} of the assembly and the one of the part "
                    f"or instance (at {self.where(p.loc)}) differ, so the latter would be kept as "
                    f"{names[p]!r}, which takes away the region number its name carries; give "
                    "one of them another name"
                )  # fmt: skip
            logger.warning(
                "the %s set %r of the assembly (%s) and the one of the part or instance (%s) "
                "differ: the assembly's keeps the name, the other is kept as %r",
                s.kind, s.name, self.where(s.loc), self.where(p.loc), names[p],
            )  # fmt: skip
        out, by_name = [], {}
        for s, rows in sorted(final.values(), key=lambda item: order[item[0]]):
            name = names[s]
            if name is None:
                continue
            other = by_name.setdefault(name, s)
            if other is not s:
                first, second = sorted((other, s), key=lambda x: x.loc)
                raise self.fail(
                    second.loc, f"this {s.kind} set and the one at {self.where(first.loc)} are "
                    f"two sets for Abaqus (a name in quotes is compared exactly, any other in "
                    f"upper case and without blanks; a set of the part is <instance>.<name> "
                    f"from the assembly) but would both be kept as {name!r}; rename one"
                )  # fmt: skip
            out.append((name, rows, s))
        return out

    @staticmethod
    def same_members(a: _Set, a_rows: np.ndarray, b: _Set, b_rows: np.ndarray) -> bool:
        if "unsorted" in (a.mode(), b.mode()):
            return np.array_equal(a_rows, b_rows)
        return np.array_equal(np.unique(a_rows), np.unique(b_rows))

    def find_rows(self, space: str, found: _Labels) -> None:
        """The rows of the numbers of every set looked up in ``space``, in one call. A node
        of the assembly gets the row ``-1 - k`` for its row ``k`` among those nodes."""
        runs, self.runs[space] = self.runs[space], []
        if not runs:
            return
        for run in runs:
            if run.ranges is not None:
                self.generate(run, space, found)
        rows = found.rows(np.concatenate([run.labels for run in runs]))
        missing = np.flatnonzero(rows < 0)
        ends = np.cumsum([len(run.labels) for run in runs])
        if missing.size:
            k = int(missing[0])
            r = int(np.searchsorted(ends, k, side="right"))
            run = runs[r]
            within = k - (int(ends[r - 1]) if r else 0)
            line = int(np.searchsorted(np.cumsum(run.counts), within, side="right"))
            raise self.fail(
                int(run.locs[line]), f"the {run.owner.kind} set {run.owner.name!r} names the "
                f"{space} {run.labels[within]}, which is not defined"
            )  # fmt: skip
        if space == "assembly node":
            rows = -1 - rows
        for run, part in zip(runs, np.split(rows, ends[:-1]), strict=True):
            run.rows = part

    def generate(self, run: _Run, space: str, found: _Labels) -> None:
        """The numbers of the ``GENERATE`` lines of ``run``, made once each range is known to
        hold no more numbers than are defined in it, so that a range far past the mesh is
        refused before it takes any memory."""
        first, last, step = run.ranges.T
        short = np.flatnonzero(run.counts > found.count_between(first, last))
        if short.size:
            k = int(short[0])
            raise self.fail(
                int(run.locs[k]), f"the {run.owner.kind} set {run.owner.name!r} generates "
                f"{run.counts[k]} numbers from {first[k]} to {last[k]}, but fewer {space}s are "
                "defined there"
            )  # fmt: skip
        sizes = run.counts
        line = np.repeat(np.arange(len(sizes)), sizes)
        offsets = np.arange(int(sizes.sum())) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        run.labels = first[line] + offsets * step[line]

    def size(self, s: _Set, upto: int | None, defs: int | None, counts: dict[str, int]) -> int:
        """At most how many rows ``s`` has from its first ``upto`` items, found before any is
        gathered: an UNSORTED set that names a set twice on each of many levels is refused
        here instead of filling the memory."""
        size = sum(len(i.labels) if isinstance(i, _Run) else i.size for i in s.items[:upto])
        if size > SET_LIMIT:
            raise self.fail(
                s.loc, f"the {s.kind} set {s.name!r} holds {size} members, more than 2**31 - 1"
            )
        return size if s.mode(defs) == "unsorted" else min(size, counts[s.kind])

    def members(self, s: _Set, upto: int | None = None, defs: int | None = None) -> np.ndarray:
        """The rows of the members of ``s`` from its first ``upto`` items and ``defs``
        definitions (all by default), kept as :meth:`_Set.mode` says."""
        parts = [item.rows for item in s.items[:upto]]
        if not parts:
            return np.zeros(0, dtype=np.int64)
        rows = parts[0] if len(parts) == 1 else np.concatenate(parts)
        mode = s.mode(defs)
        if mode == "unsorted":
            return rows
        if mode == "sorted":
            rows = np.unique(rows)  # a node of the assembly k has the row -1 - k
            return rows[np.argsort(self.numbers[s.kind][rows], kind="stable")]
        _, first = np.unique(rows, return_index=True)
        return rows if len(first) == len(rows) else rows[np.sort(first)]


class _Block:
    """The data lines of one keyword, parsed a chunk at a time."""

    from_file = False

    def __init__(self, reader: _Reader):
        self.reader = reader
        self.texts: list[str] = []
        self.locs: list[int] = []

    def add(self, s: str, loc: int) -> None:
        s = s.rstrip(", \t")
        if s:
            self.texts.append(s)
            self.locs.append(loc)
            if len(self.texts) >= CHUNK_LINES:
                self.parse(final=False)

    def finish(self) -> None:
        self.parse(final=True)

    def take(self, end: int | None = None) -> tuple[list[str], np.ndarray]:
        """The first ``end`` lines gathered (all by default), removed from the block."""
        end = len(self.texts) if end is None else end
        texts, locs = self.texts[:end], np.asarray(self.locs[:end], dtype=np.int64)
        self.texts, self.locs = self.texts[end:], self.locs[end:]
        return texts, locs

    def parse(self, final: bool) -> None:
        raise NotImplementedError


class _NodeBlock(_Block):
    def __init__(self, reader: _Reader, target: _Set | None, scope: str):
        super().__init__(reader)
        self.target = target
        self.scope = scope
        self.assembly = (
            scope == "assembly"
        )  # nodes of the assembly: numbered on their own, left out

    def parse(self, final: bool) -> None:
        texts, locs = self.take()
        if not texts:
            return
        fail = self.reader.fail
        counts = _counts(texts)
        many = np.flatnonzero(counts > 4)
        if many.size:
            k = many[0]
            raise fail(
                int(locs[k]), "a node line holds its number and at most three coordinates; this"
                f" one holds {counts[k]} values"
            )  # fmt: skip
        values = _numbers(",".join(texts))
        if values is None or len(values) != counts.sum():
            values = self.line_by_line(texts, locs)
        starts = np.cumsum(counts) - counts
        numbers = values[starts]
        labels = numbers.astype(np.int64)
        bad = np.flatnonzero(~(numbers < LABEL_LIMIT) | (labels != numbers) | (labels < 1))
        if bad.size:
            k = bad[0]
            raise fail(
                int(locs[k]), f"the node number {texts[k].split(',')[0]!r} is not a whole number"
                f" from 1 to 2**53 - 1"
            )  # fmt: skip
        coords = np.zeros((len(texts), 3))
        for axis in range(3):
            given = counts > axis + 1
            coords[given, axis] = values[starts[given] + axis + 1]
        bad = np.flatnonzero(~np.isfinite(coords).all(axis=1))
        if bad.size:
            raise fail(int(locs[bad[0]]), "a coordinate is not a finite number")
        if self.assembly:
            self.reader.assembly_labels.append(labels)
            self.reader.assembly_locs.append(locs)
        else:
            self.reader.node_labels.append(labels)
            self.reader.node_coords.append(coords)
            self.reader.node_locs.append(locs)
            self.reader.node_scopes.append(self.scope)
        if self.target is not None:
            space = "assembly node" if self.assembly else "node"
            self.reader.add_run(self.target, labels, locs, space=space)

    def line_by_line(self, texts: list[str], locs: np.ndarray) -> np.ndarray:
        """The values of each line in turn: a blank coordinate is 0, a bad field is refused."""
        out = []
        for text, loc in zip(texts, locs.tolist(), strict=True):
            for k, item in enumerate(text.split(",")):
                item = item.strip()
                if not item and k > 0:
                    out.append(0.0)
                    continue
                try:
                    out.append(float(_D_EXPONENT.sub("e", item)))
                except ValueError:
                    raise self.reader.fail(
                        loc, f"{item!r} on a node line is not a number"
                    ) from None
        return np.asarray(out, dtype=np.float64)


class _ElementBlock(_Block):
    def __init__(
        self, reader: _Reader, abaqus_type: str, cell: str, target: _Set | None, scope: str
    ):
        super().__init__(reader)
        self.scope = scope
        self.abaqus_type = abaqus_type
        self.cell = cell
        self.size = CELL_NODES[cell] + 1  # the element number and its nodes
        self.target = target
        self.parsed: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def parse(self, final: bool) -> None:
        if not self.texts:
            return
        counts = _counts(self.texts)
        ends = np.cumsum(counts)
        end = len(self.texts)
        if not final:  # parse up to the last line that ends an element; keep the rest
            closing = np.flatnonzero(ends % self.size == 0)
            if not closing.size:
                return
            end = int(closing[-1]) + 1
        texts, locs = self.take(end)
        counts, ends = counts[:end], ends[:end]
        values = _labels(",".join(texts))
        if values is None or len(values) != ends[-1]:
            self.refuse_field(texts, locs)
        line_starts = ends - counts
        record_starts = np.arange(0, int(ends[-1]), self.size)
        line = np.searchsorted(line_starts, record_starts, side="right") - 1
        fits = (line_starts[line] == record_starts) & np.isin(record_starts + self.size, ends)
        bad = np.flatnonzero(~fits)
        if bad.size:
            raise self.reader.fail(
                int(locs[line[bad[0]]]), f"the element on this line does not have the "
                f"{self.size - 1} nodes of TYPE={self.abaqus_type} (an element is its number and"
                " its nodes, which may go on over the next lines and end at the end of a line)"
            )  # fmt: skip
        records = values.reshape(-1, self.size)
        labels, nodes, record_locs = records[:, 0].copy(), records[:, 1:], locs[line]
        # node numbers below 2**31 are kept in half the memory until they become rows
        nodes = nodes.astype(np.int32 if nodes.max() < 2**31 else np.int64)
        self.parsed.append((labels, nodes, record_locs))
        if self.target is not None:
            self.reader.add_run(self.target, labels, record_locs)

    def refuse_field(self, texts: list[str], locs: np.ndarray) -> None:
        for text, loc in zip(texts, locs.tolist(), strict=True):
            for item in text.split(","):
                item = item.strip()
                if not _INTEGER.fullmatch(item) or not 1 <= int(item) < LABEL_LIMIT:
                    raise self.reader.fail(
                        loc, f"{item!r} on an element line is not a whole number from 1 to "
                        "2**53 - 1"
                    )  # fmt: skip
        raise AssertionError("numpy refused a line of positive integers")  # pragma: no cover

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Element numbers, node numbers ``[e][a]`` and the line of each element; the chunks
        they are joined from are let go."""
        parsed, self.parsed = self.parsed, []
        if not parsed:
            empty = np.zeros(0, np.int64)
            return empty, np.zeros((0, self.size - 1), np.int64), empty
        return tuple(np.concatenate(a) for a in zip(*parsed, strict=True))


class _SetBlock(_Block):
    def __init__(
        self, reader: _Reader, kw: _Keyword, sets: dict[str, _Set], target: _Set, existed: bool
    ):
        super().__init__(reader)
        self.sets = sets
        self.target = target
        self.kind = target.kind
        self.generate = "GENERATE" in kw.params
        self.instance = kw.params.get("INSTANCE")  # as written, quotes kept
        self.in_assembly = target.scope == "assembly"
        self.existed = existed  # a set may name itself if defined before this keyword
        self.items_before = len(target.items)  # and then takes these

    def parse(self, final: bool) -> None:
        texts, locs = self.take()
        if not texts:
            return
        counts = _counts(texts)
        values = _labels(",".join(texts))
        if values is not None and len(values) == counts.sum():
            if self.generate:
                self.add_generated(values, counts, locs)
            else:
                self.add_numbers(values, locs, counts, int(locs[0]))
            return
        for text, loc in zip(texts, locs.tolist(), strict=True):
            if self.generate:
                values = _labels(text)
                if values is None:
                    raise self.reader.fail(
                        loc, "a GENERATE line holds first, last and step, whole numbers from 1 "
                        "to 2**53 - 1"
                    )  # fmt: skip
                self.add_generated(values, np.asarray([len(values)]), np.asarray([loc]))
            else:
                self.add_line(text, loc)

    def add_numbers(
        self, labels, locs, counts, loc: int, qualified: bool = False, ranges=None
    ) -> None:
        space = self.kind
        if self.in_assembly and self.instance is None and not qualified and np.sum(counts):
            if self.kind == "element":
                raise self.reader.fail(
                    loc, "numbers in an element set of the assembly without INSTANCE= name "
                    "elements of the assembly, which tifem does not read"
                )  # fmt: skip
            space = "assembly node"  # nodes of the assembly: left out at the end
        self.reader.add_run(self.target, labels, locs, counts, space, ranges)

    def add_generated(self, values, counts, locs) -> None:
        bad = np.flatnonzero((counts < 2) | (counts > 3))
        if bad.size:
            raise self.reader.fail(
                int(locs[bad[0]]),
                "a GENERATE line holds first, last and step, positive whole numbers",
            )
        starts = np.cumsum(counts) - counts
        first, last = values[starts], values[starts + 1]
        step = np.where(counts == 3, values[np.minimum(starts + 2, len(values) - 1)], 1)
        bad = np.flatnonzero((first < 1) | (last < first) | (step < 1))
        if bad.size:
            raise self.reader.fail(
                int(locs[bad[0]]), "a GENERATE line needs 0 < first <= last and a step of 1 or more"
            )
        bad = np.flatnonzero((last - first) % step)
        if bad.size:
            k = bad[0]
            raise self.reader.fail(
                int(locs[k]), f"a GENERATE line from {first[k]} by {step[k]} does not reach "
                f"{last[k]}; last - first must be a multiple of the step"
            )  # fmt: skip
        sizes = (last - first) // step + 1  # made into numbers once the mesh is read
        ranges = np.column_stack((first, last, step))
        self.add_numbers(None, locs, sizes, int(locs[0]), ranges=ranges)

    def add_line(self, text: str, loc: int) -> None:
        """Numbers and set names of one line, in their order."""
        numbers: list[int] = []
        qualified = False
        for item in _split(text):
            item = item.strip()
            if not item:
                continue
            number, by_instance = self.number_of(item)
            if number is not None and number >= LABEL_LIMIT:
                raise self.reader.fail(loc, f"the number {item!r} is not below 2**53")
            if number is not None and (not numbers or by_instance == qualified):
                numbers.append(number)
                qualified = by_instance
                continue
            if numbers:
                self.add_numbers(
                    numbers, np.asarray([loc]), np.asarray([len(numbers)]), loc, qualified
                )
                numbers = []
            if number is not None:
                numbers, qualified = [number], by_instance
            else:
                self.add_named(item, loc)
        if numbers:
            self.add_numbers(numbers, np.asarray([loc]), np.asarray([len(numbers)]), loc, qualified)

    def number_of(self, item: str) -> tuple[int | None, bool]:
        """The number ``item`` gives, and whether it is written ``<instance>.<number>``."""
        if _INTEGER.fullmatch(item):
            return int(item), False
        split = _qualified(item)
        if (
            split
            and _INTEGER.fullmatch(split[1])
            and self.in_assembly
            and self.reader.is_the_instance(split[0])
        ):
            return int(split[1]), True
        return None, False

    def add_named(self, raw: str, loc: int) -> None:
        """A set named on a data line. In the part (or instance) a name is a set of the part.
        In the assembly ``<instance>.<name>`` is a set of the instance, a plain name on a line
        of ``INSTANCE=`` a set of the instance too, and any other plain name a set of the
        assembly only, as Abaqus scopes them: a set of the part needs either."""
        found, scope = None, self.target.scope
        if self.in_assembly:
            split = _qualified(raw)
            part = self.reader.part_scope()
            if split and self.reader.is_the_instance(split[0]):
                scope, raw = part, split[1]
            elif self.instance is not None:
                scope = part
        found = self.sets.get((scope, _name(raw).key))
        if found is None or (found is self.target and not self.existed):
            where = {"assembly": " in the assembly", "model": ""}.get(scope, " in the part")
            hint = ""
            if (
                scope == "assembly"
                and self.reader.instances
                and (self.reader.part_scope(), _name(raw).key) in self.sets
            ):
                instance = self.reader.instances[0][0].text
                hint = f"; from the assembly the set of the instance is {instance}.{raw}"
            raise self.reader.fail(
                loc, f"the {self.kind} set {raw} is not defined before this line{where} (a set "
                f"can name only sets defined before it){hint}"
            )  # fmt: skip
        if found is self.target:
            ref = _Ref(found, self.items_before, len(found.defs) - 1)
        else:
            ref = _Ref(found, len(found.items), len(found.defs))
        self.target.items.append(ref)
        self.reader.refs.append(ref)


class _InstanceBlock(_Block):
    """The data lines of ``*INSTANCE``: a translation and a rotation, refused unless zero."""

    def parse(self, final: bool) -> None:
        texts, locs = self.take()
        for k, (text, loc) in enumerate(zip(texts, locs.tolist(), strict=True)):
            values = _numbers(text)
            if k > 1 or values is None or len(values) != (3 if k == 0 else 7):
                raise self.reader.fail(loc, "an *INSTANCE line is not a translation or a rotation")
            if np.any(values != 0) if k == 0 else values[6] != 0:
                raise self.reader.fail(
                    loc, f"the instance has a {'translation' if k == 0 else 'rotation'}; tifem "
                    "reads an instance that neither moves nor turns its part"
                )  # fmt: skip


def read_abaqus(path):
    """Read the Abaqus input file ``path`` as a ``meshio.Mesh`` (see the module docstring).

    Raises:
        AbaqusInputError: a line that tifem refuses, named by file and line.
        FileNotFoundError: ``path`` does not exist.
    """
    return _Reader(Path(path)).mesh()

"""Check of an ``element/1`` table, and the checked table as an object, with numpy only.

The shape functions are rebuilt from ``node_coords`` and ``basis`` (``N(x) = P(x) V^-1``
with ``V[a][b]`` the monomial ``b`` at node ``a``) and the listed ``N`` and ``dN`` must
match them. A gradient that is wrong only in a direction no linear field sees passes a
patch test but fails this comparison. The basis itself, the faces, the edges and the node
order are compared with those of the known cell types.

The table must already conform to ``element_table.schema.json``; :func:`check_table`
returns ``(key, message)`` pairs and assumes the schema check has passed.

:class:`ElementTable` is a table that passed the schema and :func:`check_table`. It is what
an element loop reads: the two rules with ``N`` and ``dN`` rebuilt from the basis, the
faces, the edges and the node orders; its arrays are read-only. The checks on a distorted
sample element (Jacobian, lumped mass, rigid-body modes) use the rebuilt values too, since
those are what the element runs on. Nothing here imports Taichi.
"""

import hashlib
import math
from dataclasses import dataclass, replace
from itertools import combinations, product
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .contract import LawProvenance, UserLawError
from .target_schema import DocumentError, loads_strict, validate

TOLERANCE = 1e-12
# Largest accepted condition number of V.
MAX_CONDITION = 1e10
# Seed and size of the distortion of the sample element used for mass and stiffness.
SAMPLE_SEED = 20261224
SAMPLE_DISTORTION = 0.08
_SAMPLE_AFFINE = np.array([[1.2, 0.1, 0.05], [0.0, 0.9, 0.1], [0.05, 0.0, 1.1]])

VOLUME = {"hex": 8.0, "tet": 1.0 / 6.0, "wedge": 1.0}

_HEX = [
    (-1, -1, -1),
    (1, -1, -1),
    (1, 1, -1),
    (-1, 1, -1),
    (-1, -1, 1),
    (1, -1, 1),
    (1, 1, 1),
    (-1, 1, 1),
]
_HEX_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]
_TET = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
_TET_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
# The wedge's order in VTK files. Before VTK 9.7 the base triangle runs so that its right-hand
# normal points away from the top triangle (clockwise seen from the top); from VTK 9.7 it runs
# counter-clockwise seen from the top, as Abaqus numbers it. A file carries no mark of which
# order it was written in. The tables hold the order of VTK 9.7, so one list serves both.
_WEDGE = [(0, 0, -1), (1, 0, -1), (0, 1, -1), (0, 0, 1), (1, 0, 1), (0, 1, 1)]


def _with_midside(corners, edges):
    c = np.asarray(corners, dtype=float)
    mids = [0.5 * (c[a] + c[b]) for a, b in edges]
    return np.vstack([c, *mids])


# Half-spaces ``a . x <= b`` as rows (a1, a2, a3, b) that bound each reference cell.
_PLANES = {
    "hex": [(1, 0, 0, 1), (-1, 0, 0, 1), (0, 1, 0, 1), (0, -1, 0, 1), (0, 0, 1, 1), (0, 0, -1, 1)],
    "tet": [(-1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (1, 1, 1, 1)],
    "wedge": [(-1, 0, 0, 0), (0, -1, 0, 0), (1, 1, 0, 1), (0, 0, 1, 1), (0, 0, -1, 1)],
}
_CORNERS = {
    cell: np.asarray(corners, dtype=float)
    for cell, corners in (("hex", _HEX), ("tet", _TET), ("wedge", _WEDGE))
}


@dataclass(frozen=True)
class CellType:
    """Node coordinates in the file order of VTK and Abaqus, and the monomials of the basis."""

    vtk: int
    vtk_nodes: np.ndarray
    abaqus: str
    abaqus_nodes: np.ndarray
    basis: frozenset


_LINEAR_WEDGE = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)]
_QUADRATIC = [e for e in product(range(3), repeat=3) if sum(e) <= 2]
_SERENDIPITY = [e for e in product(range(3), repeat=3) if e.count(2) <= 1]
_TET10 = _with_midside(_TET, _TET_EDGES)
_HEX20 = _with_midside(_HEX, _HEX_EDGES)
CELL_TYPES = {
    ("tet", 4): CellType(10, _CORNERS["tet"], "C3D4", _CORNERS["tet"],
                         frozenset(e for e in _QUADRATIC if sum(e) <= 1)),
    ("hex", 8): CellType(12, _CORNERS["hex"], "C3D8", _CORNERS["hex"],
                         frozenset(product(range(2), repeat=3))),
    ("wedge", 6): CellType(13, np.asarray(_WEDGE, dtype=float), "C3D6", _CORNERS["wedge"],
                           frozenset(_LINEAR_WEDGE)),
    ("tet", 10): CellType(24, _TET10, "C3D10", _TET10, frozenset(_QUADRATIC)),
    ("hex", 20): CellType(25, _HEX20, "C3D20", _HEX20, frozenset(_SERENDIPITY)),
}  # fmt: skip


def monomials(points, basis):
    """``P[q][b]`` and ``dP[q][b][k]`` for points ``[q][3]`` and exponents ``[b][3]``."""
    x = np.asarray(points, dtype=float)
    e = np.asarray(basis, dtype=int)
    powers = x[:, None, :] ** e[None, :, :]
    P = powers.prod(axis=2)
    dP = np.zeros((*P.shape, 3))
    for k in range(3):
        lowered = e.copy()
        lowered[:, k] = np.maximum(lowered[:, k] - 1, 0)
        factor = x[:, None, :] ** lowered[None, :, :]
        dP[:, :, k] = e[None, :, k] * factor.prod(axis=2)
    return P, dP


def monomial_integral(cell: str, i: int, j: int, k: int) -> float:
    """Exact integral of ``xi^i eta^j zeta^k`` over the reference cell."""

    def line(e):
        return 0.0 if e % 2 else 2.0 / (e + 1)

    if cell == "hex":
        return line(i) * line(j) * line(k)
    if cell == "tet":
        return (
            math.factorial(i)
            * math.factorial(j)
            * math.factorial(k)
            / math.factorial(i + j + k + 3)
        )
    if cell == "wedge":
        return math.factorial(i) * math.factorial(j) / math.factorial(i + j + 2) * line(k)
    raise ValueError(f"unknown cell {cell!r}")


def shape_functions(table, points):
    """``N[q][a]`` and ``dN[q][a][k]`` rebuilt from the table's nodes and basis."""
    V, _ = monomials(table["node_coords"], table["basis"])
    P, dP = monomials(points, table["basis"])
    inverse = np.linalg.inv(V)
    return P @ inverse, np.einsum("qbk,ba->qak", dP, inverse)


def _with_integers(table):
    """A copy in which counts and node numbers written as ``3.0`` are Python integers."""

    def rule(r):
        return {**r, "exact_degree": int(r["exact_degree"])}

    def order(entry, label):
        return entry and {
            label: entry[label],
            "permutation": [int(a) for a in entry["permutation"]],
        }

    return {
        **table,
        "basis": [tuple(int(e) for e in b) for b in table["basis"]],
        "rules": {name: rule(r) for name, r in table["rules"].items()},
        "faces": [{**f, "nodes": [int(a) for a in f["nodes"]]} for f in table["faces"]],
        "edges": [[int(a) for a in e] for e in table["edges"]],
        "vtk": order(table["vtk"], "cell_type"),
        "abaqus": order(table["abaqus"], "cell_type"),
    }


def check_table(table) -> list[tuple[str, str]]:
    problems: list[tuple[str, str]] = []

    def add(key, message):
        problems.append((key, message))

    table = _with_integers(table)
    cell, n = table["cell"], len(table["node_coords"])
    if (cell, n) == ("wedge", 15):
        add("cell", "the 15-node wedge (VTK type 26, Abaqus C3D15) is not supported yet: "
            "VTK's own definitions of its node order disagree")  # fmt: skip
        return problems
    known = CELL_TYPES.get((cell, n))
    if known is None:
        names = ", ".join(f"{k}-node {c}" for c, k in CELL_TYPES)
        add("cell", f"a {n}-node {cell} is not supported; supported: {names}")
        return problems
    if not _check_sizes(table, n, add):
        return problems

    nodes = np.asarray(table["node_coords"], dtype=float)
    basis = table["basis"]
    if len(set(basis)) != len(basis):
        add("basis", "a monomial is listed twice")
        return problems
    if set(basis) != known.basis:
        extra, missing = sorted(set(basis) - known.basis), sorted(known.basis - set(basis))
        add("basis", f"is not the basis of the {n}-node {cell}: {extra} instead of {missing}")
        return problems
    condition = np.linalg.cond(monomials(nodes, basis)[0])
    if not np.isfinite(condition) or condition > MAX_CONDITION:
        add("basis", f"V is singular or ill conditioned (condition number {condition:.3g})")
        return problems

    for name in ("stiffness", "mass"):
        _check_rule(table, cell, name, table["rules"][name], add)
    _check_faces(table, cell, nodes, add)
    _check_edges(table, cell, nodes, add)
    _check_order("vtk", "cell_type", table["vtk"], known.vtk, known.vtk_nodes, nodes, add)
    if table["abaqus"] is not None:
        _check_order(
            "abaqus", "cell_type", table["abaqus"], known.abaqus, known.abaqus_nodes, nodes, add
        )
    if not problems:
        _check_sample(table, nodes, add)
    return problems


def _check_sizes(table, n, add) -> bool:
    ok = True
    if len(table["basis"]) != n:
        add("basis", f"has {len(table['basis'])} monomials for {n} nodes")
        ok = False
    for name in ("stiffness", "mass"):
        rule = table["rules"][name]
        q = len(rule["points"])
        for key in ("weights", "N", "dN"):
            if len(rule[key]) != q:
                add(f"rules.{name}.{key}", f"has {len(rule[key])} entries for {q} points")
                ok = False
        for i, row in enumerate(rule["N"]):
            if len(row) != n:
                add(f"rules.{name}.N[{i}]", f"has {len(row)} values for {n} nodes")
                ok = False
        for i, row in enumerate(rule["dN"]):
            if len(row) != n:
                add(f"rules.{name}.dN[{i}]", f"has {len(row)} gradients for {n} nodes")
                ok = False
    for key in ("faces", "edges"):
        for i, entry in enumerate(table[key]):
            indices = entry["nodes"] if key == "faces" else entry
            bad = [a for a in indices if a >= n]
            if bad:
                add(f"{key}[{i}]", f"node {bad[0]} does not exist; the element has {n} nodes")
                ok = False
    return ok


def _check_rule(table, cell, name, rule, add):
    key = f"rules.{name}"
    points = np.asarray(rule["points"], dtype=float)
    weights = np.asarray(rule["weights"], dtype=float)
    if np.any(weights <= 0.0):
        add(f"{key}.weights", "every weight must be positive")
    planes = np.asarray(_PLANES[cell], dtype=float)
    outside = np.any(points @ planes[:, :3].T > planes[:, 3] + TOLERANCE, axis=1)
    if outside.any():
        q = int(outside.argmax())
        add(f"{key}.points", f"point {q} at {points[q].tolist()} lies outside the {cell}")
    volume = VOLUME[cell]
    if abs(weights.sum() - volume) > TOLERANCE * volume:
        add(f"{key}.weights", f"sum to {float(weights.sum())!r}, the cell volume is {volume!r}")
    degree = rule["exact_degree"]
    for i, j, k in product(range(degree + 1), repeat=3):
        if i + j + k > degree:
            continue
        exact = monomial_integral(cell, i, j, k)
        P, _ = monomials(points, [(i, j, k)])
        value = float(weights @ P[:, 0])
        if abs(value - exact) > TOLERANCE * max(1.0, abs(exact)):
            add(
                f"{key}.exact_degree",
                f"the rule is not exact for xi^{i} eta^{j} zeta^{k}: {value!r} instead of {exact!r}",
            )
            break

    N, dN = shape_functions(table, points)
    listed_N = np.asarray(rule["N"], dtype=float)
    listed_dN = np.asarray(rule["dN"], dtype=float)
    error_N = np.abs(listed_N - N)
    if error_N.max() > TOLERANCE:
        q, a = np.unravel_index(error_N.argmax(), error_N.shape)
        add(
            f"{key}.N",
            f"N[{q}][{a}] = {float(listed_N[q, a])!r} differs from the basis value {float(N[q, a])!r}",
        )
    error_dN = np.abs(listed_dN - dN)
    if error_dN.max() > TOLERANCE:
        q, a, k = np.unravel_index(error_dN.argmax(), error_dN.shape)
        add(
            f"{key}.dN",
            f"dN[{q}][{a}][{k}] = {float(listed_dN[q, a, k])!r} differs from the basis value {float(dN[q, a, k])!r}",
        )


def _newell_normal(points):
    normal = np.zeros(3)
    for i in range(len(points)):
        p, q = points[i], points[(i + 1) % len(points)]
        normal += np.cross(p, q)
    return 0.5 * normal


def _corner_numbers(cell, nodes) -> list[int | None]:
    """For each local node the corner of the reference cell it sits on, or None."""
    distance = np.abs(nodes[:, None, :] - _CORNERS[cell][None, :, :]).max(axis=2)
    return [int(d.argmin()) if d.min() <= TOLERANCE else None for d in distance]


def _cell_faces(cell) -> set[frozenset]:
    """Corner numbers of each face: the corners lying on one bounding plane."""
    corners = _CORNERS[cell]
    return {
        frozenset(np.flatnonzero(np.abs(corners @ plane[:3] - plane[3]) <= TOLERANCE).tolist())
        for plane in np.asarray(_PLANES[cell], dtype=float)
    }


def _check_middle(key, a, b, middle, nodes, add):
    if np.abs(nodes[middle] - 0.5 * (nodes[a] + nodes[b])).max() > TOLERANCE:
        add(key, f"midside node {middle} is not halfway between nodes {a} and {b}")


def _check_covered(key, expected, found, corner, cell, add):
    """Report every face or edge of the cell that the table does not list."""
    local = {c: a for a, c in enumerate(corner) if c is not None}
    for entry in sorted(sorted(e) for e in expected - found):
        add(key, f"the {key[:-1]} with corners {sorted(local.get(c, -1) for c in entry)} "
            f"of the {cell} is missing")  # fmt: skip


def _check_faces(table, cell, nodes, add):
    corner, expected, found = _corner_numbers(cell, nodes), _cell_faces(cell), set()
    quadratic = len(nodes) > len(_CORNERS[cell])
    for f, face in enumerate(table["faces"]):
        key, indices = f"faces[{f}]", face["nodes"]
        n_corner = 3 if face["type"].startswith("tri") else 4
        corners = indices[:n_corner]
        face_corners = frozenset(corner[a] for a in corners)
        if face_corners not in expected or len(face_corners) != n_corner:
            add(key, f"corners {corners} are not a face of the {cell}")
            continue
        if face_corners in found:
            add(key, f"the face with corners {sorted(corners)} is listed twice")
        found.add(face_corners)
        if (len(indices) > n_corner) != quadratic:
            needed = {3: "tri6", 4: "quad8"} if quadratic else {3: "tri3", 4: "quad4"}
            add(key, f"has type {face['type']}, this element needs {needed[n_corner]}")
        normal = _newell_normal(nodes[corners])
        outward = float(normal @ (nodes[corners].mean(axis=0) - nodes.mean(axis=0)))
        if abs(outward) <= TOLERANCE:
            add(key, f"corners {corners} do not run around the face")
        elif outward < 0.0:
            add(key, f"corners {corners} are clockwise seen from outside; list them "
                "counter-clockwise")  # fmt: skip
        for i, middle in enumerate(indices[n_corner:]):
            _check_middle(key, corners[i], corners[(i + 1) % n_corner], middle, nodes, add)
    _check_covered("faces", expected, found, corner, cell, add)


def _check_edges(table, cell, nodes, add):
    corner, faces, found = _corner_numbers(cell, nodes), _cell_faces(cell), set()
    pairs = combinations(range(len(_CORNERS[cell])), 2)
    expected = {frozenset(p) for p in pairs if sum(set(p) <= f for f in faces) == 2}
    size = 3 if len(nodes) > len(_CORNERS[cell]) else 2
    for i, edge in enumerate(table["edges"]):
        key, (a, b) = f"edges[{i}]", edge[:2]
        pair = frozenset((corner[a], corner[b]))
        if pair not in expected:
            add(key, f"({a}, {b}) is not an edge of the {cell}")
        elif pair in found:
            add(key, f"edge ({a}, {b}) is listed twice")
        elif len(edge) != size:
            form = "[a, b, middle]" if size == 3 else "[a, b]"
            add(key, f"has {len(edge)} nodes, this element needs {form}")
        elif size == 3:
            _check_middle(key, a, b, edge[2], nodes, add)
        found.add(pair)
    _check_covered("edges", expected, found, corner, cell, add)


def _check_order(key, label, entry, known_label, coords, nodes, add):
    n, permutation = len(nodes), entry["permutation"]
    if entry[label] != known_label:
        add(f"{key}.{label}", f"is {entry[label]!r}, this element is {known_label!r}")
    if sorted(permutation) != list(range(n)):
        add(f"{key}.permutation", f"is not a permutation of the {n} local nodes")
        return
    for i, a in enumerate(permutation):
        if np.abs(nodes[a] - coords[i]).max() > TOLERANCE:
            add(
                f"{key}.permutation",
                f"position {i} is local node {a} at {nodes[a].tolist()}, expected {coords[i].tolist()}",
            )
            return


def sample_coordinates(nodes):
    """Node positions of a distorted physical element used for mass and stiffness."""
    rng = np.random.default_rng(SAMPLE_SEED)
    return nodes @ _SAMPLE_AFFINE.T + SAMPLE_DISTORTION * rng.uniform(-1.0, 1.0, nodes.shape)


def _rebuilt_rules(table) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``(weights, N, dN)`` of each rule, with N and dN rebuilt from the basis at its points:
    the values the element uses, not the listed ones."""
    rules = {}
    for name, rule in table["rules"].items():
        N, dN = shape_functions(table, np.asarray(rule["points"], dtype=float))
        rules[name] = (np.asarray(rule["weights"], dtype=float), N, dN)
    return rules


def _check_sample(table, nodes, add):
    # The element runs on N and dN rebuilt from the basis, so these checks use them too: a
    # listed 1e-16 where the basis gives 0 must not hide a node without mass.
    x = sample_coordinates(nodes)
    rules = _rebuilt_rules(table)
    for name in ("stiffness", "mass"):
        _, _, dN = rules[name]
        det = np.linalg.det(np.einsum("ai,qak->qik", x, dN))
        if np.any(det <= 0.0):
            add(
                f"rules.{name}",
                "the Jacobian is not positive at every point of the distorted sample",
            )
            return

    weights, N, dN = rules["mass"]
    w = weights * np.linalg.det(np.einsum("ai,qak->qik", x, dN))
    diagonal = np.einsum("q,qa,qa->a", w, N, N)
    lumped = diagonal * w.sum() / diagonal.sum()
    if np.any(lumped <= 0.0):
        add("rules.mass", f"lumped mass (HRZ) of node {int(np.argmin(lumped))} is not positive")

    weights, _, dN = rules["stiffness"]
    K = _stiffness(x, dN, weights)
    eigenvalues = np.linalg.eigvalsh(K)
    zero = int(np.sum(np.abs(eigenvalues) <= 1e-10 * eigenvalues.max()))
    if zero != 6 or eigenvalues.min() < -1e-10 * eigenvalues.max():
        add(
            "rules.stiffness",
            f"the stiffness has {zero} zero-energy modes; six rigid-body modes are expected",
        )


def _stiffness(x, dN, weights):
    E, nu = 1.0, 0.3
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    n = len(x)
    K = np.zeros((3 * n, 3 * n))
    for q in range(len(weights)):
        J = x.T @ dN[q]
        grad = dN[q] @ np.linalg.inv(J)
        B = np.zeros((6, 3 * n))
        for a in range(n):
            gx, gy, gz = grad[a]
            B[:, 3 * a : 3 * a + 3] = [
                [gx, 0, 0],
                [0, gy, 0],
                [0, 0, gz],
                [gy, gx, 0],
                [gz, 0, gx],
                [0, gz, gy],
            ]
        K += weights[q] * np.linalg.det(J) * B.T @ D @ B
    return K


# The checked table


class ElementTableError(UserLawError):
    """A table that cannot be used; ``errors`` lists every problem, each naming its key."""


def _read_only(values) -> np.ndarray:
    """A private f64 copy of ``values`` that cannot be written in place."""
    array = np.array(values, dtype=np.float64)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class QuadratureRule:
    """One rule of a table: ``points [q][3]``, ``weights [q]``, and ``N [q][a]`` and
    ``dN [q][a][k]`` rebuilt from the basis at the points. The arrays are read-only copies:
    a checked table is shared by every lookup and must stay as it was checked."""

    points: np.ndarray
    weights: np.ndarray
    N: np.ndarray
    dN: np.ndarray
    exact_degree: int

    def __post_init__(self):
        for label in ("points", "weights", "N", "dN"):
            object.__setattr__(self, label, _read_only(getattr(self, label)))

    @property
    def size(self) -> int:
        return len(self.weights)


@dataclass(frozen=True, eq=False)
class ElementTable:
    """An ``element/1`` table that passed the schema and :func:`check_table`.

    The order of the points of each rule is part of the element: state is stored in that
    order. ``faces`` holds ``(type, nodes)`` pairs, ``vtk`` and ``abaqus`` hold
    ``(cell_type, permutation)`` with ``permutation[i]`` the local node at file position
    ``i``; ``abaqus`` is None when the table gives none. ``provenance`` is set for a table
    of an installed package. ``sha256`` is the hash of the table file's bytes.

    ``node_coords`` and the arrays of the rules are read-only copies, and the file hashes of
    ``provenance`` cannot be changed: the hashes must keep describing what is used.
    """

    name: str
    version: str
    cell: str
    node_coords: np.ndarray
    basis: tuple[tuple[int, int, int], ...]
    stiffness: QuadratureRule
    mass: QuadratureRule
    faces: tuple[tuple[str, tuple[int, ...]], ...]
    edges: tuple[tuple[int, ...], ...]
    vtk: tuple[int, tuple[int, ...]]
    abaqus: tuple[str, tuple[int, ...]] | None
    sha256: str
    provenance: LawProvenance | None = None

    def __post_init__(self):
        object.__setattr__(self, "node_coords", _read_only(self.node_coords))
        if self.provenance is not None:
            files = MappingProxyType(dict(self.provenance.files))
            object.__setattr__(self, "provenance", replace(self.provenance, files=files))

    @property
    def n_nodes(self) -> int:
        return len(self.node_coords)

    @property
    def coefficients(self) -> np.ndarray:
        """``V^-1``, ``[b][a]``: shape function ``a`` is ``sum_b P_b(x) V^-1[b][a]``."""
        V, _ = monomials(self.node_coords, self.basis)
        return np.linalg.inv(V)

    def shape_functions(self, points) -> tuple[np.ndarray, np.ndarray]:
        """``N[q][a]`` and ``dN[q][a][k]`` at ``points [q][3]``, rebuilt from the basis."""
        return shape_functions(
            {"node_coords": self.node_coords, "basis": self.basis}, np.atleast_2d(points)
        )

    def identity(self) -> dict:
        """What tells two tables apart, as plain values for a JSON file."""
        found = {"name": self.name, "version": self.version, "cell": self.cell,
                 "nodes": self.n_nodes, "stiffness_points": self.stiffness.size,
                 "mass_points": self.mass.size, "table_sha256": self.sha256}  # fmt: skip
        if self.provenance is not None:
            found["provenance"] = self.provenance.as_dict()
        return found

    @classmethod
    def from_bytes(
        cls, raw: bytes, *, name: str, version: str = "", provenance=None
    ) -> "ElementTable":
        """The table in ``raw``, the bytes of a table file; :class:`ElementTableError` with
        every problem when it is not readable, does not conform to the schema or fails
        :func:`check_table`."""
        subject = f"Element {name!r}"
        try:
            document = loads_strict(raw.decode("utf-8"))
        except (UnicodeDecodeError, DocumentError) as exc:
            raise ElementTableError(subject, [f"table: {exc}"]) from exc
        errors = validate(document, "element_table")
        if errors:
            raise ElementTableError(subject, [f"table.{e.location()}: {e.message}" for e in errors])
        problems = check_table(document)
        if problems:
            raise ElementTableError(subject, [f"table.{key}: {text}" for key, text in problems])
        table = _with_integers(document)
        # N and dN are rebuilt from the basis, not taken from the file: the listed values only
        # had to agree with them to 1e-12, and the element must not depend on that slack.
        rules = {
            label: QuadratureRule(
                points=table["rules"][label]["points"],
                weights=weights,
                N=N,
                dN=dN,
                exact_degree=table["rules"][label]["exact_degree"],
            )
            for label, (weights, N, dN) in _rebuilt_rules(table).items()
        }
        abaqus = table["abaqus"]
        return cls(
            name=name,
            version=version,
            cell=table["cell"],
            node_coords=table["node_coords"],
            basis=tuple(table["basis"]),
            stiffness=rules["stiffness"],
            mass=rules["mass"],
            faces=tuple((f["type"], tuple(f["nodes"])) for f in table["faces"]),
            edges=tuple(tuple(e) for e in table["edges"]),
            vtk=(int(table["vtk"]["cell_type"]), tuple(table["vtk"]["permutation"])),
            abaqus=None if abaqus is None else (abaqus["cell_type"], tuple(abaqus["permutation"])),
            sha256=hashlib.sha256(raw).hexdigest(),
            provenance=provenance,
        )

    @classmethod
    def from_file(cls, path, *, name: str | None = None) -> "ElementTable":
        """The table in the file ``path``, for tests and tools. A configuration never names a
        file: it chooses an installed element by name."""
        path = Path(path)
        return cls.from_bytes(path.read_bytes(), name=name or path.stem)

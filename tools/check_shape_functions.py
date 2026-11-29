#!/usr/bin/env python3
"""Check every tifem reference element's shape functions and derivatives against SymPy.

The reference is built independently of the hand-typed formulas in
``apps/tifem/src/tifem/Ref_elements``: for each element the tool takes the node
coordinates of the documented node order and the element's polynomial space
(trilinear, serendipity, complete quadratic, ...), solves the nodal interpolation
problem exactly in rational arithmetic, and differentiates the result with SymPy.

Checks, per element:

1. the symbolic basis itself: Kronecker property ``N_a(x_b) = delta_ab``, partition of
   unity, reproduction of the coordinates (``sum N_a x_a = x``; also ``x_i x_j`` for
   complete quadratic spaces), derivatives summing to zero;
2. the code's node coordinates (``verts``) against the documented ones, and every
   mid-edge node of a quadratic element at the midpoint of its edge (``Edgeid``);
3. the code's ``ShapeFunction`` and ``get_dN`` against the symbolic ``N`` and ``dN``
   at the nodes, the Gauss points and random points of the reference domain;
4. the precomputed Gauss-point tables (``N_qp``, ``dN_qp``) where the element has them;
5. host twins and other hand-typed copies: ``hex8_natural_gradients`` (tifem), the
   VTU post-processing ``QuadratureTable`` (tiprpo, f32) and the p-transfer tables
   (tisolvers ``_hex8_shape_at`` / ``_tet4_shape_at``).

A mismatch is reported per node and component with the symbolic derivative, so a
wrong table entry names itself (see lesson L20261106-2e90, the Tet10 dN_5/dx = 4x
instead of 4y).

Usage::

    python tools/check_shape_functions.py             # all elements
    python tools/check_shape_functions.py tet10 hex20 # a subset
    python tools/check_shape_functions.py --json out.json

Exit codes: 0 all checks pass, 1 a check failed.
"""

import argparse
import itertools
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sympy as sp

TOL = 1e-12  # f64 evaluation of O(1) polynomials
X, Y, Z = sp.symbols("x y z", real=True)
R = sp.Rational
HALF = R(1, 2)


# ---------------------------------------------------------------------------
# Symbolic reference elements
# ---------------------------------------------------------------------------
@dataclass
class SymbolicElement:
    """Nodal basis of a polynomial space, solved exactly from the node coordinates.

    ``nodes`` are rational reference coordinates in the code's node order; ``basis``
    spans the element's polynomial space. ``N`` follows from ``V c = I`` with
    ``V_ab = p_b(x_a)``.
    """

    name: str
    nodes: list[tuple]
    basis: list[sp.Expr]
    domain: str  # "cube" ([-1, 1]^d) or "simplex" (x_i >= 0, sum x_i <= 1)
    quadratic_complete: bool = False
    edges: list[tuple[int, int, int]] = field(default_factory=list)  # (a, b, mid)

    def __post_init__(self) -> None:
        self.dim = len(self.nodes[0])
        self.vars = (X, Y, Z)[: self.dim]
        n = len(self.nodes)
        if len(self.basis) != n:
            raise ValueError(f"{self.name}: {len(self.basis)} basis terms for {n} nodes")
        V = sp.Matrix(n, n, lambda a, b: self.basis[b].subs(dict(zip(self.vars, self.nodes[a]))))
        if V.det() == 0:
            raise ValueError(f"{self.name}: nodes are not unisolvent for the basis")
        C = V.inv()  # column a holds the coefficients of N_a
        p = sp.Matrix(self.basis)
        self.N = [sp.expand((p.T * C[:, a])[0]) for a in range(n)]
        self.dN = [[sp.expand(sp.diff(Na, v)) for v in self.vars] for Na in self.N]
        self._N_fn = sp.lambdify(self.vars, self.N, "numpy")
        self._dN_fn = sp.lambdify(self.vars, self.dN, "numpy")

    @property
    def nverts(self) -> int:
        return len(self.nodes)

    def eval(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``N`` (n_pts, nverts) and ``dN`` (n_pts, nverts, dim) at ``pts``."""
        N = np.empty((len(pts), self.nverts))
        dN = np.empty((len(pts), self.nverts, self.dim))
        for i, q in enumerate(pts):
            N[i] = np.asarray(self._N_fn(*q), dtype=np.float64)
            dN[i] = np.asarray(self._dN_fn(*q), dtype=np.float64)
        return N, dN

    def random_points(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if self.domain == "cube":
            return rng.uniform(-1.0, 1.0, size=(n, self.dim))
        # uniform in the simplex: sorted uniforms -> spacings
        u = np.sort(rng.uniform(size=(n, self.dim)), axis=1)
        return np.diff(np.concatenate([np.zeros((n, 1)), u], axis=1), axis=1)

    def self_check(self) -> list[str]:
        """Basis-level identities, exact in SymPy."""
        errs = []
        for a, xa in enumerate(self.nodes):
            sub = dict(zip(self.vars, xa))
            for b, Nb in enumerate(self.N):
                if sp.simplify(Nb.subs(sub) - (1 if a == b else 0)) != 0:
                    errs.append(f"N_{b}(x_{a}) != delta")
        if sp.simplify(sum(self.N) - 1) != 0:
            errs.append("sum N != 1")
        for k, v in enumerate(self.vars):
            if sp.simplify(sum(Na * xa[k] for Na, xa in zip(self.N, self.nodes)) - v) != 0:
                errs.append(f"sum N_a x_a != {v}")
            if sp.simplify(sum(row[k] for row in self.dN)) != 0:
                errs.append(f"sum dN/d{v} != 0")
        if self.quadratic_complete:
            for i, j in itertools.combinations_with_replacement(range(self.dim), 2):
                lhs = sum(Na * xa[i] * xa[j] for Na, xa in zip(self.N, self.nodes))
                if sp.simplify(lhs - self.vars[i] * self.vars[j]) != 0:
                    errs.append(f"quadratic reproduction fails for {self.vars[i]}*{self.vars[j]}")
        for a, b, m in self.edges:
            mid = tuple((self.nodes[a][k] + self.nodes[b][k]) / 2 for k in range(self.dim))
            if tuple(self.nodes[m]) != mid:
                errs.append(f"node {m} is not the midpoint of edge ({a}, {b})")
        return errs


def _mono(dim: int, exps: Sequence[tuple]) -> list[sp.Expr]:
    vs = (X, Y, Z)[:dim]
    return [sp.Mul(*[v**e for v, e in zip(vs, ex)]) for ex in exps]


def _complete(dim: int, degree: int) -> list[sp.Expr]:
    exps = [e for e in itertools.product(range(degree + 1), repeat=dim) if sum(e) <= degree]
    return _mono(dim, exps)


def _midpoint(p, q):
    return tuple((a + b) / 2 for a, b in zip(p, q))


def _with_midsides(corners, edge_pairs):
    nodes = [tuple(c) for c in corners]
    edges = []
    for a, b in edge_pairs:
        edges.append((a, b, len(nodes)))
        nodes.append(_midpoint(corners[a], corners[b]))
    return nodes, edges


# Corner layouts (gmsh order), rational.
_HEX_CORNERS = [
    (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
    (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
]  # fmt: skip
_TET_CORNERS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
_QUAD_CORNERS = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
_TRI_CORNERS = [(0, 0), (1, 0), (0, 1)]

# Mid-edge node order per element, as documented in the Ref_elements modules.
_HEX20_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]  # fmt: skip
_TET10_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]  # nodes 4..9: 8 = (1,3), 9 = (2,3)
_QUAD8_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0)]
_TRI6_EDGES = [(0, 1), (1, 2), (2, 0)]

_SERENDIPITY20 = _mono(
    3,
    [e for e in itertools.product(range(3), repeat=3) if sum(e) <= 2]
    + [(2, 1, 0), (2, 0, 1), (1, 2, 0), (0, 2, 1), (1, 0, 2), (0, 1, 2)]
    + [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2)],
)
_SERENDIPITY8 = _mono(2, [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (2, 1), (1, 2)])


def _cube_corners(c):
    return [tuple(sp.Integer(v) for v in p) for p in c]


def build_symbolic() -> dict[str, SymbolicElement]:
    hex20_nodes, hex20_edges = _with_midsides(_cube_corners(_HEX_CORNERS), _HEX20_EDGES)
    tet10_nodes, tet10_edges = _with_midsides(_cube_corners(_TET_CORNERS), _TET10_EDGES)
    quad8_nodes, quad8_edges = _with_midsides(_cube_corners(_QUAD_CORNERS), _QUAD8_EDGES)
    tri6_nodes, tri6_edges = _with_midsides(_cube_corners(_TRI_CORNERS), _TRI6_EDGES)
    return {
        "hex8": SymbolicElement(
            "hex8",
            _cube_corners(_HEX_CORNERS),
            _mono(3, itertools.product(range(2), repeat=3)),
            "cube",
        ),
        "hex20": SymbolicElement("hex20", hex20_nodes, _SERENDIPITY20, "cube", edges=hex20_edges),
        "tet4": SymbolicElement("tet4", _cube_corners(_TET_CORNERS), _complete(3, 1), "simplex"),
        "tet10": SymbolicElement(
            "tet10",
            tet10_nodes,
            _complete(3, 2),
            "simplex",
            quadratic_complete=True,
            edges=tet10_edges,
        ),
        "quad4": SymbolicElement(
            "quad4",
            _cube_corners(_QUAD_CORNERS),
            _mono(2, itertools.product(range(2), repeat=2)),
            "cube",
        ),
        "quad8": SymbolicElement("quad8", quad8_nodes, _SERENDIPITY8, "cube", edges=quad8_edges),
        "tri3": SymbolicElement("tri3", _cube_corners(_TRI_CORNERS), _complete(2, 1), "simplex"),
        "tri6": SymbolicElement(
            "tri6",
            tri6_nodes,
            _complete(2, 2),
            "simplex",
            quadratic_complete=True,
            edges=tri6_edges,
        ),
    }


# ---------------------------------------------------------------------------
# Code adapters
# ---------------------------------------------------------------------------
@dataclass
class CodeElement:
    """What the tool evaluates from the code for one reference element."""

    label: str
    sym: str  # key into build_symbolic()
    eval_fn: Callable[[np.ndarray], tuple[np.ndarray | None, np.ndarray]]
    gauss_points: np.ndarray
    verts: np.ndarray | None = None
    edge_ids: np.ndarray | None = None  # rows (a, b, mid)
    gp_tables: tuple[np.ndarray, np.ndarray | None] | None = None  # (N_qp, dN_qp)
    tol: float = TOL  # relative tolerance (f32 copies get a looser one)


def _taichi_adapters() -> list[CodeElement]:
    # No `from __future__ import annotations` in this module: Taichi reads the kernel
    # annotations below at definition time.
    import taichi as ti

    from tifem.Ref_elements.HEX8 import Hexahedron8R, hex8_natural_gradients
    from tifem.Ref_elements.HEX20 import Hex20
    from tifem.Ref_elements.Tet4 import Tet4
    from tifem.Ref_elements.Tet10 import Tet10

    @ti.kernel
    def _eval(
        elem: ti.template(), pts: ti.types.ndarray(), N: ti.types.ndarray(), dN: ti.types.ndarray()
    ):
        for p in range(pts.shape[0]):
            Nv = elem.ShapeFunction(pts[p, 0], pts[p, 1], pts[p, 2])
            dNv = elem.get_dN(pts[p, 0], pts[p, 1], pts[p, 2])
            for a in ti.static(range(elem.nverts)):
                N[p, a] = Nv[a]
                for k in ti.static(range(3)):
                    dN[p, a, k] = dNv[a, k]

    def evaluator(elem):
        def f(pts):
            pts = np.ascontiguousarray(pts, dtype=np.float64)
            N = np.zeros((len(pts), elem.nverts))
            dN = np.zeros((len(pts), elem.nverts, 3))
            _eval(elem, pts, N, dN)
            return N, dN

        return f

    def edges(elem):
        if not hasattr(elem, "Edgeid") or getattr(elem, "E_nverts", 2) != 3:
            return None
        return elem.Edgeid.to_numpy().astype(int)

    out = []
    for label, sym, elem in (
        ("Hexahedron8R(reduced)", "hex8", Hexahedron8R(reducedI=True)),
        ("Hexahedron8R(full)", "hex8", Hexahedron8R(reducedI=False)),
        ("Hex20(full)", "hex20", Hex20(Mfull=True)),
        ("Hex20(reduced)", "hex20", Hex20(Mfull=False)),
        ("Tet4", "tet4", Tet4()),
        ("Tet10", "tet10", Tet10()),
    ):
        gps = elem.GPs.to_numpy()[:, :3]
        out.append(
            CodeElement(
                label,
                sym,
                evaluator(elem),
                gps,
                verts=elem.verts.to_numpy(),
                edge_ids=edges(elem),
                gp_tables=(elem.N_qp.to_numpy(), elem.dN_qp.to_numpy()),
            )
        )
    hex8_gps = Hexahedron8R(reducedI=False).GPs.to_numpy()[:, :3]
    out.append(
        CodeElement(
            "hex8_natural_gradients", "hex8", lambda p: (None, hex8_natural_gradients(p)), hex8_gps
        )
    )
    return out


def _lib_adapters() -> list[CodeElement]:
    """Hand-typed copies outside tifem: tiprpo's VTU quadrature table, tisolvers' p-transfer."""
    from tiprpo.pre.mesh.quadrature_table import QuadratureTable
    from tisolvers.linear import p_transfer as pt

    out = []
    f32 = 1e-6  # QuadratureTable stores float32
    for label, sym, nv, ngp, fn in (
        ("tiprpo QuadratureTable hex20", "hex20", 20, 8, QuadratureTable._shape_hex20),
        ("tiprpo QuadratureTable hex8", "hex8", 8, 8, QuadratureTable._shape_hex8),
        ("tiprpo QuadratureTable hex8R", "hex8", 8, 1, QuadratureTable._shape_hex8),
    ):
        qt = QuadratureTable(nv=nv, nGP=ngp)
        out.append(
            CodeElement(
                label,
                sym,
                lambda p, fn=fn: (np.array([fn(*q) for q in p]), None),
                qt.GPs[:, :3].astype(np.float64),
                gp_tables=(qt.Ng.astype(np.float64), qt.dNg.astype(np.float64)),
                tol=f32,
            )
        )
    syms = build_symbolic()
    hex20_nodes = np.array(syms["hex20"].nodes, dtype=np.float64)
    tet10_xyz = np.array(syms["tet10"].nodes, dtype=np.float64)
    out.append(
        CodeElement(
            "tisolvers _hex8_shape_at / P_hex20->hex8",
            "hex8",
            lambda p: (pt._hex8_shape_at(np.asarray(p)), None),
            hex20_nodes,
            gp_tables=(pt._P_HEX20_TO_HEX8, None),
        )
    )

    def tet4_at(p):
        p = np.asarray(p)
        return pt._tet4_shape_at(np.column_stack([1.0 - p.sum(axis=1), p])), None

    out.append(
        CodeElement(
            "tisolvers _tet4_shape_at / P_tet10->tet4",
            "tet4",
            tet4_at,
            tet10_xyz,
            gp_tables=(pt._P_TET10_TO_TET4, None),
        )
    )
    return out


def _face_adapters() -> list[CodeElement]:
    from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8, FaceTri3, FaceTri6

    def evaluator(elem):
        def f(pts):
            N = np.array([elem.ShapeFunction(*q) for q in pts], dtype=np.float64)
            dN = np.array([elem.get_dN(*q) for q in pts], dtype=np.float64)
            if dN.shape[1:] == (2, N.shape[1]):  # (2, nverts) layout -> (nverts, 2)
                dN = dN.transpose(0, 2, 1)
            return N, dN

        return f

    def gps(elem):
        if hasattr(elem, "GP_coords"):
            return np.asarray(elem.GP_coords, dtype=np.float64)
        return np.zeros((0, 2))

    out = []
    for label, sym, elem in (
        ("FaceQuad4(gauss)", "quad4", FaceQuad4()),
        ("FaceQuad4(newton_cotes)", "quad4", FaceQuad4("newton_cotes")),
        ("FaceQuad8(gauss)", "quad8", FaceQuad8()),
        ("FaceQuad8(newton_cotes)", "quad8", FaceQuad8("newton_cotes")),
        ("FaceTri3", "tri3", FaceTri3()),
        ("FaceTri6", "tri6", FaceTri6()),
    ):
        out.append(CodeElement(label, sym, evaluator(elem), gps(elem)))
    return out


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------
@dataclass
class Report:
    label: str
    errors: list[str] = field(default_factory=list)
    max_err_N: float = 0.0
    max_err_dN: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.errors


def _sample_points(sym: SymbolicElement, code: CodeElement, n_random: int) -> np.ndarray:
    nodes = np.array(sym.nodes, dtype=np.float64)
    parts = [nodes, sym.random_points(n_random, seed=1234)]
    if len(code.gauss_points):
        parts.append(code.gauss_points[:, : sym.dim])
    return np.concatenate(parts)


def _diff_dN(
    sym: SymbolicElement,
    got: np.ndarray,
    ref: np.ndarray,
    pts: np.ndarray,
    where: str,
    tol: float = TOL,
) -> list[str]:
    errs = []
    bad = np.abs(got - ref) > tol * np.maximum(1.0, np.abs(ref))
    for a, k in sorted({(a, k) for _, a, k in zip(*np.nonzero(bad))}):
        i = int(np.argmax(np.abs(got[:, a, k] - ref[:, a, k])))
        errs.append(
            f"{where} dN_{a}/d{sym.vars[k]}: code {got[i, a, k]:.6g}, expected {ref[i, a, k]:.6g} "
            f"at {np.round(pts[i], 4).tolist()} (symbolic: {sym.dN[a][k]})"
        )
    return errs


def check(code: CodeElement, sym: SymbolicElement, n_random: int = 64) -> Report:
    rep = Report(code.label)
    d = sym.dim
    if code.verts is not None:
        ref_nodes = np.array(sym.nodes, dtype=np.float64)
        if code.verts.shape != ref_nodes.shape or not np.allclose(code.verts, ref_nodes, atol=TOL):
            for a in np.nonzero(np.any(np.abs(code.verts - ref_nodes) > TOL, axis=1))[0]:
                rep.errors.append(
                    f"verts[{a}] = {code.verts[a].tolist()}, expected {ref_nodes[a].tolist()}"
                )
    if code.edge_ids is not None:
        v = code.verts if code.verts is not None else np.array(sym.nodes, dtype=np.float64)
        for a, b, m in code.edge_ids:
            if not np.allclose(v[m], 0.5 * (v[a] + v[b]), atol=TOL):
                rep.errors.append(f"Edgeid ({a}, {b}, {m}): node {m} is not the edge midpoint")

    pts = _sample_points(sym, code, n_random)
    N_ref, dN_ref = sym.eval(pts)
    N, dN = code.eval_fn(pts)
    if N is not None:
        errN = np.abs(np.asarray(N) - N_ref)
        rep.max_err_N = float(errN.max())
        for a in np.nonzero(errN.max(axis=0) > code.tol)[0]:
            i = int(np.argmax(errN[:, a]))
            rep.errors.append(
                f"N_{a}: code {N[i, a]:.6g}, expected {N_ref[i, a]:.6g} at {np.round(pts[i], 4).tolist()} "
                f"(symbolic: {sym.N[a]})"
            )
    if dN is not None:
        dN = np.asarray(dN)[:, :, :d]
        rep.max_err_dN = float(np.abs(dN - dN_ref).max())
        rep.errors += _diff_dN(sym, dN, dN_ref, pts, "", code.tol)

    if code.gp_tables is not None and len(code.gauss_points):
        Nq, dNq = code.gp_tables
        Ng, dNg = sym.eval(code.gauss_points[:, :d])
        errq = np.abs(Nq - Ng).max()
        rep.max_err_N = max(rep.max_err_N, float(errq))
        if errq > code.tol:
            rep.errors.append(f"tabulated N differs from symbolic N by {errq:.3g}")
        if dNq is not None:
            rep.max_err_dN = max(rep.max_err_dN, float(np.abs(dNq[:, :, :d] - dNg).max()))
            rep.errors += _diff_dN(
                sym, dNq[:, :, :d], dNg, code.gauss_points, "tabulated", code.tol
            )
    return rep


def run(
    selected: Sequence[str] | None = None, n_random: int = 64
) -> tuple[list[str], list[Report]]:
    syms = build_symbolic()
    if selected:
        unknown = set(selected) - set(syms)
        if unknown:
            raise SystemExit(f"unknown element(s) {sorted(unknown)}; choose from {sorted(syms)}")
    basis_errors = []
    for key, sym in syms.items():
        if selected and key not in selected:
            continue
        basis_errors += [f"{key}: {e}" for e in sym.self_check()]
    codes = _taichi_adapters() + _face_adapters() + _lib_adapters()
    reports = [check(c, syms[c.sym], n_random) for c in codes if not selected or c.sym in selected]
    return basis_errors, reports


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "elements", nargs="*", help="hex8 hex20 tet4 tet10 quad4 quad8 tri3 tri6 (default: all)"
    )
    ap.add_argument("--random", type=int, default=64, help="random points per element (default 64)")
    ap.add_argument("--json", type=Path, help="write the report as JSON")
    args = ap.parse_args(argv)

    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)
    basis_errors, reports = run(args.elements, args.random)

    for e in basis_errors:
        print(f"BASIS FAIL {e}")
    for r in reports:
        status = "ok  " if r.ok else "FAIL"
        print(
            f"{status} {r.label:<42} max|dN err| {r.max_err_dN:.1e}  max|N err| {r.max_err_N:.1e}"
        )
        for e in r.errors:
            print(f"       {e}")
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "basis_errors": basis_errors,
                    "elements": [r.__dict__ | {"ok": r.ok} for r in reports],
                },
                indent=2,
            )
        )
    failed = bool(basis_errors) or not all(r.ok for r in reports)
    print("FAILED" if failed else "all shape functions and derivatives match SymPy")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

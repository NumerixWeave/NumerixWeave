#!/usr/bin/env python
"""Element eigen-scan of the explicit tifem time-step limits (damage CFL constant, P-wave factor).

For HEX8 (1-point and 2x2x2), HEX20, TET4 and TET10 this builds, per distorted element, the
operators tifem's explicit routes integrate, from tifem's own reference elements (shape
functions, natural gradients and Gauss rules are sampled from ``tifem.Ref_elements`` through a
Taichi kernel, not re-derived):

* damage (phase field), ``FE_integrators/_pf_base.py``:
  ``K_ij = k0 sum_gp w |J| dN_i . dN_j`` over the regular rule (``element.nGP``), and the
  damage mass ``m_i = eta s HRZ(int N_i^2)`` over the full rule (27 points on HEX20, the
  regular rule elsewhere), ``k0 / s = 2 ell^2``. The reaction tangent ``K2_a N_i N_j`` is
  HRZ-lumped over the regular rule on HEX20 and consistent elsewhere;
* mechanics: ``K = sum_gp w |J| B^T D B`` over the regular rule, HRZ-lumped ``rho`` mass over
  the full rule (``FE_integrator_Disp_Elastic.lumped_mass_matrix``).

Forward Euler on ``m phidot = -K phi`` is stable for ``dt <= 2 / lambda_max(M^-1 K)``; with
``lambda_max = (2 ell^2 / eta) lambda_lap`` that is ``dt <= eta / (ell^2 lambda_lap)``. The
strategy uses ``dt_damage = cfl_factor eta h^2 / (C 2 ell^2)``
(``ExplicitDynamicStrategy._compute_damage_cfl_dt``), so stability for every ``cfl_factor <= 1``
needs ``C >= C_need = lambda_lap h^2 / 2``, ``h`` measured exactly as the strategy measures it
(``_estimate_min_element_length``). The element bound is a global bound:
``lambda_max(M^-1 K) <= max_e lambda_max(M_e^-1 K_e)`` for an assembled positive lumped mass.

The mechanical self-check reports ``f = (2 / omega_max) c_p / h``; the strategy uses
``dt = cfl_factor f_code h / c_p`` with ``f_code = _mech_cfl_length_factor(nverts)`` (0.45 on
HEX20 and TET10, 1 elsewhere), so it is stable when ``f_code <= min f``.

``rho_reac`` is ``lambda_max(M^-1 M_reac)``: the reaction tangent ``K2_a`` (e.g. ``2 H`` from
the degradation, or ``2 Gc / (c_alpha ell)`` for AT2) adds at most ``rho_reac K2_a / (eta s)``
to ``lambda_max``. The forward-Euler strategy adds it per step from the current ``max H``
(``ExplicitForwardEulerPFFStrategy._reaction_limited_dt``, constants
``_DAMAGE_REACTION_RHO_BY_NVERTS``).

Usage::

    python tools/element_cfl_scan.py                 # full scan, table to stdout
    python tools/element_cfl_scan.py --elements hex20 tet10 --n-random 50
    python tools/element_cfl_scan.py --json out.json --worst 3

Exit status: 0 when every damage constant, and the calibrated HEX20 / TET10 P-wave factors,
cover their element scan; 1 otherwise. The uncalibrated factor 1 of the other elements is reported (element
bound ``f_min`` and the assembled regular-patch value) but does not set the exit status.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _src in ("apps/tifem/src", "libs/ticonstit/src", "libs/tisolvers/src", "libs/tiprpo/src"):
    _p = str(REPO_ROOT / _src)
    if _p not in sys.path:
        sys.path.insert(0, _p)

ELEMENT_TYPES = ("hex8r", "hex8", "hex20", "tet4", "tet10")
POISSON = (0.0, 0.3, 0.49)


# --------------------------------------------------------------------------------------------
# Reference data sampled from tifem's reference elements
# --------------------------------------------------------------------------------------------
@dataclass
class RefData:
    """Shape data of one tifem reference element at its Gauss points and nodes."""

    name: str
    nverts: int
    corners: int  # corner nodes (8 hex, 4 tet), listed first
    reg_w: np.ndarray  # (nreg,)
    reg_N: np.ndarray  # (nreg, nverts)
    reg_dN: np.ndarray  # (nreg, nverts, 3)
    full_w: np.ndarray
    full_N: np.ndarray
    full_dN: np.ndarray
    node_lin: np.ndarray  # (nverts, corners): linear corner map of each node (straight edges)


def _sample(ref, pts: np.ndarray):
    """``ShapeFunction`` and ``get_dN`` of ``ref`` at reference points ``pts`` (n, 3)."""
    import taichi as ti

    n, nv = pts.shape[0], ref.nverts
    P = ti.field(ti.f64, shape=(n, 3))
    Nf = ti.field(ti.f64, shape=(n, nv))
    dNf = ti.field(ti.f64, shape=(n, nv, 3))
    P.from_numpy(np.ascontiguousarray(pts, dtype=np.float64))

    @ti.kernel
    def _k():
        for p in range(n):
            N = ref.ShapeFunction(P[p, 0], P[p, 1], P[p, 2])
            dN = ref.get_dN(P[p, 0], P[p, 1], P[p, 2])
            for a in ti.static(range(nv)):
                Nf[p, a] = N[a]
                for j in ti.static(range(3)):
                    dNf[p, a, j] = dN[a, j]

    _k()
    return Nf.to_numpy(), dNf.to_numpy()


def build_reference(name: str) -> RefData:
    """Instantiate the tifem reference element ``name`` (after ``ti.init``) and sample it."""
    import taichi as ti

    from tifem.Ref_elements import Hex20, Hexahedron8R, Tet4, Tet10

    if name == "hex8r":
        ref, lin = Hexahedron8R(reducedI=True, ti_type=ti.f64), None
    elif name == "hex8":
        ref, lin = Hexahedron8R(reducedI=False, ti_type=ti.f64), None
    elif name == "hex20":
        ref, lin = Hex20(Mfull=True, ti_type=ti.f64), Hexahedron8R(reducedI=False, ti_type=ti.f64)
    elif name == "tet4":
        ref, lin = Tet4(ti_type=ti.f64), None
    elif name == "tet10":
        ref, lin = Tet10(ti_type=ti.f64), Tet4(ti_type=ti.f64)
    else:
        raise ValueError(f"unknown element type {name!r}; choose from {ELEMENT_TYPES}")

    reg = ref.GPs.to_numpy()
    # Same rule choice as PFIntegratorBase / lumped_mass_matrix: Element exposes GPs_Full only
    # for 20-node elements, every other element lumps over its regular rule.
    full = ref.GPs_Full.to_numpy() if ref.nverts == 20 else reg
    reg_N, reg_dN = _sample(ref, reg[:, :3])
    full_N, full_dN = _sample(ref, full[:, :3])
    corners = 8 if ref.nverts in (8, 20) else 4
    verts = ref.verts.to_numpy()
    for label, dN in (("regular", reg_dN), ("full", full_dN)):
        # Partition of unity: sum_a dN_a/dxi = 0 at every point, else get_dN is not dN/dxi.
        err = float(np.abs(dN.sum(axis=1)).max())
        if err > 1e-10:
            raise RuntimeError(
                f"{name}: sum_a dN_a/dxi = {err:.3e} != 0 on the {label} rule; "
                "the reference element's get_dN is inconsistent with ShapeFunction"
            )
    if lin is None:
        node_lin = np.eye(ref.nverts)
    else:
        node_lin, _ = _sample(lin, verts)
    return RefData(
        name=name,
        nverts=ref.nverts,
        corners=corners,
        reg_w=reg[:, 3],
        reg_N=reg_N,
        reg_dN=reg_dN,
        full_w=full[:, 3],
        full_N=full_N,
        full_dN=full_dN,
        node_lin=node_lin,
    )


# --------------------------------------------------------------------------------------------
# Element operators
# --------------------------------------------------------------------------------------------
def _hrz(N: np.ndarray, w: np.ndarray, detJ: np.ndarray) -> np.ndarray:
    """HRZ lump: ``int N_i^2`` rescaled to ``int 1`` (the ``_lumped_damage_mass_kernel`` rule)."""
    dv = w * np.abs(detJ)
    diag = (N * N * dv[:, None]).sum(axis=0)
    return diag * dv.sum() / diag.sum()


def _jac(X: np.ndarray, dN: np.ndarray):
    """``J = X^T dN`` per point, its determinant, and the physical gradients ``dN J^-1``."""
    J = np.einsum("ai,paj->pij", X, dN)
    detJ = np.linalg.det(J)
    dNx = np.einsum("paj,pji->pai", dN, np.linalg.inv(J))
    return detJ, dNx


def element_valid(ref: RefData, X: np.ndarray) -> bool:
    """True when ``det J > 0`` at every regular and full-rule point (no inverted element)."""
    d1, _ = _jac(X, ref.reg_dN)
    d2, _ = _jac(X, ref.full_dN)
    return bool(np.all(d1 > 0.0) and np.all(d2 > 0.0))


def pf_eigen(ref: RefData, X: np.ndarray) -> tuple[float, float]:
    """``(lambda_max(M^-1 K_lap), lambda_max(M^-1 M_reac))`` of the damage operator, unit coefficients."""
    detJ, dNx = _jac(X, ref.reg_dN)
    dv = ref.reg_w * detJ
    K = np.einsum("p,pai,pbi->ab", dv, dNx, dNx)
    dfull, _ = _jac(X, ref.full_dN)
    m = _hrz(ref.full_N, ref.full_w, dfull)
    if ref.nverts == 20:
        Mr = np.diag(_hrz(ref.reg_N, ref.reg_w, detJ))
    else:
        Mr = np.einsum("p,pa,pb->ab", dv, ref.reg_N, ref.reg_N)
    s = 1.0 / np.sqrt(m)
    lam = float(np.linalg.eigvalsh(K * np.outer(s, s)).max())
    rho = float(np.linalg.eigvalsh(Mr * np.outer(s, s)).max())
    return lam, rho


def _elastic_D(nu: float) -> np.ndarray:
    """Isotropic engineering-Voigt stiffness at E = 1."""
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1.0 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[range(3), range(3)] += 2 * mu
    D[3:, 3:] = np.eye(3) * mu
    return D


def _mech_element(ref: RefData, X: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Element elastic stiffness (regular rule) and HRZ-lumped unit-density mass per DOF."""
    detJ, dNx = _jac(X, ref.reg_dN)
    nv = ref.nverts
    B = np.zeros((dNx.shape[0], 6, 3 * nv))
    for i in range(3):
        B[:, i, i::3] = dNx[:, :, i]
    B[:, 3, 0::3], B[:, 3, 1::3] = dNx[:, :, 1], dNx[:, :, 0]
    B[:, 4, 1::3], B[:, 4, 2::3] = dNx[:, :, 2], dNx[:, :, 1]
    B[:, 5, 0::3], B[:, 5, 2::3] = dNx[:, :, 2], dNx[:, :, 0]
    K = np.einsum("p,pki,kl,plj->ij", ref.reg_w * detJ, B, D, B)
    dfull, _ = _jac(X, ref.full_dN)
    return K, np.repeat(_hrz(ref.full_N, ref.full_w, dfull), 3)


def mech_factor(ref: RefData, X: np.ndarray, h: float, nu: float) -> float:
    """``(2 / omega_max) c_p / h`` of the lumped-mass elastic element (E = rho = 1)."""
    D = _elastic_D(nu)
    K, m = _mech_element(ref, X, D)
    s = 1.0 / np.sqrt(m)
    lam = float(np.linalg.eigvalsh(K * np.outer(s, s)).max())
    return 2.0 / math.sqrt(lam) * math.sqrt(D[0, 0]) / h


class _Pos:
    def __init__(self, a):
        self._a = a

    def to_numpy(self):
        return self._a


class _NoMechOp:
    """Stands in for the strategy: no mechanical operator and no erosion state."""

    _mech_op = None

    def _erosion_assembly(self):
        return None


def code_length(X: np.ndarray) -> float:
    """``h`` of one element exactly as ``ExplicitDynamicStrategy._estimate_min_element_length``."""
    from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy

    sim = type("SimStub", (), {})()
    sim.h_min = None
    sim.position = _Pos(X)
    sim.ICON = _Pos(np.arange(X.shape[0])[None, :])
    h = ExplicitDynamicStrategy._estimate_min_element_length(_NoMechOp(), sim)
    if h is None:
        raise RuntimeError("strategy returned no element length")
    return float(h)


def code_constants(nverts: int) -> tuple[float, float]:
    """``(C_damage, f_mech)`` the strategy applies to an ``nverts``-node mesh."""
    from tifem.Sim_managers.strategies import explicit_dynamic as ed

    c = float(ed._damage_cfl_constant(nverts))
    f = float(ed._mech_cfl_length_factor(nverts))
    return c, f


# --------------------------------------------------------------------------------------------
# Shapes (corner coordinates; higher-order nodes sit on straight edges)
# --------------------------------------------------------------------------------------------
_HEX_C = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=float,
)
_TET_C = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
_ASPECTS = [
    (1, 1, 1),
    (1, 1, 0.5),
    (1, 1, 0.2),
    (1, 1, 0.1),
    (1, 1, 2),
    (1, 1, 5),
    (1, 1, 10),
    (1, 0.5, 0.25),
    (1, 0.2, 0.04),
    (1, 2, 4),
]
# Kuhn subdivision of the unit cube into six tetrahedra (positive orientation fixed below).
_KUHN = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def _orient_tet(C: np.ndarray) -> np.ndarray:
    v = np.dot(C[1] - C[0], np.cross(C[2] - C[0], C[3] - C[0]))
    return C if v > 0 else C[[0, 2, 1, 3]]


def hex_shapes(n_random: int, rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
    """Bricks (aspect 1:10 to 10:1), sheared, tapered, twisted and randomly distorted corners."""
    out = [(f"brick {a}x{b}x{c}", _HEX_C * [a, b, c]) for a, b, c in _ASPECTS]
    for sh in (0.3, 0.6, 1.0, 2.0, 3.0):
        for ht in (1.0, 0.5, 0.2):
            X = _HEX_C * [1, 1, ht]
            X[4:, 0] += sh * ht
            out.append((f"sheared {sh} h{ht}", X))
    for t in (0.7, 0.4, 0.2):
        X = _HEX_C.copy()
        X[[1, 2, 5, 6], 1] = 0.5 + (X[[1, 2, 5, 6], 1] - 0.5) * t
        X[[1, 2, 5, 6], 2] = 0.5 + (X[[1, 2, 5, 6], 2] - 0.5) * t
        out.append((f"tapered {t}", X))
    for ang in (15.0, 30.0, 45.0):
        X = _HEX_C - 0.5
        a = math.radians(ang)
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        X[4:] = X[4:] @ R.T
        out.append((f"twisted {ang:g}deg", X + 0.5))
    for k in range(n_random):
        amp = (0.1, 0.2, 0.3)[k % 3]
        asp = np.array(_ASPECTS[k % len(_ASPECTS)], float)
        X = (_HEX_C + rng.uniform(-amp, amp, (8, 3))) * asp
        out.append((f"random{k} a{amp} {asp[0]:g}x{asp[1]:g}x{asp[2]:g}", X))
    return out


def tet_shapes(n_random: int, rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
    """Regular, right-corner, Kuhn tets of the bricks, slivers, needles, caps, wedges, random."""
    out = [
        ("regular", np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)),
        ("right-corner", _TET_C.copy()),
    ]
    for a, b, c in _ASPECTS:
        for k, idx in enumerate(_KUHN):
            out.append((f"kuhn{k} {a}x{b}x{c}", (_HEX_C * [a, b, c])[list(idx)]))
    for e in (0.3, 0.1, 0.03, 0.01):
        out.append((f"sliver {e}", np.array([[0, 0, 0], [1, 0, e], [1, 1, 0], [0, 1, e]], float)))
        out.append((f"needle {e}", np.array([[0, 0, 0], [e, 0, 0], [0, e, 0], [0, 0, 1]], float)))
        out.append((f"cap {e}", np.array([[0, 0, 0], [1, 0, 0], [0.5, 0.87, 0], [0.5, 0.29, e]])))
        out.append((f"wedge {e}", np.array([[0, 0, 0], [1, 0, 0], [0, e, 0], [0, 0, 1]], float)))
        out.append((f"spindle {e}", np.array([[0, 0, 0], [1, 0, 0], [0.5, e, 0], [0.5, 0, e]])))
    k = 0
    while k < n_random:
        C = rng.uniform(0.0, 1.0, (4, 3))
        if _tet_quality(C) < 0.05:
            continue
        out.append((f"random{k}", C))
        k += 1
    return [(n, _orient_tet(np.asarray(C, float))) for n, C in out]


def _tet_quality(C: np.ndarray) -> float:
    """Normalised radius ratio 3 r_in / r_circ (1 regular, 0 degenerate)."""
    vol = abs(np.dot(C[1] - C[0], np.cross(C[2] - C[0], C[3] - C[0]))) / 6.0
    faces = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]
    area = sum(0.5 * np.linalg.norm(np.cross(C[j] - C[i], C[k] - C[i])) for i, j, k in faces)
    if vol <= 1e-14:
        return 0.0
    r_in = 3.0 * vol / area
    A = 2.0 * (C[1:] - C[0])
    b = np.sum(C[1:] ** 2 - C[0] ** 2, axis=1)
    r_c = np.linalg.norm(np.linalg.solve(A, b) - C[0])
    return 3.0 * r_in / r_c


# --------------------------------------------------------------------------------------------
# Scan
# --------------------------------------------------------------------------------------------
@dataclass
class ShapeResult:
    shape: str
    h: float
    lam_lap_h2: float  # lambda_lap * h^2
    c_need: float  # lambda_lap h^2 / 2
    rho_reac: float
    f_mech_min: float  # min over POISSON of (2/omega_max) c_p / h


@dataclass
class ElementSummary:
    element: str
    nverts: int
    shapes: int
    skipped: int
    c_need_max: float
    c_need_worst_shape: str
    c_need_regular: float  # first shape (unit cube / regular tet)
    c_need_patch: float  # assembled 3^3 regular mesh (cubes / Kuhn tets), nan when skipped
    c_code: float
    damage_margin: float  # c_code / c_need_max (>= 1 stable)
    rho_reac_max: float
    f_mech_min: float
    f_mech_worst_shape: str
    f_mech_patch: float  # mesh-level factor of the regular 3^3 patch, nan when skipped
    f_code: float
    mech_margin: float  # f_mech_min / f_code (>= 1 stable)
    results: list[ShapeResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Damage constant covers the scan, and a calibrated P-wave factor (HEX20, TET10) its bound."""
        mech_ok = self.f_code == 1.0 or math.isnan(self.mech_margin) or self.mech_margin >= 1.0
        return self.damage_margin >= 1.0 and mech_ok


def scan_element(
    name: str, n_random: int, seed: int, mech: bool = True, patch: bool = True
) -> ElementSummary:
    """Scan one element type over its shape family; ``ti.init`` must have run."""
    ref = build_reference(name)
    rng = np.random.default_rng(seed)
    shapes = hex_shapes(n_random, rng) if ref.corners == 8 else tet_shapes(n_random, rng)
    results: list[ShapeResult] = []
    skipped = 0
    for sname, C in shapes:
        X = ref.node_lin @ C
        if not element_valid(ref, X):
            skipped += 1
            continue
        h = code_length(X)
        lam, rho = pf_eigen(ref, X)
        f = min(mech_factor(ref, X, h, nu) for nu in POISSON) if mech else math.nan
        results.append(ShapeResult(sname, h, lam * h * h, 0.5 * lam * h * h, rho, f))
    c_code, f_code = code_constants(ref.nverts)
    worst = max(results, key=lambda r: r.c_need)
    if mech:
        wm = min(results, key=lambda r: r.f_mech_min)
        f_min, f_shape = wm.f_mech_min, wm.shape
    else:
        f_min, f_shape = math.nan, ""
    return ElementSummary(
        element=name,
        nverts=ref.nverts,
        shapes=len(results),
        skipped=skipped,
        c_need_max=worst.c_need,
        c_need_worst_shape=worst.shape,
        c_need_regular=results[0].c_need,
        c_need_patch=patch_c_need(ref) if patch else math.nan,
        c_code=c_code,
        damage_margin=c_code / worst.c_need,
        rho_reac_max=max(r.rho_reac for r in results),
        f_mech_min=f_min,
        f_mech_worst_shape=f_shape,
        f_mech_patch=patch_f_mech(ref) if (mech and patch) else math.nan,
        f_code=f_code,
        mech_margin=f_min / f_code if mech else math.nan,
        results=results,
    )


def _connectivity(elements: list[np.ndarray]) -> tuple[list[list[int]], int]:
    """Node numbering of a mesh given as per-element node coordinates (shared nodes merged)."""
    keys: dict[tuple, int] = {}
    conn = []
    for X in elements:
        row = []
        for x in X:
            k = tuple(np.round(x * 1e6).astype(np.int64))
            row.append(keys.setdefault(k, len(keys)))
        conn.append(row)
    return conn, len(keys)


def _assemble_pf(ref: RefData, elements: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Global Laplacian and HRZ damage lump of a mesh given as per-element node coordinates."""
    conn, n = _connectivity(elements)
    K = np.zeros((n, n))
    m = np.zeros(n)
    for X, row in zip(elements, conn):
        detJ, dNx = _jac(X, ref.reg_dN)
        K[np.ix_(row, row)] += np.einsum("p,pai,pbi->ab", ref.reg_w * detJ, dNx, dNx)
        dfull, _ = _jac(X, ref.full_dN)
        m[row] += _hrz(ref.full_N, ref.full_w, dfull)
    return K, m


def _patch_elements(ref: RefData, n: int) -> list[np.ndarray]:
    """Element node coordinates of an ``n^3`` unit-cube mesh (six Kuhn tets per cube for tets)."""
    elements = []
    for i, j, k in itertools.product(range(n), repeat=3):
        cube = _HEX_C + np.array([i, j, k], dtype=float)
        if ref.corners == 8:
            elements.append(ref.node_lin @ cube)
        else:
            elements.extend(ref.node_lin @ _orient_tet(cube[list(idx)]) for idx in _KUHN)
    return elements


def patch_c_need(ref: RefData, n: int = 3) -> float:
    """``C_need`` of the assembled regular ``n^3`` patch, free boundary.

    Shows how far the element bound sits above the mesh-level ``lambda_max`` on a regular mesh.
    """
    elements = _patch_elements(ref, n)
    K, m = _assemble_pf(ref, elements)
    s = 1.0 / np.sqrt(m)
    lam = float(np.linalg.eigvalsh(K * np.outer(s, s)).max())
    h = min(code_length(X) for X in elements[: 6 if ref.corners == 4 else 1])
    return 0.5 * lam * h * h


def patch_f_mech(ref: RefData, n: int = 3) -> float:
    """Mesh-level P-wave factor ``min_nu (2 / omega_max) c_p / h`` of the same regular patch."""
    elements = _patch_elements(ref, n)
    conn, nn = _connectivity(elements)
    h = min(code_length(X) for X in elements[: 6 if ref.corners == 4 else 1])
    f = math.inf
    for nu in POISSON:
        D = _elastic_D(nu)
        K = np.zeros((3 * nn, 3 * nn))
        m = np.zeros(3 * nn)
        for X, row in zip(elements, conn):
            Ke, me = _mech_element(ref, X, D)
            dofs = np.array([3 * a + c for a in row for c in range(3)])
            K[np.ix_(dofs, dofs)] += Ke
            m[dofs] += me
        s = 1.0 / np.sqrt(m)
        lam = float(np.linalg.eigvalsh(K * np.outer(s, s)).max())
        f = min(f, 2.0 / math.sqrt(lam) * math.sqrt(D[0, 0]) / h)
    return f


def init_taichi() -> None:
    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)


def format_table(summaries: list[ElementSummary], worst: int = 0) -> str:
    """Plain-text report of the per-element summaries (and the ``worst`` damage shapes)."""
    lines = [
        "Damage CFL: stable for cfl_factor <= 1 iff C_code >= C_need = lambda_lap h^2 / 2.",
        "Mechanics: stable iff f_code <= f_min = min (2/omega_max) c_p / h (nu in "
        + ", ".join(f"{n:g}" for n in POISSON)
        + ").",
        "",
        f"{'element':8s} {'shapes':>6s} {'C_need reg':>10s} {'patch':>6s} {'C_need max':>10s} {'C_code':>7s} "
        f"{'margin':>7s} {'rho_reac':>8s} {'f_min':>7s} {'patch':>6s} {'f_code':>7s} {'margin':>7s}"
        "  worst damage shape",
    ]
    for s in summaries:
        lines.append(
            f"{s.element:8s} {s.shapes:6d} {s.c_need_regular:10.3f} {s.c_need_patch:6.3f} "
            f"{s.c_need_max:10.3f} "
            f"{s.c_code:7.2f} {s.damage_margin:7.3f} {s.rho_reac_max:8.3f} {s.f_mech_min:7.3f} {s.f_mech_patch:6.3f} "
            f"{s.f_code:7.2f} {s.mech_margin:7.3f}  {s.c_need_worst_shape}"
        )
    for s in summaries:
        if worst <= 0:
            break
        lines.append("")
        lines.append(f"{s.element}: worst {worst} damage shapes (C_need) / mechanical (f)")
        for r in sorted(s.results, key=lambda r: -r.c_need)[:worst]:
            lines.append(f"  {r.shape:34s} h={r.h:.4g} C_need={r.c_need:.3f}")
        for r in sorted(s.results, key=lambda r: r.f_mech_min)[:worst]:
            lines.append(f"  {r.shape:34s} h={r.h:.4g} f={r.f_mech_min:.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Eigen-scan tifem's HEX8/HEX20/TET4/TET10 elements for the explicit damage CFL "
            "constant C (dt = cfl eta h^2 / (2 C ell^2)) and the mechanical P-wave length "
            "factor, over distorted shapes and aspect ratios, and compare with the constants "
            "in Sim_managers/strategies/explicit_dynamic.py. hex8r is the 1-point HEX8, hex8 "
            "the 2x2x2 one. Exit 1 when a damage constant (or a calibrated P-wave factor) does not "
            "cover its scan."
        )
    )
    parser.add_argument("--elements", nargs="+", choices=ELEMENT_TYPES, default=list(ELEMENT_TYPES))
    parser.add_argument(
        "--n-random", type=int, default=150, help="random distorted shapes per type"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-mech", action="store_true", help="skip the mechanical scan")
    parser.add_argument(
        "--no-patch", action="store_true", help="skip the assembled 3^3 regular-mesh check"
    )
    parser.add_argument("--worst", type=int, default=0, help="list the N worst shapes per type")
    parser.add_argument("--json", type=Path, help="write the summaries (with per-shape rows) here")
    args = parser.parse_args(argv)

    init_taichi()
    summaries = [
        scan_element(e, args.n_random, args.seed, mech=not args.no_mech, patch=not args.no_patch)
        for e in args.elements
    ]
    print(format_table(summaries, args.worst))
    if args.json:
        args.json.write_text(json.dumps([asdict(s) for s in summaries], indent=1))
    return 0 if all(s.ok for s in summaries) else 1


if __name__ == "__main__":
    sys.exit(main())

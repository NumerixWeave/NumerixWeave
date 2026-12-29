"""Largest stable Courant number of the assembled mesh, for the explicit P-wave limit.

The step ``dt = C h / c`` (``h`` the smallest element length, ``c`` the largest P-wave speed) is
stable while ``dt <= 2 / omega_max`` of ``M^-1 K``. How large ``C`` may be depends on the mesh: a
free cubic HEX8 element allows ``sqrt((1 - nu) / (1 + nu))`` (0.73 at Poisson ratio 0.3, 0.62 at
0.45), a mesh one element thick a little more, a thick block about 0.96. No bound from single
elements separates these cases, so ``omega_max`` is estimated on the assembled free system:
``LANCZOS_STEPS`` matrix-free products from a random start vector give a Ritz value below the
largest eigenvalue, and ``largest_eigenvalue_bound`` adds the margin for which the result is an
upper bound except with probability ``FAILURE_PROBABILITY``.

Constraints are left out: they only lower ``omega_max``, and a boundary may be released during
the run. ``K`` uses the pristine elastic moduli (``pristine_isotropic_moduli``); damage and
plastic flow soften it.

The start mesh is measured first. On the total-Lagrangian route the strategy measures again on the
deformed mesh once the elements have changed shape so far that the step might not be stable any
more (``ExplicitDynamicStrategy._follow_element_shape``). There ``K`` has the gradients of the
deformed mesh, with the masses and Gauss weights of the start mesh: a modulus per reference
volume, for which the wave speed is that of the start, as in the deformed-mesh limit ``C h / c``.
Left out are the geometric stiffness of the current stress and any stiffening of an equation of
state under compression, which that limit does not follow either.

F-bar is not modelled: it replaces the dilatation of ``K`` by one value per element. With the
volume average that lowers every frequency. The centroid value can raise ``omega_max^2`` of a
distorted element, by up to 3 percent in a scan (1.5 percent of the step), which the margin of
``CUT_SHARE`` covers.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

LANCZOS_STEPS: int = 64
FAILURE_PROBABILITY: float = 1.0e-6

# The start step takes at most START_SHARE of the stable Courant number, and the deformed-mesh
# check cuts dt once it passes CUT_SHARE of it: the bound already carries its own margin of one
# to two percent, and the gap between the two keeps small length changes from cutting dt.
START_SHARE: float = 0.9
CUT_SHARE: float = 0.97

# The ratio is rounded down to a multiple of 1 / _ROUNDING, so the summation order (threads,
# ranks) does not reach dt except when the ratio lies within round-off of such a multiple.
_ROUNDING: int = 512

# Largest value ``element_courant`` gives a HEX8 element. It takes over below nu = 0.27, where
# the dilatation of the cube allows more, up to 1 at nu = 0.
_HEX8_ELEMENT_CAP: float = 0.76
# Elements per launch of the element bound.
_ELEMENT_BLOCK: int = 1 << 18
# Slivers of the TET4 scan, for every Poisson ratio.
_TET4_ELEMENT_COURANT: float = 0.5


def largest_eigenvalue_bound(
    advance: Callable[[float], tuple[float, float]],
    unknowns: int,
    *,
    steps: int = LANCZOS_STEPS,
    failure: float = FAILURE_PROBABILITY,
) -> tuple[float, int]:
    """``(bound, products)``: an upper bound of the largest eigenvalue of an SPD operator.

    ``advance(beta)`` makes the vector left by the previous call (norm ``beta``; 0 on the first
    call) the current basis vector, applies the operator and returns ``(alpha, beta_next)`` of
    the three-term recurrence. The start vector must be random and isotropic. The Ritz value
    ``t`` of ``k`` steps then satisfies ``lambda <= t / (1 - e)``,
    ``e = (ln(1.648 sqrt(n) / failure) / (2 k - 1))^2``, except with probability ``failure``
    (Kuczynski and Wozniakowski, SIAM J. Matrix Anal. Appl. 13, 1992). ``t`` is taken as exact
    when the recurrence closes or ``k`` reaches the ``unknowns``.
    """
    alphas: list[float] = []
    betas: list[float] = []
    beta = 0.0
    closed = False
    for _ in range(min(steps, unknowns)):
        alpha, beta = advance(beta)
        if not (math.isfinite(alpha) and math.isfinite(beta)):
            return math.inf, len(alphas) + 1
        alphas.append(alpha)
        betas.append(beta)
        if beta <= 1.0e-12 * max(alphas):
            closed = True
            break
    k = len(alphas)
    off = np.array(betas[: k - 1])
    ritz = float(np.linalg.eigvalsh(np.diag(alphas) + np.diag(off, 1) + np.diag(off, -1))[-1])
    if closed or k >= unknowns:
        return ritz, k
    gap = (math.log(1.648 * math.sqrt(unknowns) / failure) / (2 * k - 1)) ** 2
    return ritz / (1.0 - min(gap, 0.9)), k


def round_down(courant: float) -> float:
    """``courant`` rounded down to a multiple of 1/512 (``inf`` and values below that unchanged)."""
    if not math.isfinite(courant) or courant * _ROUNDING < 1.0:
        return courant
    return math.floor(courant * _ROUNDING) / _ROUNDING


def element_courant(nverts: int | None, poisson: float = 0.5) -> float:
    """Stable Courant number of one free element of the worst regular shape of this type.

    Relative to the length the P-wave limit uses, so 1 for HEX20 and TET10, whose length factor
    0.45 already lies below their worst element, and 1 for the 6-node wedge, whose length is
    ``2 c / omega`` of each element itself (``_table_cfl``). For HEX8 it is the value of the
    cube, which a brick of any other proportions reaches when it deforms. It is no bound for
    sheared HEX8 elements: a parallelepiped with shears up to 1 goes down to 0.64 at
    ``nu = 0.3`` (cube 0.73). ``element_eigenvalue_bound`` measures the elements of the mesh;
    a caller takes the smaller. Any other node count raises ``ValueError``.
    """
    if nverts in (6, 10, 20):
        return 1.0
    if nverts == 4:
        return _TET4_ELEMENT_COURANT
    if nverts != 8:
        raise ValueError(f"no stable Courant number is known for {nverts}-node elements")
    nu = min(max(poisson, 0.0), 0.5)
    return min(_HEX8_ELEMENT_CAP, math.sqrt((1.0 - nu) / (1.0 + nu)))


def isotropic_majorant(C4: np.ndarray) -> tuple[float, float]:
    """``(lame, mu)`` of an isotropic stiffness above ``C4`` in every strain, in any rotation.

    ``e : C : e <= e : C_iso : e`` for all strains ``e``, so the frequencies of the isotropic
    body bound those of the anisotropic one. With ``C`` in Kelvin form split into its volumetric
    entry ``c``, deviatoric block ``D`` and coupling ``b``, the condition is ``2 mu > max eig D``
    and ``3 K >= c + b . (2 mu - D)^-1 b``; ``mu`` minimises ``K + 4 mu / 3``.
    """
    from ticonstit.utils.elastic_tensor import tensor4_to_mandel

    C6 = np.asarray(tensor4_to_mandel(np.asarray(C4, dtype=np.float64)))
    C6 = 0.5 * (C6 + C6.T)
    volumetric = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) / math.sqrt(3.0)
    basis = np.linalg.svd(np.eye(6) - np.outer(volumetric, volumetric))[0][:, :5]
    values, vectors = np.linalg.eigh(basis.T @ C6 @ basis)
    coupling = (vectors.T @ (basis.T @ (C6 @ volumetric))) ** 2
    two_mu = values[-1] * (1.0 + np.geomspace(1.0e-9, 10.0, 2000))
    bulk = volumetric @ C6 @ volumetric + (coupling / (two_mu[:, None] - values)).sum(axis=1)
    bulk = bulk / 3.0
    best = int(np.argmin(bulk + 2.0 * two_mu / 3.0))
    return float(bulk[best] - two_mu[best] / 3.0), float(0.5 * two_mu[best])


def pristine_isotropic_moduli(
    material: Any, physical_rho: float | None, wave_speed: float
) -> tuple[float, float] | None:
    """``(lame, mu)`` [Pa] whose P-wave modulus is ``rho wave_speed^2``, or ``None`` if unreadable.

    ``wave_speed`` is the material's own estimate, which already holds a stiffer EOS bulk
    modulus. A constant anisotropic stiffness gives its ``isotropic_majorant`` instead. A built
    ``UserLaw_v1`` law gives the moduli of its elastic row, whose P-wave speed is its estimate:
    this assumes that the law is never stiffer than that row in any strain direction.
    """
    from ticonstit.user_law import CONTRACT

    if getattr(material, "contract", None) == CONTRACT:
        bulk, mu = (float(value) for value in material.resolved.elastic_row)
        return bulk - 2.0 * mu / 3.0, mu
    elastic = getattr(getattr(material, "StressModel", None), "elastic", None)
    for candidate in (elastic, material):
        if candidate is None:
            continue
        rho = getattr(candidate, "rho", None)
        rho = physical_rho if rho is None or float(rho) <= 0.0 else float(rho)
        if rho is None or rho <= 0.0:
            continue
        stiffness = getattr(candidate, "C4_tensor_np", None)
        if isinstance(stiffness, np.ndarray):
            return isotropic_majorant(stiffness)
        mu = getattr(candidate, "mu", None)
        if mu is None:
            young, poisson = getattr(candidate, "E", None), getattr(candidate, "nu", None)
            if young is None or poisson is None:
                continue
            mu = float(young) / (2.0 * (1.0 + float(poisson)))
        mu = float(mu)
        return rho * wave_speed**2 - 2.0 * mu, mu
    return None


def _mix(x: np.ndarray) -> np.ndarray:
    """The splitmix64 finaliser: decorrelates neighbouring 64-bit integers."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def start_vector(points: np.ndarray, *, block: int = 1 << 20) -> np.ndarray:
    """One normal deviate per component of each node, from the bits of the node's position.

    The same node gives the same values in every node ordering and decomposition.
    """
    golden = np.uint64(0x9E3779B97F4A7C15)
    out = np.empty((len(points), 3))
    for first in range(0, len(points), block):
        # + 0.0 turns -0.0 into 0.0.
        rows = np.ascontiguousarray(points[first : first + block], dtype=np.float64) + 0.0
        bits = rows.view(np.uint64)
        key = np.full(len(rows), golden)
        for j in range(3):
            key = _mix((key ^ bits[:, j]) + golden)
        draws = []
        for _ in range(6):
            key = key + golden
            # 53 random bits, shifted into (0, 1) so the logarithm is finite.
            draws.append(((_mix(key) >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0**-53)
        for j in range(3):
            radius = np.sqrt(-2.0 * np.log(draws[2 * j]))
            out[first : first + block, j] = radius * np.cos(2.0 * math.pi * draws[2 * j + 1])
    return out


def _device_room_for(n_bytes: int) -> bool:
    """False without a free SNode tree, or on CUDA when the free memory is too small or unknown."""
    from tifem.Sim_managers.strategies._initial_state import (
        _cuda_memory_info,
        _runtime_arch,
        clone_margin_bytes,
    )
    from tisolvers.utils.snode_trees import SNODE_TREE_LIMIT, snode_trees_in_use

    if snode_trees_in_use() >= SNODE_TREE_LIMIT:
        return False
    if _runtime_arch() != "cuda":
        return True
    memory = _cuda_memory_info()
    return memory is not None and memory[0] - n_bytes >= clone_margin_bytes(memory[1])


def room_on_every_rank(n_bytes: int, parallel_run: Any = None) -> bool:
    """Whether a new field tree of ``n_bytes`` fits on the device of every rank (collective)."""
    room = _device_room_for(n_bytes)
    if parallel_run is not None:
        room = parallel_run.reduce("min", float(room)) > 0.0
    return room


class LanczosVectors:
    """The device vectors of the estimate: two f64 node vectors and a node mask, 49 bytes a node.

    ``release`` frees them, which clears every compiled kernel of the program; an estimate that
    is repeated during a run keeps them instead.
    """

    def __init__(self, nnodes: int) -> None:
        import taichi as ti

        from tisolvers.utils.snode_trees import OwnedFields

        self._fields = OwnedFields()
        self.q = self._fields.vector(3, ti.f64, nnodes)
        self.p = self._fields.vector(3, ti.f64, nnodes)
        self.mask = self._fields.scalar(ti.i8, nnodes)
        self._fields.finalize()

    @classmethod
    def allocate(cls, nnodes: int, parallel_run: Any = None) -> LanczosVectors | None:
        """The vectors, or ``None`` when a rank has no room for them (collective)."""
        if not room_on_every_rank(nnodes * (2 * 3 * 8 + 1), parallel_run):
            return None
        return cls(nnodes)

    def release(self) -> None:
        self._fields.release()


def assembled_eigenvalue_bound(
    sim: Any,
    cards: np.ndarray,
    parallel_run: Any = None,
    *,
    displacement: Any = None,
    vectors: LanczosVectors | None = None,
) -> tuple[float, int] | None:
    """``(bound, products)`` of ``omega_max^2`` [1/s^2] of the free system.

    The mesh is the start mesh, or with ``displacement`` the deformed one. ``cards`` holds
    ``(lame, mu, rho)`` of each material card (``rho`` is not used). ``sim`` provides
    ``position``, ``ICON``, the card ``mat_id_ti`` of each element, the lumped ``Mass``, the
    element's Gauss tables and ``Force``, which holds the product. ``Force`` is left at zero on
    the start mesh and gets its values back, bit for bit through a host copy, with
    ``displacement``. Without ``vectors`` the work vectors are allocated here and freed on return.
    In a decomposed run every rank must call this: the products are assembled over the
    cut and the sums taken over owned nodes, so all ranks return the same bound. ``None`` when a
    rank has no room for the vectors.
    """
    from tifem.Sim_managers.strategies import _stable_courant_kernels as kernels

    nnodes = int(sim.position.shape[0])
    work = vectors
    if work is None:
        work = LanczosVectors.allocate(nnodes, parallel_run)
        if work is None:
            return None

    def total(value: float) -> float:
        if parallel_run is None:
            return float(value)
        return math.fsum(parallel_run.ctx.transport.allgather_object(float(value)))

    owned = np.ones(nnodes, dtype=np.int8)
    if parallel_run is not None:
        owned = parallel_run.local.owned_mask.astype(np.int8)
    start = start_vector(np.asarray(sim.position.to_numpy(), dtype=np.float64))
    if parallel_run is not None:
        parallel_run.refresh_host(start)
    rows = start[owned != 0]
    start /= math.sqrt(total(float(np.vdot(rows, rows))))
    unknowns = 3 * round(total(int(np.count_nonzero(owned))))
    del rows

    force, mass = sim.Force, sim.Mass
    held = None if displacement is None else force.to_numpy()
    q, p, mask = work.q, work.p, work.mask
    try:
        q.from_numpy(start)
        p.fill(0.0)
        mask.from_numpy(owned)
        del start

        def advance(beta: float) -> tuple[float, float]:
            if beta > 0.0:
                kernels.advance_kernel(q, p, beta)
            force.fill(0.0)
            kernels.linear_force_kernel(
                sim.position,
                sim.ICON,
                sim.element.dN_qp,
                sim.element.GPs,
                mass,
                q,
                force,
                sim.mat_id_ti,
                cards,
                sim.position if displacement is None else displacement,
                displacement is not None,
            )
            if parallel_run is not None:
                parallel_run.assemble(force)
            alpha = total(kernels.residual_kernel(q, p, force, mass, mask, beta))
            norm_sq = total(kernels.orthogonalise_kernel(q, p, mask, alpha))
            return alpha, math.sqrt(norm_sq)

        return largest_eigenvalue_bound(advance, unknowns)
    finally:
        if held is None:
            force.fill(0.0)
        else:
            force.from_numpy(held)
        if vectors is None:
            work.release()


def poisson_ends(wave_modulus: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """``(lame, mu)`` at Poisson ratio 0 and 1/2 of an isotropic body of this P-wave modulus [Pa].

    An element's stiffness is linear in ``mu`` at a fixed P-wave modulus and its largest
    eigenvalue is convex in the stiffness, so the larger value of the two ends bounds every
    Poisson ratio between them.
    """
    return (0.0, 0.5 * wave_modulus), (wave_modulus, 0.0)


def element_eigenvalue_bound(
    sim: Any,
    tables: list[np.ndarray],
    parallel_run: Any = None,
    *,
    displacement: Any = None,
    eroded: Any = None,
    pressure_only: bool = False,
) -> float:
    """Upper bound of the largest ``omega^2`` [1/s^2] of any single free element.

    On the start mesh, or with ``displacement`` on the deformed one, where the elements deleted
    by the erosion latch ``eroded`` are left out (``pressure_only``: only those of state 2).
    Elements that erosion leaves in any arrangement, each with the lumped mass of its live
    elements, have no higher frequency. ``tables`` holds one ``cards`` array ``(lame, mu, rho)``
    or several, of which the largest result counts. The bound is above the eigenvalue by less
    than 1e-4 when that is well separated, by 1.7 percent when it is threefold, and by 4.6
    percent at most for HEX8 (6.2 for HEX20).

    Uses no fields: the work array of an element (4.8 kB for HEX8, 29 kB for HEX20) is local to
    its thread. The elements go to the device in blocks, and the largest value so far lets
    softer elements stop early. In a decomposed run every rank must call this and gets the
    value of the whole mesh.
    """
    from tifem.Sim_managers.strategies import _stable_courant_kernels as kernels

    element = sim.element
    largest = 0.0
    for cards in tables:
        for first in range(0, int(sim.ICON.shape[0]), _ELEMENT_BLOCK):
            value = kernels.element_eigenvalue_kernel(
                sim.position,
                sim.ICON,
                element.dN_qp,
                element.GPs,
                element,
                # The mass rule of the integrators: 27 points on HEX20, else the stiffness rule.
                getattr(element, "GPs_Full", element.GPs),
                sim.mat_id_ti,
                cards,
                first,
                min(first + _ELEMENT_BLOCK, int(sim.ICON.shape[0])),
                largest,
                sim.position if displacement is None else displacement,
                displacement is not None,
                sim.ICON if eroded is None else eroded,
                eroded is not None,
                pressure_only,
            )
            largest = max(largest, float(value))
    if parallel_run is not None:
        largest = parallel_run.reduce("max", largest)
    return largest

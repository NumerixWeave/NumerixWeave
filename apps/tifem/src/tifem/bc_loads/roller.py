"""Rigid analytic cylinders pressed onto a HEX8 surface: ``RollerContact``.

Each roller ``r`` has a unit axis ``e``, a radius ``R``, a point ``c0`` on its axis and a
travel vector ``d``; at amplitude ``s`` the axis passes through ``c = c0 + s d``. A
candidate node at ``x = X + u`` has

    r = P (x - c),  P = I - e e^T,  rho = |r|,  g = rho - R,  n = r / rho.

Node-to-surface penalty, frictionless. With nodal stiffness ``k`` (penalty times the
tributary area of the node) and ``p = max(-g, 0)`` the penalty energy is ``k p^2 / 2``. The
force on the node is ``f_ext = k p n`` (pointing away from the axis) and the tangent of the
residual contribution ``R_c = -f_ext`` is

    K_c = k [ n n^T - (p / rho) (I - e e^T - n n^T) ].

The second term is negative: a node pressed onto a convex cylinder lowers its energy by
sliding sideways. ``K_ext = -K_c`` in the ``ExternalLoadBase`` convention.

The force is active for ``g < 0``. The tangent is active for ``g <= g_tol`` (``1e-9 R`` in
f64, ``1e-5 R`` in f32), so a roller seated at ``g = 0`` already holds the specimen with
``k n n^T``. The band changes the Newton matrix only; the converged state is set by the
residual. A node closer than ``1e-9 R`` to the axis has no normal: it is left out and
counted as an axis hit.

The stored per-candidate tangent is frozen at the last ``update_tangent``, so the matvec,
the Jacobi diagonal and the load derivative ``dR/dlam`` all see the same matrix.
"""

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import taichi as ti

from .loads import ExternalLoadBase

_AXIS_FRACTION = 1e-9  # rho below this fraction of R: no normal, the node is an axis hit
_AXIS_HIT_MESSAGE = "a node reached the roller axis; the roller penalty is too low for this load"
_SUMMARY_COLUMNS = 6  # Fx, Fy, Fz, max_penetration, n_active, amp


def gap_tolerance_fraction(dtype: Any) -> float:
    """Width of the first-touch tangent band as a fraction of the radius."""
    return 1e-5 if dtype == ti.f32 else 1e-9


@ti.func
def roller_gap(x, c, e, R):
    """``(g, n, rho)`` of a point ``x`` against the cylinder through ``c`` with axis ``e``.

    ``n`` is zero when ``rho == 0``.
    """
    dx = x - c
    r = dx - dx.dot(e) * e
    rho = r.norm()
    n = r * 0.0
    if rho > 0.0:
        n = r / rho
    return rho - R, n, rho


@ti.func
def roller_force(k, g, n):
    """Force of the roller on the node, ``k max(-g, 0) n``."""
    return k * ti.max(-g, 0.0) * n


@ti.func
def roller_tangent(k, g, n, rho, e, g_tol):
    """Tangent ``K_c`` of the residual contribution; zero when ``g > g_tol``."""
    nn = n.outer_product(n)
    K = nn * 0.0
    if g <= g_tol:
        tangential = -nn - e.outer_product(e)
        for i in ti.static(range(3)):
            tangential[i, i] += 1.0
        p = ti.max(-g, 0.0)
        K = k * (nn - (p / rho) * tangential)
    return K


@ti.data_oriented
class RollerContact(ExternalLoadBase):
    """All rollers of a run, as one external load in ``bc_context.loads``.

    Args:
        position, displacement: the reference coordinates and displacement fields of the
            body. They are bound here; the ``state`` argument of the load methods is ignored,
            because the explicit route passes ``state=None``.
        names: one name per roller.
        axis, center0, travel: ``(n_rollers, 3)`` unit axis, axis point at amplitude 0 and
            axis translation per unit amplitude (zero for a fixed roller).
        radius: ``(n_rollers,)``.
        cand_node, cand_roller, cand_k: one row per (roller, candidate node) pair: the node,
            the roller and the nodal penalty stiffness.
        amplitudes: per roller, a callable ``t -> s`` used under time stepping, or ``None``.
        dtype: Taichi float type of the run.
    """

    def __init__(
        self,
        *,
        position: Any,
        displacement: Any,
        names: Sequence[str],
        axis: np.ndarray,
        radius: np.ndarray,
        center0: np.ndarray,
        travel: np.ndarray,
        cand_node: np.ndarray,
        cand_roller: np.ndarray,
        cand_k: np.ndarray,
        amplitudes: Sequence[Callable[[float], float] | None],
        dtype: Any = ti.f64,
    ) -> None:
        super().__init__(name="rollers")
        self.position = position
        self.displacement = displacement
        self.names = tuple(names)
        self.dtype = dtype
        n_rollers = len(self.names)
        if n_rollers == 0:
            raise ValueError("RollerContact needs at least one roller")
        self.n_rollers = n_rollers

        axis = np.asarray(axis, dtype=np.float64).reshape(n_rollers, 3)
        norms = np.linalg.norm(axis, axis=1)
        if np.any(norms <= 0.0):
            raise ValueError("roller axis must be a nonzero vector")
        axis = axis / norms[:, None]
        radius = np.asarray(radius, dtype=np.float64).reshape(n_rollers)
        if np.any(radius <= 0.0):
            raise ValueError("roller radius must be positive")
        self._travel_np = np.asarray(travel, dtype=np.float64).reshape(n_rollers, 3)
        self._driven_np = np.linalg.norm(self._travel_np, axis=1) > 0.0
        self._radius_np = radius

        cand_node = np.asarray(cand_node, dtype=np.int32).reshape(-1)
        cand_roller = np.asarray(cand_roller, dtype=np.int32).reshape(-1)
        cand_k = np.asarray(cand_k, dtype=np.float64).reshape(-1)
        if not (cand_node.size == cand_roller.size == cand_k.size) or cand_node.size == 0:
            raise ValueError("roller candidates need matching, nonempty node/roller/k arrays")
        if np.any(cand_k <= 0.0):
            raise ValueError("roller nodal stiffness must be positive")
        self.n_candidates = int(cand_node.size)
        self._cand_node_np = cand_node
        self._cand_roller_np = cand_roller
        self._cand_k_np = cand_k

        amplitudes = list(amplitudes)
        if len(amplitudes) != n_rollers:
            raise ValueError("one amplitude entry (or None) per roller is required")
        self._amplitudes = amplitudes

        f = dtype
        self.axis = ti.Vector.field(3, f, shape=(n_rollers,))
        self.radius = ti.field(f, shape=(n_rollers,))
        self.g_tol = ti.field(f, shape=(n_rollers,))
        self.center0 = ti.Vector.field(3, f, shape=(n_rollers,))
        self.travel = ti.Vector.field(3, f, shape=(n_rollers,))
        self.driven = ti.field(ti.i32, shape=(n_rollers,))
        self.amp = ti.field(f, shape=(n_rollers,))
        self.cand_node = ti.field(ti.i32, shape=(self.n_candidates,))
        self.cand_roller = ti.field(ti.i32, shape=(self.n_candidates,))
        self.cand_k = ti.field(f, shape=(self.n_candidates,))
        self.Kc = ti.Matrix.field(3, 3, f, shape=(self.n_candidates,))
        # Positive part k n n^T of Kc, for preconditioners that need a positive matrix.
        self.Kc_pos = ti.Matrix.field(3, 3, f, shape=(self.n_candidates,))
        self.diag_kn = ti.Vector.field(3, f, shape=(self.n_candidates,))
        self.reaction = ti.Vector.field(3, f, shape=(n_rollers,))
        self.n_active = ti.field(ti.i32, shape=(n_rollers,))
        self.axis_hits = ti.field(ti.i32, shape=(n_rollers,))
        self.max_penetration = ti.field(f, shape=(n_rollers,))
        self.min_gap = ti.field(f, shape=(n_rollers,))
        self.force_axis_hits = ti.field(ti.i32, shape=())
        self.tangent_axis_hits = ti.field(ti.i32, shape=())
        # Per roller (Fx, Fy, Fz, max_penetration, n_active, amp): the roller history reads
        # it in one device-to-host copy.
        self.summary = ti.field(f, shape=(n_rollers, _SUMMARY_COLUMNS))

        np_f = np.float32 if dtype == ti.f32 else np.float64
        self.axis.from_numpy(axis.astype(np_f))
        self.radius.from_numpy(radius.astype(np_f))
        self.g_tol.from_numpy((gap_tolerance_fraction(dtype) * radius).astype(np_f))
        # center0 never changes after construction: centres are formed on the host.
        self._center0_np = np.asarray(center0, dtype=np_f).reshape(n_rollers, 3).astype(np.float64)
        self.center0.from_numpy(np.asarray(center0, dtype=np_f).reshape(n_rollers, 3))
        self.travel.from_numpy(self._travel_np.astype(np_f))
        self.driven.from_numpy(self._driven_np.astype(np.int32))
        self.cand_node.from_numpy(cand_node)
        self.cand_roller.from_numpy(cand_roller)
        self.cand_k.from_numpy(cand_k.astype(np_f))
        self._np_f = np_f
        self._stale = True
        # Under time stepping an axis hit raises in the force assembly and the tangent
        # refresh; path following turns this off and refuses the attempt instead.
        self.raise_on_axis_hit = True

    # ------------------------------------------------------------------ kernels

    @ti.kernel
    def _assemble(self, pos: ti.template(), disp: ti.template(), out: ti.template()):
        self.force_axis_hits[None] = 0
        for r in range(self.n_rollers):
            self.reaction[r] = ti.Vector.zero(self.dtype, 3)
            self.n_active[r] = 0
            self.axis_hits[r] = 0
            self.max_penetration[r] = 0.0
            self.min_gap[r] = ti.cast(1e30, self.dtype)
        for i in range(self.n_candidates):
            node = self.cand_node[i]
            r = self.cand_roller[i]
            R = self.radius[r]
            c = self.center0[r] + self.amp[r] * self.travel[r]
            g, n, rho = roller_gap(pos[node] + disp[node], c, self.axis[r], R)
            ti.atomic_min(self.min_gap[r], g)
            if rho < _AXIS_FRACTION * R:
                ti.atomic_add(self.axis_hits[r], 1)
                ti.atomic_add(self.force_axis_hits[None], 1)
            elif g < 0.0:
                f = roller_force(self.cand_k[i], g, n)
                for a in ti.static(range(3)):
                    ti.atomic_add(out[node][a], f[a])
                    ti.atomic_add(self.reaction[r][a], f[a])
                ti.atomic_add(self.n_active[r], 1)
                ti.atomic_max(self.max_penetration[r], -g)

    @ti.kernel
    def _refresh(self, pos: ti.template(), disp: ti.template()):
        self.tangent_axis_hits[None] = 0
        for i in range(self.n_candidates):
            node = self.cand_node[i]
            r = self.cand_roller[i]
            R = self.radius[r]
            e = self.axis[r]
            c = self.center0[r] + self.amp[r] * self.travel[r]
            g, n, rho = roller_gap(pos[node] + disp[node], c, e, R)
            K = n.outer_product(n) * 0.0
            K_pos = K
            dk = n * 0.0
            if rho < _AXIS_FRACTION * R:
                ti.atomic_add(self.tangent_axis_hits[None], 1)
            elif g <= self.g_tol[r]:
                k = self.cand_k[i]
                K = roller_tangent(k, g, n, rho, e, self.g_tol[r])
                K_pos = k * n.outer_product(n)
                dk = k * n * n
            self.Kc[i] = K
            self.Kc_pos[i] = K_pos
            self.diag_kn[i] = dk

    @ti.kernel
    def _apply(self, v: ti.template(), out: ti.template()):
        for i in range(self.n_candidates):
            node = self.cand_node[i]
            y = -(self.Kc[i] @ v[node])
            for a in ti.static(range(3)):
                ti.atomic_add(out[node][a], y[a])

    @ti.kernel
    def _diag(self, out: ti.template(), scale: ti.f64):
        # K_ext = -K_c; only the k n n^T part enters (see add_Kext_diagonal).
        for i in range(self.n_candidates):
            node = self.cand_node[i]
            dk = self.diag_kn[i]
            for a in ti.static(range(3)):
                ti.atomic_add(out[node][a], -scale * dk[a])

    @ti.kernel
    def _blocks(self, src: ti.template(), out: ti.template(), scale: ti.f64):
        for i in range(self.n_candidates):
            node = self.cand_node[i]
            K = src[i]
            for a in ti.static(range(3)):
                for b in ti.static(range(3)):
                    ti.atomic_add(out[node][a, b], -scale * K[a, b])

    @ti.kernel
    def _dR_dlam(self, out: ti.template()):
        for i in range(self.n_candidates):
            r = self.cand_roller[i]
            if self.driven[r] != 0:
                node = self.cand_node[i]
                y = -(self.Kc[i] @ self.travel[r])
                for a in ti.static(range(3)):
                    ti.atomic_add(out[node][a], y[a])

    @ti.kernel
    def _pack_summary(self):
        for r in range(self.n_rollers):
            for a in ti.static(range(3)):
                self.summary[r, a] = self.reaction[r][a]
            self.summary[r, 3] = self.max_penetration[r]
            self.summary[r, 4] = ti.cast(self.n_active[r], self.dtype)
            self.summary[r, 5] = self.amp[r]

    @ti.kernel
    def _set_driven_amplitude(self, lam: ti.template()):
        for r in range(self.n_rollers):
            if self.driven[r] != 0:
                self.amp[r] = lam[None]

    # ------------------------------------------------------------------ ExternalLoadBase

    def assemble_fext(self, state: Any, out_fext, *, add: bool = True) -> None:
        """``out_fext += f_ext``; also refreshes the reaction and diagnostic fields.

        Raises ``RuntimeError`` when a node reached a roller axis and ``raise_on_axis_hit``
        is set (one scalar read): such a node carries no force, so a step accepted with it
        would hold the specimen with too little contact force.
        """
        if not add:
            out_fext.fill(0.0)
        self._stale = True
        self._assemble(self.position, self.displacement, out_fext)
        if self.raise_on_axis_hit and int(self.force_axis_hits[None]) != 0:
            # The reactions leave out the node on the axis: keep them stale.
            raise RuntimeError(_AXIS_HIT_MESSAGE)
        self._stale = False

    def contributes_tangent(self) -> bool:
        return True

    def apply_Kext(self, v, state: Any, out_y) -> None:
        """``out_y += K_ext v = -K_c v`` with the tangent of the last ``update_tangent``."""
        self._apply(v, out_y)

    def update_tangent(self, state: Any) -> None:
        """Recompute the stored ``K_c`` at the current displacement.

        Raises ``RuntimeError`` when a node reached a roller axis and
        ``raise_on_axis_hit`` is set (one scalar read).
        """
        self._refresh(self.position, self.displacement)
        if self.raise_on_axis_hit and int(self.tangent_axis_hits[None]) != 0:
            raise RuntimeError(_AXIS_HIT_MESSAGE)

    def add_Kext_diagonal(self, out_diag, scale: float) -> None:
        """``out_diag[node][c] += scale * (-k n_c^2)`` over the tangent set.

        The negative geometric term is left out so that the Jacobi diagonal stays positive.
        """
        self._diag(out_diag, float(scale))

    def add_Kext_blocks(self, out_blocks, scale: float, positive_only: bool = False) -> None:
        """``out_blocks[node] += scale * (-K_c)`` over the candidates, full 3x3 blocks.

        With ``positive_only`` only ``k n n^T`` enters (the negative sliding term is dropped),
        for a preconditioner matrix that must stay positive definite.
        """
        self._blocks(self.Kc_pos if positive_only else self.Kc, out_blocks, float(scale))

    def tangent_block_field(self, positive_only: bool = False):
        """The device field of the last ``update_tangent``'s blocks: ``K_c`` (``(n_candidates,)``
        3x3 blocks, the same as :meth:`tangent_node_blocks` without the host copy), or
        ``k n n^T`` with ``positive_only``. Read in place by the device tangent assembly."""
        return self.Kc_pos if positive_only else self.Kc

    def tangent_block_nodes(self) -> np.ndarray:
        """Node of every candidate, in the order of :meth:`tangent_block_field`'s blocks."""
        return self._cand_node_np.copy()

    def tangent_node_blocks(self, positive_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Host ``(K_c, nodes)`` of the last ``update_tangent``: ``(n_candidates, 3, 3)`` and
        ``(n_candidates,)``; with ``positive_only``, ``k n n^T`` instead of ``K_c``.

        Every candidate is listed, in or out of contact, so a sparse matrix built from them
        keeps one pattern while the contact set changes.
        """
        blocks = (self.Kc_pos if positive_only else self.Kc).to_numpy()
        return np.asarray(blocks, dtype=np.float64), self._cand_node_np.copy()

    # ------------------------------------------------------------------ motion

    @property
    def driven_mask(self) -> np.ndarray:
        """``(n_rollers,)`` bool: rollers with a nonzero travel."""
        return self._driven_np.copy()

    @property
    def radii(self) -> np.ndarray:
        """``(n_rollers,)`` radii."""
        return self._radius_np.copy()

    @property
    def gap_tolerances(self) -> np.ndarray:
        """``(n_rollers,)`` width of the first-touch tangent band."""
        return gap_tolerance_fraction(self.dtype) * self._radius_np

    @property
    def has_amplitude(self) -> bool:
        return any(a is not None for a in self._amplitudes)

    def __call__(self, t: float) -> float:
        """Set each roller's amplitude from its own curve at time ``t`` (``TimeBCUpdater``)."""
        amp = np.zeros(self.n_rollers, dtype=self._np_f)
        for r, curve in enumerate(self._amplitudes):
            if curve is not None:
                amp[r] = float(curve(t))
        self.amp.from_numpy(amp)
        return float(amp.max()) if amp.size else 0.0

    def set_amplitude_from(self, lam) -> None:
        """Device copy ``amp[r] = lam[None]`` for every driven roller (``lam`` a 0-d field)."""
        self._set_driven_amplitude(lam)

    def add_dR_dlam(self, out) -> None:
        """``out[node] += -K_c d_r`` for the candidates of driven rollers."""
        self._dR_dlam(out)

    # ------------------------------------------------------------------ explicit stability

    def contact_frequency_sq(self, lumped_mass) -> float:
        """``max_i sum_r k_i,r / m_i`` over candidate nodes.

        ``lumped_mass`` is the nodal mass, per node ``(Nnodes,)`` or repeated per component
        ``(3 Nnodes,)`` as ``compute_lumped_mass`` returns it.
        """
        mass = np.asarray(lumped_mass, dtype=np.float64).reshape(-1)
        nnodes = int(self.position.shape[0])
        if mass.size == 3 * nnodes:
            mass = mass[::3]
        if mass.size != nnodes:
            raise ValueError(
                f"lumped mass has {mass.size} entries; expected {nnodes} or {3 * nnodes}"
            )
        k_node = np.zeros(nnodes, dtype=np.float64)
        np.add.at(k_node, self._cand_node_np, self._cand_k_np)
        nodes = np.unique(self._cand_node_np)
        m = mass[nodes]
        if np.any(m <= 0.0):
            raise ValueError("a roller candidate node has no positive lumped mass")
        return float(np.max(k_node[nodes] / m))

    # ------------------------------------------------------------------ output

    def reactions(self) -> np.ndarray:
        """``(n_rollers, 3)`` force of each roller on the specimen, from the last ``assemble_fext``.

        Raises after ``mark_stale`` until the next force assembly.
        """
        if self._stale:
            raise RuntimeError(
                "roller reactions are stale: they belong to a rejected trial or were never "
                "assembled"
            )
        return np.asarray(self.reaction.to_numpy(), dtype=np.float64)

    def loads(self, reactions: np.ndarray | None = None) -> np.ndarray:
        """``(n_rollers,)`` load: ``F_r . d_r / |d_r|`` for a driven roller, ``|F_r|`` for a fixed one."""
        F = self.reactions() if reactions is None else np.asarray(reactions)
        out = np.linalg.norm(F, axis=1)
        for r in np.flatnonzero(self._driven_np):
            d = self._travel_np[r]
            out[r] = float(F[r] @ d) / float(np.linalg.norm(d))
        return out

    def actuator_load(self, reactions: np.ndarray | None = None) -> float:
        """``P``: the sum of the loads of the driven rollers (positive in compression)."""
        return float(np.sum(self.loads(reactions)[self._driven_np]))

    def diagnostics(self) -> dict[str, np.ndarray]:
        """Per roller: active nodes, largest penetration, axis hits and smallest gap."""
        return {
            "n_active": self.n_active.to_numpy().astype(np.int64),
            "max_penetration": self.max_penetration.to_numpy().astype(np.float64),
            "axis_hits": self.axis_hits.to_numpy().astype(np.int64),
            "min_gap": self.min_gap.to_numpy().astype(np.float64),
        }

    def axis_hit_count(self) -> int:
        """Axis hits of the last force assembly (one scalar read)."""
        return int(self.force_axis_hits[None])

    def mark_stale(self) -> None:
        """Block ``reactions()`` until the next ``assemble_fext`` (after a rejected trial)."""
        self._stale = True

    def centres(self, amp: np.ndarray | None = None) -> np.ndarray:
        """``(n_rollers, 3)`` axis points ``c0 + s d``; reads ``amp`` (one small read) unless given."""
        if amp is None:
            amp = self.amp.to_numpy()
        return self._center0_np + np.asarray(amp, dtype=np.float64)[:, None] * self._travel_np

    def history_summary(self) -> dict[str, np.ndarray]:
        """Reactions, active nodes, largest penetration and centres in one device read.

        Raises after ``mark_stale`` until the next force assembly, like ``reactions()``.
        """
        if self._stale:
            raise RuntimeError(
                "roller reactions are stale: they belong to a rejected trial or were never "
                "assembled"
            )
        self._pack_summary()
        s = np.asarray(self.summary.to_numpy(), dtype=np.float64)
        return {
            "reactions": s[:, 0:3].copy(),
            "max_penetration": s[:, 3].copy(),
            "n_active": np.rint(s[:, 4]).astype(np.int64),
            "centres": self.centres(s[:, 5]),
        }

"""Explicit dynamic strategy (``ExplicitDynamicStrategy``): central difference with lumped mass.

Per step: ``u = u0 + dt v + dt^2 a / 2``, BCs, stress update, internal force,
``a = -f_int / M``, ``v = v0 + dt ((1-gamma) a0 + gamma a)`` with gamma = 0.5.
A velocity-driven DOF takes ``v = V(t_n)`` and ``a = (V(t_n+1) - V(t_n)) / dt`` in the
predictor, so its displacement advances by ``dt (V(t_n) + V(t_n+1)) / 2``.
``dt = min(dt_mech, dt_damage)`` from the P-wave CFL (tightened by the element frequency
bound of the hourglass-stabilised HEX8 when enabled) and, with PF damage, the
viscous-damage limit. The P-wave step is ``C h / c`` with ``C = cfl_factor``, or less on a mesh
that is not stable up to it, such as one a single element wide: the largest stable ``C`` of the
assembled mesh is measured at the start (``_stable_courant``), and on the total-Lagrangian route
again whenever the elements have changed shape enough for the step to pass it
(``_follow_element_shape``).
On the total-Lagrangian route the P-wave limit follows the deformed
mesh: every ``_CFL_REFRESH_INTERVAL`` steps the smallest current element length rescales it,
and dt drops to the rescaled limit once the running dt would exceed ``_courant_max`` of the
deformed stability length (``_refresh_deformed_cfl``). The viscous-damage limit keeps its
reference value, because the phase-field operator is assembled on the reference mesh.
"""

from __future__ import annotations

import logging
import math
import sys
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from tifem.Sim_managers.strategies._stable_courant import CUT_SHARE, START_SHARE
from tifem.Sim_managers.strategies.base import (
    CutbackBudgetExhausted,
    ExplicitDtCollapse,
    SolveStrategyBase,
    StepResult,
    _StateSnapshot,
)

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

logger = logging.getLogger(__name__)


# Constant C in dt_damage <= safety * eta_t * h_min^2 / (C * 2 * b_t^2), the
# forward-Euler limit of the damage diffusion eta_t phidot = 2 b^2 lap(phi) + ...
# (mass scaled by Gc/(c_alpha b), see crack_energy_scale). Forward Euler needs
# dt * (2 b^2/eta_t) * lambda_max(M^-1 K) <= 2, so stability for every cfl_factor <= 1
# needs C >= lambda_max h^2 / 2, h as _estimate_min_element_length measures it. Per element
# type from the element eigen-scan tools/element_cfl_scan.py (worst C_need over bricks of
# aspect 1:10 to 10:1, sheared, tapered, twisted and random shapes): HEX8 (1-point or 2x2x2)
# 3.41 (2.0 on the cube), HEX20 (HRZ 27-point damage lump) 11.44 on the cube itself, TET4 8
# (the sliver limit and a bound: lambda_max <= trace = 4 sum_i |grad N_i|^2 <= 16 / h^2),
# TET10 7.75 (slivers). Other node counts take _DAMAGE_CFL_C.
_DAMAGE_CFL_C: float = 6.0
_DAMAGE_CFL_C_BY_NVERTS: dict[int, float] = {8: 6.0, 20: 12.0, 4: 8.0, 10: 8.0}


# A step that would stop short of an event (ramp start or end, end time) by less than this
# fraction of itself takes the remainder too: rounding at a ramp end otherwise leaves a
# step of ~1 ulp of the time (1e-23 to 1e-20 s on the demos).
_EVENT_ABSORB_RTOL: float = 1.0e-9


def _damage_cfl_constant(nverts: int | None) -> float:
    """The damage CFL constant C of an ``nverts``-node element mesh (``_DAMAGE_CFL_C`` if unknown)."""
    return _DAMAGE_CFL_C_BY_NVERTS.get(nverts, _DAMAGE_CFL_C)


# Reaction factor rho_reac = lambda_max(M^-1 M_reac) of the damage operator: the reaction
# tangent K2 N_i N_j of PF_R adds at most rho_reac K2 / (eta_t s) to lambda_max(M^-1 K), with
# M = eta_t s HRZ(int N^2) the forward-Euler damage lump (s = Gc / (c_alpha ell)). Worst value
# over the eigen-scan of tools/element_cfl_scan.py: HEX8 1.000 (1-point) / 1.076 (2x2x2), HEX20
# 1.114 (reaction HRZ-lumped like PF_R, ``_lump_reaction``), TET4 1.000 (consistent reaction:
# exactly 1), TET10 1.985 (consistent reaction against the HRZ mass, which starves the corners).
# Rounded up; other node counts take _DAMAGE_REACTION_RHO.
_DAMAGE_REACTION_RHO: float = 2.0
_DAMAGE_REACTION_RHO_BY_NVERTS: dict[int, float] = {8: 1.1, 20: 1.15, 4: 1.0, 10: 2.0}


def _damage_reaction_rho(nverts: int | None) -> float:
    """The damage reaction factor rho_reac of an ``nverts``-node mesh (``_DAMAGE_REACTION_RHO`` if unknown)."""
    return _DAMAGE_REACTION_RHO_BY_NVERTS.get(nverts, _DAMAGE_REACTION_RHO)


# HEX20 P-wave length factor. The serendipity HEX20 (2x2x2 stiffness, HRZ-lumped 27-point mass)
# has element-level dt_crit = 2 / omega_max between 0.47 and 0.97 of h / c_p, h the geometric
# length of ``_estimate_min_element_length`` (regular bricks of aspect 1:5 to 5:1: 0.50-0.60;
# sheared, tapered and randomly distorted elements down to 0.47; nu in [0, 0.49]). 0.45 keeps
# cfl_factor * 0.45 h / c_p below the element bound, hence stable, for every cfl_factor <= 1.
_HEX20_CFL_LENGTH_FACTOR: float = 0.45

# TET10 P-wave length factor, by the same margin logic. tools/element_cfl_scan.py gives the
# 10-node tetrahedron (4-point stiffness, HRZ-lumped mass) the element bound
# f_min = min (2 / omega_max) c_p / h = 0.508 (quality-0.01 slivers; the assembled
# 3^3 Kuhn-tet patch 0.72), against 0.491 for HEX20, whose factor 0.45 sits at
# 0.45 / 0.491 = 0.917 of its bound. 0.917 * 0.508 = 0.466, rounded down to a multiple of
# 0.05: 0.45 (margin 0.508 / 0.45 = 1.13), so cfl_factor * 0.45 h / c_p stays below the
# element bound for every cfl_factor <= 1. Without it the default cfl_factor 0.8 gives
# 0.8 h / c_p, 1.57 times the sliver bound.
_TET10_CFL_LENGTH_FACTOR: float = 0.45
# Elements without an entry take factor 1 (HEX8, TET4).
_CFL_LENGTH_FACTOR_BY_NVERTS: dict[int, float] = {
    20: _HEX20_CFL_LENGTH_FACTOR,
    10: _TET10_CFL_LENGTH_FACTOR,
}


def _mech_cfl_length_factor(nverts: int | None) -> float:
    """The P-wave CFL length factor of an ``nverts``-node element mesh (1 if uncalibrated)."""
    return _CFL_LENGTH_FACTOR_BY_NVERTS.get(nverts, 1.0)


# Deformed-mesh CFL (total Lagrangian): the smallest current element length h is measured every
# _CFL_REFRESH_INTERVAL steps. dt drops to the rescaled limit C * h / c only once the
# running dt reaches _CFL_COURANT_MAX of h / c, so a run whose elements do not shrink that far
# keeps its initial dt (and its time grid) unchanged. On a mesh that is unstable at that value
# the trigger is lower (``ExplicitDynamicStrategy._courant_max``).
_CFL_REFRESH_INTERVAL: int = 10
_CFL_COURANT_MAX: float = 0.9


class DeformedCflLimits(NamedTuple):
    """The stability limits of one deformed-mesh CFL check [s], with the Courant number applied.

    ``ratio``: smallest current over reference dilatational length, h / h0. ``dt_mech``: the
    P-wave (or hourglass) limit dt_mech0 * h / h0. ``dt_diffusion``: the reference viscous-damage
    limit (``None`` without PF viscosity); it does not follow h because the phase-field residual
    and the lumped damage mass are assembled on the reference mesh. ``dt_limit``: their minimum.
    """

    ratio: float
    dt_mech: float
    dt_diffusion: float | None
    dt_limit: float


# solver.time.min_dt_ratio when the config carries none (test doubles), equal to the schema
# default: a stability bound below this fraction of the initial dt stops the run
# (ExplicitDtCollapse, ``_check_dt_floor``).
_MIN_DT_RATIO: float = 5.0e-4

# Corner faces of the hexahedron (VTK / Abaqus order: 0-3 bottom, 4-7 top) and of the tetrahedron.
_HEX_FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
_TET_FACES = ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3))
# Reference corners of the trilinear hexahedron in the same order.
_HEX_XI = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ]
)


def _hex_volume(Xc: np.ndarray) -> np.ndarray:
    """Volumes of trilinear hexahedra ``Xc`` (n, 8, 3) by 2x2x2 Gauss quadrature of det J."""
    vol = np.zeros(Xc.shape[0], dtype=float)
    g = 1.0 / math.sqrt(3.0)
    for p in _HEX_XI * g:
        # dN_a/dxi_i = xi_a,i / 8 * prod_{j != i} (1 + xi_a,j p_j)
        terms = 1.0 + _HEX_XI * p  # (8, 3)
        dN = np.empty((8, 3), dtype=float)
        for i in range(3):
            others = [j for j in range(3) if j != i]
            dN[:, i] = _HEX_XI[:, i] / 8.0 * terms[:, others[0]] * terms[:, others[1]]
        J = np.einsum("ai,eaj->eij", dN, Xc)
        vol += np.linalg.det(J)
    return vol


#: Node counts with a geometric element length (``_characteristic_lengths``).
GEOMETRIC_LENGTH_NODES = (4, 8, 10, 20)


def _characteristic_lengths(X: np.ndarray, conn: np.ndarray) -> np.ndarray:
    """Per-element dilatational length ``V / A_max`` (hex) or ``3 V / A_max`` (tet).

    For a cube it is the edge, but for a skewed or tapered element it is the face-to-face height,
    which can be several times shorter than the shortest edge (the governing P-wave length).
    Quadratic elements (20 / 10 nodes) use their corner element at half the length. Only the
    corner nodes are read. Any other node count raises ``ValueError``: no length of its nodes
    alone is known to bound its frequencies, and the shortest node distance can give a step
    above the stable one. A table element without this formula has its own lengths
    (``_table_cfl``).
    """
    nverts = conn.shape[1]
    if nverts in (8, 20):
        Xc = X[conn[:, :8]]
        vol = np.abs(_hex_volume(Xc))
        areas = [
            0.5
            * np.linalg.norm(np.cross(Xc[:, f[2]] - Xc[:, f[0]], Xc[:, f[3]] - Xc[:, f[1]]), axis=1)
            for f in _HEX_FACES
        ]
        lengths = vol / np.max(areas, axis=0)
    elif nverts in (4, 10):
        Xc = X[conn[:, :4]]
        vol = (
            np.abs(
                np.einsum(
                    "ei,ei->e",
                    Xc[:, 1] - Xc[:, 0],
                    np.cross(Xc[:, 2] - Xc[:, 0], Xc[:, 3] - Xc[:, 0]),
                )
            )
            / 6.0
        )
        areas = [
            0.5
            * np.linalg.norm(np.cross(Xc[:, f[1]] - Xc[:, f[0]], Xc[:, f[2]] - Xc[:, f[0]]), axis=1)
            for f in _TET_FACES
        ]
        lengths = 3.0 * vol / np.max(areas, axis=0)
    else:
        raise ValueError(
            f"no element length is known for {nverts}-node elements, so no stable explicit "
            f"step; elements with a length: {GEOMETRIC_LENGTH_NODES} nodes, and table elements"
        )
    if nverts in (20, 10):
        lengths = 0.5 * lengths
    return lengths


def _old_state_pairs(config: Any) -> list[tuple[str, str]]:
    """The old-state pairs of ``config``, derived as the allocator derives them.

    Light test configs (mocks) carry no material list; they keep the physics-only pairs.

    Raises:
        AttributeError: ``config`` has no ``physics``.
    """
    from tifem.Sim_managers.allocation.field_registry import (
        config_old_state_pairs,
        get_old_state_pairs,
    )

    if not isinstance(getattr(config, "materials", None), (list, tuple)):
        return get_old_state_pairs(config.physics)
    return config_old_state_pairs(config)


def _is_f64_field(*objs: Any) -> bool:
    """True when every object is a Taichi f64 field (the device central-difference path).

    Anything else (numpy-backed test doubles, f32 runs) takes the numpy path.
    """
    import taichi as ti

    from tifem.Sim_managers.strategies.base import is_device_field

    return all(is_device_field(o) and o.dtype == ti.f64 for o in objs)


def _like_field(ref: Any) -> Any:
    """A zeroed Taichi field of ``ref``'s shape, vector width and dtype."""
    import taichi as ti

    n = getattr(ref, "n", None)
    if n is None or getattr(ref, "m", 1) != 1:
        return ti.field(ref.dtype, shape=ref.shape)
    return ti.Vector.field(int(n), ref.dtype, shape=ref.shape)


def _element_owning_material_ids(sim: Any, cards: list[Any]) -> set[Any] | None:
    """Ids of the material cards that own at least one bulk element, or ``None`` if unknown.

    Read from the domain manager (``DomainInfo.mat`` is the index into ``config.materials``);
    a sim without one gives ``None`` and the caller checks every card.
    """
    domains = getattr(getattr(sim, "domain_manager", None), "domains", None)
    if not isinstance(domains, (list, tuple)) or not cards:
        return None
    owned = set()
    for domain in domains:
        mat, nelem = getattr(domain, "mat", None), getattr(domain, "nelem", 0)
        if not isinstance(mat, (int, np.integer)) or not 0 <= mat < len(cards):
            return None
        if nelem > 0:
            owned.add(getattr(cards[mat], "id", None))
    return owned


def _missing_wave_speed_message(mat_key: Any, card: Any, mat: Any) -> str:
    """Configuration error for a material card that gives no P-wave speed."""
    from ticonstit.HyperElastic import HyperElasticHGO
    from ticonstit.Stress_models.ElasticField import ElasticField

    card_type = getattr(card, "type", type(mat).__name__)
    elastic = getattr(getattr(mat, "StressModel", None), "elastic", None)
    if isinstance(mat, HyperElasticHGO):
        reason = (
            "HyperElastic model 'hgo' is not supported under explicit dynamics: its exponential "
            "fibre stiffening has no stretch-independent bound, and the matrix kappa and mu "
            "alone would understate the wave speed."
        )
    elif isinstance(elastic, ElasticField):
        reason = (
            "Elastic model 'field' is not supported under explicit dynamics: the per-Gauss-point "
            "stiffness can be refilled during the run, so no setup-time wave speed bounds it."
        )
    else:
        reason = (
            "The estimate needs a positive density (Physical.rho, or Elastic.rho) and elastic "
            "moduli it can read: Elastic E and nu, an anisotropic Elastic C_voigt, or "
            "HyperElastic K (or kappa) and mu."
        )
    return (
        f"Explicit dynamics: material card id={mat_key!r} (type {card_type!r}) gives no finite "
        f"positive P-wave speed for the stable time step. {reason}"
    )


def _element_nverts(sim: Any) -> int | None:
    """Nodes per element from ``sim.nverts`` or the ``ICON`` shape, or ``None`` if neither is known."""
    nverts = getattr(sim, "nverts", None)
    if isinstance(nverts, int) and not isinstance(nverts, bool):
        return nverts
    icon = getattr(sim, "ICON", None)
    shape = getattr(icon, "shape", None)
    if isinstance(shape, tuple) and len(shape) == 2:
        return int(shape[1])
    if hasattr(icon, "to_numpy"):
        conn = np.asarray(icon.to_numpy())
        if conn.ndim == 2:
            return int(conn.shape[1])
    return None


class _LawRetry(Exception):
    """A Law card's step attempt whose failed points all ask for a shorter step; the message
    names the first of them. Raised and caught inside ``_advance_law_step``."""


class ExplicitDynamicStrategy(SolveStrategyBase):
    """Central-difference explicit dynamics with a lumped (diagonal) mass, no linear solve."""

    # Device copies of the operator lumped mass and the frozen-DOF mask, refilled on the first
    # corrector after ``_lumped_mass`` / ``_frozen_dofs`` change. They are allocated once and
    # refilled in place: every Taichi field allocated after a kernel launch is a new SNode tree,
    # never freed, and the CPU backend segfaults past ~512 of them (an erosion run changes the
    # mass hundreds of times; see lesson L20261106-yrzd). Class-level so strategies built
    # without __init__ (test doubles) have them too.
    _mass_dev: Any = None
    _mass_per_dof: bool = False
    _mass_dev_stale: bool = True
    _frozen_dev: Any = None
    _frozen_dev_stale: bool = True
    _bc_prev_dev: dict[str, Any] | None = None
    # Host copy of the start-of-step velocity for the numpy displacement-BC rates when
    # ``Velocity0`` is ``Velocity`` (in-place archive, ``_velocity_in_place``).
    _velocity_old_host: np.ndarray | None = None
    # Largest stable Courant number of the assembled mesh: the last measurement, at most the value
    # of the start mesh; inf where it is not measured (``_compute_stable_courant``).
    # ``_stable_courant_products``: the matrix products of all measurements.
    _stable_courant: float = math.inf
    _stable_courant_products: int = 0
    _start_stable_courant: float = math.inf
    # The mesh the element shapes are compared with (``_follow_element_shape``): its stable Courant
    # number, its smallest element length [m] and its displacement (``None``: the start mesh).
    _shape_courant: float = math.inf
    _shape_length: float = math.inf
    _shape_reference: Any = None
    # Kept from the first measurement on a deformed mesh to the end of the run: freeing a field
    # tree makes every kernel of the run compile again.
    _lanczos_vectors: Any = None
    _start_card_moduli: Any = None
    # ``_mech_courant`` when ``_cfl_dt_mech0`` was set.
    _cfl_start_courant: float | None = None

    @property
    def _mech_courant(self) -> float:
        """Courant number of the P-wave step: ``cfl_factor``, or less where the mesh needs it."""
        return min(self._cfl_factor, START_SHARE * self._stable_courant)

    @property
    def _courant_max(self) -> float:
        """Courant number above which the deformed-mesh check cuts dt."""
        return min(_CFL_COURANT_MAX, CUT_SHARE * self._stable_courant)

    @property
    def _lumped_mass(self) -> np.ndarray | None:
        """Operator lumped mass per DOF (validated in ``initialize``); erosion replaces it."""
        return self.__dict__.get("_lumped_mass_host")

    @_lumped_mass.setter
    def _lumped_mass(self, value: np.ndarray | None) -> None:
        self.__dict__["_lumped_mass_host"] = value
        self._mass_dev_stale = True

    @property
    def _frozen_dofs(self) -> np.ndarray | None:
        """Per-DOF mask of nodes frozen by element erosion (v = a = 0); None when nothing is frozen."""
        return self.__dict__.get("_frozen_dofs_host")

    @_frozen_dofs.setter
    def _frozen_dofs(self, value: np.ndarray | None) -> None:
        self.__dict__["_frozen_dofs_host"] = value
        self._frozen_dev_stale = True

    @property
    def dt(self) -> float:
        return self._dt

    @dt.setter
    def dt(self, value: float) -> None:
        """Set the step and push it to ``sim.dt`` at once, before any kernel of the step reads it.

        The stress update runs before ``_assemble_internal_forces``; a sim written only there
        would hand that update the previous step's dt whenever dt changes (ramp window, last
        step clipped to the end time).
        """
        SolveStrategyBase.dt.fset(self, value)
        sim = self.__dict__.get("_sim")
        if sim is not None:
            sim.dt = self._dt

    _grouped_step_snapshot: _StateSnapshot | None = None
    # True when an owner (the thermo-mechanical stagger) archives the state pairs itself: an
    # accepted step then commits only the trial-only element history (``_swap_state``).
    defer_state_archive: bool = False
    # True when an owner (``MechanicalSubSolver``) completes the start state itself: ``initialize``
    # then leaves it to the owner's call of ``_complete_start_state``.
    defer_start_state: bool = False

    def __init__(self, config: SimConfig, components: Any) -> None:
        super().__init__(config, components)
        self._mech_op: Any = None
        self._sim: Any = None
        self._gamma: float = 0.5  # Newmark gamma (central difference)
        self._cfl_factor: float = 0.8
        self._dt_base: float = 0.0
        self._disp_bc_prev: np.ndarray | None = None
        self._disp_bc_curr: np.ndarray | None = None
        self._vel_bc_prev: np.ndarray | None = None
        self._vel_bc_curr: np.ndarray | None = None
        self._frozen_dofs = None

    def _debug_refresh(self, *names):
        run = self.parallel_run
        if (
            run is not None
            and run.options.refresh_every
            and self._step_count % run.options.refresh_every == 0
        ):
            for name in names:
                run.refresh(getattr(self._sim, name))

    def initialize(self) -> None:
        """Compute lumped mass and initial CFL time step."""
        self._mech_op = self.components.fe_operators["mechanical"]
        self._sim = self._mech_op.sim

        self._cfl_factor = self.config.solver.time.cfl_factor
        if self.parallel_run is not None:
            self.parallel_run.bind_fields(self._sim)

        self._compute_lumped_mass()
        self._assert_lumped_mass_is_positive()
        if self.parallel_run is not None:
            rows = self._lumped_mass.reshape(-1, 3)
            self.parallel_run.assemble_host(rows)
            self._sim.Mass.from_numpy(np.ascontiguousarray(rows[:, 0]))
            self._parallel_h_min = self.parallel_run.reduce(
                "min", self._estimate_min_element_length(self._sim)
            )

        # Mechanical CFL from pristine properties (damage only lowers wave speed).
        dt_mech = self._compute_cfl_dt()
        # A Law integrator keeps the wave speed and moduli of this step to guard later row changes.
        record = getattr(getattr(self._mech_op, "integrator", None), "record_step_wave_speed", None)
        if record is not None:
            record()
        self._stable_courant = self._compute_stable_courant(dt_mech)
        if self._mech_courant < self._cfl_factor:
            logger.info(
                "ExplicitDynamicStrategy: the mesh is stable up to Courant number %.3f; the "
                "P-wave step uses %.3f instead of cfl_factor %.3f (dt=%.6e from %.6e)",
                self._stable_courant,
                self._mech_courant,
                self._cfl_factor,
                dt_mech * (self._mech_courant / self._cfl_factor),
                dt_mech,
            )
            dt_mech *= self._mech_courant / self._cfl_factor
        # Stabilised one-point HEX8: the element bound 2 / omega_max of K_0 + K_h may be
        # tighter than the P-wave estimate.
        dt_hourglass = self._compute_hourglass_dt()
        if dt_hourglass is not None and dt_hourglass < dt_mech:
            logger.info(
                "ExplicitDynamicStrategy: hourglass-stabilised element limit governs "
                "(dt=%.6e < P-wave CFL dt=%.6e)",
                dt_hourglass,
                dt_mech,
            )
            dt_mech = dt_hourglass

        # None for configs without PF viscosity.
        dt_damage = self._base_step_damage_cfl_dt()

        self._roller_omega_sq = self._roller_frequency_sq()
        dt_mech_bulk = dt_mech
        dt_mech = self._with_contact_stiffness(dt_mech)
        if dt_mech < dt_mech_bulk:
            logger.info(
                "ExplicitDynamicStrategy: roller penalty lowers the mechanical limit "
                "(dt=%.6e from %.6e, omega_c^2=%.6e)",
                dt_mech,
                dt_mech_bulk,
                self._roller_omega_sq,
            )

        dt_cfl = dt_mech if dt_damage is None else min(dt_mech, dt_damage)

        time_cfg = self.config.solver.time

        if isinstance(time_cfg.dt, (int, float)):
            dt_selected = min(time_cfg.dt, dt_cfl)
        else:
            dt_selected = dt_cfl

        self._dt_base = float(dt_selected)
        # The deformed-mesh rescale scales the bulk limit; the contact term is applied after it.
        self._start_deformed_cfl(dt_mech_bulk, dt_damage)
        self._start_dt_floor()
        self.dt = self._resolve_explicit_dt(self._time, dt_selected)

        self._apply_initial_velocity()
        self._apply_initial_velocity_constraints()

        if dt_damage is None:
            logger.info(
                "ExplicitDynamicStrategy initialized: dt=%.6e (CFL=%.6e, factor=%.2f)",
                self._dt,
                dt_mech,
                self._cfl_factor,
            )
        else:
            governs = "damage" if dt_damage < dt_mech else "mechanical"
            logger.info(
                "ExplicitDynamicStrategy initialized: dt=%.6e "
                "(dt_mech=%.6e, dt_damage=%.6e, %s limit governs, factor=%.2f)",
                self._dt,
                dt_mech,
                dt_damage,
                governs,
                self._cfl_factor,
            )

        # Device constraints keep their start-of-step values on the device (``_update_bcs``).
        disp_bc = None
        if not self._constraint_on_device("displacement"):
            disp_bc = self._capture_constraint_state("displacement")
        self._disp_bc_prev = disp_bc
        self._disp_bc_curr = None if disp_bc is None else disp_bc.copy()
        vel_bc = None
        if not self._constraint_on_device("velocity"):
            vel_bc = self._capture_constraint_state("velocity")
        self._vel_bc_prev = vel_bc
        self._vel_bc_curr = None if vel_bc is None else vel_bc.copy()

        material_flags = getattr(self._mech_op, "explicit_failure_flags", None)
        if isinstance(material_flags, tuple) and material_flags:
            self._prepare_grouped_step(material_flags)

        if not self.defer_start_state:
            self._complete_start_state()

    def _complete_start_state(self) -> None:
        """Finish the start state once the start velocity is on it: the start acceleration.

        ``initialize`` calls it last; with ``defer_start_state`` the owner calls it once it has
        written the start velocity.
        """
        if self.parallel_run is not None:
            for name in (
                "Displacement",
                "Displacement0",
                "Velocity",
                "Velocity0",
                "Phi",
                "Phi0",
                "Phi_shear",
                "Phi0_shear",
            ):
                field = getattr(self._sim, name, None)
                if field is not None:
                    self.parallel_run.refresh(field)
        self._start_acceleration()

    def _start_acceleration(self) -> None:
        """Seed the consistent start acceleration ``a_0 = M^-1 (f_ext(0) - f_int(u_0))``.

        The step is velocity Verlet, ``v_1 = v_0 + dt (a_0 + a_1) / 2``: a body loaded at
        ``t = 0`` that started from ``a_0 = 0`` would carry a velocity error of ``dt a_0 / 2``
        for the whole run. ``f_int(u_0) - f_ext(0)`` is evaluated by the same stress update and
        force assembly as a step (``_evaluate_start_force``, loads and follower pressures
        included), at the start displacement with the values prescribed at ``t = 0`` on it, and
        divided by the lumped mass. A failure the step would report (a grouped return map, invalid
        kinematics, a nonfinite force) raises once the state, ``Force`` included, is restored: the
        start has no dt to cut. On displacement-prescribed DOFs ``a_0`` is the boundary value's own
        start acceleration (``prescribed_start_acceleration``, as for implicit dynamics), on
        velocity-prescribed DOFs zero (``apply_start_velocity_constraints``); a step overwrites
        both before it reads them. ``Force`` keeps the start residual; nothing else changes: the
        evaluation runs under a ``StartStateGuard`` over every Taichi field of the state and of the
        mechanical operator, so plastic strain, damage, porosity, phase-field history, erosion and
        hourglass state are written back bitwise. A body unloaded and stress-free at ``t = 0``
        keeps ``a_0 = 0`` exactly. A restart takes the checkpointed acceleration and skips this.
        """
        from tifem.Sim_managers.strategies._initial_state import (
            StartStateGuard,
            prescribed_start_acceleration,
            reachable_taichi_fields,
        )
        from tifem.Sim_managers.strategies.base import is_device_field

        if getattr(getattr(self.config, "restart", None), "restart_from", None) is not None:
            return
        sim = self._sim
        acceleration_field = getattr(sim, "Acceleration", None)
        force = getattr(sim, "Force", None)
        # Numpy or mock test doubles have no device state to evaluate.
        if not (is_device_field(acceleration_field) and is_device_field(force)):
            return
        guard = StartStateGuard(
            reachable_taichi_fields((sim, self._mech_op)), keep=(acceleration_field, force)
        )
        guard.take()
        # Everything after the take is inside the try: the clone tree holds an SNode tree slot
        # and device memory, so any failure (even the host read below) must restore and release.
        # see lesson L20261128-fm24
        try:
            force_before = force.to_numpy()
            try:
                self._evaluate_start_force()
                # The guard also restores the failure flags.
                failure = self._start_evaluation_failure()
            except Exception as exc:
                if self.parallel_run is None:
                    raise
                self.parallel_run.status.fail(exc)
                failure = None
        finally:
            guard.restore()
            # The restore zeroes the roller reaction fields the evaluation assembled; the
            # reactions belong to no step until the first step assembles them again.
            self._mark_rollers_stale()
        if self.parallel_run is not None:
            self.parallel_run.guard = guard.record()
        residual = force.to_numpy()
        if failure is None and not np.all(np.isfinite(residual)):
            failure = "nonfinite internal force"
        if failure is not None:
            message = (
                f"{type(self).__name__}: the start-acceleration evaluation at t = 0 failed "
                f"({failure}); the state is restored and there is no smaller step to retry "
                "at the start"
            )
            if self.parallel_run is None:
                force.from_numpy(force_before)
                raise RuntimeError(message)
            self.parallel_run.status.fail(message)
        if self.parallel_run is not None:
            try:
                self.parallel_run.assemble_host(residual)
            except RuntimeError:
                force.from_numpy(force_before)
                raise
            force.from_numpy(residual)
        mass = np.asarray(self._lumped_mass, dtype=np.float64).reshape(residual.shape)
        acceleration = -residual.astype(np.float64) / mass
        prescribed_start_acceleration(
            acceleration,
            self._get_constraints("displacement"),
            getattr(self.components, "time_bcs", None) or (),
        )
        velocity_mask = getattr(self._get_constraints("velocity"), "mask", None)
        if velocity_mask is not None:
            acceleration[velocity_mask.to_numpy() != 0] = 0.0
        if self._frozen_dofs is not None:
            acceleration[np.asarray(self._frozen_dofs).reshape(residual.shape)] = 0.0
        # -F / M of a zero force is -0.0; store +0.0, so an unloaded start keeps its zero bits.
        if self.parallel_run is not None:
            self.parallel_run.refresh_host(acceleration)
        acceleration += 0.0
        acceleration_field.from_numpy(acceleration.astype(residual.dtype))

    def _start_evaluation_failure(self) -> str | None:
        """The failure the step itself would report after the start evaluation, or ``None``.

        The grouped route reduces its material, nodal and Gauss-point status
        (``_observe_explicit_status``); the ungrouped route reads the stateless TL kinematic
        status (``_raise_on_kinematic_failure``) and, for a Law card or a GTN card, the flags of
        its failed points.
        """
        if self._grouped_step_snapshot is not None:
            return self._observe_explicit_status()
        flags = self.__dict__.get("_start_local_flags") or ()
        if flags:
            import taichi as ti

            from tifem.Sim_managers.strategies._material_trial import first_failed_flag

            status = self.__dict__.get("_local_flag_status")
            if status is None:
                status = self._local_flag_status = ti.field(ti.i32, shape=())
            index = first_failed_flag(flags, status)
            if index is not None:
                return self._mech_op.explicit_local_failure_report(index)
        failed_return = self._read_failed_return()
        if failed_return is not None:
            return failed_return[2]
        if getattr(type(self._mech_op), "kinematic_status", None) is None:
            return None
        status = self._mech_op.kinematic_status
        if status is not None and int(status[None]) != 0:
            return "invalid kinematics or nonfinite response of the stateless TL trial"
        return None

    def _evaluate_start_force(self) -> None:
        """Write ``f_int(u) - f_ext`` of the current state to ``Force`` as a step's assembly does.

        The ungrouped route runs the stress update and the internal-force assembly (with the
        nodal and follower loads), the grouped route its residual assembly. The values
        ``U(0)`` of the displacement constraints are written to ``Displacement`` first, so the
        free neighbours of a displacement prescribed as nonzero feel it from the start. On those
        DOFs ``U(0)`` replaces whatever the state holds, as the first step does with ``U(dt)``.
        Every other DOF keeps its displacement: a velocity-driven one has no prescribed
        displacement, and the first step adds its travel to the accepted value, ``Displacement0``.
        That field is not changed here: the first step takes the whole prescribed increment
        through the constitutive update. ``Displacement`` and the history the update writes are the
        caller's to restore (``_start_acceleration``).
        """
        constraints = self._get_constraints("displacement")
        if constraints is not None:
            constraints.apply_state(self._sim.Displacement, self._sim)
        if self._grouped_step_snapshot is None:
            integrator = getattr(self._mech_op, "integrator", None)
            if callable(getattr(integrator, "law_failure_fields", None)):
                self._start_local_flags = self._reset_explicit_local_flags()
            self._update_stress()
            self._assemble_internal_forces()
        else:
            from tifem.Sim_managers.strategies._explicit_kernels import (
                reset_explicit_trial_flags,
            )

            reset_explicit_trial_flags(self._explicit_material_flags, self._explicit_status)
            self._mech_op.assemble_residual(x=None, state=self._sim, out_r=None)
            self._subtract_explicit_loads()

    def _prepare_grouped_step(self, material_flags: tuple[tuple[int, Any], ...]) -> None:
        """Bind the state and device status shared by all explicit material groups."""
        import taichi as ti

        self._explicit_material_ids, self._explicit_material_flags = zip(
            *material_flags, strict=True
        )
        default_label = getattr(self._mech_op, "explicit_failure_label", "return map failed")
        labels = tuple(getattr(self._mech_op, "explicit_failure_labels", ()) or ())
        # One description per flag; operators that name none report return-map failures.
        if len(labels) != len(self._explicit_material_flags):
            labels = (default_label,) * len(self._explicit_material_flags)
        self._explicit_failure_labels = labels
        self._explicit_status = ti.field(dtype=ti.i32, shape=())
        self._explicit_gp_scalars = tuple(
            field
            for name in (
                "PEEQ",
                "EPrate",
                "El_Temp",
                "Heat_Source",
                "E_int_eos",
                "psi_vol_eos_full",
            )
            if (field := getattr(self._sim, name, None)) is not None
        )
        # The grouped mass assembly already filled the validated nodal mass.
        self._mass_dev = self._sim.Mass
        self._mass_per_dof = False
        self._mass_dev_stale = False

        names, extras = self._device_step_state()
        names += [
            "Stress",
            "Strain",
            "PEEQ",
            "EPrate",
            "El_Temp",
            "Heat_Source",
            "dt_field",
            *getattr(self._mech_op, "explicit_history_names", ()),
        ]
        erosion = getattr(self._mech_op, "erosion", None)
        if erosion is not None:
            self._explicit_gp_scalars += (erosion.state.work, erosion.state.force)
            force = self._sim.Force
            if self._frozen_dev is None:
                self._frozen_dev = ti.Vector.field(force.n, ti.i8, shape=force.shape)
            else:
                self._frozen_dev.fill(0)
            self._frozen_dofs = np.zeros(int(np.prod(force.shape)) * force.n, dtype=bool)
            self._frozen_dev_stale = False
            extras.update(
                erosion_mass=self._sim.Mass,
                erosion_phase_mass=self._sim.Mass_phi,
                erosion_frozen=self._frozen_dev,
            )
        for name in ("displacement", "velocity"):
            constraints = self._get_constraints(name)
            if constraints is None:
                continue
            if not self._constraint_on_device(name):
                raise RuntimeError(f"Grouped explicit {name} constraints must be device-resident")
            self._snapshot_bc_prev(name)
            extras[f"{name}_bc_values"] = constraints.xD
            extras[f"{name}_bc_mask"] = constraints.mask
            extras[f"{name}_bc_previous_values"] = self._bc_prev_dev[name]

        if erosion is not None and self._checkpoint_mgr is not None:
            self._erosion_checkpoint_fields = {
                name: field
                for name, field in extras.items()
                if name.startswith(
                    (
                        "mechanical.erosion_",
                        "displacement_bc_",
                        "velocity_bc_",
                        "bc_updater_values_",
                    )
                )
                or name == "erosion_frozen"
            }
            self._erosion_checkpoint_fields["dt_field"] = self._sim.dt_field

        self._grouped_step_snapshot = _StateSnapshot(
            self._sim, names, extra_fields=extras, device_only=True
        )
        self._grouped_step_snapshot.take()

    def _install_erosion_mirrors(self, lumped, frozen, *, mass_dev_current: bool) -> None:
        """Publish the host mirrors of a mass and frozen-dof mask erosion wrote on the device.

        ``_frozen_dev`` already holds ``frozen`` and, when ``mass_dev_current``, ``_mass_dev``
        holds ``lumped`` (otherwise the corrector uploads it). The velocity and displacement
        constraints of the frozen nodes are removed: applied after the corrector, they would
        move a node that no element holds.
        """
        from tifem.Sim_managers.strategies._explicit_kernels import clear_frozen_constraints

        self.__dict__["_lumped_mass_host"] = lumped
        self.__dict__["_frozen_dofs_host"] = frozen
        self._mass_dev_stale = not mass_dev_current
        self._frozen_dev_stale = False
        for name in ("displacement", "velocity"):
            mask = getattr(self._get_constraints(name), "mask", None)
            if mask is not None:
                clear_frozen_constraints(mask, self._frozen_dev)

    def _erosion_assembly(self):
        """Resolve shared erosion state, or the singleton integrator."""
        erosion = getattr(self._mech_op, "erosion", None)
        if erosion is None:
            erosion = getattr(self._mech_op, "integrator", None)
        return erosion

    def _checkpoint_load(self) -> tuple[int, float, float] | None:
        result = super()._checkpoint_load()
        if result is not None:
            if self.parallel_run is not None and self._cfl_h0 is not None:
                # What the end of the last step gave the check of the deformed mesh.
                self.parallel_run.next_length = self._current_dilatational_length()
            if self._checkpoint_mgr.solver_settings_changed:
                self._keep_stricter_step(result)
            self._after_checkpoint_load(result)
        return result

    def _current_dilatational_length(self) -> float | None:
        """``_min_current_dilatational_length`` of the deformed mesh, over all ranks (collective);
        infinite there without a valid length."""
        h = self._min_current_dilatational_length(self._sim, displaced=True)
        if self.parallel_run is not None:
            h = self.parallel_run.reduce("min", math.inf if h is None else h)
        return h

    def _keep_stricter_step(self, restored: tuple[int, float, float]) -> None:
        """Lower the restored ``_dt_base`` to what the changed ``solver`` settings allow;
        ``restored`` is the ``(step, time, dt)`` of the checkpoint.

        The bounds are the start step of this run (a numeric ``solver.time.dt``, ``cfl_factor``)
        and, on the total-Lagrangian route, the limit of the restored mesh. A looser setting never
        raises the step: the checkpoint's run may have lowered it for a distorted element. With
        unchanged settings the caller leaves the step as restored, since between two rescales it
        may lie above the limit of the mesh (``_courant_max``). A limit of the mesh below the dt
        floor raises ``ExplicitDtCollapse``, as it does in a rescale, also where the restored
        step is within that limit: the floor (``min_dt_ratio``) may be what changed.
        """
        allowed = self._dt_initial
        if self._cfl_h0 is not None:
            h = self._current_dilatational_length()
            if h is not None and math.isfinite(h) and h > 0.0:
                limit = self._deformed_cfl_limits(h).dt_limit
                # The message names the step and time, which the run loop sets only later.
                self._step_count, self._time = restored[0] + 1, restored[1]
                self._check_dt_floor(limit, lambda: self._deformed_cfl_source(h), bound="P-wave")
                allowed = min(allowed, limit)
        if allowed < self._dt_base:
            logger.warning(
                "The current solver settings (solver.time.dt, cfl_factor) allow dt=%.6e; the "
                "restart lowers the checkpoint's dt=%.6e to it",
                allowed,
                self._dt_base,
            )
            self._dt_base = float(allowed)

    def _after_checkpoint_load(self, result: tuple[int, float, float]) -> None:
        """Rebuild the derived state a checkpoint does not hold; ``result`` is ``(step, time, dt)``.

        Called after the fields and controls are restored, also by an owner that restores the
        checkpoint itself and drives this strategy step by step (the thermo-mechanical
        stagger). The prescribed values the next step's BC rates difference are evaluated again
        (see lesson L20261111-3tkx); grouped erosion restores them from its own checkpoint fields.

        The values are a function of time alone, so evaluating every updater at the checkpoint
        time gives the bits the uninterrupted run held there, whatever the length of the step
        that reached it (a ramp window, an event landing, a retried step). An ``after_ramp:
        release`` updater past its release time releases again here, which zeroes the same
        mask entries and sets its latch.
        """
        if getattr(self._mech_op, "erosion", None) is not None:
            return
        _, time, dt = result
        self.dt = dt
        self._update_bcs(time - dt)
        self._update_bcs(time)

    def _law_route(self) -> bool:
        """True when the mechanical integrator runs a Law card (``commit_law_state`` on its
        class, which a test double does not have)."""
        integrator = getattr(getattr(self, "_mech_op", None), "integrator", None)
        return callable(getattr(type(integrator), "commit_law_state", None))

    def _takes_fixed_steps(self) -> bool:
        """The CFL limit sizes each step, and the step lands on the end time by itself."""
        return False

    def _run_step_limit(self) -> int | None:
        """``solver.time.n_steps``, else ``None``: the run ends at the end time.

        The explicit dt is the CFL limit (a numeric ``solver.time.dt`` only caps it), shrinks
        with the deformed mesh, ramp windows and grouped retries, and the last step is clipped
        to land on the end time, so ``total / dt`` is no step count.
        """
        return self.config.solver.time.n_steps

    def _run_ends(self, step: int, n_steps: int | None, total_time: float) -> bool:
        """Also at the end time while steps of ``n_steps`` are left: the CFL limit sizes the
        steps, so the run may be there before the budget is used up."""
        return super()._run_ends(step, n_steps, total_time) or self._time >= total_time

    def _step_number(self) -> int:
        """The number of the step under way, counted from 1.

        ``execute`` counts a step before it advances it; a direct first ``_step()`` leaves 0.
        """
        return max(self._step_count, 1)

    def _advance_execution_step(self, step: int) -> StepResult:
        if self.parallel_run is None:
            return super()._advance_execution_step(step)
        with self.parallel_run.step():
            return super()._advance_execution_step(step)

    def _finish_execution_step(self) -> None:
        if self.parallel_run is not None:
            refresh = (
                self._cfl_h0 is not None and (self._step_count + 1) % _CFL_REFRESH_INTERVAL == 0
            )
            self.parallel_run.finish_step(self, refresh)

    def _step(self) -> StepResult:
        """Advance central difference, with transactional retry for grouped material trials."""
        snapshot = self._grouped_step_snapshot
        if snapshot is None:
            self.dt = self._resolve_explicit_dt(self._time)
            if self._step_count % _CFL_REFRESH_INTERVAL == 0:
                # Reads nothing where the CFL refresh of this step has looked at the flags.
                self._check_steps()
            cutback = self._law_retry_policy()
            if cutback is None:
                result = self._advance_explicit_trial()
            else:
                result = self._advance_law_step(cutback)
            self._swap_state()
            return result

        from tifem.Sim_managers.strategies._explicit_kernels import reset_explicit_trial_flags

        snapshot.take()
        accepted_dt, accepted_landing = self._dt, self._landing
        cutback = self.config.solver.time.cutback
        try:
            dt = self._initial_grouped_explicit_dt()
            cuts = 0
            while True:
                self.dt = dt
                reset_explicit_trial_flags(self._explicit_material_flags, self._explicit_status)
                result = self._advance_explicit_trial()
                failure = self._observe_explicit_status()
                if failure is None:
                    self._finalize_explicit_trial(result)
                    return result
                error = (
                    f"Grouped explicit step failed at t={result.time:.6g}, dt={dt:.6g}: {failure}"
                )
                if not cutback.enabled:
                    raise RuntimeError(error)
                retry_dt = dt * cutback.factor
                if (
                    cuts >= cutback.max_cuts
                    or retry_dt < (cutback.dt_min or 0.0)
                    or self._time + retry_dt <= self._time
                ):
                    raise CutbackBudgetExhausted(error)
                snapshot.restore()
                self._restore_explicit_retry_controls()
                self._landing = None
                dt = retry_dt
                cuts += 1
                logger.warning("%s. Restored state and retrying with dt=%.6g", error, dt)
        except Exception:
            snapshot.restore()
            self._dt, self._landing = accepted_dt, accepted_landing
            # The snapshot restored dt_field. Restore its host mirror without another write.
            self._sim._dt_value = accepted_dt
            raise

    def _law_retry_policy(self) -> Any:
        """``solver.time.cutback`` when a Law card's step may be retried, else ``None``.

        Only on the Law route with cut-back enabled, on one process and without a rigid-wall
        contact (whose arming a retry does not undo; the Law route refuses contact anyway).
        """
        if self.parallel_run is not None or not self._law_route():
            return None
        cutback = getattr(getattr(self.config.solver, "time", None), "cutback", None)
        if cutback is None or not cutback.enabled or self._get_contacts():
            return None
        return cutback

    def _advance_law_step(self, cutback: Any) -> StepResult:
        """Advance one step of a Law card, repeating it with a shorter dt while its law asks
        for one.

        An attempt in which every failed point reports status 1 (retry) is rolled back
        (``_roll_back_law_attempt``) and repeated from the same start with ``dt *
        cutback.factor``; the attempt is not committed. Status 2 or 3 at any point stops the
        run as before. More than ``cutback.max_cuts`` cuts, a dt below ``cutback.dt_min``, or
        one that no longer advances the time raises ``CutbackBudgetExhausted``. An accepted
        short step does not land on an event; the next step takes its dt from the CFL limit
        and the events again.

        No field is copied per step: an attempt that fails has only run the boundary update,
        the predictor and the force evaluation, and what they write is either rebuilt from the
        time and the committed values or overwritten by the next attempt before it is read.
        """
        t_start = self._time
        dt = self._dt
        cuts = 0
        while True:
            release = self._release_state(t_start + dt)
            self._law_retry_armed = True
            try:
                return self._advance_explicit_trial()
            except _LawRetry as request:
                failure = str(request)
            finally:
                self._law_retry_armed = False
            retry_dt = dt * cutback.factor
            if (
                cuts >= cutback.max_cuts
                or retry_dt < (cutback.dt_min or 0.0)
                or t_start + retry_dt <= t_start
            ):
                raise CutbackBudgetExhausted(
                    f"{failure}. The step was cut {cuts} time(s) and the next dt "
                    f"{retry_dt:.6g} is beyond the cut-back budget (solver.time.cutback: "
                    f"factor={cutback.factor}, max_cuts={cutback.max_cuts}, "
                    f"dt_min={cutback.dt_min}); the run stops"
                )
            self._roll_back_law_attempt(t_start, release)
            dt = retry_dt
            cuts += 1
            self.dt = dt
            self._landing = None
            logger.warning("%s; the attempt is rolled back and retried with dt=%.6g", failure, dt)

    def _releasing_updaters(self) -> list[Any]:
        """The time-BC updaters with an ``after_ramp: release`` time."""
        return [
            updater
            for updater in getattr(self.components, "time_bcs", ())
            if getattr(updater, "release_at", None) is not None
            and callable(getattr(updater, "snapshot_state", None))
        ]

    def _release_state(self, t_end: float) -> tuple[list[Any], list[Any], list[Any]]:
        """The release latches of the updaters, and a host copy of each constraint mask that
        an attempt ending at ``t_end`` may change (an updater not yet released whose release
        time is before ``t_end``). Only those few steps copy a mask."""
        updaters = self._releasing_updaters()
        latches = [updater.snapshot_state() for updater in updaters]
        masks = {}
        for updater, released in zip(updaters, latches, strict=True):
            mask = updater.constraint.mask
            # One copy per mask, however many updaters share it.
            if not released and updater.release_at < t_end and id(mask) not in masks:
                masks[id(mask)] = (mask, mask.to_numpy())
        return updaters, latches, list(masks.values())

    def _roll_back_law_attempt(self, t_start: float, release: tuple) -> None:
        """Undo what a failed attempt of a Law step changed, before the next attempt.

        The release latches and masks come back from ``release``. Every time-BC updater is
        evaluated again at ``t_start``, which gives the load amplitudes the step started with;
        the prescribed displacements and velocities then take back the values the attempt
        started from, out of the start-of-step buffers its BC update kept (``_update_bcs``).
        Those are the values the step began with also where a constant condition and one that
        varies in time prescribe the same DOF, which evaluating the updaters alone would not
        give: at the start of the run the entry later in the configuration holds the DOF, an
        updater would hand it to the varying one. The next attempt's previous values are taken
        from them. The law's trial state, the point stress and strain and its status fields
        take the committed values. The attempt's displacement is overwritten by the next
        predictor, which reads only ``Displacement0``, the velocity and the acceleration; it
        changed the velocity and acceleration only on velocity-prescribed DOFs, where the next
        attempt writes them again before reading them, and its force is assembled again from
        zero.
        """
        updaters, latches, masks = release
        for updater, released in zip(updaters, latches, strict=True):
            updater.restore_state(released)
        for mask, values in masks:
            mask.from_numpy(values)
        for updater in getattr(self.components, "time_bcs", ()):
            updater(t_start)
        self._restore_start_constraint_values()
        self._mech_op.integrator.sync_trial_from_committed()

    def _restore_start_constraint_values(self) -> None:
        """Write the start-of-step buffers of ``_update_bcs`` back to the displacement and
        velocity constraint values: on the device for Taichi constraints, from the host
        snapshots otherwise."""
        host = {"displacement": self._disp_bc_prev, "velocity": self._vel_bc_prev}
        for name, previous in host.items():
            constraints = self._get_constraints(name)
            if constraints is None or getattr(constraints, "xD", None) is None:
                continue
            if self._constraint_on_device(name):
                constraints.xD.copy_from(self._bc_prev_dev[name])
            elif previous is not None and hasattr(constraints.xD, "from_numpy"):
                constraints.xD.from_numpy(previous)

    def _finalize_explicit_trial(self, result: StepResult) -> None:
        """Archive a grouped attempt after it passes the aggregate validity check."""
        self._swap_state()

    def _initial_grouped_explicit_dt(self) -> float:
        return self._resolve_explicit_dt(self._time)

    def _restore_explicit_retry_controls(self) -> None:
        """Restore any additional host controls before a smaller trial."""

    def _reduce_additional_explicit_status(self, status_field) -> None:
        """Reduce any additional device failures into the common status."""

    def _observe_explicit_status(self) -> str | None:
        """Reduce all material and finite-state failures before the single host read."""
        from tifem.Sim_managers.strategies._explicit_kernels import (
            FAILED_MATERIAL_MASK,
            INVALID_GP_STATE,
            INVALID_NODAL_STATE,
            INVALID_PHASE_STATE,
            reduce_explicit_gp_status,
            reduce_explicit_material_flags,
            reduce_explicit_nodal_status,
        )

        sim = self._sim
        status_field = self._explicit_status
        reduce_explicit_material_flags(self._explicit_material_flags, status_field)
        reduce_explicit_nodal_status(
            sim.Displacement, sim.Velocity, sim.Acceleration, sim.Force, status_field
        )
        reduce_explicit_gp_status(sim.Stress, sim.Strain, self._explicit_gp_scalars, status_field)
        self._reduce_additional_explicit_status(status_field)
        status = int(status_field[None])
        if status == 0:
            return None
        failures = []
        failed_material = status & FAILED_MATERIAL_MASK
        if failed_material:
            material_id = self._explicit_material_ids[failed_material - 1]
            label = self._explicit_failure_labels[failed_material - 1]
            failures.append(f"{label} for material ID {material_id}")
        if status & INVALID_NODAL_STATE:
            failures.append("nonfinite nodal state")
        if status & INVALID_GP_STATE:
            if getattr(self._mech_op, "erosion", None) is not None:
                failures.append("nonfinite integration-point or erosion state")
            else:
                failures.append("nonfinite integration-point state")
        if status & INVALID_PHASE_STATE:
            phase = self.components.fe_operators.get("phase_field")
            if getattr(phase, "partial_support", False):
                failures.append("invalid explicit phase state or inactive support")
            else:
                failures.append("nonfinite explicit phase state")
        return ", ".join(failures)

    def _advance_explicit_trial(self) -> StepResult:
        """Evaluate the shared nodal central-difference step without archiving it."""
        step = self._step_count + 1
        t = self._step_end_time()

        self._update_bcs(t)

        self._advance_nodal_mechanics(t)

        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=True,
            iterations=1,
            residual_norm=0.0,
        )

    def _advance_nodal_mechanics(self, t: float) -> None:
        """Advance the replicated nodal fields from element-local stresses and forces."""
        # The predictor integrates the prescribed motion of the velocity-driven DOFs.
        self._apply_predictor_velocity_bcs()

        # Predictor: u^{n+1} = u^n + dt*v^n + 0.5*dt^2*a^n
        self._update_displacement()

        self._apply_displacement_bcs()
        self._debug_refresh("Displacement")
        if self.parallel_run is not None:
            self.parallel_run.expect_assembly(self._sim.Force)

        if self._grouped_step_snapshot is None:
            local_flags = self._reset_explicit_local_flags()
            self._update_stress()
            self._assemble_internal_forces()
            self._raise_on_kinematic_failure(t)
            self._raise_on_local_failure(t, local_flags)
        else:
            self._mech_op.assemble_residual(x=None, state=self._sim, out_r=None)
            self._subtract_explicit_loads()

        if self.parallel_run is not None:
            self.parallel_run.assemble(self._sim.Force)
        self._update_acceleration_velocity()

        self._apply_velocity_bcs()
        self._debug_refresh("Acceleration", "Velocity")

    def _compute_lumped_mass(self) -> None:
        """Cache the operator's lumped mass after validating it (no unit-mass fallback)."""
        compute_mass = getattr(self._mech_op, "compute_lumped_mass", None)
        if not callable(compute_mass):
            raise RuntimeError(
                "ExplicitDynamicStrategy.initialize: the mechanical operator must "
                "implement compute_lumped_mass() before explicit stepping. "
                "Refusing to substitute unit mass."
            )

        mass = compute_mass()
        if mass is None:
            raise RuntimeError(
                "ExplicitDynamicStrategy.initialize: operator.compute_lumped_mass() "
                "returned None; refusing to step with no physical mass."
            )
        mass = np.asarray(mass, dtype=np.float64).reshape(-1)
        if mass.size == 0:
            raise RuntimeError(
                "ExplicitDynamicStrategy.initialize: operator.compute_lumped_mass() "
                "returned an empty mass vector."
            )
        if not np.all(np.isfinite(mass)):
            raise RuntimeError(
                "ExplicitDynamicStrategy.initialize: operator.compute_lumped_mass() "
                "returned non-finite mass values."
            )
        if not np.all(mass > 0.0):
            raise RuntimeError(
                "ExplicitDynamicStrategy.initialize: operator.compute_lumped_mass() "
                "returned non-positive mass values."
            )

        displacement = getattr(self._sim, "Displacement", None)
        if displacement is not None and hasattr(displacement, "to_numpy"):
            expected_size = int(np.asarray(displacement.to_numpy()).size)
            if mass.size != expected_size:
                raise RuntimeError(
                    "ExplicitDynamicStrategy.initialize: operator.compute_lumped_mass() "
                    f"returned {mass.size} entries, expected {expected_size} displacement DOFs."
                )
        self._lumped_mass = mass

    def _assert_lumped_mass_is_positive(self) -> None:
        """Reject an assembled ``sim.Mass`` that is not finite and strictly positive.

        See lesson L131.
        """
        sim = self._sim
        mass_field = getattr(sim, "Mass", None)
        if mass_field is None or not hasattr(mass_field, "to_numpy"):
            raise RuntimeError(
                "ExplicitDynamicStrategy.initialize: no assembled sim.Mass field is "
                "available after operator.compute_lumped_mass()."
            )
        mass = np.asarray(mass_field.to_numpy(), dtype=np.float64).reshape(-1)
        if mass.size == 0:
            raise RuntimeError(
                "ExplicitDynamicStrategy.initialize: assembled sim.Mass is empty after "
                "operator.compute_lumped_mass()."
            )

        # Check finiteness first: ``inf > 0`` would pass the positivity test.
        n_nan = int(np.count_nonzero(~np.isfinite(mass)))
        if not n_nan and np.all(mass > 0.0):
            return

        offenders = []
        rho_by_mat = getattr(sim, "rho_by_mat", None)
        rho_host = (
            np.asarray(rho_by_mat.to_numpy(), dtype=np.float64).reshape(-1)
            if rho_by_mat is not None and hasattr(rho_by_mat, "to_numpy")
            else None
        )
        for idx, mat_cfg in enumerate(getattr(self.config, "materials", []) or []):
            rho = None
            if rho_host is not None and idx < rho_host.size:
                rho = float(rho_host[idx])
            else:
                rho = getattr(getattr(mat_cfg, "Physical", None), "rho", None)
                if rho is not None:
                    rho = float(rho)
            if rho is None or rho <= 0.0:
                offenders.append(
                    f"materials[{idx}] (id={getattr(mat_cfg, 'id', '?')}, "
                    f"type={getattr(mat_cfg, 'type', '?')}, Physical.rho={rho!r})"
                )

        n_nonpos = int(np.count_nonzero(mass <= 0.0))

        if n_nan:
            raise RuntimeError(
                "ExplicitDynamicStrategy.initialize: the assembled lumped mass is "
                f"malformed — {n_nan} non-finite and {n_nonpos} non-positive of "
                f"{mass.size} nodes. "
                + (
                    "Material(s) with no usable Physical.rho: " + "; ".join(offenders) + ". "
                    if offenders
                    else "Every configured material carries a usable density, so "
                    "the fault is in the mass assembly itself, not the material card. "
                )
                + "Refusing to start rather than integrate meaningless dynamics."
            )

        if np.all(mass == 0.0):
            raise RuntimeError(
                "ExplicitDynamicStrategy.initialize: the assembled lumped mass is "
                f"uniformly zero ({mass.size} nodes) after operator assembly. This is "
                "a mass assembly/contract failure, not a permissible fallback. "
                + (
                    "Material(s) with no usable Physical.rho: " + "; ".join(offenders) + ". "
                    if offenders
                    else "Every configured material carries a usable Physical.rho, so "
                    "the operator or integrator failed to assemble mass. "
                )
                + "Refusing to start rather than integrate meaningless dynamics."
            )

        description = "uniformly negative" if np.all(mass < 0.0) else "non-positive"

        raise RuntimeError(
            "ExplicitDynamicStrategy.initialize: the assembled lumped mass is "
            f"malformed ({description}; {n_nonpos} of {mass.size} nodes are <= 0). "
            "The explicit corrector must not run on a floored mass. "
            + (
                "Material(s) with no usable Physical.rho: " + "; ".join(offenders) + ". "
                if offenders
                else "Every configured material carries a usable Physical.rho, so "
                "the fault is in mass assembly. "
            )
            + "Refusing to start rather than integrate meaningless dynamics."
        )

    def _compute_cfl_dt(self) -> float:
        """Return ``cfl_factor * h_min / c_max`` with ``c_max = sqrt((lambda + 2 mu) / rho)``.

        Evaluated from pristine properties on the reference mesh (damage only lowers the wave
        speed); on the total-Lagrangian route ``_refresh_deformed_cfl`` rescales it by the
        deformed element length. On HEX20 and TET10 meshes ``h_min`` is scaled by
        ``_mech_cfl_length_factor`` (0.45 each): the corner-to-midside length alone
        overestimates the stable step of the HRZ-lumped quadratic elements. ``initialize`` lowers
        the result where the mesh is not stable at it (``_compute_stable_courant``). A configured
        ``solver.time.dt`` is capped by this value, so every explicit run needs it;
        ``_max_material_wave_speed`` raises when a material gives no wave speed.
        """
        sim = self._sim

        if hasattr(sim, "compute_dt_CFL"):
            return float(sim.compute_dt_CFL())

        c_max = self._max_material_wave_speed()

        # True minimum edge, so cfl_factor is a real safety fraction; see
        # lesson L036.
        h_min = self._estimate_min_element_length(sim)
        if h_min is None or h_min <= 0.0:
            h_min = float(getattr(sim, "h_min", 0.001))
            logger.warning(
                "CFL: could not derive an element characteristic length from "
                "mesh geometry; falling back to h_min=%.3e m. The explicit "
                "time step may be inaccurate for this mesh.",
                h_min,
            )

        h_min *= _mech_cfl_length_factor(_element_nverts(sim))
        return self._cfl_factor * h_min / c_max

    def _compute_stable_courant(self, dt_mech: float) -> float:
        """Largest stable Courant number ``dt c / h`` of the start mesh, or ``inf`` if not measured.

        ``_remeasure_stable_courant`` repeats the measurement on the deformed mesh.

        ``dt_mech`` is the step at ``cfl_factor`` (``_compute_cfl_dt``), which fixes ``h / c``.
        The value is ``2 / omega_max`` over ``h / c``, with the upper bound of ``omega_max`` from
        ``_stable_courant.assembled_eigenvalue_bound``. Element erosion can separate elements
        that the start mesh holds together, so with erosion it is capped at the value of one free
        element (``_free_element_courant``), which also replaces an estimate that cannot be made
        (moduli that cannot be read, no device memory). Not measured, because another bound applies: a step the sim provides,
        a fixed ``sim.h_min``, and hourglass control, whose element frequency bound is already a
        bound of the assembled system. A sim without Taichi fields (test doubles) is skipped.
        """
        from tifem.Sim_managers.strategies._initial_state import _is_taichi_field

        sim = self._sim
        self._stable_courant_products = 0
        fields = [getattr(sim, name, None) for name in ("position", "ICON", "Mass", "Force")]
        h_fixed = getattr(sim, "h_min", None)
        if (
            hasattr(sim, "compute_dt_CFL")
            or (isinstance(h_fixed, (int, float)) and h_fixed > 0.0)
            or not all(_is_taichi_field(field) for field in fields)
        ):
            return math.inf
        integrator = self._erosion_assembly()
        if getattr(integrator, "_hourglass_control", False) is True:
            return math.inf

        unit = dt_mech / self._cfl_factor
        self._start_card_moduli = tables = self._pristine_card_moduli()
        value = self._assembled_courant(unit)
        if value is None:
            single = self._free_element_courant(unit, tables)
            logger.warning(
                "ExplicitDynamicStrategy: the largest frequency of the mesh could not be "
                "estimated; the P-wave step uses the limit of a single free element "
                "(Courant number %.3f), which is lower than most meshes need.",
                single,
            )
            return single
        if getattr(integrator, "_erosion", False) is True:
            value = min(value, self._free_element_courant(unit, tables))
        return value

    def _assembled_courant(self, unit: float, *, displaced: bool = False) -> float | None:
        """Stable Courant number of the assembled mesh, rounded down; ``unit`` is ``h / c`` [s].

        ``displaced``: of the deformed mesh, with work vectors that stay allocated. ``None`` when
        a card's moduli cannot be read, there is no room for the vectors, or no finite value
        comes out.
        """
        from tifem.Sim_managers.strategies import _stable_courant as courant

        sim, tables = self._sim, self._start_card_moduli
        # One table: every card's moduli are known. Two: their extremes, for the elements only.
        readable = tables is not None and len(tables) == 1
        if self.parallel_run is not None:
            readable = self.parallel_run.reduce("min", float(readable)) > 0.0
        if not readable:
            return None
        if displaced and self._lanczos_vectors is None:
            nnodes = int(sim.position.shape[0])
            self._lanczos_vectors = courant.LanczosVectors.allocate(nnodes, self.parallel_run)
            if self._lanczos_vectors is None:
                return None
        estimate = courant.assembled_eigenvalue_bound(
            sim,
            tables[0],
            self.parallel_run,
            displacement=sim.Displacement if displaced else None,
            vectors=self._lanczos_vectors if displaced else None,
        )
        if estimate is None:
            return None
        bound, products = estimate
        self._stable_courant_products += products
        if not (math.isfinite(bound) and bound > 0.0):
            return None
        return courant.round_down(2.0 / math.sqrt(bound) / unit)

    def _erosion_latch(self) -> tuple[Any, bool]:
        """``(eroded, pressure_only)`` for the device kernels; ``(None, False)`` without erosion."""
        integrator = self._erosion_assembly()
        if getattr(integrator, "_erosion", False) is not True:
            return None, False
        return integrator.eroded, bool(getattr(integrator, "_ero_pressure_only", False))

    def _free_element_courant(
        self, unit: float, tables: list[np.ndarray] | None, *, displaced: bool = False
    ) -> float:
        """Stable Courant number of single free elements; ``unit`` is ``h / c`` [s].

        The smaller of two values: the worst element in its own shape on the start mesh, or with
        ``displaced`` the worst live one on the deformed mesh (``element_eigenvalue_bound``), and
        the cube (``element_courant``), into which bricks of other proportions may deform. Without
        ``tables`` only the second is left, which is no bound for sheared elements.
        """
        from tifem.Sim_managers.strategies import _stable_courant as courant

        poisson = 0.5
        if tables is not None and len(tables) == 1:
            lame, mu = tables[0][:, 0], tables[0][:, 1]
            owned = lame + mu > 0.0
            # nu = lame / (2 (lame + mu)); the value of the cube falls with it.
            ratios = lame[owned] / (2.0 * (lame[owned] + mu[owned]))
            poisson = float(ratios.max(initial=0.0))
        measured = tables is not None
        if self.parallel_run is not None:
            poisson = self.parallel_run.reduce("max", poisson)
            measured = self.parallel_run.reduce("min", float(measured)) > 0.0
        value = courant.element_courant(_element_nverts(self._sim), poisson)
        if not measured:
            return value
        deformed = {}
        if displaced:
            eroded, pressure_only = self._erosion_latch()
            deformed = {
                "displacement": self._sim.Displacement,
                "eroded": eroded,
                "pressure_only": pressure_only,
            }
        bound = courant.element_eigenvalue_bound(self._sim, tables, self.parallel_run, **deformed)
        return min(value, 2.0 / math.sqrt(bound) / unit)

    def _pristine_card_moduli(self) -> list[np.ndarray] | None:
        """``(lame, mu, rho)`` of every material card that owns elements, zero for the others.

        One table when all moduli are known. When a card gives a wave speed but no moduli, two
        tables with the extremes of its Poisson ratio (``poisson_ends``). ``None`` when a card
        gives no wave speed or density, or the sim has no element or material tables.
        ``rho`` is the density of the lumped mass, ``rho_by_mat``.
        """
        from tifem.Sim_managers.strategies import _stable_courant as courant

        sim = self._sim
        cards = list(getattr(self.config, "materials", None) or [])
        domains = getattr(getattr(sim, "domain_manager", None), "domains", None)
        densities = getattr(sim, "rho_by_mat", None)
        if (
            not isinstance(domains, (list, tuple))
            or not cards
            or densities is None
            or getattr(sim, "mat_id_ti", None) is None
            or getattr(sim, "element", None) is None
        ):
            return None
        densities = np.asarray(densities.to_numpy(), dtype=np.float64)
        low, high = np.zeros((len(cards), 3)), np.zeros((len(cards), 3))
        known = True
        for index in sorted({domain.mat for domain in domains if domain.nelem > 0}):
            card = cards[index]
            material = self.components.materials.get(card.id)
            rho = getattr(getattr(card, "Physical", None), "rho", None)
            rho = None if rho is None else float(rho)
            speed = self._eos_wave_speed(
                material, self._estimate_material_wave_speed(material, physical_rho=rho)
            )
            density = float(densities[index])
            if speed is None or not density > 0.0:
                return None
            moduli = courant.pristine_isotropic_moduli(material, rho, speed)
            known = known and moduli is not None
            ends = courant.poisson_ends(density * speed**2) if moduli is None else (moduli, moduli)
            low[index] = (*ends[0], density)
            high[index] = (*ends[1], density)
        return [low] if known else [low, high]

    def _roller_frequency_sq(self) -> float:
        """``omega_c^2 = max_i sum_r k_i,r / m_i`` of the roller penalty (0 without rollers)."""
        from tifem.Sim_managers.strategies._path_following import find_rollers

        rollers = find_rollers(getattr(self._mech_op, "bc_context", None))
        if rollers is None:
            return 0.0
        if getattr(self._erosion_assembly(), "_erosion", False) is True:
            # The bound uses the start masses; erosion would replace them during the run.
            raise NotImplementedError("contact.rollers does not run with element erosion")
        return float(rollers.contact_frequency_sq(self._sim.Mass.to_numpy()))

    def _mark_rollers_stale(self) -> None:
        """Block the roller reactions until the next force assembly (no-op without rollers)."""
        from tifem.Sim_managers.strategies._path_following import find_rollers

        rollers = find_rollers(getattr(self._mech_op, "bc_context", None))
        if rollers is not None:
            rollers.mark_stale()

    def _roller_history_every(self) -> int:
        """``contact.history_every``: explicit steps are many and cheap, so the roller history
        samples them (the first and last step are always written)."""
        from tifem.Sim_managers.strategies._roller_history import DEFAULT_EXPLICIT_EVERY

        contact = getattr(self._config, "contact", None)
        return int(getattr(contact, "history_every", DEFAULT_EXPLICIT_EVERY))

    def _with_contact_stiffness(self, dt_mech: float) -> float:
        """Lower a mechanical limit for the roller penalty springs.

        With the unfactored bulk step ``dt_b = dt_mech / C`` (``C`` = ``_mech_courant``) and
        ``omega_max^2 <= omega_b^2 + omega_c^2`` (Weyl), the stable step is
        ``dt_b / sqrt(1 + (omega_c dt_b / 2)^2)`` for ``dt_b = 2 / omega_b``; the Courant number
        is applied again after. On a mesh stable only up to ``r < 1`` the bulk limit
        ``2 / omega_b`` is ``r dt_b``; ``C`` stays below ``r``, and the larger ``dt_b`` under the
        root only lowers the result.
        """
        omega_sq = self.__dict__.get("_roller_omega_sq", 0.0)
        if not omega_sq:
            return dt_mech
        courant = self._mech_courant
        dt_b = dt_mech / courant
        return courant * dt_b / math.sqrt(1.0 + 0.25 * omega_sq * dt_b * dt_b)

    def _compute_hourglass_dt(self) -> float | None:
        """``cfl_factor * 2 / omega_max`` of the stabilised elements, or ``None`` without hourglass control."""
        integrator = getattr(self._mech_op, "integrator", None)
        if getattr(integrator, "_hourglass_control", False) is not True:
            return None
        omega_sq = getattr(integrator, "hourglass_omega_max_sq", None)
        if not isinstance(omega_sq, float) or not math.isfinite(omega_sq) or omega_sq <= 0.0:
            raise RuntimeError(
                "ExplicitDynamicStrategy: hourglass control is enabled but its element "
                f"frequency bound is invalid (omega_max^2 = {omega_sq!r})."
            )
        if self.parallel_run is not None:
            omega_sq = self.parallel_run.reduce("max", omega_sq)
        return self._cfl_factor * 2.0 / math.sqrt(omega_sq)

    def _get_damage_viscosity(self) -> float | None:
        """Return ``physics.damage.pf_viscosity`` (eta_t), or ``None`` if absent, disabled or <= 0."""
        physics = getattr(self.config, "physics", None)
        damage = getattr(physics, "damage", None) if physics is not None else None
        if damage is None:
            return None
        if getattr(damage, "enabled", True) is False:
            return None
        eta = getattr(damage, "pf_viscosity", None)
        if eta is None:
            return None
        eta = float(eta)
        if eta <= 0.0:
            return None
        return eta

    def _get_pf_length_scale(self) -> float | None:
        """Return the smallest spall PF length scale ``b_t`` [m] over all materials.

        Read from ``PF_model.params.ell`` (or ``.b`` for Zhang spall PF-CZM); coupled
        params use the ``spall`` sub-section. The legacy route selects the minimum;
        grouped forward Euler supplies the largest bound length for the shared channel.
        """
        materials = getattr(self.config, "materials", None)
        if not materials:
            return None

        b_min: float | None = None
        for mat in materials:
            pf_model = getattr(mat, "PF_model", None)
            if pf_model is None:
                continue
            params = getattr(pf_model, "params", None)
            if params is None:
                continue

            pf_params = getattr(params, "spall", params)

            b = getattr(pf_params, "ell", None)
            if b is None:
                b = getattr(pf_params, "b", None)
            if b is None:
                continue
            b = float(b)
            if b <= 0.0:
                continue
            b_min = b if b_min is None else min(b_min, b)

        return b_min

    def _compute_damage_cfl_dt(self) -> float | None:
        """Return the viscous-damage forward-Euler limit, or ``None`` if an input is missing.

        ``dt_damage = cfl_factor * eta_t * h_min^2 / (C * 2 * b_t^2)``, eta_t the
        spall PF viscosity [time], b_t the spall PF length scale, h_min the
        smallest element edge, C = ``_damage_cfl_constant(nverts)`` per element type.

        Raises:
            ValueError: the limit is non-finite or <= 0 (pf_viscosity units violated).
        """
        # INVARIANT(units): pf_viscosity is TIME-dimensioned (c_alpha b / G-scaled eta).
        eta_t = self._get_damage_viscosity()
        if eta_t is None:
            return None

        b_t = self._get_pf_length_scale()
        if b_t is None or b_t <= 0.0:
            return None

        sim = self._sim
        h_min = self._estimate_min_element_length(sim)
        if h_min is None or h_min <= 0.0:
            h_min = float(getattr(sim, "h_min", 0.0))
        if h_min <= 0.0:
            return None

        c_damage = _damage_cfl_constant(_element_nverts(sim))
        dt_damage = self._cfl_factor * eta_t * h_min * h_min / (c_damage * 2.0 * b_t * b_t)

        if not math.isfinite(dt_damage) or dt_damage <= 0.0:
            raise ValueError(
                "viscous-damage CFL produced a non-finite or non-positive "
                f"dt_damage={dt_damage!r} (eta_t={eta_t!r}, b_t={b_t!r}, "
                f"h_min={h_min!r}). This indicates a violated pf_viscosity "
                "units contract: pf_viscosity must be the time-dimensioned, "
                "cα·b/G-scaled η̄ so that [eta_t*h^2/b^2]=time."
            )
        return dt_damage

    def _base_step_damage_cfl_dt(self) -> float | None:
        """The damage diffusion limit that caps the base step ``_dt_base``, or ``None``.

        The spall diffusion limit ``_compute_damage_cfl_dt`` by default. A strategy that
        advances the damage in its own sub-sweeps returns ``None``, so the base step, its
        deformed-mesh rescale and the dt floor follow the mechanical limits alone.
        """
        return self._compute_damage_cfl_dt()

    def _start_deformed_cfl(self, dt_mech: float, dt_damage: float | None) -> None:
        """Record the reference CFL limits and length for ``_refresh_deformed_cfl`` (TL only).

        Off (``_cfl_h0 = None``) for other formulations, a fixed ``sim.h_min``, a sim-provided
        ``compute_dt_CFL``, a sim without ``position`` / ``Displacement`` or an element type
        without a dilatational length.
        """
        self._cfl_h0 = None
        self._cfl_last = None
        self._cfl_dt_mech0 = float(dt_mech)
        self._cfl_start_courant = self._mech_courant
        self._cfl_dt_damage0 = None if dt_damage is None else float(dt_damage)
        sim = self._sim
        mechanics = getattr(getattr(self.config, "physics", None), "mechanics", None)
        if getattr(mechanics, "formulation", None) != "total_lagrangian":
            return
        h_fixed = getattr(sim, "h_min", None)
        if isinstance(h_fixed, (int, float)) and h_fixed > 0.0:
            return
        if hasattr(sim, "compute_dt_CFL"):
            return
        if not hasattr(getattr(sim, "Displacement", None), "to_numpy"):
            return
        if not hasattr(getattr(sim, "position", None), "to_numpy"):
            return
        h0 = self._min_current_dilatational_length(sim, displaced=False)
        if self.parallel_run is not None:
            h0 = self.parallel_run.reduce("min", h0 if h0 is not None else math.inf)
            if not math.isfinite(h0):
                h0 = None
        if h0 is not None and h0 > 0.0:
            self._cfl_h0 = float(h0)
            self._start_stable_courant = self._shape_courant = self._stable_courant
            self._shape_length = self._cfl_h0
            self._shape_reference = None

    def _min_current_dilatational_length(self, sim: Any, *, displaced: bool) -> float | None:
        """``_min_dilatational_length`` at ``position`` (+ ``Displacement`` when ``displaced``).

        On f64 Taichi fields one device reduction (``min_dilatational_length_kernel``) returns
        the scalar: the numpy form reads the nodal arrays and the connectivity back and costs
        ~3.4 us per element on one core, ~10 s per refresh on the 2.95 M-element fem/26 shell,
        which left the GPU idle most of the run. Anything else (numpy test doubles,
        f32 runs, other connectivities) takes the numpy form. The reference length ``h0``, the
        periodic refresh and the regrow after a collapse erosion all read this one function.
        """
        position = getattr(sim, "position", None)
        u_field = getattr(sim, "Displacement", None) if displaced else position
        icon = getattr(sim, "ICON", None)
        h = self._device_min_dilatational_length(position, u_field, icon, displaced)
        if h is not NotImplemented:
            return h
        X = np.asarray(position.to_numpy(), dtype=float)
        if displaced:
            u = np.asarray(u_field.to_numpy(), dtype=float)
            X = X + u.reshape(X.shape)
        return self._min_dilatational_length(sim, X)

    def _device_min_dilatational_length(
        self, position: Any, u_field: Any, icon: Any, displaced: bool
    ) -> Any:
        """The device minimum, ``None`` when no element has a valid length, or
        ``NotImplemented`` when the fields are not f64 / i32 Taichi fields of a known element."""
        import taichi as ti

        from tifem.Sim_managers.strategies.base import is_device_field

        if not (_is_f64_field(position, u_field) and is_device_field(icon)):
            return NotImplemented
        if icon.dtype != ti.i32 or len(icon.shape) != 2 or icon.shape[1] not in (4, 8, 10, 20):
            return NotImplemented
        if getattr(position, "n", None) != 3 or getattr(u_field, "n", None) != 3:
            return NotImplemented
        integrator = self._erosion_assembly()
        eroded = None
        if getattr(integrator, "_erosion", False) is True:
            eroded = getattr(integrator, "eroded", None)
            if not is_device_field(eroded):
                return NotImplemented
        from tifem.Sim_managers.strategies._cfl_kernels import min_dilatational_length_kernel

        h = float(
            min_dilatational_length_kernel(
                position,
                u_field,
                icon,
                icon if eroded is None else eroded,
                bool(displaced),
                eroded is not None,
                bool(getattr(integrator, "_ero_pressure_only", False)),
                self._failed_return_flags(),
            )
        )
        if h < 0.0:
            self._check_steps()
        else:
            self._mark_steps_checked()
        # With no live element the reduction returns its identity, which Taichi gives as the
        # largest f64 rather than inf; both mean "no length", as in the numpy form.
        return h if math.isfinite(h) and 0.0 < h < sys.float_info.max else None

    def _min_dilatational_length(self, sim: Any, X: np.ndarray) -> float | None:
        """Smallest ``_characteristic_lengths`` (``V / A_max``) of the live elements at ``X``.

        The deformed-mesh rescale reads this length rather than the shortest node distance: a
        sheared or hourglass-distorted element shortens an edge without raising its highest
        frequency much, while a flattened one loses height, which ``V / A_max`` measures.
        """
        icon = getattr(sim, "ICON", None)
        if not hasattr(icon, "to_numpy"):
            return None
        conn = np.asarray(icon.to_numpy())
        integrator = self._erosion_assembly()
        if getattr(integrator, "_erosion", False) is True and conn.ndim == 2:
            conn = conn[~np.asarray(integrator.erosion_deleted_mask())]
        if conn.ndim != 2 or conn.shape[0] == 0:
            return None
        lengths = _characteristic_lengths(np.asarray(X, dtype=float), conn)
        lengths = lengths[np.isfinite(lengths) & (lengths > 0.0)]
        return float(lengths.min()) if lengths.size else None

    def _deformed_cfl_limits(self, h: float) -> DeformedCflLimits:
        """The deformed-mesh limits at the smallest current dilatational length ``h``.

        Only the P-wave limit scales with ``h / h0``, and with the Courant number of the step
        once a measurement on the deformed mesh has changed that. The viscous-damage diffusion
        operator ``M^-1 K`` is assembled from the reference positions, gradients and volumes
        (``PF_R`` reads ``get_el_pos`` and ``Vol0``; the lumped damage mass is filled on the
        reference mesh), so its largest eigenvalue, and the forward-Euler limit it sets, do not
        change when the mesh deforms. See lesson L20261119-0mzm.
        """
        ratio = h / self._cfl_h0
        courant = self._mech_courant
        change = courant / (self._cfl_start_courant or courant)
        dt_mech = self._with_contact_stiffness(self._cfl_dt_mech0 * ratio * change)
        dt_diffusion = self._cfl_dt_damage0
        dt_limit = dt_mech if dt_diffusion is None else min(dt_mech, dt_diffusion)
        return DeformedCflLimits(ratio, dt_mech, dt_diffusion, dt_limit)

    def _refresh_deformed_cfl(self) -> None:
        """Drop ``_dt_base`` to the CFL limit of the deformed mesh before it turns unstable.

        The P-wave limit scales with the smallest element length ``h``, so it is rescaled by
        ``h / h0``, ``h`` the smallest ``_min_dilatational_length`` on the current positions
        ``X + u``; the viscous-damage limit stays at its reference value
        (``_deformed_cfl_limits``). A large compression (the first element layer on the axis
        of a Taylor rod reaches ``h / h0 ~ 0.3`` by 19 us) otherwise leaves the reference-mesh
        dt above the stability limit and the explicit update diverges. Checked every
        ``_CFL_REFRESH_INTERVAL`` steps; dt only shrinks, and only once the running dt reaches
        ``_courant_max`` of the stability length (the limit over ``_mech_courant``). A limit below
        the dt floor raises ``ExplicitDtCollapse`` (``_check_dt_floor``); ``_regrow_deformed_cfl``
        raises dt again once the element that set it is eroded. The last check's limits are kept
        in ``_cfl_last`` for the progress diagnostics. ``h`` does not see that a mesh loses
        stability as its elements change shape: ``_follow_element_shape`` then lowers
        ``_mech_courant`` and ``_courant_max``, and dt is checked against them at once.
        See lessons L20261107-vzjs, L20261108-ywf2 and L20261119-0mzm.
        """
        h0 = self.__dict__.get("_cfl_h0")
        if h0 is None:
            return
        step = int(getattr(self, "_step_count", 0) or 0)
        if step % _CFL_REFRESH_INTERVAL != 0:
            return
        if self.parallel_run is None:
            h = self._min_current_dilatational_length(self._sim, displaced=True)
        else:
            h = self.parallel_run.next_length
            if h is None or not math.isfinite(h):
                return
        if h is None or h <= 0.0:
            return
        self._cut_to_deformed_cfl(h, step)
        if self._follow_element_shape(h, step):
            self._cut_to_deformed_cfl(h, step)

    def _cut_to_deformed_cfl(self, h: float, step: int) -> None:
        """Cut ``_dt_base`` to the limit at element length ``h`` once it is above ``_courant_max``."""
        limits = self._deformed_cfl_limits(h)
        self._cfl_last = limits
        dt_limit = limits.dt_limit
        if self._dt_base * self._mech_courant > self._courant_max * dt_limit:
            self._check_dt_floor(dt_limit, lambda: self._deformed_cfl_source(h), bound="P-wave")
            logger.info(
                "ExplicitDynamicStrategy: deformed-mesh CFL at step %d (h_min/h0 = %.3f): "
                "dt %.6e -> %.6e",
                step,
                limits.ratio,
                self._dt_base,
                dt_limit,
            )
            self._dt_base = float(dt_limit)

    def _follow_element_shape(self, h: float, step: int) -> bool:
        """Measure the stable Courant number again when the element shapes no longer vouch for it.

        ``change`` (``shape_change_kernel``) is 1 when the mesh has the shape it had at the last
        measurement, and the stable Courant number ``r`` has since fallen by less than that
        factor. This is exact for a free element with one Gauss point, where the frequencies grow
        with each stretch of the gradients; on assembled HEX8 meshes a search for the steepest
        fall found ``change^0.9``. The running Courant number therefore lies below the current
        ``r`` while ``change`` times it is not above the measured one. At the start value
        ``0.9 r`` that is a shape change of 11 percent, at the largest value before a cut 3
        percent, and more for a step further below ``r``, by ``cfl_factor`` or a numeric dt.

        The new value may be above the last one, since a flattened element is more stable than a
        cube, but never above that of the start mesh. It only lowers dt here; a higher value
        delays the next cut. Returns whether a measurement was made. Collective.
        """
        if not math.isfinite(self._start_stable_courant):
            return False
        unit = self._cfl_dt_mech0 / self._cfl_start_courant * (h / self._cfl_h0)
        change = self._element_shape_change(h)
        if change * (self._dt_base / unit) <= self._shape_courant:
            return False
        previous = self._stable_courant
        self._remeasure_stable_courant(unit, h)
        logger.info(
            "ExplicitDynamicStrategy: element shapes changed by a factor %.3f at step %d; the "
            "deformed mesh is stable up to Courant number %.3f (before: %.3f), the P-wave step "
            "uses %.3f and is cut above %.3f",
            change,
            step,
            self._stable_courant,
            previous,
            self._mech_courant,
            self._courant_max,
        )
        return True

    def _element_shape_change(self, h: float) -> float:
        """Largest change of element shape since the last measurement (``shape_change_kernel``).

        ``h``: the smallest element length now. Read at the Gauss points of the stiffness, the only
        places where its gradients enter; for HEX8 always the 2x2x2 rule, which also sees the
        hourglass motion that a single point misses.
        """
        from tifem.Sim_managers.strategies._cfl_kernels import _HEX_DN, shape_change_kernel

        sim = self._sim
        gradients = self.__dict__.get("_shape_gradients")
        if gradients is None:
            rule = _HEX_DN if sim.ICON.shape[1] == 8 else sim.element.dN_qp.to_numpy()
            gradients = self._shape_gradients = np.ascontiguousarray(rule, dtype=np.float64)
        eroded, pressure_only = self._erosion_latch()
        reference = self._shape_reference
        change = float(
            shape_change_kernel(
                sim.position,
                sim.Displacement if reference is None else reference,
                sim.Displacement,
                sim.ICON,
                sim.ICON if eroded is None else eroded,
                gradients,
                reference is not None,
                eroded is not None,
                pressure_only,
                h / self._shape_length,
            )
        )
        if self.parallel_run is not None:
            change = self.parallel_run.reduce("max", change)
        return change

    def _remeasure_stable_courant(self, unit: float, h: float) -> None:
        """Measure the deformed mesh and make it the one the shapes are compared with.

        ``unit`` is ``h / c`` [s] on the deformed mesh. With element erosion, which may leave
        single elements, only the live elements are bounded one by one; no assembled frequency
        exceeds theirs. The same bound serves when the device has no room. Without room for the
        reference displacement the shapes stay compared with the start mesh, so that every check
        past the first measurement measures again.
        """
        from tifem.Sim_managers.strategies import _stable_courant as courant

        sim = self._sim
        if self._shape_reference is None:
            nnodes = int(sim.Displacement.shape[0])
            if courant.room_on_every_rank(nnodes * 3 * 8, self.parallel_run):
                self._shape_reference = _like_field(sim.Displacement)
        eroding = getattr(self._erosion_assembly(), "_erosion", False) is True
        value = None
        if self._shape_reference is not None and not eroding:
            value = self._assembled_courant(unit, displaced=True)
        if value is None:
            if not eroding and not self.__dict__.get("_element_limit_logged"):
                self._element_limit_logged = True
                logger.warning(
                    "ExplicitDynamicStrategy: the largest frequency of the deformed mesh could "
                    "not be estimated; the P-wave step uses the limit of a single free element."
                )
            value = self._free_element_courant(unit, self._start_card_moduli, displaced=True)
        if not value > 0.0:
            # A collapsed element: its length already takes dt to zero.
            value = self._stable_courant
        self._stable_courant = min(self._start_stable_courant, value)
        if self._shape_reference is not None:
            self._shape_reference.copy_from(sim.Displacement)
            self._shape_courant = value
            self._shape_length = float(h)

    def _checkpoint_controls(self) -> dict[str, int | float | None]:
        """The base controls plus the state of ``_follow_element_shape``, where it is active."""
        controls = super()._checkpoint_controls()
        if math.isfinite(self._start_stable_courant):
            for name in ("_stable_courant", "_shape_courant", "_shape_length"):
                controls[name] = getattr(self, name)
        return controls

    def _checkpoint_arrays(self) -> dict[str, np.ndarray]:
        if self._shape_reference is None:
            return {}
        return {"stable_courant_displacement": self._shape_reference.to_numpy()}

    def _restore_checkpoint_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        """Restore the displacement of the last measurement; without one it was the start mesh."""
        reference = arrays.get("stable_courant_displacement")
        if reference is None or not math.isfinite(self._start_stable_courant):
            return
        nnodes, dim = self._sim.Displacement.shape[0], self._sim.Displacement.n
        if reference.shape != (nnodes, dim) or not np.all(np.isfinite(reference)):
            raise ValueError("Checkpoint stable_courant_displacement does not fit the mesh")
        self._shape_reference = _like_field(self._sim.Displacement)
        self._shape_reference.from_numpy(reference)

    def _start_dt_floor(self) -> None:
        """Record the dt floor ``solver.time.min_dt_ratio`` x the initial ``_dt_base``."""
        time_cfg = getattr(getattr(self.config, "solver", None), "time", None)
        ratio = getattr(time_cfg, "min_dt_ratio", None)
        self._min_dt_ratio = float(ratio) if isinstance(ratio, (int, float)) else _MIN_DT_RATIO
        self._dt_initial = float(self._dt_base)
        self._dt_floor = self._min_dt_ratio * self._dt_initial

    def _check_dt_floor(self, dt: float, source: Any, *, bound: Any = None) -> None:
        """Raise ``ExplicitDtCollapse`` when the stability bound ``dt`` is below the dt floor.

        A bound that follows a collapsing element (``dt ~ h`` while ``h`` closes at a finite
        speed), or a damage reaction limit at a runaway drive, shrinks per step without the time
        getting anywhere, so the run would step on for hours at a vanishing dt. ``bound`` names
        the governing bound in the first sentence (a string, or a callable evaluated only
        here: ``"P-wave"``, ``"Phi reaction (K2 = ...)"``); ``source`` (a callable, evaluated
        only here) gives the details. No floor before ``_start_dt_floor``.
        """
        floor = self.__dict__.get("_dt_floor")
        if floor is None or dt >= floor:
            return
        name = bound() if callable(bound) else bound
        governing = "" if name is None else f" (governing bound: {name})"
        raise ExplicitDtCollapse(
            f"{type(self).__name__}: at step {int(getattr(self, '_step_count', 0) or 0)} "
            f"(t = {float(self._time):.6e} s) the stable dt{governing} fell to {dt:.3e} s, below "
            f"solver.time.min_dt_ratio = {self._min_dt_ratio:g} of the initial dt "
            f"{self._dt_initial:.3e} s. {source()}"
        )

    def _deformed_cfl_source(self, h: float) -> str:
        """Identify the element that sets the deformed-mesh limit. See lesson L20261111-zs3k.

        Only the P-wave limit can fall below the dt floor: the reference diffusion limit is at
        least the initial dt, which is above the floor ``min_dt_ratio`` x the initial dt.
        """
        if self.parallel_run is not None:
            return (
                f"The global minimum deformed element length is {h:.3e} m "
                f"({h / self._cfl_h0:.3e} of the reference minimum)."
            )
        sim = self._sim
        conn = np.asarray(sim.ICON.to_numpy())
        reference = np.asarray(sim.position.to_numpy(), dtype=float)
        displacement = np.asarray(sim.Displacement.to_numpy(), dtype=float)
        lengths = _characteristic_lengths(reference + displacement.reshape(reference.shape), conn)
        lengths_ref = _characteristic_lengths(reference, conn)
        live = np.isfinite(lengths) & (lengths > 0.0)
        integrator = self._erosion_assembly()
        if getattr(integrator, "_erosion", False) is True:
            live &= ~np.asarray(integrator.erosion_deleted_mask())
        e = int(np.argmin(np.where(live, lengths, np.inf)))
        return (
            f"The deformed-mesh CFL (P-wave bound) is set by element {e} (row of sim.ICON): its "
            f"length V / A_max is {h:.3e} m, {h / self._cfl_h0:.3e} of the reference minimum and "
            f"{lengths[e] / lengths_ref[e]:.3e} of its own reference length. dt follows h, so an "
            "element that closes at a finite speed drives dt to zero before the time reaches the "
            "collapse. Remove it (damage.erosion.min_cfl_ratio erodes an element whose length "
            "collapses) or fix the mesh, material or contact there; solver.time.min_dt_ratio "
            "moves this floor."
        )

    def _regrow_deformed_cfl(self) -> None:
        """Raise ``_dt_base`` to the current deformed-mesh limit, never above the initial dt.

        Called after elements were eroded because their length collapsed (``damage.erosion.
        min_cfl_ratio``): the dt ``_refresh_deformed_cfl`` cut followed one of them and would
        otherwise stay for the rest of the run. Never lowers dt, so an uncut dt is unchanged.
        The length is the same one ``_refresh_deformed_cfl`` measures
        (``_min_current_dilatational_length``, one device reduction on f64 fields), so an eroding
        step reads no nodal or element array back for it.
        """
        h0 = self.__dict__.get("_cfl_h0")
        if h0 is None:
            return
        h = self._min_current_dilatational_length(self._sim, displaced=True)
        if self.parallel_run is not None:
            # The smallest length of every rank; inf from a rank without a live element.
            h = self.parallel_run.reduce("min", math.inf if h is None else h)
            if not math.isfinite(h):
                return
        if h is None or h <= 0.0:
            return
        limits = self._deformed_cfl_limits(h)
        self._cfl_last = limits
        dt_new = min(float(self.__dict__.get("_dt_initial", self._dt_base)), limits.dt_limit)
        if dt_new <= self._dt_base:
            return
        logger.info(
            "ExplicitDynamicStrategy: deformed-mesh CFL after erosion (h_min/h0 = %.3f): "
            "dt %.6e -> %.6e",
            limits.ratio,
            self._dt_base,
            dt_new,
        )
        self._dt_base = float(dt_new)

    def _estimate_min_element_length(self, sim: Any, X: np.ndarray | None = None) -> float | None:
        """Return the smallest element characteristic length, or ``None``.

        ``X`` (nodes x dim) are the node positions to measure, default the reference mesh
        ``sim.position``; ``sim.h_min`` wins when set. Per element it is the smaller of the
        shortest intra-element node distance (for quadratic elements the corner-to-midside
        distance) and the dilatational length of ``_characteristic_lengths``; the edge
        alone overestimates the stable dt of skewed elements. A table element whose cell has no
        such length (the wedge) takes ``2 / omega_e`` of each element at unit wave speed
        (``_table_cfl``); any other node count raises ``ValueError``.
        """
        if X is None and getattr(self, "_parallel_h_min", None) is not None:
            return self._parallel_h_min
        h = getattr(sim, "h_min", None)
        if isinstance(h, (int, float)) and h > 0.0:
            return float(h)

        position = getattr(sim, "position", None)
        icon = getattr(sim, "ICON", None)
        if position is None or icon is None:
            return None
        if not (hasattr(position, "to_numpy") and hasattr(icon, "to_numpy")):
            return None

        if X is None:
            X = np.asarray(position.to_numpy(), dtype=float)
        else:
            X = np.asarray(X, dtype=float)
        conn = np.asarray(icon.to_numpy())
        # Deleted elements carry no waves: they never set the CFL length (a pressure-only
        # element of compression_only keeps its mass and its bulk wave, so it still counts).
        integrator = self._erosion_assembly()
        if getattr(integrator, "_erosion", False) is True and conn.ndim == 2:
            conn = conn[~np.asarray(integrator.erosion_deleted_mask())]
        if X.ndim != 2 or X.shape[0] == 0 or conn.ndim != 2 or conn.shape[0] == 0:
            return None

        table = getattr(getattr(sim, "element", None), "table", None)
        if table is not None and table.cell != "hex":
            from tifem.Sim_managers.strategies._table_cfl import table_element_lengths

            lengths = table_element_lengths(X, conn, table)
            smallest = float(lengths.min())
            return smallest if np.isfinite(smallest) and smallest > 0.0 else None

        nverts = conn.shape[1]
        if nverts not in GEOMETRIC_LENGTH_NODES:
            raise ValueError(
                f"no element length is known for {nverts}-node elements, so no stable explicit "
                f"step; elements with a length: {GEOMETRIC_LENGTH_NODES} nodes, and table elements"
            )
        # Pairwise to keep memory O(n_elements).
        min_d2 = np.full(conn.shape[0], np.inf, dtype=float)
        for i in range(nverts):
            xi = X[conn[:, i]]
            for j in range(i + 1, nverts):
                d2 = np.sum((xi - X[conn[:, j]]) ** 2, axis=1)
                np.minimum(min_d2, d2, out=min_d2)

        char_len = _characteristic_lengths(X, conn)
        valid = np.isfinite(char_len) & (char_len > 0.0)
        min_d2 = np.where(valid, np.minimum(min_d2, char_len * char_len), min_d2)

        min_d2_overall = float(min_d2.min())
        if not np.isfinite(min_d2_overall) or min_d2_overall <= 0.0:
            return None
        return float(np.sqrt(min_d2_overall))

    def _max_material_wave_speed(self) -> float:
        """Largest pristine P-wave speed over the bulk material cards that own elements.

        Every such card must give a finite positive speed; a card that does not is a
        configuration error (``ValueError`` naming the card), since skipping it would let a
        faster material run above its stable step. Cohesive laws own interface elements, not
        bulk ones, and are not part of this estimate. Card ownership comes from the domain
        manager when the sim has one; otherwise every bulk card is checked.
        """
        from ticonstit.Cohesive import CohesiveLaw

        cards = list(getattr(self.config, "materials", None) or [])
        cards_by_id = {getattr(card, "id", None): card for card in cards}
        owned = _element_owning_material_ids(self._sim, cards)

        c_max = 0.0
        checked = 0
        for mat_key, mat in self.components.materials.items():
            if isinstance(mat, CohesiveLaw) or (owned is not None and mat_key not in owned):
                continue
            card = cards_by_id.get(mat_key)
            rho_cfg = getattr(getattr(card, "Physical", None), "rho", None)
            c_p = self._estimate_material_wave_speed(
                mat, physical_rho=None if rho_cfg is None else float(rho_cfg)
            )
            c_p = self._eos_wave_speed(mat, c_p)
            if c_p is None or not math.isfinite(c_p) or c_p <= 0.0:
                raise ValueError(_missing_wave_speed_message(mat_key, card, mat))
            c_max = max(c_max, c_p)
            checked += 1

        if checked == 0:
            raise ValueError(
                "Explicit dynamics needs the P-wave speed of at least one bulk material for "
                "its stable time step, but no material card owning elements was found."
            )
        return c_max

    @staticmethod
    def _eos_wave_speed(mat: Any, c_p: float | None) -> float | None:
        """``c_p``, or the EOS P-wave speed ``sqrt((rho0 C0^2 + 4 mu / 3) / rho)`` when larger.

        A material whose return takes its pressure from an EOS (explicit PF route) carries waves
        at the EOS reference bulk modulus, which can exceed the elastic one.
        """
        stress_model = getattr(mat, "StressModel", None)
        eos = getattr(stress_model, "EOS", None)
        elastic = getattr(stress_model, "elastic", None)
        tangent = getattr(eos, "volumetric_tangent_reference", None)
        mu = getattr(elastic, "mu", None)
        rho = getattr(elastic, "rho", None)
        if not callable(tangent) or mu is None or rho is None or float(rho) <= 0.0:
            return c_p
        c_eos = math.sqrt((float(tangent()) + 4.0 * float(mu) / 3.0) / float(rho))
        return c_eos if c_p is None else max(c_p, c_eos)

    def _estimate_material_wave_speed(
        self, mat: Any, physical_rho: float | None = None
    ) -> float | None:
        """Return the pristine P-wave speed of a material object, or ``None``.

        A built ``UserLaw_v1`` law gives its resolved ``wave_speed_bound``. Otherwise moduli
        come from ``mat.StressModel.elastic`` or ``mat`` (Lame/mu, K/mu or
        E/nu, and kappa/mu for the Neo-Hookean law, whose reference P-wave speed is
        ``sqrt((kappa + 4 mu / 3) / rho)``); ``physical_rho`` (the card's ``Physical.rho``)
        is used only when the object has no density. Laws with fibre stiffening (HGO)
        are not read through kappa: their reference modulus would understate the speed.
        A constant anisotropic stiffness (``C4_tensor_np``) uses the rigorous upper bound
        :func:`ticonstit.utils.elastic_tensor.max_wave_speed_bound`, which holds for every
        propagation direction and is unchanged by the material orientation, so per-element
        rotations need no separate estimate.
        """
        from ticonstit.HyperElastic import HyperElasticNeoHookean
        from ticonstit.user_law import CONTRACT
        from ticonstit.utils.elastic_tensor import max_wave_speed_bound

        if getattr(mat, "contract", None) == CONTRACT:
            # A Law card: the bound its resolved description declares.
            return float(mat.wave_speed_bound)

        candidates = [mat]
        stress_model = getattr(mat, "StressModel", None)
        elastic = getattr(stress_model, "elastic", None)
        if elastic is not None:
            candidates.insert(0, elastic)

        for candidate in candidates:
            rho = getattr(candidate, "rho", None)
            if rho is None or float(rho) <= 0.0:
                rho = physical_rho
            if rho is None:
                continue
            rho = float(rho)
            if rho <= 0.0:
                continue

            stiffness = getattr(candidate, "C4_tensor_np", None)
            if isinstance(stiffness, np.ndarray):
                return max_wave_speed_bound(stiffness, rho)

            lame = getattr(candidate, "Lame", None)
            mu = getattr(candidate, "mu", None)
            if lame is not None and mu is not None:
                wave_sq = (float(lame) + 2.0 * float(mu)) / rho
                if wave_sq > 0.0:
                    return math.sqrt(wave_sq)

            bulk = getattr(candidate, "K", None)
            if bulk is None and isinstance(candidate, HyperElasticNeoHookean):
                bulk = candidate.kappa
            mu = getattr(candidate, "mu", None)
            if bulk is not None and mu is not None:
                wave_sq = (float(bulk) + 4.0 * float(mu) / 3.0) / rho
                if wave_sq > 0.0:
                    return math.sqrt(wave_sq)

            E = getattr(candidate, "E", None)
            nu = getattr(candidate, "nu", None)
            if E is not None and nu is not None:
                E = float(E)
                nu = float(nu)
                denom = (1.0 + nu) * (1.0 - 2.0 * nu)
                if E > 0.0 and abs(denom) > 1.0e-14:
                    lam = E * nu / denom
                    mu = E / (2.0 * (1.0 + nu))
                    wave_sq = (lam + 2.0 * mu) / rho
                    if wave_sq > 0.0:
                        return math.sqrt(wave_sq)

        return None

    def _resolve_explicit_dt(self, t: float, dt_base: float | None = None) -> float:
        """Return the explicit dt at time ``t``.

        Velocity ramp windows cap dt at a third of the ramp duration, a future ramp clips dt
        to land on its start, and dt never overshoots the end time. A step that would leave
        less than ``_EVENT_ABSORB_RTOL`` of itself before the next event (ramp start or end,
        end time) takes that remainder too, so floating-point leftovers never become sliver
        steps; dt then exceeds its cap by at most that fraction. A step that ends on an event
        records it, and ``_step_end_time`` returns the event itself rather than ``t + dt``
        (which can miss it by an ulp whatever the float dt).
        """
        dt = self._local_explicit_dt(t, dt_base)
        run = self.parallel_run
        if run is not None and run.options.debug:
            run.status.check()
            signature = (float(dt).hex(), self._landing)
            if len(set(run.ctx.transport.allgather_object(signature))) != 1:
                raise RuntimeError("ranks disagree on dt or landing")
        return dt

    def _local_explicit_dt(self, t, dt_base):
        self._landing = None
        if dt_base is None:
            self._refresh_deformed_cfl()
        base_dt = float(self._dt_base if dt_base is None else dt_base)
        t = float(t)
        resolved_dt = base_dt
        total_time = float(self.config.solver.time.total)
        remaining_time = total_time - t

        events: list[float] = []
        for t_start, t_end in self._get_velocity_transition_windows():
            duration = t_end - t_start
            if duration <= 0.0:
                continue

            ramp_dt = duration / 3.0

            if t < t_start:
                events.append(t_start)
                resolved_dt = min(resolved_dt, t_start - t)
            elif t < t_end:
                events.append(t_end)
                resolved_dt = min(resolved_dt, ramp_dt, t_end - t)

        if remaining_time > 0.0:
            events.append(total_time)
            resolved_dt = min(resolved_dt, remaining_time)

        if resolved_dt <= 0.0:
            if remaining_time > 0.0:
                return remaining_time
            return min(base_dt, 1.0e-15)

        # The nearest event this step reaches, or misses by less than the absorb tolerance.
        landing = None
        for event in sorted(events):
            if event - t <= resolved_dt * (1.0 + _EVENT_ABSORB_RTOL):
                landing = event
                break
        if landing is None:
            return resolved_dt
        dt = landing - t
        self._landing = (t, dt, landing)
        return dt

    def _step_end_time(self) -> float:
        """End time of the step about to run: ``time + dt``, or the event it was resolved to hit.

        Every explicit ``_step`` takes its end time from here, so a step resolved onto a ramp
        start or end or the end time lands on it exactly (no sliver step after it, and the
        run loop's ``time >= total`` test sees the end time itself).

        see lesson L20261108-snq4
        """
        landing = self.__dict__.get("_landing")
        if landing is not None and landing[0] == self._time and landing[1] == self._dt:
            return landing[2]
        return self._time + self._dt

    def _get_velocity_transition_windows(self) -> list[tuple[float, float]]:
        """Return active velocity-transition windows as ``(t_start, t_end)`` pairs."""
        bc_cfg = getattr(self.config, "boundary_conditions", None)
        if self.parallel_run is not None:
            bc_cfg = self.parallel_run.global_bcs
        if bc_cfg is None:
            return []

        windows: list[tuple[float, float]] = []
        for dbc in getattr(bc_cfg, "dirichlet", []):
            if getattr(dbc, "field", None) != "velocity":
                continue
            value = getattr(dbc, "value", None)
            if isinstance(value, (int, float)):
                continue

            bc_type = getattr(value, "type", None)
            if bc_type in {"ramp", "cosine_ramp"}:
                t_start = float(getattr(value, "t_start", 0.0))
                t_end = float(getattr(value, "t_end", 0.0))
                if t_end > t_start:
                    windows.append((t_start, t_end))
            elif bc_type == "tabular":
                table = getattr(value, "table", None) or []
                if len(table) >= 2:
                    t_start = float(table[0][0])
                    t_end = float(table[-1][0])
                    if t_end > t_start:
                        windows.append((t_start, t_end))

        return windows

    def _update_displacement(self) -> None:
        """Predictor: u^{n+1} = u^n + dt*v^n + 0.5*dt^2*a^n."""
        sim = self._sim
        dt = self._dt

        if hasattr(sim, "Update_Displacement"):
            sim.Update_Displacement()
        elif (
            hasattr(sim, "Displacement")
            and hasattr(sim, "Displacement0")
            and hasattr(sim, "Velocity")
            and hasattr(sim, "Acceleration")
        ):
            if _is_f64_field(sim.Displacement, sim.Displacement0, sim.Velocity, sim.Acceleration):
                from tifem.Sim_managers.strategies._explicit_kernels import predictor_kernel

                # 0.5 * dt**2 formed on the host exactly as the numpy expression below does.
                predictor_kernel(
                    sim.Displacement,
                    sim.Displacement0,
                    sim.Velocity,
                    sim.Acceleration,
                    dt,
                    0.5 * dt**2,
                )
                return
            u0 = sim.Displacement0.to_numpy()
            v = sim.Velocity.to_numpy()
            a = sim.Acceleration.to_numpy()
            u_new = u0 + dt * v + 0.5 * dt**2 * a
            sim.Displacement.from_numpy(u_new)

    def _update_acceleration_velocity(self) -> None:
        """Corrector: ``a = -F/M``, ``v = v0 + dt (gamma a + (1-gamma) a0)``."""
        sim = self._sim
        dt = self._dt
        gamma = self._gamma
        self._velocity_old_host = None

        if hasattr(sim, "Update_Acc_Vel"):
            sim.Update_Acc_Vel()
        elif hasattr(sim, "Force") and hasattr(sim, "Velocity0") and hasattr(sim, "Acceleration"):
            if _is_f64_field(sim.Force, sim.Velocity0, sim.Acceleration, sim.Velocity):
                self._corrector_on_device(sim, dt, gamma)
                return
            f = sim.Force.to_numpy()
            v0 = sim.Velocity0.to_numpy()
            if self._velocity_in_place(sim):
                # The corrector overwrites the start-of-step velocity the BC rates still need.
                self._velocity_old_host = v0
            a_old = sim.Acceleration.to_numpy()
            m = np.asarray(getattr(self, "_lumped_mass", None), dtype=np.float64).reshape(-1)

            if m.size != f.size:
                raise RuntimeError(
                    "ExplicitDynamicStrategy: the cached operator lumped-mass vector "
                    f"has {m.size} entries, but the force has {f.size} DOFs."
                )

            m = m.reshape(f.shape)

            a_new = -f / m
            v_new = v0 + dt * ((1.0 - gamma) * a_old + gamma * a_new)
            if self._frozen_dofs is not None:
                # Nodes of eroded elements only: dropped from the update (erosion booked their KE).
                frozen = self._frozen_dofs.reshape(f.shape)
                a_new[frozen] = 0.0
                v_new[frozen] = 0.0

            sim.Velocity.from_numpy(v_new)
            sim.Acceleration.from_numpy(a_new)

    @staticmethod
    def _velocity_in_place(sim: Any) -> bool:
        """True when ``Velocity0`` is ``Velocity`` (in-place archive of the forward-Euler route)."""
        velocity = getattr(sim, "Velocity", None)
        return velocity is not None and getattr(sim, "Velocity0", None) is velocity

    def _displacement_rates_on_device(self) -> bool:
        """True when ``_apply_displacement_derived_velocity_bcs`` takes its device kernel."""
        prev_dev = (self._bc_prev_dev or {}).get("displacement")
        return prev_dev is not None and self._constraint_on_device("displacement")

    def _corrector_keep_mask(self, sim: Any) -> Any:
        """The displacement-BC mask the corrector must leave untouched, or ``None``.

        With ``Velocity0`` aliasing ``Velocity`` the displacement-BC rates ``a = (v_bc - v0) / dt``
        need the start-of-step velocity after the corrector: the device kernel keeps it on those
        DOFs (their ``v`` and ``a`` are overwritten by the rates anyway); a host rates path gets
        a host copy taken here.
        """
        if not self._velocity_in_place(sim):
            return None
        if self._displacement_rates_on_device():
            return self._get_constraints("displacement").mask
        constraints = self._get_constraints("displacement")
        if getattr(constraints, "mask", None) is not None:
            self._velocity_old_host = sim.Velocity.to_numpy()
        return None

    def _corrector_on_device(self, sim: Any, dt: float, gamma: float) -> None:
        """Device form of the numpy corrector (same mass vector, same frozen DOFs)."""
        from tifem.Sim_managers.strategies._explicit_kernels import corrector_kernel

        force = sim.Force
        keep = self._corrector_keep_mask(sim)
        if self._mass_dev is None or self._mass_dev_stale:
            m = np.asarray(getattr(self, "_lumped_mass", None), dtype=np.float64).reshape(-1)
            n_dof = int(np.prod(force.shape)) * int(getattr(force, "n", 1))
            if m.size != n_dof:
                raise RuntimeError(
                    "ExplicitDynamicStrategy: the cached operator lumped-mass vector "
                    f"has {m.size} entries, but the force has {n_dof} DOFs."
                )
            import taichi as ti

            m = m.reshape(*force.shape, force.n)
            # One mass per node (the operator repeats the nodal mass per component), or per DOF.
            per_dof = not bool(np.all(m == m[..., :1]))
            if self._mass_dev is None or per_dof != self._mass_per_dof:
                if per_dof:
                    self._mass_dev = ti.Vector.field(force.n, ti.f64, shape=force.shape)
                else:
                    self._mass_dev = ti.field(ti.f64, shape=force.shape)
                self._mass_per_dof = per_dof
            self._mass_dev.from_numpy(np.ascontiguousarray(m if per_dof else m[..., 0]))
            self._mass_dev_stale = False
        frozen = self._frozen_dofs
        if frozen is not None and (self._frozen_dev is None or self._frozen_dev_stale):
            import taichi as ti

            if self._frozen_dev is None:
                self._frozen_dev = ti.Vector.field(force.n, ti.i8, shape=force.shape)
            self._frozen_dev.from_numpy(
                np.ascontiguousarray(np.asarray(frozen).reshape(*force.shape, force.n), np.int8)
            )
            self._frozen_dev_stale = False
        corrector_kernel(
            sim.Velocity,
            sim.Acceleration,
            force,
            sim.Velocity0,
            self._mass_dev,
            self._frozen_dev if frozen is not None else self._mass_dev,
            dt,
            1.0 - gamma,
            gamma,
            self._mass_per_dof,
            frozen is not None,
            keep if keep is not None else self._mass_dev,
            keep is not None,
        )

    def _update_stress(self) -> None:
        """Update kinematics and stress through the sim or integrator ``Update()``.

        An operator without a single integrator (the grouped elastic operator) updates
        stress inside its residual assembly.
        """
        sim = self._sim
        integrator = getattr(self._mech_op, "integrator", None)

        if hasattr(sim, "Update"):
            sim.Update()
        elif hasattr(integrator, "Update"):
            integrator.Update()
        if callable(getattr(type(integrator), "read_failed_return", None)):
            self.__dict__.setdefault("_unread_steps", []).append((self._step_end_time(), self._dt))

    def _failed_return_flags(self) -> tuple:
        """The device flags of failed explicit GTN returns, for a kernel that reduces them."""
        integrator = getattr(getattr(self, "_mech_op", None), "integrator", None)
        if getattr(type(integrator), "explicit_return_flags", None) is None:
            return ()
        flags = integrator.explicit_return_flags()
        return () if flags is None else (flags,)

    def _read_failed_return(self) -> tuple[float, float, str] | None:
        """End time, dt and report of the first unread step with a failed local GTN return.

        ``None`` without one. One host read, and none when no step was taken since the last one.
        """
        steps, self._unread_steps = self.__dict__.get("_unread_steps"), []
        if not steps:
            return None
        failure = self._mech_op.integrator.read_failed_return()
        if failure is None:
            return None
        update, report = failure
        return *steps[min(update, len(steps) - 1)], report

    def _mark_steps_checked(self) -> None:
        """Skip the next read: the caller has seen that no step since the last one failed."""
        if self.__dict__.get("_unread_steps"):
            self._unread_steps = []
            self._mech_op.integrator.forget_updates()

    def _check_steps(self) -> None:
        """Stop when a step since the last check left a failed local GTN return.

        The flags are read with the deformed-mesh CFL limit (every ``_CFL_REFRESH_INTERVAL``
        steps) and before anything is written, since a read each step would leave the device idle.
        The run may thus stop up to that many steps after the failure; the message names the step
        that failed, and no output or checkpoint holds a later state.
        """
        steps = self.__dict__.get("_unread_steps") or [(self._time, self._dt)]
        failure = self._read_failed_return()
        if failure is None:
            return
        t, dt, report = failure
        later = "" if t == steps[-1][0] else f" (found after the step to t={steps[-1][0]:.6g})"
        self._mechanical_failure(f"Explicit step at t={t:.6g}, dt={dt:.6g}: {report}{later}")

    def _assemble_internal_forces(self) -> None:
        """Assemble the internal force from the PK1 stress."""
        sim = self._sim

        # The dt setter already pushed sim.dt; kept for strategies that restore _dt directly.
        self._sim.dt = self._dt

        if hasattr(sim, "Force") and hasattr(sim.Force, "fill"):
            sim.Force.fill(0.0)

        integrator = getattr(self._mech_op, "integrator", None)
        if hasattr(sim, "Force_update"):
            sim.Force_update()
            self._subtract_explicit_loads(nodal=True)
        elif hasattr(integrator, "Force_update"):
            integrator.Force_update()
            self._subtract_explicit_loads(nodal=True)
        else:
            self._mech_op.assemble_residual(x=None, state=None, out_r=None)
            self._subtract_explicit_loads()
        self._raise_on_gp_inversion(integrator)

    def _mechanical_failure(self, message: str) -> None:
        if self.parallel_run is None:
            raise RuntimeError(message)
        self.parallel_run.status.fail(message)

    def _raise_on_gp_inversion(self, integrator: Any) -> None:
        """Stop when the force pass met an inverted live Gauss point that erosion will not remove.

        The integrator skipped the point (its inverse does not exist), so the step lacks that
        point's stress; continuing would hide it. Read through the class so that integrator
        doubles without the method opt out.
        """
        if getattr(type(integrator), "gp_inversion_failure", None) is None:
            return
        failure = integrator.gp_inversion_failure()
        if failure is not None:
            self._mechanical_failure(
                f"{type(self).__name__}: explicit step {self._step_number()} "
                f"(t = {self._time + self._dt:.6g}, dt = {self._dt:.6g}): {failure}"
            )

    def _reset_explicit_local_flags(self) -> tuple:
        """Reset and return the local-update failure flags of an ungrouped operator's law.

        ``MechanicalOperatorPartial.explicit_local_failure_fields``: the ``EVP_Uni`` return-map
        flag and counters. Empty for other operators.
        """
        fields = getattr(self._mech_op, "explicit_local_failure_fields", None)
        flags = tuple(fields().values()) if callable(fields) else ()
        if flags:
            from tifem.Sim_managers.strategies._material_trial import reset_failure_flags

            reset_failure_flags(flags)
        return flags

    def _raise_on_local_failure(self, t: float, flags: tuple) -> None:
        """Stop when a local constitutive update of the step failed (one scalar read per step).

        Like an invalid kinematic state, the ungrouped step has no snapshot to retry from; only
        a Law card's step under cut-back is repeated (``_advance_law_step``), and its statuses
        are read only when the flag is set.
        """
        if not flags:
            return
        import taichi as ti

        from tifem.Sim_managers.strategies._material_trial import first_failed_flag

        status = self.__dict__.get("_local_flag_status")
        if status is None:
            status = self._local_flag_status = ti.field(ti.i32, shape=())
        index = first_failed_flag(flags, status)
        if index is None:
            return
        if self.__dict__.get("_law_retry_armed", False):
            # A Law card under cut-back: a step whose failed points all ask for a retry is
            # repeated with a shorter dt (``_advance_law_step``); otherwise it stops, and the
            # report names a point that stops it.
            from ticonstit.user_law import STATUS_RETRY

            integrator = self._mech_op.integrator
            statuses = integrator.failed_statuses()
            if statuses == {STATUS_RETRY}:
                raise _LawRetry(
                    f"Explicit step at t={t:.6g}, dt={self._dt:.6g}: "
                    f"{integrator.law_failure_report()}"
                )
            failure = integrator.law_failure_report(skip=(STATUS_RETRY,))
        else:
            failure = self._mech_op.explicit_local_failure_report(index)
        self._mechanical_failure(f"Explicit step at t={t:.6g}, dt={self._dt:.6g}: {failure}")

    def _raise_on_kinematic_failure(self, t: float) -> None:
        """Stop when a checked stateless TL owner saw a nonpositive Jacobian or a nonfinite response.

        The step has no snapshot to retry from, so the run ends here instead of continuing
        from a state the owners could not evaluate.
        """
        # Read through the class so that operator doubles without the property opt out.
        if getattr(type(self._mech_op), "kinematic_status", None) is None:
            return
        status = self._mech_op.kinematic_status
        if status is not None and int(status[None]) != 0:
            self._mechanical_failure(
                f"Explicit step at t={t:.6g}, dt={self._dt:.6g}: the stateless "
                "total-Lagrangian trial had invalid kinematics or nonfinite response"
            )

    def _subtract_explicit_loads(self, *, nodal: bool = False) -> None:
        """Subtract the external loads from ``sim.Force``: ``F = F_int - F_ext``.

        Follower pressure loads (current configuration) are always subtracted here, without the
        faces of deleted elements. The nodal loads (traction, body force) are subtracted only with
        ``nodal=True``: the mechanical operator's ``assemble_residual`` already subtracts them from
        the same boundary context, but a ``Force_update`` kernel (the explicit GTN integrators)
        assembles ``F_int`` alone.
        """
        sim = self._sim
        bc_ctx = getattr(self.components, "bc_context", None)
        if nodal and getattr(bc_ctx, "loads", None):
            from tifem.bc_loads import subtract_fields

            work = self.__dict__.get("_nodal_load_work")
            if work is None:
                work = self._nodal_load_work = _like_field(sim.Force)
            bc_ctx.assemble_fext(sim, work, add=False)
            subtract_fields(sim.Force, work, sim.Force)
        for load in getattr(bc_ctx, "explicit_loads", None) or ():
            load.subtract_from_internal_force(sim, sim.Force)

    def _get_constraints(self, field: str = "displacement") -> Any:
        """Return the Dirichlet constraint policy for a given field, or None."""
        bc_ctx = getattr(self.components, "bc_context", None)
        if bc_ctx is None:
            return None
        if hasattr(bc_ctx, "get_constraints"):
            return bc_ctx.get_constraints(field)
        if field == "displacement":
            return getattr(bc_ctx, "constraints", None)
        field_constraints = getattr(bc_ctx, "field_constraints", None)
        if field_constraints is None:
            return None
        return field_constraints.get(field)

    def _capture_constraint_state(self, field: str) -> np.ndarray | None:
        """Return a numpy snapshot of a vector Dirichlet constraint field."""
        constraints = self._get_constraints(field)
        if constraints is None or not hasattr(constraints, "xD"):
            return None
        xD = constraints.xD
        if not hasattr(xD, "to_numpy"):
            return None
        return xD.to_numpy().copy()

    def _constraint_on_device(self, field: str) -> bool:
        """True when the ``field`` constraint and the nodal state are Taichi f64 fields."""
        constraints = self._get_constraints(field)
        sim = self._sim
        mask = getattr(constraints, "mask", None)
        xD = getattr(constraints, "xD", None)
        if constraints is None or mask is None or xD is None:
            return False
        from tifem.Sim_managers.strategies.base import is_device_field

        if not is_device_field(mask):
            return False
        names = ("Velocity", "Acceleration", "Velocity0")
        return _is_f64_field(xD, *(getattr(sim, n, None) for n in names))

    def _snapshot_bc_prev(self, field: str) -> None:
        """Copy the constraint values ``xD`` to its device start-of-step snapshot."""
        xD = self._get_constraints(field).xD
        if self._bc_prev_dev is None:
            self._bc_prev_dev = {}
        prev = self._bc_prev_dev.get(field)
        if prev is None:
            prev = _like_field(xD)
            self._bc_prev_dev[field] = prev
        prev.copy_from(xD)

    def _resolve_nodes(self, region: str) -> np.ndarray:
        """Resolve a region name to node ids, including full-domain aliases."""
        if region in {"all", "all_nodes", "*"}:
            nnodes = self._sim.__dict__.get("Nnodes")
            if not isinstance(nnodes, (int, np.integer)) or nnodes <= 0:
                mesh = getattr(self.components, "mesh", None)
                nnodes = getattr(mesh, "Nnodes", None) if mesh is not None else None
            if (
                (not isinstance(nnodes, (int, np.integer)) or nnodes <= 0)
                and hasattr(self._sim, "Velocity")
                and hasattr(self._sim.Velocity, "to_numpy")
            ):
                nnodes = int(self._sim.Velocity.to_numpy().shape[0])
            if not isinstance(nnodes, (int, np.integer)) or nnodes <= 0:
                raise ValueError("Cannot resolve full-domain initial velocity node set")
            return np.arange(nnodes, dtype=np.int32)

        mesh = getattr(self.components, "mesh", None)
        if mesh is None or not hasattr(mesh, "get_nodes_by_region"):
            raise ValueError(
                f"Cannot resolve region '{region}' for initial velocity: mesh access is unavailable"
            )
        nodes = mesh.get_nodes_by_region(region)
        if nodes is None:
            raise ValueError(f"Initial velocity region '{region}' not found in mesh")
        return np.asarray(nodes, dtype=np.int32)

    def _apply_initial_velocity(self) -> None:
        """Seed the nodal velocity field from config-provided initial conditions."""
        bc_cfg = getattr(self.config, "boundary_conditions", None)
        initial_velocity = getattr(bc_cfg, "initial_velocity", None)
        if not initial_velocity:
            return
        sim = self._sim
        if not (
            hasattr(sim, "Velocity")
            and hasattr(sim.Velocity, "to_numpy")
            and hasattr(sim.Velocity, "from_numpy")
            and hasattr(sim, "Velocity0")
            and hasattr(sim.Velocity0, "from_numpy")
        ):
            return

        from tifem.Sim_managers.strategies._initial_state import (
            initial_velocity_field,
            write_initial_velocity,
        )

        needs_coords = any(getattr(ivc, "gradient", None) is not None for ivc in initial_velocity)
        coords = sim.position.to_numpy() if needs_coords else None
        velocity = initial_velocity_field(
            initial_velocity, sim.Velocity.to_numpy(), self._resolve_nodes, coords
        )

        write_initial_velocity(sim, velocity)

        if hasattr(sim, "Acceleration") and hasattr(sim.Acceleration, "from_numpy"):
            acceleration = sim.Acceleration.to_numpy()
            acceleration.fill(0.0)
            sim.Acceleration.from_numpy(acceleration)

    def _apply_initial_velocity_constraints(self) -> None:
        """Seed the t=0 velocity constraints onto the state (``apply_start_velocity_constraints``)."""
        from tifem.Sim_managers.strategies._initial_state import apply_start_velocity_constraints

        apply_start_velocity_constraints(self._get_constraints("velocity"), self._sim)

    def _update_bcs(self, t: float) -> None:
        """Update time-dependent BC values.

        The start-of-step constraint values are kept for the BC rates: on the device for Taichi
        constraints (the end-of-step values are the live ``xD``), as numpy snapshots otherwise.
        """
        disp_device = self._constraint_on_device("displacement")
        vel_device = self._constraint_on_device("velocity")
        if disp_device:
            self._snapshot_bc_prev("displacement")
        else:
            disp_bc = self._capture_constraint_state("displacement")
            if disp_bc is not None:
                self._disp_bc_prev = disp_bc

        if vel_device:
            self._snapshot_bc_prev("velocity")
        else:
            vel_bc = self._capture_constraint_state("velocity")
            if vel_bc is not None:
                self._vel_bc_prev = vel_bc

        for tbc in getattr(self.components, "time_bcs", []):
            tbc(t)

        if not disp_device:
            disp_bc = self._capture_constraint_state("displacement")
            if disp_bc is not None:
                if self._disp_bc_prev is None:
                    self._disp_bc_prev = disp_bc.copy()
                self._disp_bc_curr = disp_bc

        if not vel_device:
            vel_bc = self._capture_constraint_state("velocity")
            if vel_bc is not None:
                if self._vel_bc_prev is None:
                    self._vel_bc_prev = vel_bc.copy()
                self._vel_bc_curr = vel_bc

        # A released after_ramp contact puts its wall at u^n before this step's predictor.
        for contact in self._get_contacts():
            if contact.armed and not contact.active:
                if getattr(self._mech_op, "erosion", None) is not None:
                    contact.activate(self._sim, require_planar=True)
                else:
                    contact.activate(self._sim)
                stage = " (trial)" if self._grouped_step_snapshot is not None else ""
                logger.info(
                    "ExplicitDynamicStrategy: velocity BC released into rigid-wall contact%s "
                    "'%s' at t=%.6e (%d nodes)",
                    stage,
                    contact.name,
                    t,
                    contact.nodes.shape[0],
                )

    def _get_contacts(self) -> list[Any]:
        """Return the ``after_ramp='contact'`` rigid walls carried by the velocity BC updaters."""
        from tifem.bc_loads import RigidWallContact

        contacts = []
        for tbc in getattr(self.components, "time_bcs", []):
            contact = getattr(tbc, "contact", None)
            if isinstance(contact, RigidWallContact):
                contacts.append(contact)
        return contacts

    def _apply_predictor_velocity_bcs(self) -> None:
        """Put the prescribed motion over the step on the velocity-driven DOFs for the predictor.

        The velocity is the prescribed one at the start of the step and the acceleration its
        mean rate over the step, so ``dt v + dt^2 a / 2 = dt (V_n + V_n+1) / 2``: exact for a
        velocity that varies linearly within the step. The end-of-step velocity here would add
        ``dt (V_n+1 - V_n)`` to the travel of every step. Skipped when the sim owns ``Apply_BC``.
        """
        sim = self._sim
        if hasattr(sim, "Apply_BC"):
            return
        self._apply_velocity_constraint_policy(start_of_step=True)

    def _apply_displacement_bcs(self) -> None:
        """Apply prescribed displacement BCs after predictor step."""
        sim = self._sim
        if hasattr(sim, "Apply_Disp"):
            sim.Apply_Disp()
        elif hasattr(sim, "Apply_BC"):
            sim.Apply_BC(0)
        else:
            constraints = self._get_constraints("displacement")
            if constraints is not None and hasattr(sim, "Displacement"):
                constraints.apply_state(sim.Displacement, sim)

        for contact in self._get_contacts():
            if contact.active:
                contact.project_displacement(sim.Displacement)

    def _apply_velocity_constraint_policy(self, *, start_of_step: bool = False) -> bool:
        """Apply velocity constraints; set constrained acceleration from the BC rate.

        The velocity is the end-of-step value ``xD``, or with ``start_of_step`` the value kept
        by ``_update_bcs`` from before it moved the constraints to the end of the step. The
        acceleration is ``(end - start) / dt`` in both cases.
        """
        sim = self._sim
        constraints = self._get_constraints("velocity")
        if constraints is None or not hasattr(sim, "Velocity"):
            return False
        if not (hasattr(sim.Velocity, "to_numpy") and hasattr(sim.Velocity, "from_numpy")):
            return False

        constraints.apply_state(sim.Velocity, sim)

        prev_dev = (self._bc_prev_dev or {}).get("velocity")
        if prev_dev is not None and self._constraint_on_device("velocity"):
            from tifem.Sim_managers.strategies._explicit_kernels import (
                constrained_rate_kernel,
                constrained_value_kernel,
            )

            if start_of_step:
                constrained_value_kernel(sim.Velocity, constraints.mask, prev_dev)
            constrained_rate_kernel(
                sim.Acceleration, constraints.mask, constraints.xD, prev_dev, self._dt
            )
            return True

        mask_field = getattr(constraints, "mask", None)
        if mask_field is None or not hasattr(mask_field, "to_numpy"):
            return True

        mask = mask_field.to_numpy() != 0
        if not np.any(mask):
            return True

        x_curr = self._vel_bc_curr
        if x_curr is None:
            x_curr = self._capture_constraint_state("velocity")
        if x_curr is None:
            return True

        x_prev = self._vel_bc_prev
        if x_prev is None:
            x_prev = x_curr

        if start_of_step:
            velocity = sim.Velocity.to_numpy()
            velocity[mask] = x_prev[mask]
            sim.Velocity.from_numpy(velocity)

        if hasattr(sim, "Acceleration") and hasattr(sim.Acceleration, "to_numpy"):
            acceleration = sim.Acceleration.to_numpy()
            acceleration[mask] = (x_curr[mask] - x_prev[mask]) / self._dt
            sim.Acceleration.from_numpy(acceleration)

        return True

    def _apply_velocity_bcs(self) -> None:
        """Apply velocity BCs after the corrector, then hold the touching rigid-wall nodes.

        Velocity-BC and displacement-BC nodes are disjoint and handled independently;
        see lesson L037.
        """
        sim = self._sim
        if hasattr(sim, "Apply_Vel"):
            sim.Apply_Vel()
        elif hasattr(sim, "Apply_BC"):
            sim.Apply_BC(1)
        else:
            self._apply_velocity_constraint_policy()
            self._apply_displacement_derived_velocity_bcs()

        for contact in self._get_contacts():
            if contact.active:
                contact.enforce_velocity(sim.Velocity, getattr(sim, "Acceleration", None))

    def _apply_displacement_derived_velocity_bcs(self) -> None:
        """Set velocity/acceleration on displacement-BC nodes by finite difference of the BC values."""
        sim = self._sim
        constraints = self._get_constraints("displacement")
        if constraints is None or not hasattr(sim, "Velocity"):
            return
        mask_field = getattr(constraints, "mask", None)
        if mask_field is None or not hasattr(mask_field, "to_numpy"):
            return
        if not (hasattr(sim.Velocity, "to_numpy") and hasattr(sim.Velocity, "from_numpy")):
            return

        prev_dev = (self._bc_prev_dev or {}).get("displacement")
        if prev_dev is not None and self._constraint_on_device("displacement"):
            from tifem.Sim_managers.strategies._explicit_kernels import (
                displacement_bc_rates_kernel,
            )

            displacement_bc_rates_kernel(
                sim.Velocity,
                sim.Acceleration,
                sim.Velocity0,
                mask_field,
                constraints.xD,
                prev_dev,
                self._dt,
            )
            return

        mask = mask_field.to_numpy() != 0
        if not np.any(mask):
            return

        x_curr = self._disp_bc_curr
        if x_curr is None:
            x_curr = self._capture_constraint_state("displacement")
        if x_curr is None:
            return

        x_prev = self._disp_bc_prev
        if x_prev is None:
            x_prev = x_curr

        velocity = sim.Velocity.to_numpy()
        velocity_bc = (x_curr - x_prev) / self._dt
        velocity[mask] = velocity_bc[mask]
        sim.Velocity.from_numpy(velocity)

        if (
            hasattr(sim, "Acceleration")
            and hasattr(sim.Acceleration, "to_numpy")
            and hasattr(sim.Acceleration, "from_numpy")
            and hasattr(sim, "Velocity0")
            and hasattr(sim.Velocity0, "to_numpy")
        ):
            acceleration = sim.Acceleration.to_numpy()
            if self._velocity_in_place(sim):
                velocity0 = self._velocity_old_host
                if velocity0 is None:
                    raise RuntimeError(
                        "ExplicitDynamicStrategy: Velocity0 is updated in place, but the "
                        "corrector kept no start-of-step velocity for the displacement-BC rates."
                    )
            else:
                velocity0 = sim.Velocity0.to_numpy()
            acceleration[mask] = (velocity[mask] - velocity0[mask]) / self._dt
            sim.Acceleration.from_numpy(acceleration)

    def _resolve_old_state_pairs(self) -> list[tuple[str, str]]:
        """Return the old-state field pairs archived at step acceptance.

        The same pairs the allocator allocates: on explicit dynamics the rate-form plastic
        archives are implicit-only, so a plastic card adds the rate-form eigenstrain pairs
        (``EigTemp``, and ``EigRot`` for an orthotropic card on corotational TL) and a
        finite-strain plastic law its ``be_t`` / ``ep_t`` history, which the next step starts
        from. Test configs without physics fall back to the pairs the sim carries.
        """
        try:
            return _old_state_pairs(self.config)
        except AttributeError:
            sim = self._sim
            fallback_pairs: list[tuple[str, str]] = []
            candidate_pairs = [
                ("Displacement", "Displacement0"),
                ("Velocity", "Velocity0"),
                ("Acceleration", "Acceleration0"),
                ("Temperature", "Temperature0"),
                ("Phi", "Phi0"),
                ("VoidFraction", "VoidFraction0"),
                ("PEEQ", "PEEQ0"),
                ("EPrate", "EPrate0"),
                ("El_Temp", "El_Temp0"),
            ]
            for current, old in candidate_pairs:
                if hasattr(sim, current) and hasattr(sim, old):
                    fallback_pairs.append((current, old))
            return fallback_pairs

    def _swap_state(self) -> None:
        """Swap old/new state pairs (unless ``defer_state_archive``) and commit element history."""
        from tifem.Sim_managers.strategies.base import swap_state_fields

        if not self.defer_state_archive:
            swap_state_fields(self._sim, self._resolve_old_state_pairs())
        self._commit_element_history()

    def _commit_element_history(self) -> None:
        """Commit the trial-only element history of the accepted step (no field archive).

        Cohesive ``max_delta`` / damage through the operator's ``commit_step`` and the
        incremental hourglass state. ``MechanicalSubSolver`` calls it when it steps explicit
        mechanics for the thermo-mechanical stagger, whose own archive copies the state pairs.
        """
        commit_step = getattr(self._mech_op, "commit_step", None)
        if callable(commit_step):
            commit_step(self._sim)
        self._commit_hourglass_state()

    def _commit_hourglass_state(self) -> None:
        """Archive the incremental hourglass state of the accepted step (stateful routes only)."""
        integrator = getattr(self._mech_op, "integrator", None)
        if getattr(integrator, "_hg_incremental", False) is True:
            integrator.commit_hourglass_state()

    def _get_output_fields(self) -> dict[str, np.ndarray]:
        """Read requested outputs in original mesh order (``mesh_order_numpy``).

        A Law card adds its committed state variables under their declared names.
        """
        from tifem.Sim_managers.strategies._output_fields import (
            MECHANICS_OUTPUT_NAMES,
            mesh_order_numpy,
        )

        sim = self._sim
        fields: dict[str, np.ndarray] = {}
        output_names = dict(MECHANICS_OUTPUT_NAMES)
        if hasattr(sim, "El_Temp"):
            output_names["El_Temp"] = ("temperature", "el_temp")
        else:
            output_names["Temperature"] = ("temperature",)

        for name, aliases in output_names.items():
            if not self._wants_output(*aliases):
                continue
            data = mesh_order_numpy(sim, name)
            if data is not None:
                for alias in aliases:
                    fields[alias] = data
        # A Law card's committed state, by the names its layout declares.
        integrator = getattr(self._mech_op, "integrator", None)
        state_names = getattr(integrator, "state_output_names", None)
        if callable(state_names):
            for name in state_names():
                if self._wants_output(name):
                    fields[name] = integrator.state_output(name)
        return fields

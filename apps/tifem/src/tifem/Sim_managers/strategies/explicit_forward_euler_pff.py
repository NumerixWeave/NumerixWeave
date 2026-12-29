"""Explicit forward-Euler phase-field fracture strategy (``ExplicitForwardEulerPFFStrategy``).

Replaces the PF stagger with one nodal sweep per step, ``phi <- clamp(max(phi0 -
dt R / Mass_phi, phi0), 0, 1)``. ``PF_R`` writes ``R = +dPi/dphi``, so the viscous
flow ``eta phidot = -dPi/dphi`` takes the MINUS sign; see
lesson L038.

The step is limited each step by the damage diffusion and the largest local reaction tangent
``PF_R`` assembled in the previous step (``_reaction_limited_dt``). The diffusion limits are the
reference-mesh ones on every route: ``PF_R`` and the lumped damage mass are assembled on the
reference configuration, so mesh deformation does not change them.

With ``solver.time.damage_subcycling.enabled`` the step is sized by the mechanical limits and
the damage is advanced in sub-sweeps inside it (``_subcycled_damage_update``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tifem.fe_operators.adapters import OwnedForwardEulerPhaseOperator
from tifem.Sim_managers.strategies._pf_helper import SHEAR, SPALL, FieldTriplet
from tifem.Sim_managers.strategies._prescribed_phase import prescribed_phase_of
from tifem.Sim_managers.strategies.base import StepResult
from tifem.Sim_managers.strategies.explicit_dynamic import (
    _CFL_REFRESH_INTERVAL,
    ExplicitDynamicStrategy,
    _damage_cfl_constant,
    _damage_reaction_rho,
    _element_nverts,
)
from tifem.Sim_managers.strategies.explicit_dynamic_pff import (
    ExplicitDynamicPFFStrategy,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tifem.Sim_managers.config.schema import SimConfig

logger = logging.getLogger(__name__)

# Growth limit per step of the damage-increment step cap while the increment stays below its
# limit: the cap follows a proportional prediction but never more than doubles in one step.
_INCREMENT_CAP_GROWTH = 2.0
# Sub-sweep redos of one mechanical step after which an unstable damage update is an error.
_MAX_SUBCYCLE_REDOS = 8
# Relative slack of the sub-sweep count: a step that exceeds N stable sub-steps by less than
# this (an event-absorbed step, rounding) keeps N sub-sweeps.
_SUBSTEP_COUNT_RTOL = 1.0e-6


def crack_energy_scale(pf_model: Any) -> float:
    """Return ``Gc / (c_alpha * ell)`` [energy/volume] of a phase-field model, or 1.0.

    ``PF_R`` assembles the energy-scaled residual (crack term ``Gc/(c_alpha ell)
    alpha'``, gradient coefficient ``2 Gc ell / c_alpha``), while ``pf_viscosity``
    is the time-dimensioned, ``c_alpha ell / Gc``-scaled viscosity. The lumped
    damage mass must carry this factor, ``m = int eta_t Gc/(c_alpha ell) N dOmega``,
    for ``dt R / m`` to be dimensionless and for the viscous-damage CFL
    ``eta_t h^2 / b^2`` to apply. 1.0 (no rescale) when the model is unavailable;
    see lesson L20261102-waan.
    """
    params = getattr(pf_model, "Params", None)
    if params is None:
        return 1.0
    try:
        gc = float(params.Gc)
        c_alpha = float(params.c_alpha)
        ell = float(params.ell)
    except (AttributeError, TypeError, ValueError):
        return 1.0
    if gc <= 0.0 or c_alpha <= 0.0 or ell <= 0.0:
        return 1.0
    return gc / (c_alpha * ell)


def reaction_tangent_floor(pf_model: Any) -> float:
    """The drive-free part ``2 (1 - xi) Gc / (c_alpha ell)`` of ``PF_R``'s reaction tangent.

    ``PF_R``'s local residual is ``a0 + s0 = s alpha'(d) + (1 - kappa) omega'(d) H`` with
    ``s = Gc / (c_alpha ell)`` and ``alpha = xi d + (1 - xi) d^2``, so its tangent is
    ``K2 = 2 (1 - xi) s + (1 - kappa) omega''(d) H``: AT2 (``xi = 0``) carries ``2 s`` at
    ``H = 0``, AT1 none, PF-CZM (``xi = 2``) ``-2 s``. 0.0 when the model has no parameters.
    """
    params = getattr(pf_model, "Params", None)
    if params is None:
        return 0.0
    try:
        xi = float(params.xi)
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return 2.0 * (1.0 - xi) * crack_energy_scale(pf_model)


@dataclass(frozen=True)
class _ReactionDriver:
    """One forward-Euler damage driver's step-limit data (``_reaction_limited_dt``).

    ``reaction_max``: the PF integrator's 1-slot device field holding ``max(0, max_gp K2)`` of
    its last ``PF_R`` (``enable_reaction_max``). ``scale``: ``rho_reac / min(eta s)`` over
    the driver's owners, so ``lambda_reac = scale * K2`` bounds the shared reaction.
    ``floor``: ``max(0, sum of reaction_tangent_floor)`` over the
    families this driver assembles, the bound before the first ``PF_R`` has run. ``dt_diff``:
    its diffusion limit (with ``cfl_factor``), or ``None`` when no length scale is known.
    ``tag``: the driver's field triplet (``SPALL`` / ``SHEAR``). ``k2``: the tangent last read
    from ``reaction_max`` (one device read per driver per step, right after ``PF_R``).
    """

    reaction_max: Any
    scale: float
    floor: float
    dt_diff: float | None
    tag: Any = None
    k2: list[float | None] = field(default_factory=lambda: [None])

    def read_k2(self) -> float:
        """Read the device maximum (never below ``floor``) and remember it."""
        k2 = max(float(self.reaction_max[0]), self.floor)
        self.k2[0] = k2
        return k2

    def last_k2(self) -> float:
        """The tangent last read, or a fresh read before the first one."""
        k2 = self.k2[0]
        return self.read_k2() if k2 is None else k2


class ExplicitForwardEulerPFFStrategy(ExplicitDynamicPFFStrategy):
    """Explicit dynamics with one forward-Euler damage sweep per driver per step."""

    # Class-level so strategies built without initialize (test doubles) step at _dt_base.
    _reaction_drivers: tuple[_ReactionDriver, ...] = ()
    _reaction_governs_logged: bool = False
    # Host scalars of the last ``_reaction_limited_dt``: the base step it was capped by and, per
    # driver, (tag, diffusion limit, its bound, K2 used). Read by the progress diagnostics only.
    _last_dt_bounds: tuple[float, tuple[tuple[Any, float | None, float, float], ...]] | None = None
    _owned_pf_op: OwnedForwardEulerPhaseOperator | None = None
    # ``solver.time.damage_subcycling`` when enabled, else None (one sweep per step).
    _subcycling: Any = None
    # Subcycling host controls, checkpointed (``_checkpoint_controls``): the damage-increment
    # cap on the next step (None while inactive) and each driver's reaction tangent.
    _subcycle_dt_cap: float | None = None
    _subcycle_k2_spall: float | None = None
    _subcycle_k2_shear: float | None = None
    # Diagnostics of the last subcycled step: (sub-sweeps, bound that set dt, its value).
    _last_subcycle: tuple[int, str, float] | None = None
    # Stable damage step of the last ``_subcycled_dt`` (smallest driver bound).
    _subcycle_dt_damage: float = math.inf
    # Largest nodal damage increase of the last subcycled step, and the run's sub-sweep redos.
    _last_damage_increase: float = 0.0
    _subcycle_redos: int = 0
    _subcycle_cap_logged: bool = False

    def __init__(self, config: SimConfig, components: Any) -> None:
        super().__init__(config, components)
        phase = getattr(components, "fe_operators", {}).get("phase_field")
        self._owned_pf_op = phase if isinstance(phase, OwnedForwardEulerPhaseOperator) else None
        time_cfg = getattr(getattr(config, "solver", None), "time", None)
        subcycling = getattr(time_cfg, "damage_subcycling", None)
        self._subcycling = subcycling if getattr(subcycling, "enabled", False) is True else None
        self._subcycle_snapshots: dict[str, Any] = {}
        self._subcycle_stats: Any = None
        # Units: both viscosities are TIME-dimensioned (c_alpha b / G-scaled eta).
        # eta_t: spall driver; eta_s: shear/ASB driver (coupled mode only).
        self._pf_viscosity: float = 0.0
        self._pf_viscosity_asb: float = 0.0
        self._erosion_execution_step: int | None = None

    def initialize(self) -> None:
        """Run the base setup, then fill the lumped damage mass ``int eta Gc/(c_alpha ell) N_k``.

        ``sim.Mass_phi`` uses ``pf_viscosity`` (eta_t); in coupled mode
        ``sim.Mass_phi_shear`` uses ``pf_viscosity_asb`` (eta_s). The kernel
        enforces ``eta > 0`` per node, so the sweep's division is safe.
        """
        super().initialize()

        physics_damage = getattr(getattr(self.config, "physics", None), "damage", None)
        self._pf_viscosity = float(getattr(physics_damage, "pf_viscosity", 0.0) or 0.0)
        self._pf_viscosity_asb = float(getattr(physics_damage, "pf_viscosity_asb", 0.0) or 0.0)

        if self._pf_op is not None:
            integrator = getattr(self._pf_op, "integrator", None)
            if integrator is not None and hasattr(integrator, "lumped_damage_mass"):
                constit = getattr(self._sim, "Constit", None)
                if self._owned_pf_op is not None:
                    self._owned_pf_op.lumped_damage_mass()
                    logger.info(
                        "ExplicitForwardEulerPFFStrategy: lumped shared spall capacity for %d owners",
                        len(self._owned_pf_op.capacities),
                    )
                else:
                    scale_t = crack_energy_scale(getattr(constit, "PF_Spall", None))
                    integrator.lumped_damage_mass(self._pf_viscosity * scale_t)
                    logger.info(
                        "ExplicitForwardEulerPFFStrategy: lumped spall damage-mass filled "
                        "(eta_t=%.3e, Gc/(c_alpha ell)=%.3e) into sim.Mass_phi",
                        self._pf_viscosity,
                        scale_t,
                    )

                pf_type = getattr(physics_damage, "pf_type", None)
                if pf_type == "coupled" and self._pf_viscosity_asb > 0.0:
                    sim = self._sim
                    mass_phi_shear = getattr(sim, "Mass_phi_shear", None)
                    if mass_phi_shear is not None:
                        scale_s = crack_energy_scale(getattr(constit, "PF_ASB", None))
                        integrator.lumped_damage_mass(
                            self._pf_viscosity_asb * scale_s, mass_phi_shear
                        )
                        logger.info(
                            "ExplicitForwardEulerPFFStrategy: lumped shear damage-mass "
                            "filled (eta_s=%.3e) into sim.Mass_phi_shear",
                            self._pf_viscosity_asb,
                        )

        if self.parallel_run is not None:
            self.parallel_run.assemble(self._sim.Mass_phi)
            if self._coupled_pf:
                self.parallel_run.assemble(self._sim.Mass_phi_shear)
        self._setup_reaction_limit()
        if self._subcycling is not None:
            self._check_subcycling_route()

    def _check_subcycling_route(self) -> None:
        """Refuse damage subcycling where the strategy cannot bound each sub-sweep.

        The grouped per-material route (``OwnedForwardEulerPhaseOperator``) runs the damage
        inside its transactional trial and is not subcycled. Every phase driver needs its
        reaction-limit data, or the stable sub-step would be unknown.
        """
        if self._owned_pf_op is not None:
            raise ValueError(
                "solver.time.damage_subcycling is not supported on the grouped per-material "
                "explicit spall route; disable it there"
            )
        expected = 1 + int(self._coupled_pf and self._pf_op_shear is not None)
        if self._pf_op is not None and len(self._reaction_drivers) != expected:
            raise ValueError(
                "solver.time.damage_subcycling needs the reaction-limit data of every phase "
                f"driver ({len(self._reaction_drivers)} of {expected} found); check "
                "pf_viscosity / pf_viscosity_asb > 0"
            )
        logger.info(
            "ExplicitForwardEulerPFFStrategy: damage subcycling on (max_substeps=%d, "
            "max_damage_increment=%.3g); the mechanical limits size the step",
            self._subcycling.max_substeps,
            self._subcycling.max_damage_increment,
        )

    def _base_step_damage_cfl_dt(self) -> float | None:
        """``None`` with damage subcycling: the sub-sweeps carry the damage limits instead."""
        if self._subcycling is not None:
            return None
        return super()._base_step_damage_cfl_dt()

    def _setup_reaction_limit(self) -> None:
        """Collect each driver's reaction-limit data (the reference-mesh diffusion limits).

        A driver takes part when its PF integrator records its reaction tangent
        (``enable_reaction_max``, set by the operator factory on this route) and its viscosity
        is positive. The spall driver's
        diffusion limit is the base ``_compute_damage_cfl_dt``; the coupled shear driver's is the
        same formula at ``eta_s`` and the ASB length scale.
        """
        constit = getattr(self._sim, "Constit", None)
        if constit is None:
            return
        nverts = _element_nverts(self._sim)
        rho = _damage_reaction_rho(nverts)
        candidates = [
            (self._pf_op, self._pf_viscosity, "PF_Spall", self._compute_damage_cfl_dt(), SPALL)
        ]
        if self._coupled_pf and self._pf_op_shear is not None and self._pf_viscosity_asb > 0.0:
            ell_s = getattr(getattr(getattr(constit, "PF_ASB", None), "Params", None), "ell", None)
            candidates.append(
                (
                    self._pf_op_shear,
                    self._pf_viscosity_asb,
                    "PF_ASB",
                    self._diffusion_dt(self._pf_viscosity_asb, ell_s, nverts),
                    SHEAR,
                )
            )
        drivers = []
        for op, eta, mass_model, dt_diff, tag in candidates:
            integrator = getattr(op, "integrator", None)
            reaction_max = getattr(integrator, "_f_reaction_max", None)
            if reaction_max is None or not eta > 0.0:
                continue
            floor = 0.0
            for flag, has, model in (
                ("_drive_shear", "has_asb", "PF_ASB"),
                ("_drive_spall", "has_spall", "PF_Spall"),
            ):
                if getattr(integrator, flag, False) and getattr(constit, has, False):
                    floor += reaction_tangent_floor(getattr(constit, model, None))
            # The raw shared maximum is bounded using the smallest owner capacity.
            scale = (
                op.reaction_scale
                if isinstance(op, OwnedForwardEulerPhaseOperator)
                else rho / (eta * crack_energy_scale(getattr(constit, mass_model, None)))
            )
            drivers.append(_ReactionDriver(reaction_max, scale, max(floor, 0.0), dt_diff, tag))
        self._reaction_drivers = tuple(drivers)

    def _diffusion_dt(self, eta: float, ell: Any, nverts: int | None) -> float | None:
        """``cfl_factor eta h_min^2 / (C 2 ell^2)``, the base damage limit at ``(eta, ell)``."""
        if ell is None or not float(ell) > 0.0:
            return None
        h_min = self._estimate_min_element_length(self._sim)
        if h_min is None or not h_min > 0.0:
            return None
        ell = float(ell)
        return (
            self._cfl_factor
            * eta
            * h_min
            * h_min
            / (_damage_cfl_constant(nverts) * 2.0 * ell * ell)
        )

    def _reaction_limited_dt(self) -> float:
        """The base step, limited by each driver's diffusion + reaction forward-Euler bound.

        Forward Euler on ``M phidot = -R(phi)`` is stable for ``dt lambda_max(M^-1 dR/dphi) <= 2``.
        With ``M = eta s HRZ(int N^2)`` the diffusion part is bounded by ``2 cfl / dt_diff`` and
        the reaction part ``K2 N_i N_j`` by ``lambda_reac = rho_reac K2 / (eta s)``, ``K2`` the
        largest local reaction tangent of the last ``PF_R`` (one step old, the scalar
        ``_damage_substeps`` read after it, never below the drive-free ``floor``). The two parts
        together bound ``lambda_max``, so ``dt = dt_diff / (1 + lambda_reac dt_diff / (2 cfl))``,
        which is ``dt_diff`` at ``K2 <= 0`` (e.g. ``H = 0`` on AT1 and PF-CZM). Elements whose
        nodes are all within ``_REACTION_SATURATION_ROOM`` of 1 are left out of ``K2``: the clamp
        and irreversibility hold their nodes, so any overshoot there is bounded by that room
        (``PFIntegratorBase.enable_reaction_max``); the sub-sweep counts use the same ``K2``.
        ``dt_diff`` is the
        reference-mesh limit, also on a deformed total-Lagrangian mesh (the operator is assembled
        on the reference configuration). Capped by ``_dt_base``, which this method never writes
        (it keeps the mechanical / spall-diffusion base step).
        """
        dt = float(self._dt_base)
        dt_cap = dt
        bounds = []
        for driver in self._reaction_drivers:
            bound, lam, k2 = self._driver_bound(driver)
            dt = min(dt, bound)
            bounds.append((driver.tag, driver.dt_diff, bound, k2))
            self._check_dt_floor(
                dt,
                lambda d=driver, lam=lam: self._reaction_source(d, lam),
                bound=lambda d=driver, lam=lam: self._reaction_bound_name(d, lam),
            )
        self._last_dt_bounds = (dt_cap, tuple(bounds))
        if dt < dt_cap and not self._reaction_governs_logged:
            self._reaction_governs_logged = True
            logger.info(
                "ExplicitForwardEulerPFFStrategy: the damage reaction limit governs from step %d "
                "(dt=%.6e < %.6e)",
                self._step_number(),
                dt,
                dt_cap,
            )
        return dt

    def _driver_bound(self, driver: _ReactionDriver) -> tuple[float, float, float]:
        """``(bound, lambda_reac, K2)``: one driver's forward-Euler step at its last tangent.

        ``bound = dt_diff / (1 + lambda_reac dt_diff / (2 cfl))`` puts the sweep's stability
        number at ``cfl_factor`` (``_reaction_limited_dt``).
        """
        two_cfl = 2.0 * self._cfl_factor
        k2 = driver.last_k2()
        lam = max(driver.scale * k2, 0.0)
        bound = math.inf
        if driver.dt_diff is not None:
            # At lam = 0 this is the driver's own diffusion limit: the coupled shear driver's
            # (eta_s, ell_s) is not in _dt_base, which carries the spall one only.
            bound = driver.dt_diff / (1.0 + lam * driver.dt_diff / two_cfl)
        elif lam > 0.0:
            bound = two_cfl / lam
        return bound, lam, k2

    def _subcycled_dt(self) -> float:
        """The base step of a subcycled step: the mechanical limit, capped for the damage.

        ``_dt_base`` carries the mechanical limits only (``_base_step_damage_cfl_dt``). It is
        capped by ``max_substeps`` times the stable damage step ``dt_damage`` (the smallest
        driver bound at the last tangents) and by the damage-increment cap of the last step.
        Records the bound that set it, with the driver bounds, for the progress line.

        The dt floor is checked against ``max_substeps`` times each driver bound, the step that
        bound allows the run to take: a damage sub-step far below the mechanical step is what
        subcycling is for, and only a mechanical step driven towards zero is a stall.
        """
        dt_mech = float(self._dt_base)
        dt_damage = math.inf
        bounds = []
        for driver in self._reaction_drivers:
            bound, lam, k2 = self._driver_bound(driver)
            dt_damage = min(dt_damage, bound)
            bounds.append((driver.tag, driver.dt_diff, bound, k2))
            n_max = self._subcycling.max_substeps
            self._check_dt_floor(
                n_max * bound,
                lambda d=driver, lam=lam, b=bound, n=n_max: (
                    f"It is max_substeps = {n} times the damage sub-step {b:.3e} s. "
                    + self._reaction_source(d, lam)
                ),
                bound=lambda d=driver, lam=lam: self._reaction_bound_name(d, lam),
            )
        self._last_dt_bounds = (dt_mech, tuple(bounds))
        candidates = [("mechanical limit", dt_mech)]
        if math.isfinite(dt_damage):
            candidates.append(
                (
                    f"max_substeps x damage step ({self._subcycling.max_substeps} x "
                    f"{dt_damage:.4e} s)",
                    self._subcycling.max_substeps * dt_damage,
                )
            )
        if self._subcycle_dt_cap is not None:
            candidates.append(("damage-increment cap", float(self._subcycle_dt_cap)))
        source, dt = min(candidates, key=lambda item: item[1])
        self._subcycle_dt_damage = dt_damage
        self._last_subcycle = (0, source, dt)
        return dt

    def _substep_count(self, dt: float, dt_damage: float) -> int:
        """Sub-sweeps of ``dt`` that keep each at most ``dt_damage`` (within the count slack)."""
        if not math.isfinite(dt_damage) or dt_damage <= 0.0:
            return 1
        return max(1, math.ceil(dt / dt_damage * (1.0 - _SUBSTEP_COUNT_RTOL)))

    def _reaction_bound_name(self, driver: _ReactionDriver, lam: float) -> str:
        """``"Phi reaction (K2 = ...)"``, or ``"Phi_shear diffusion"`` at a nonpositive tangent."""
        name = getattr(driver.tag, "phi", driver.tag)
        if lam > 0.0:
            return f"{name} reaction (K2 = {driver.last_k2():.3e})"
        return f"{name} diffusion"

    def _reaction_source(self, driver: _ReactionDriver, lam: float) -> str:
        """``ExplicitDtCollapse`` detail of a driver's damage bound."""
        dt_diff = "none" if driver.dt_diff is None else f"{driver.dt_diff:.3e} s"
        return (
            f"The forward-Euler damage bound of the {getattr(driver.tag, 'phi', driver.tag)} "
            f"driver sets it: largest Gauss-point reaction tangent K2 = {driver.last_k2():.3e} "
            f"(a device maximum over the live, unsaturated elements; floor {driver.floor:.3e}), lambda_reac = "
            f"{lam:.3e} 1/s, reference diffusion limit {dt_diff}. "
            "solver.time.min_dt_ratio moves this floor."
        )

    def _stability_number(self, driver: _ReactionDriver, dt: float, k2: float) -> float:
        """``dt (lambda_diff + lambda_reac) / 2``: the sweep of ``driver`` is stable when <= 1."""
        lam = max(driver.scale * k2, 0.0)
        if driver.dt_diff is not None:
            lam += 2.0 * self._cfl_factor / driver.dt_diff
        return 0.5 * dt * lam

    def _read_global_k2(self, driver):
        value = driver.read_k2()
        if self.parallel_run is not None:
            value = driver.k2[0] = self.parallel_run.reduce("max", value)
        return value

    def _damage_substeps(self, field_tag: FieldTriplet) -> int:
        """Sweeps this step's damage update of ``field_tag`` needs, from the tangent ``PF_R`` just reduced.

        The step was sized with the previous step's tangent. When this step's own tangent (read
        here, the driver's one device read per step) makes the sweep unstable (stability number
        ``r > 1``, e.g. a drive that jumps at impact onset), the sweep is split into
        ``ceil(r / cfl_factor)`` sub-sweeps at frozen mechanics, each back on the
        ``cfl_factor`` bound. 1 otherwise, and for a driver without reaction data.
        """
        for driver in self._reaction_drivers:
            if driver.tag is field_tag:
                r = self._stability_number(driver, float(self._dt), self._read_global_k2(driver))
                if r > 1.0:
                    return math.ceil(r / self._cfl_factor)
                return 1
        return 1

    def _get_damage_viscosity(self) -> float | None:
        if self._owned_pf_op is not None:
            return self._owned_pf_op.diffusion_viscosity
        return super()._get_damage_viscosity()

    def _get_pf_length_scale(self) -> float | None:
        if self._owned_pf_op is not None:
            return self._owned_pf_op.length_scale
        return super()._get_pf_length_scale()

    def _initial_grouped_explicit_dt(self) -> float:
        self._refresh_deformed_cfl()
        return self._resolve_explicit_dt(self._time, self._reaction_limited_dt())

    def _restore_explicit_retry_controls(self) -> None:
        self._reaction_drivers[0].k2[0] = self._saved_reaction_k2
        if self._erosion is not None:
            self._erosion.restore_contact_trial()

    def _reduce_additional_explicit_status(self, status_field) -> None:
        from tifem.Sim_managers.strategies._explicit_kernels import reduce_explicit_phase_status

        reduce_explicit_phase_status(self._owned_pf_op.trial_failure, status_field)

    def _advance_explicit_trial(self) -> StepResult:
        result = super()._advance_explicit_trial()
        if self._owned_pf_op is not None:
            self._owned_pf_op.trial_failure.fill(0)
            self._forward_euler_damage(SPALL)
        return result

    def _checkpoint_controls(self) -> dict[str, int | float | None]:
        """The base controls plus the reaction tangent of each driver and, with damage
        subcycling, the damage-increment cap.

        The next step is sized from them, so a restart that dropped them would step differently
        from the uninterrupted run. The grouped route saves its tangent as a state field
        (``OwnedForwardEulerPhaseOperator.checkpoint_state_fields``).
        """
        controls = super()._checkpoint_controls()
        if self._subcycling is not None:
            controls["_subcycle_dt_cap"] = self._subcycle_dt_cap
            controls["_subcycle_k2_spall"] = self._subcycle_k2_spall
            if self._coupled_pf and self._pf_op_shear is not None:
                controls["_subcycle_k2_shear"] = self._subcycle_k2_shear
        elif self._owned_pf_op is None:
            for driver in self._reaction_drivers:
                controls[self._reaction_control(driver)] = driver.k2[0]
        return controls

    @staticmethod
    def _reaction_control(driver: _ReactionDriver) -> str:
        return "_reaction_k2_shear" if driver.tag is SHEAR else "_reaction_k2_spall"

    def _checkpoint_load(self) -> tuple[int, float, float] | None:
        result = super()._checkpoint_load()
        if result is None:
            return None
        if self._owned_pf_op is not None:
            self._reaction_drivers[0].read_k2()
        elif self._subcycling is not None:
            for driver in self._reaction_drivers:
                driver.k2[0] = (
                    self._subcycle_k2_shear if driver.tag is SHEAR else self._subcycle_k2_spall
                )
        else:
            self._restore_reaction_tangents(self._checkpoint_mgr.restored_controls)
        return result

    def _restore_reaction_tangents(self, controls: dict[str, int | float | None]) -> None:
        """Take each driver's tangent from the restored ``controls``.

        A checkpoint of an earlier version lacks them. The tangent of the restored state replaces
        them: the last sweep of the earlier run measured it before it advanced the damage, so
        the two differ where the damage grew in that sweep, and a warning says so.
        """
        missing = []
        for driver in self._reaction_drivers:
            driver.k2[0] = controls.get(self._reaction_control(driver))
            if driver.k2[0] is None:
                missing.append(driver)
        for driver in missing:
            op = self._pf_op_shear if driver.tag is SHEAR else self._pf_op
            driver.reaction_max.fill(0.0)
            op.assemble_residual(x=None, state=None, out_r=None)
            self._read_global_k2(driver)
        if missing:
            logger.warning(
                "The checkpoint does not hold the damage reaction tangent that limits the next "
                "step; it is taken from the restored state (K2 = %s). While the damage grows the "
                "first step may differ from that of the uninterrupted run",
                ", ".join(f"{driver.last_k2():.6e}" for driver in missing),
            )

    def _finalize_explicit_trial(self, result: StepResult) -> None:
        """Accept erosion and publish its ledger row together. See lesson L20261112-gz35."""
        if self._erosion is None:
            super()._finalize_explicit_trial(result)
            return
        snapshot = self._erosion.capture_host_state()
        first_row = len(self._erosion.rows)
        try:
            step = self._erosion_execution_step
            if step is None:
                step = result.step
            self._erosion.pass_(step, result.time, defer_output=True)
            super()._finalize_explicit_trial(result)
            self._erosion.publish_rows(first_row)
        except Exception:
            self._erosion.restore_host_state(snapshot)
            raise

    def _step(self) -> StepResult:
        """One step: mechanics + one forward-Euler damage sweep (``iterations == 1``)."""
        if self._owned_pf_op is not None:
            self._saved_reaction_k2 = self._reaction_drivers[0].k2[0]
            cfl = self._dt_base, self._reaction_governs_logged
            erosion = self._erosion
            if erosion is not None:
                erosion.capture_contact_trial()
            try:
                result = ExplicitDynamicStrategy._step(self)
            except Exception:
                self._restore_explicit_retry_controls()
                self._dt_base, self._reaction_governs_logged = cfl
                raise
            return result
        # dt = min(dt_mech, dt_damage(max K2))
        dt_base = None
        if self._subcycling is not None:
            self._refresh_deformed_cfl()
            dt_base = self._subcycled_dt()
        elif self._reaction_drivers:
            # A deformed-mesh CFL rescale of _dt_base runs first; an explicit dt_base would skip
            # it inside _resolve_explicit_dt.
            refresh = getattr(self, "_refresh_deformed_cfl", None)
            if callable(refresh):
                refresh()
            dt_base = self._reaction_limited_dt()
        self.dt = self._resolve_explicit_dt(self._time, dt_base)
        step = self._step_count + 1
        t = self._step_end_time()
        self._update_bcs(t)

        self._mechanical_step()

        # Per-driver histories H_t, H_s never mix.
        if self._uses_history:
            self._update_history(SPALL)
            if self._coupled_pf:
                self._update_history(SHEAR)

        if self._pf_op is not None and self._subcycling is not None:
            self._subcycled_damage_update()
        elif self._pf_op is not None:
            self._forward_euler_damage(SPALL)
            # The kernel already applies irreversibility; the inherited call is
            # idempotent and keeps the implicit path's side effects.
            self._enforce_irreversibility(SPALL)
            self._apply_damage_dirichlet(SPALL)
            self._debug_refresh("Phi")

            # Shear sweep after spall: PF_R for shear reads the updated spall Phi.
            if self._coupled_pf and self._pf_op_shear is not None:
                self._forward_euler_damage(SHEAR)
                self._enforce_irreversibility(SHEAR)
                self._apply_damage_dirichlet(SHEAR)

        self._raise_on_nonfinite_damage_input(t)
        self._erosion_pass(t)

        self._swap_state()

        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=True,
            iterations=1,
            residual_norm=0.0,
        )

    def _advance_execution_step(self, step: int) -> StepResult:
        if self._owned_pf_op is None or self._erosion is None:
            return super()._advance_execution_step(step)
        accepted_step = self._step_count
        self._erosion_execution_step = step + 1
        try:
            return super()._advance_execution_step(step)
        except Exception:
            self._step_count = accepted_step
            raise
        finally:
            self._erosion_execution_step = None

    def _log_progress(
        self,
        step: int,
        dt: float,
        total_time: float,
        now: float,
        wall_start: float,
        last: tuple[float, int],
    ) -> tuple[float, int]:
        mark = super()._log_progress(step, dt, total_time, now, wall_start, last)
        logger.info("%s", self._dt_bounds_line(step, dt))
        return mark

    def _dt_bounds_line(self, step: int, dt: float) -> str:
        """The progress companion line: which stability bound set ``dt`` and the others' values.

        Built from host scalars only (the last deformed-mesh check, the last
        ``_reaction_limited_dt`` and the K2 values it used), so it never reads the device. The
        printed P-wave bound already carries the Courant number ``_mech_courant``; the closing
        Courant field states the step taken against the bare stability length,
        ``_mech_courant * dt / bound``, which the deformed-mesh check lets rise to
        ``_courant_max`` before it cuts dt.
        """
        dt_mech0 = getattr(self, "_cfl_dt_mech0", None)
        limits = getattr(self, "_cfl_last", None)
        if limits is not None:
            mech = f"P-wave {limits.dt_mech:.4e} s (h/h0 {limits.ratio:.4f})"
        elif dt_mech0 is not None:
            mech = f"P-wave {dt_mech0:.4e} s (reference mesh)"
        else:
            mech = "P-wave n/a"
        parts = [f"step {step} dt bounds: {mech}"]
        bounds = self._last_dt_bounds
        mech_bound = dt_mech0 if limits is None else limits.dt_mech
        if self._subcycling is not None:
            parts += self._subcycle_bounds_parts(dt, bounds)
            return "; ".join([*parts, self._courant_part(dt, mech_bound)])
        dt_cap = float(self._dt_base) if bounds is None else bounds[0]
        governing = None
        for tag, dt_diff, bound, k2 in () if bounds is None else bounds[1]:
            name = getattr(tag, "phi", tag)
            diff = "none" if dt_diff is None else f"{dt_diff:.4e} s"
            parts.append(
                f"{name}: reference diffusion {diff}, reaction-limited {bound:.4e} s, K2 {k2:.4e}"
            )
            if bound < dt_cap and (governing is None or bound < governing[1]):
                kind = "diffusion" if dt_diff is not None and bound == dt_diff else "reaction"
                governing = (f"{name} {kind}", bound)
        if governing is not None:
            source = governing[0]
        else:
            dt_damage0 = getattr(self, "_cfl_dt_damage0", None)
            if dt_damage0 is not None and dt_cap >= dt_damage0 * (1.0 - 1e-12):
                source = "reference spall diffusion"
            elif mech_bound is not None and dt_cap >= mech_bound * (1.0 - 1e-12):
                source = "P-wave"
            else:
                source = "base step (P-wave at the last deformed-mesh cut, or solver.time.dt)"
        governing_dt = dt_cap if governing is None else governing[1]
        if dt < governing_dt * (1.0 - 1e-9):
            source += ", clipped to an event"
        parts.append(f"dt {dt:.4e} s set by {source}")
        parts.append(self._courant_part(dt, mech_bound))
        return "; ".join(parts)

    def _courant_part(self, dt: float, mech_bound: float | None) -> str:
        """The Courant number of the step taken on the smallest element, with the rescale rule.

        ``_mech_courant * dt / mech_bound`` is ``dt c / h`` at the last deformed-mesh check (or on
        the reference mesh before the first one). The check runs every ``_CFL_REFRESH_INTERVAL``
        steps and cuts dt back to ``_mech_courant`` only once this number exceeds
        ``_courant_max``, so values between the two are expected. ``limit`` is the largest stable
        value of the mesh as last measured, 1 where it is larger or not measured.
        """
        if mech_bound is None or not mech_bound > 0.0:
            return "Courant number n/a"
        courant = self._mech_courant * dt / mech_bound
        if getattr(self, "_cfl_last", None) is not None:
            where = "at the last deformed-mesh check"
        else:
            where = "of the reference mesh"
        if self.__dict__.get("_cfl_h0") is None:
            rule = "no deformed-mesh rescale on this route"
        else:
            rule = (
                f"dt rescaled to {self._rescale_target()} when above "
                f"{self._courant_max:.3g} at a check every {_CFL_REFRESH_INTERVAL} steps"
            )
        limit = min(1.0, self._stable_courant)
        return (
            f"Courant number {courant:.3f} on the smallest element {where} "
            f"(limit {limit:.3g}; {rule})"
        )

    def _rescale_target(self) -> str:
        if self._mech_courant < self._cfl_factor:
            return f"{self._mech_courant:.3g} (cfl_factor {self._cfl_factor:g} is unstable here)"
        return f"cfl_factor {self._cfl_factor:g}"

    def _subcycle_bounds_parts(self, dt: float, bounds: Any) -> list[str]:
        """The subcycled tail of the progress line: damage bounds, N, what set the step."""
        parts = []
        for tag, dt_diff, bound, k2 in () if bounds is None else bounds[1]:
            name = getattr(tag, "phi", tag)
            diff = "none" if dt_diff is None else f"{dt_diff:.4e} s"
            parts.append(
                f"{name}: reference diffusion {diff}, damage step {bound:.4e} s, K2 {k2:.4e}"
            )
        cap = self._subcycle_dt_cap
        parts.append(
            f"damage-increment cap {'off' if cap is None else f'{cap:.4e} s'} (last increase "
            f"{self._last_damage_increase:.3g}, limit {self._subcycling.max_damage_increment:g})"
        )
        n_sub, source, dt_set = self._last_subcycle or (1, "mechanical limit", dt)
        if dt < dt_set * (1.0 - 1e-9):
            source += ", clipped to an event"
        parts.append(
            f"dt {dt:.4e} s set by {source}; {n_sub} damage sub-sweeps of {dt / n_sub:.4e} s "
            f"({self._subcycle_redos} redos so far)"
        )
        return parts

    def _record_step_diagnostics(
        self, *, step: int, result: StepResult, wrote_output: bool
    ) -> None:
        if self._owned_pf_op is not None and self._erosion is not None:
            self._erosion.publish_pending_events()
        super()._record_step_diagnostics(step=step, result=result, wrote_output=wrote_output)

    def _rebuild_damage_mass(self) -> list[Any]:
        """Re-lump the damage masses (eroded elements excluded); return the rebuilt fields."""
        if self._owned_pf_op is not None:
            self._owned_pf_op.lumped_damage_mass(validate=False)
            return [self._sim.Mass_phi]
        integrator = getattr(self._pf_op, "integrator", None) if self._pf_op is not None else None
        if integrator is None or not hasattr(integrator, "lumped_damage_mass"):
            return []
        sim = self._sim
        constit = getattr(sim, "Constit", None)
        rebuilt = []
        mass_phi = getattr(sim, "Mass_phi", None)
        if mass_phi is not None and self._pf_viscosity > 0.0:
            scale_t = crack_energy_scale(getattr(constit, "PF_Spall", None))
            integrator.lumped_damage_mass(self._pf_viscosity * scale_t)
            rebuilt.append(mass_phi)
        mass_phi_shear = getattr(sim, "Mass_phi_shear", None)
        if self._coupled_pf and mass_phi_shear is not None and self._pf_viscosity_asb > 0.0:
            scale_s = crack_energy_scale(getattr(constit, "PF_ASB", None))
            integrator.lumped_damage_mass(self._pf_viscosity_asb * scale_s, mass_phi_shear)
            rebuilt.append(mass_phi_shear)
        return rebuilt

    def _forward_euler_damage(self, field_tag: FieldTriplet = SPALL) -> None:
        """Assemble ``R = +dPi/dphi`` (no operator update, no solve), then run the forward-Euler kernel."""
        sim = self._sim
        if field_tag == SHEAR:
            op = self._pf_op_shear
            mass_attr = "Mass_phi_shear"
        else:
            op = self._pf_op
            mass_attr = "Mass_phi"
        if op is None:
            return

        phi_field = getattr(sim, field_tag.phi, None)
        phi0_field = getattr(sim, field_tag.phi0, None)
        force_field = getattr(sim, field_tag.force, None)
        mass_field = getattr(sim, mass_attr, None)
        if phi_field is None or phi0_field is None or force_field is None or mass_field is None:
            return

        if self.parallel_run is not None:
            self.parallel_run.expect_assembly(force_field)

        # PF_R assembles at Phi + dPhi; zero dPhi so it assembles at Phi. On this route dPhi is
        # normally not allocated (allocation_route) and PF_R reads Phi alone.
        dphi_field = getattr(sim, field_tag.dphi, None)
        if dphi_field is not None:
            dphi_field.fill(0.0)

        # Coupled PF_R reads the other driver's damage, so zero both dPhi fields.
        if self._coupled_pf:
            dphi_spall = getattr(sim, "dPhi", None)
            dphi_shear = getattr(sim, "dPhi_shear", None)
            if dphi_spall is not None:
                dphi_spall.fill(0.0)
            if dphi_shear is not None:
                dphi_shear.fill(0.0)

        # PF_R reduces this sweep's largest reaction tangent into it (the next step's limit).
        reaction_max = getattr(getattr(op, "integrator", None), "_f_reaction_max", None)
        if reaction_max is not None:
            reaction_max.fill(0.0)

        # Residual only: the sweep reads no K_phi, so the PF operator is never updated (and the
        # route allocates no KPF / PF_GlobalDiag).
        op.assemble_residual(x=None, state=None, out_r=None)

        # Lazy import: the kernel must be decorated after ``ti.init()``.
        from tifem.Sim_managers.strategies._forward_euler_pff_kernel import (
            forward_euler_damage_kernel,
        )

        # phi0_field is phi_field itself when the archive is in place (allocation_route): the
        # kernel reads each node's old value before it writes it, and Phi is unchanged between
        # the last swap and this sweep.
        if self.parallel_run is not None:
            self.parallel_run.assemble(force_field)
        n_sub = self._damage_substeps(field_tag) if self._reaction_drivers else 1
        dt_sub = float(self._dt) / n_sub
        trial_failure = self._owned_pf_op.trial_failure if self._owned_pf_op is not None else None
        partial_support = self._owned_pf_op is not None and self._owned_pf_op.partial_support
        forward_euler_damage_kernel(
            phi_field,
            phi0_field,
            force_field,
            mass_field,
            dt_sub,
            trial_failure=trial_failure,
            partial_support=partial_support,
        )
        # phase_field Dirichlet values hold after every sweep (never below the swept phase).
        prescribed = prescribed_phase_of(op)
        if prescribed is not None:
            prescribed.refresh(phi_field)
            prescribed.pin(phi_field)
        self._debug_refresh(field_tag.phi)
        if n_sub > 1:
            logger.info(
                "ExplicitForwardEulerPFFStrategy: step %d, %s damage sweep split into %d "
                "sub-sweeps (the reaction tangent grew past the step's bound)",
                self._step_number(),
                field_tag.phi,
                n_sub,
            )
            for _ in range(n_sub - 1):
                if reaction_max is not None:
                    reaction_max.fill(0.0)
                op.assemble_residual(x=None, state=None, out_r=None)
                if self.parallel_run is not None:
                    self.parallel_run.assemble(force_field)
                forward_euler_damage_kernel(
                    phi_field,
                    phi0_field,
                    force_field,
                    mass_field,
                    dt_sub,
                    trial_failure=trial_failure,
                    partial_support=partial_support,
                )
                if prescribed is not None:
                    prescribed.refresh(phi_field)
                    prescribed.pin(phi_field)
                self._debug_refresh(field_tag.phi)
            # The next step is sized with the tangent after the last sub-sweep. On ranks this
            # is the tangent of the rank's own elements, which ``ParallelRun.finish_step``
            # replaces by the largest of all ranks at the end of the step.
            if reaction_max is not None:
                reaction_max.fill(0.0)
                op.assemble_residual(x=None, state=None, out_r=None)
                for driver in self._reaction_drivers:
                    if driver.tag is field_tag:
                        driver.read_k2()

    def _subcycle_fields(self) -> list[tuple[FieldTriplet, Any, Any, Any, Any, Any, Any]]:
        """Per phase driver, in sweep order: ``(tag, op, phi, force, mass, reaction_max, driver)``."""
        sim = self._sim
        entries = [(SPALL, self._pf_op, "Mass_phi")]
        if self._coupled_pf and self._pf_op_shear is not None:
            entries.append((SHEAR, self._pf_op_shear, "Mass_phi_shear"))
        fields = []
        for tag, op, mass_attr in entries:
            phi = getattr(sim, tag.phi, None)
            force = getattr(sim, tag.force, None)
            mass = getattr(sim, mass_attr, None)
            if op is None or phi is None or force is None or mass is None:
                continue
            reaction_max = getattr(getattr(op, "integrator", None), "_f_reaction_max", None)
            driver = next((d for d in self._reaction_drivers if d.tag is tag), None)
            fields.append((tag, op, phi, force, mass, reaction_max, driver))
        return fields

    def _subcycle_buffers(self, fields: list[tuple]) -> tuple[dict[str, Any], Any]:
        """Device copies of each damage field at the start of the sweeps, and the stats vector.

        Built on first use. ``stats`` holds per driver ``[K2 max, damage increase max]``.
        """
        import taichi as ti

        from tifem.Sim_managers.strategies.explicit_dynamic import _like_field

        for tag, _, phi, *_ in fields:
            if tag.phi not in self._subcycle_snapshots:
                self._subcycle_snapshots[tag.phi] = _like_field(phi)
        if self._subcycle_stats is None:
            self._subcycle_stats = ti.field(ti.f64, shape=4)
        return self._subcycle_snapshots, self._subcycle_stats

    def _subcycled_damage_update(self) -> None:
        """Advance every damage field over the step ``dt`` in ``N`` forward-Euler sub-sweeps.

        The displacement, stress and drive histories stay at this step's values (the mechanics
        and ``_update_history`` ran before). Each sub-sweep of ``dt / N`` runs the drivers in
        the order of one unsubcycled step: spall ``PF_R`` and sweep, then the shear ``PF_R``
        (which reads the updated spall field) and sweep, each followed by its prescribed values
        and crack Dirichlet pins. ``N = ceil(dt / dt_damage)``, ``dt_damage`` the stable step at
        the tangents of the last step.

        Stability of every sub-sweep: ``PF_R`` max-reduces the reaction tangent of the state it
        assembles at into the driver's ``reaction_max``, which is cleared once per attempt, so
        after the sweeps it holds the largest tangent any sub-sweep used. With it the host
        checks the stability number of the sub-step ``dt / N`` (one read per mechanical step,
        no read inside the sweeps). Above 1 (a tangent that grew inside the step past the
        estimate, e.g. a drive that jumps at onset) the damage fields go back to their values
        at the start of the sweeps, and the sweeps are redone with
        ``N' = ceil(N r / cfl_factor)``; only the damage is redone, the mechanics is frozen.
        The largest tangent of the accepted sweeps sizes the next step, and the largest nodal
        damage increase sets the damage-increment cap on it (``_update_increment_cap``).
        """
        from tifem.Sim_managers.strategies._damage_subcycle_kernels import (
            store_max_increase,
            store_reaction_max,
        )
        from tifem.Sim_managers.strategies._forward_euler_pff_kernel import (
            forward_euler_damage_kernel,
        )

        fields = self._subcycle_fields()
        if not fields:
            return
        snapshots, stats = self._subcycle_buffers(fields)
        sim = self._sim
        for tag, _, phi, *_ in fields:
            snapshots[tag.phi].copy_from(phi)
            # PF_R assembles at Phi + dPhi; dPhi is normally not allocated on this route.
            dphi = getattr(sim, tag.dphi, None)
            if dphi is not None:
                dphi.fill(0.0)
        prescribed = {tag.phi: prescribed_phase_of(op) for tag, op, *_ in fields}

        dt = float(self._dt)
        n_sub = self._substep_count(dt, self._subcycle_dt_damage)
        redos = 0
        while True:
            for *_, reaction_max, _ in fields:
                if reaction_max is not None:
                    reaction_max.fill(0.0)
            dt_sub = dt / n_sub
            for _ in range(n_sub):
                for tag, op, phi, force, mass, _, _ in fields:
                    op.assemble_residual(x=None, state=None, out_r=None)
                    # phi as its own irreversibility bound: each sub-sweep starts from the last.
                    forward_euler_damage_kernel(phi, phi, force, mass, dt_sub)
                    held = prescribed[tag.phi]
                    if held is not None:
                        held.refresh(phi)
                        held.pin(phi)
                    self._apply_damage_dirichlet(tag)
            for slot, (tag, _, phi, _, _, reaction_max, _) in enumerate(fields):
                if reaction_max is not None:
                    store_reaction_max(stats, 2 * slot, reaction_max)
                store_max_increase(stats, 2 * slot + 1, phi, snapshots[tag.phi])
            values = stats.to_numpy()
            ratio = 0.0
            k2s = []
            for slot, (*_, reaction_max, driver) in enumerate(fields):
                if driver is None or reaction_max is None:
                    k2s.append(None)
                    continue
                k2 = max(float(values[2 * slot]), driver.floor)
                k2s.append(k2)
                ratio = max(ratio, self._stability_number(driver, dt_sub, k2))
            if ratio <= 1.0:
                break
            redos += 1
            if redos > _MAX_SUBCYCLE_REDOS:
                raise RuntimeError(
                    f"{type(self).__name__}: step {self._step_number()}: the damage sub-sweeps "
                    f"stayed unstable after {_MAX_SUBCYCLE_REDOS} redos (stability number "
                    f"{ratio:.3g} at {n_sub} sub-sweeps of {dt_sub:.3e} s)"
                )
            n_prev = n_sub
            n_sub = max(n_sub + 1, math.ceil(n_sub * ratio / self._cfl_factor))
            self._subcycle_redos += 1
            logger.debug(
                "ExplicitForwardEulerPFFStrategy: step %d, damage sub-sweeps redone with %d "
                "instead of %d (the reaction tangent grew inside the step: stability number "
                "%.3g)",
                self._step_number(),
                n_sub,
                n_prev,
                ratio,
            )
            for tag, _, phi, *_ in fields:
                phi.copy_from(snapshots[tag.phi])

        # Each sub-sweep is bounded below by the field it starts from, so the step's sweeps
        # already keep phi >= its start-of-step value; the inherited call keeps the side
        # effects of the unsubcycled step (a no-op on the in-place archive of this route).
        for tag, *_ in fields:
            self._enforce_irreversibility(tag)
        for (tag, *_, driver), k2 in zip(fields, k2s, strict=True):
            if driver is not None and k2 is not None:
                driver.k2[0] = k2
                if tag is SHEAR:
                    self._subcycle_k2_shear = k2
                else:
                    self._subcycle_k2_spall = k2
        increase = max(float(values[2 * slot + 1]) for slot in range(len(fields)))
        self._update_increment_cap(dt, increase)
        source, dt_set = (self._last_subcycle or (0, "mechanical limit", dt))[1:]
        self._last_subcycle = (n_sub, source, dt_set)
        self._last_damage_increase = increase

    def _update_increment_cap(self, dt: float, increase: float) -> None:
        """Set the damage-increment cap on the next step from this step's largest increase.

        Above ``max_damage_increment`` the next step is cut in proportion,
        ``dt max_increment / increase``. While a cap is active and the increase stays below the
        limit, the cap follows the same proportional prediction but grows at most
        ``_INCREMENT_CAP_GROWTH`` per step, and it is dropped once it exceeds the mechanical
        limit. A run whose increase never exceeds the limit never has a cap.
        """
        limit = float(self._subcycling.max_damage_increment)
        cap = self._subcycle_dt_cap
        if increase > limit:
            cap = dt * limit / increase
        elif cap is not None:
            growth = _INCREMENT_CAP_GROWTH
            if increase > 0.0:
                growth = min(growth, limit / increase)
            cap = dt * growth
            if cap >= float(self._dt_base):
                cap = None
        if increase > limit:
            log = logger.debug if self._subcycle_cap_logged else logger.info
            self._subcycle_cap_logged = True
            log(
                "ExplicitForwardEulerPFFStrategy: step %d raised the damage by %.3g > "
                "max_damage_increment %.3g; next step capped at %.4e s",
                self._step_number(),
                increase,
                limit,
                cap,
            )
        self._subcycle_dt_cap = cap

    def _apply_damage_dirichlet(self, field_tag: FieldTriplet = SPALL) -> None:
        """Pin ``phi = 1`` on predefined-crack nodes (sim kernel or mask field; no-op if none)."""
        sim = self._sim

        apply_kernel = getattr(sim, "Apply_Phi_Dirichlet", None)
        if callable(apply_kernel):
            apply_kernel()
            return

        mask_field = getattr(sim, "Phi_dirichlet_mask", None)
        phi_field = getattr(sim, field_tag.phi, None)
        if mask_field is None or phi_field is None:
            return
        if not (hasattr(mask_field, "to_numpy") and hasattr(phi_field, "to_numpy")):
            return

        mask = mask_field.to_numpy()
        phi = phi_field.to_numpy()
        phi[mask > 0.5] = 1.0
        phi_field.from_numpy(phi)

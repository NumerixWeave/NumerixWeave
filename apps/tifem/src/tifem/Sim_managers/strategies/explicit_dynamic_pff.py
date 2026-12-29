"""Explicit dynamic + phase-field fracture strategy (``ExplicitDynamicPFFStrategy``).

Each step staggers the explicit mechanical update with a PF solve and
irreversibility (``phi >= phi_old``). In coupled mode (``pf_type == "coupled"``)
the order is spall then shear, converged when ``max(dphi_s, dphi_sh) < stagger_tol``.
With ``damage.erosion`` enabled, every accepted step ends with the erosion pass
(``_erosion.ErosionDriver``) before the state swap.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import numpy as np

from tifem.Sim_managers.strategies._erosion import ErosionDriver
from tifem.Sim_managers.strategies._pf_helper import (
    SHEAR,
    SPALL,
    FieldTriplet,
    damage_solve_kwargs_of,
    solve_phase_field,
    update_history,
)
from tifem.Sim_managers.strategies.base import StepResult
from tifem.Sim_managers.strategies.explicit_dynamic import (
    ExplicitDynamicStrategy,
    _like_field,
)
from tifem.utils.field_ops import elementwise_max_field

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

logger = logging.getLogger(__name__)

# Live start-of-step state that one explicit mechanical pass reads and overwrites in place (no
# old-state archive on the explicit path): the central-difference predictor/corrector read
# Velocity and Acceleration, the plastic return maps read PEEQ / El_Temp (and the finite-strain
# be_t / ep_t), the PF drive accumulators (W_p_*, EOS energy) advance with PEEQ, and the history
# route maxes into History. A repeated pass inside the stagger loop
# must start from these start-of-step values, or each iteration advances the step again.
_STAGGER_ROLLBACK_FIELDS: tuple[str, ...] = (
    "Velocity",
    "Acceleration",
    "PEEQ",
    "El_Temp",
    "EPrate",
    "Plastic_Strain",
    "be_t",
    "ep_t",
    "History",
    "History_shear",
    "W_p_dev",
    "W_p_vol_tensile",
    "psi_vol_eos_full",
    "E_int_eos",
    "CrackN",
)

# Start-of-step archives a repeated stagger pass reads (never rolled back: the pass does not
# write them). An in-place archive (``FieldSet.aliases``) would hand it the overwritten value.
_STAGGER_ARCHIVES: tuple[tuple[str, str], ...] = (
    ("Velocity", "Velocity0"),
    ("Stress_eff", "Stress_eff0"),
    ("Phi", "Phi0"),
    ("Phi_shear", "Phi0_shear"),
)

# Drives the mechanics accumulates per Gauss point; the history maximum hides a NaN in them.
_ACCUMULATED_DRIVES: tuple[str, ...] = ("W_p_dev", "W_p_vol_tensile", "psi_vol_eos_full")


class ExplicitDynamicPFFStrategy(ExplicitDynamicStrategy):
    """Explicit dynamics staggered with phase-field fracture (spall, plus shear when coupled)."""

    # Erosion driver (damage.erosion); class-level None for strategies built without __init__.
    _erosion: ErosionDriver | None = None

    def __init__(self, config: SimConfig, components: Any) -> None:
        super().__init__(config, components)
        self._pf_op: Any = None
        self._pf_op_shear: Any = None
        self._max_stagger: int = 1
        self._stagger_tol: float = 1e-6
        self._on_stagger_failure: str = "accept_best"
        # Unconverged-stagger count and the largest accepted residual, reported at finalize.
        self._stagger_failures: int = 0
        self._stagger_residual_max: float = 0.0
        # Read from config.physics.damage in initialize(), never from the integrator.
        self._coupled_pf: bool = False
        self._uses_history: bool = False
        self._erosion = None
        self._step_diag_fieldnames = (*self._step_diag_fieldnames, "stagger_residual")

    def initialize(self) -> None:
        """Compute lumped mass, CFL dt, and cache phase-field operators / flags."""
        super().initialize()

        # ``phase_field_shear`` exists only in coupled mode.
        self._pf_op = self.components.fe_operators.get("phase_field")
        self._pf_op_shear = self.components.fe_operators.get("phase_field_shear")

        damage_cfg = self.config.solver.damage
        if damage_cfg is not None:
            self._max_stagger = getattr(damage_cfg, "max_stagger", 1)
            self._stagger_tol = getattr(damage_cfg, "stagger_tol", 1e-6)
            policy = getattr(damage_cfg, "on_stagger_failure", "accept_best")
            self._on_stagger_failure = policy if isinstance(policy, str) else "accept_best"

        # Keep these reads in sync with operator_factory.py.
        physics_damage = getattr(getattr(self.config, "physics", None), "damage", None)
        if physics_damage is not None:
            self._coupled_pf = getattr(physics_damage, "pf_type", None) == "coupled"
            self._uses_history = (
                getattr(physics_damage, "solver_approach", "history") == "history"
                or getattr(physics_damage, "initial_damage", None) is not None
            )
        else:
            self._coupled_pf = False
            self._uses_history = False

        logger.info(
            "ExplicitDynamicPFFStrategy initialized: coupled=%s, max_stagger=%d, stagger_tol=%.2e",
            self._coupled_pf,
            self._max_stagger,
            self._stagger_tol,
        )
        if not self.defer_start_state:
            self._start_erosion()

    def _complete_start_state(self) -> None:
        """Seed the start acceleration, then, with ``defer_start_state``, start the erosion driver.

        The driver's energy ledger starts from the start acceleration and force, so an owner
        that completes the start state after ``initialize`` starts it here.
        """
        super()._complete_start_state()
        if self.defer_start_state:
            self._start_erosion()

    def _start_erosion(self) -> None:
        """Create the erosion driver when ``damage.erosion`` is on (after the masses are built)."""
        physics_damage = getattr(getattr(self.config, "physics", None), "damage", None)
        erosion_cfg = getattr(physics_damage, "erosion", None)
        if getattr(erosion_cfg, "enabled", False) is not True:
            return
        if self.parallel_run is not None:
            from tifem.Sim_managers.strategies._erosion_distributed import (
                DistributedErosionDriver,
            )

            with self.parallel_run.collective():
                self._erosion = DistributedErosionDriver(self, erosion_cfg)
            self._erosion.join()
        else:
            output_dir = getattr(getattr(self.config, "output", None), "directory", None)
            self._erosion = ErosionDriver(
                self, erosion_cfg, None if output_dir is None else Path(output_dir)
            )
        if self._erosion.grouped and self._checkpoint_mgr is not None:
            self._checkpoint_mgr.register_grouped_erosion(
                self._erosion, self._erosion_checkpoint_fields
            )
        self.output_manager.include_field("eroded")

    def _erosion_pass(self, t: float) -> None:
        """Run the erosion pass of an accepted step (no-op without erosion)."""
        if self._erosion is not None:
            self._erosion.pass_(self._step_number(), t)

    def finalize(self) -> None:
        """Report the unconverged staggers and close the erosion log."""
        super().finalize()
        if self._stagger_failures:
            logger.warning(
                "PF stagger: %d of %d steps hit max_stagger=%d (%s); largest accepted "
                "max|dphi| = %.3e",
                self._stagger_failures,
                self._step_count,
                self._max_stagger,
                self._on_stagger_failure,
                self._stagger_residual_max,
            )
        if self._erosion is not None:
            self._erosion.close()

    def _step(self) -> StepResult:
        """One step: mechanics + phase-field stagger iteration (spall, then shear if coupled).

        The stagger residual of iterate ``k`` is ``max|phi_k - phi_(k-1)|`` over the solved
        fields (``phi_(-1)`` the start-of-step field). When ``max_stagger`` iterations leave it
        above ``stagger_tol``, ``solver.damage.on_stagger_failure`` decides: ``accept_last``
        keeps the last iterate, ``accept_best`` the one with the smallest residual (its
        mechanical pass is re-run from the start state with that iterate's input damage, and
        its output damage is written back), ``raise`` stops the run.
        """
        self.dt = self._resolve_explicit_dt(self._time)
        step = self._step_count + 1
        t = self._step_end_time()

        self._update_bcs(t)

        converged = False
        stagger_iters = 0
        dphi_s = dphi_sh = 0.0
        residuals: list[float] = []
        best_k = -1
        policy = self._on_stagger_failure if self._max_stagger > 1 else "accept_last"

        # Each stagger iteration re-runs the step from its start state with the updated damage.
        start_state = self._capture_stagger_state() if self._max_stagger > 1 else {}

        for stagger_iter in range(self._max_stagger):
            stagger_iters = stagger_iter + 1
            if stagger_iter > 0:
                self._restore_stagger_state(start_state)
            keep = policy == "accept_best" and self._pf_op is not None
            if keep:
                self._hold_phase_fields("in")

            # Reads Phi and, in coupled mode, Phi_shear.
            self._mechanical_step()

            if self._uses_history:
                self._update_history(SPALL)
                if self._coupled_pf:
                    self._update_history(SHEAR)

            if self._pf_op is None:
                converged = True
                break

            dphi_s = self._solve_phase_field(SPALL)
            self._enforce_irreversibility(SPALL)

            # Combined-max convergence: a divergent shear field cannot mask spall.
            if self._coupled_pf and self._pf_op_shear is not None:
                dphi_sh = self._solve_phase_field(SHEAR)
                self._enforce_irreversibility(SHEAR)
            residual = max(dphi_s, dphi_sh)
            residuals.append(residual)
            if residual < self._stagger_tol:
                converged = True
                break
            # Ties go to the later iterate (no re-run when the last one ties the best).
            if keep and (best_k < 0 or residual <= residuals[best_k]):
                best_k = stagger_iter
                self._commit_held_phase_fields()

        stagger_residual = residuals[-1] if residuals else 0.0
        if not converged and self._max_stagger > 1:
            stagger_residual = self._resolve_stagger_failure(
                step, t, policy, residuals, best_k, start_state
            )

        self._raise_on_nonfinite_damage_input(t)
        self._erosion_pass(t)

        # Registry-driven; includes the shear pair when allocated.
        self._swap_state()

        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=converged,
            iterations=stagger_iters,
            residual_norm=0.0,
            metadata={
                "stagger_residual": stagger_residual,
                "stagger_residual_last": residuals[-1] if residuals else 0.0,
            },
        )

    def _raise_on_nonfinite_damage_input(self, t: float) -> None:
        """Stop when the force or a damage residual of the step is NaN or infinite.

        The bounds of the damage update return their finite operand, so a failed point would
        read as "no growth" and the run would go on. One device reduction and one scalar read
        per step cover:

        - each driver's assembled residual, which carries a nonfinite drive or damage value;
        - the internal force, for a failure the drives do not show: the spall drive reads the
          volumetric strain, not the stress, and its positive part turns NaN into zero;
        - with a history field, the accumulated drives, because ``max(H, H0)`` drops their NaN
          before the residual is assembled.

        Runs before the erosion pass, which could remove the failed element, and before the
        state is archived. On a decomposed run the failure is recorded, and the next status
        check raises it on every rank.
        """
        from taichi.lang.field import Field

        sim = self._sim
        drivers = ((SPALL, self._pf_op), (SHEAR, self._pf_op_shear))
        tags = [
            tag
            for tag, op in drivers
            if op is not None and isinstance(getattr(sim, tag.force, None), Field)
        ]
        forces = tuple(f for f in (getattr(sim, "Force", None),) if isinstance(f, Field))
        names = _ACCUMULATED_DRIVES if self._uses_history else ()
        names = [name for name in names if isinstance(getattr(sim, name, None), Field)]
        if not (tags or forces or names):
            return

        # Lazy import: the kernel must be decorated after ``ti.init()``.
        from tifem.Sim_managers.strategies._explicit_kernels import (
            NONFINITE_DRIVE,
            NONFINITE_FORCE,
            NONFINITE_PHASE_RESIDUAL,
            explicit_phase_nonfinite_kernel,
        )

        integrator = getattr(self._pf_op, "integrator", None)
        erosion = getattr(integrator, "_erosion", False) is True
        status = explicit_phase_nonfinite_kernel(
            forces,
            tuple(getattr(sim, tag.force) for tag in tags),
            tuple(getattr(sim, name) for name in names),
            integrator._f_eroded if erosion else None,
            erosion,
        )
        if status == 0:
            return
        found = []
        if status & NONFINITE_FORCE:
            found.append("internal force (Force)")
        if status & NONFINITE_DRIVE:
            found.append(f"damage drive ({' or '.join(names)})")
        found += [
            f"damage residual of {tag.phi} ({tag.force})"
            for k, tag in enumerate(tags)
            if status & (NONFINITE_PHASE_RESIDUAL << k)
        ]
        self._mechanical_failure(
            f"{type(self).__name__}: explicit step {self._step_count} (t = {t:.6g}, "
            f"dt = {self._dt:.6g}): nonfinite {', '.join(found)}. The damage update would read "
            "it as no growth, so the run stops before the step is accepted."
        )

    # ------------------------------------------------------------------ stagger failure
    def _hold_phase_fields(self, slot: str) -> None:
        """Copy the live phase fields into the ``slot`` ("in" / "out") hold of this iterate."""
        from tifem.Sim_managers.strategies.base import is_device_field

        holds = self.__dict__.setdefault("_phase_holds", {})
        for name in self._phase_field_names():
            field = getattr(self._sim, name)
            key = (slot, name)
            if is_device_field(field):
                hold = holds.get(key)
                if hold is None:
                    hold = holds[key] = _like_field(field)
                hold.copy_from(field)
            else:
                holds[key] = np.array(field.to_numpy(), copy=True)

    def _commit_held_phase_fields(self) -> None:
        """Make this iterate the best one: its input hold and its live output damage."""
        holds = self.__dict__.setdefault("_phase_holds", {})
        self._hold_phase_fields("out")
        for name in self._phase_field_names():
            src_in, src_out = holds[("in", name)], holds[("out", name)]
            for slot, src in (("best_in", src_in), ("best_out", src_out)):
                if isinstance(src, np.ndarray):
                    holds[(slot, name)] = src.copy()
                else:
                    dst = holds.get((slot, name))
                    if dst is None:
                        dst = holds[(slot, name)] = _like_field(src)
                    dst.copy_from(src)

    def _write_held_phase_fields(self, slot: str) -> None:
        holds = self.__dict__.get("_phase_holds", {})
        for name in self._phase_field_names():
            src = holds[(slot, name)]
            field = getattr(self._sim, name)
            if isinstance(src, np.ndarray):
                field.from_numpy(src)
            else:
                field.copy_from(src)

    def _phase_field_names(self) -> tuple[str, ...]:
        names = [SPALL.phi]
        if self._coupled_pf and self._pf_op_shear is not None:
            names.append(SHEAR.phi)
        return tuple(n for n in names if hasattr(getattr(self._sim, n, None), "to_numpy"))

    def _resolve_stagger_failure(
        self,
        step: int,
        t: float,
        policy: str,
        residuals: list[float],
        best_k: int,
        start_state: dict[str, Any],
    ) -> float:
        """Apply ``on_stagger_failure`` to an unconverged step; return the accepted residual."""
        self._stagger_failures += 1
        last = residuals[-1] if residuals else 0.0
        history = ", ".join(f"{r:.3e}" for r in residuals)
        if policy == "raise":
            raise RuntimeError(
                f"Step {step} (t={t:.6e}): PF stagger did not converge in {len(residuals)} "
                f"iterations (stagger_tol={self._stagger_tol:.3e}; residuals max|dphi| = "
                f"{history}); solver.damage.on_stagger_failure='raise'"
            )
        accepted = last
        chosen = len(residuals) - 1
        if policy == "accept_best" and 0 <= best_k < len(residuals) - 1:
            # Rebuild iterate best_k: its mechanical pass from the start state with its input
            # damage, then its output damage (deterministic up to threaded reductions).
            self._restore_stagger_state(start_state)
            self._write_held_phase_fields("best_in")
            self._mechanical_step()
            if self._uses_history:
                self._update_history(SPALL)
                if self._coupled_pf:
                    self._update_history(SHEAR)
            self._write_held_phase_fields("best_out")
            accepted = residuals[best_k]
            chosen = best_k
        self._stagger_residual_max = max(self._stagger_residual_max, accepted)
        logger.warning(
            "Step %d (t=%.6e): PF stagger did not converge in %d iterations "
            "(stagger_tol=%.3e; max|dphi| per iterate: %s); %s: accepting iterate %d "
            "(max|dphi| = %.3e)",
            step,
            t,
            len(residuals),
            self._stagger_tol,
            history,
            policy,
            chosen + 1,
            accepted,
        )
        return accepted

    def _capture_stagger_state(self) -> dict[str, Any]:
        """Copy the live start-of-step fields of ``_STAGGER_ROLLBACK_FIELDS`` that the sim carries.

        Taichi fields are copied on the device into snapshot fields built on the first capture
        (so only ``max_stagger > 1`` runs allocate them); other objects through numpy.
        """
        from tifem.Sim_managers.strategies.base import is_device_field

        sim = self._sim
        # A repeated pass restarts from the archives (Stress_eff0, Velocity0, Phi0): they must be
        # separate fields, which allocation_route keeps on every route with a stagger loop.
        for current, old in _STAGGER_ARCHIVES:
            live = getattr(sim, current, None)
            if live is not None and getattr(sim, old, None) is live:
                raise RuntimeError(
                    f"PF stagger rollback needs a separate {old} archive, but it is updated in "
                    f"place (the forward-Euler route's allocation); max_stagger > 1 is not "
                    "supported there."
                )
        state: dict[str, Any] = {}
        snapshots = self.__dict__.setdefault("_stagger_snapshots", {})
        for name in _STAGGER_ROLLBACK_FIELDS:
            field = getattr(sim, name, None)
            if field is None or not hasattr(field, "to_numpy") or not hasattr(field, "from_numpy"):
                continue
            if is_device_field(field):
                snap = snapshots.get(name)
                if snap is None:
                    snap = _like_field(field)
                    snapshots[name] = snap
                snap.copy_from(field)
                state[name] = snap
                continue
            data = field.to_numpy()
            # Mocked sims return non-arrays; there is nothing to restore for them.
            if isinstance(data, np.ndarray):
                state[name] = data.copy()
        return state

    def _restore_stagger_state(self, state: dict[str, Any]) -> None:
        """Write the captured start-of-step fields back before a repeated mechanical pass."""
        sim = self._sim
        for name, data in state.items():
            if isinstance(data, np.ndarray):
                getattr(sim, name).from_numpy(data)
            else:
                getattr(sim, name).copy_from(data)

    def _mechanical_step(self) -> None:
        """Execute the mechanical predictor-corrector (no swap)."""
        if self.parallel_run is not None:
            return self._advance_nodal_mechanics(self._step_end_time())
        # The predictor integrates the prescribed motion of the velocity-driven DOFs.
        self._apply_predictor_velocity_bcs()
        self._update_displacement()
        self._apply_displacement_bcs()
        self._update_stress()
        self._assemble_internal_forces()
        self._update_acceleration_velocity()
        self._apply_velocity_bcs()

    def _update_history(self, field_tag: FieldTriplet = SPALL) -> None:
        """Set ``H = max(H0, drive)`` for one driver on device (``_pf_helper.update_history``)."""
        op = self._pf_op_shear if field_tag == SHEAR else self._pf_op
        update_history(self._sim, op, field_tag)

    def _solve_phase_field(self, field_tag: FieldTriplet = SPALL) -> float:
        """Solve the PF problem for one driver; return ``max|dphi|`` within ``[Phi0, 1]`` (no re-seeding)."""
        op = self._pf_op_shear if field_tag == SHEAR else self._pf_op
        return cast(
            float,
            solve_phase_field(
                self._sim,
                self.components.solvers.damage,
                op,
                logger=None,
                return_phi_change=True,
                seed=False,
                return_residual=False,
                fields=field_tag,
                solve_kwargs=damage_solve_kwargs_of(self.components.solvers),
            ),
        )

    def _enforce_irreversibility(self, field_tag: FieldTriplet = SPALL) -> None:
        """Enforce ``phi >= phi_old`` for one driver."""
        sim = self._sim
        if field_tag == SPALL and hasattr(sim, "Enforce_Phi_Irreversibility"):
            sim.Enforce_Phi_Irreversibility()
            return

        phi = getattr(sim, field_tag.phi, None)
        phi0 = getattr(sim, field_tag.phi0, None)
        if phi is None or phi0 is None:
            return

        if isinstance(phi, Mock) or isinstance(phi0, Mock):
            phi_np = phi.to_numpy()
            phi_old = phi0.to_numpy()
            phi.from_numpy(np.maximum(phi_np, phi_old))
        else:
            elementwise_max_field(phi, phi0)

    def _swap_state(self) -> None:
        """Swap old/new state pairs from the field registry (shear pair included when coupled).

        With ``defer_state_archive`` the owner archives the pairs; the hourglass and erosion
        state are committed here either way.
        """
        from tifem.Sim_managers.strategies.base import swap_state_fields

        if not self.defer_state_archive:
            swap_state_fields(self._sim, self._resolve_old_state_pairs())
        self._commit_hourglass_state()
        if self._erosion is not None:
            self._erosion.mech.commit_erosion_state()

    def _get_output_fields(self) -> dict[str, np.ndarray]:
        """Return output fields plus the phase-field keys.

        Single mode: ``phi``/``phase_field`` and ``history``. Coupled mode:
        ``phi_spall``, ``phi_shear``, ``history_spall``, ``history_shear`` (no
        combined alias). Either mode adds the allocated drive state (``w_p_dev``,
        ``w_p_vol_tensile``, ``psi_vol_eos_full``, ``e_int_eos``).
        """
        from tifem.Sim_managers.strategies._output_fields import (
            PHASE_FIELD_DRIVE_OUTPUT_NAMES,
            eroded_output,
            phase_field_output_names,
        )

        fields = super()._get_output_fields()
        sim = self._sim
        if self._erosion is not None:
            fields["eroded"] = eroded_output(self._erosion)

        output_names = {
            **phase_field_output_names(self._coupled_pf),
            **PHASE_FIELD_DRIVE_OUTPUT_NAMES,
        }

        for attr_name, aliases in output_names.items():
            if hasattr(sim, attr_name) and self._wants_output(*aliases):
                field = getattr(sim, attr_name)
                if hasattr(field, "to_numpy"):
                    data = field.to_numpy()
                    for alias in aliases:
                        fields[alias] = data

        return fields

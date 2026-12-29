"""Strategy for ``loading.control == 'strain'`` with optional mech <-> phase-field stagger.

Entry point: :class:`MacroStrainStrategy`. Without damage each step is one ``mech_step``.
With damage each load step is one transaction: pin ``damage_prev``, apply the increment
once (``mech_step``), re-equilibrate on later staggers (``mech_reequilibrate``), solve
phase field, gather damage, and commit only after acceptance; any failure rolls the whole
step back. see lesson L134
"""

import math
import warnings
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import taichi as ti

from tifft.Sim_managers.strategies.anderson_controller import (
    AndersonCoupledController,
    anderson_config_enabled,
    run_anderson_coupled_step,
)
from tifft.Sim_managers.strategies.base import SolveStrategyBase, StepResult
from tisolvers.utils.backend import resolve_reduce_dtype

if TYPE_CHECKING:
    from tifft.Sim_managers.config.schema import DamageSolverConfig
    from tifft.Sim_managers.factories import TifftOutputManager
    from tifft.Sim_managers.factories.grid_factory import GridMetadata
    from tifft.Sim_managers.strategies.sub_solvers import PFFSubSolver

LoadingFn = Callable[[int], Any]
MechStep = Callable[[int, Any, float], dict]
MechReequilibrate = Callable[[int, float], dict]
PFFStateProvider = Callable[[int], dict]
FieldProvider = Callable[[int], dict]
PhiSeedFn = Callable[[], None]
GatherDamageFn = Callable[[], None]
SnapshotDamagePrevFn = Callable[[], None]
LoadStepTransactionFn = Callable[[], None]
StepAcceptFn = Callable[[int, dict], None]
EnergyDiagnosticsProvider = Callable[[int], dict]


# ``PFFSubSolver`` certificate keys copied into stagger records as ``phase_<key>``.
_PFF_CERTIFICATE_KEYS = (
    "kkt_start_over_a0",
    "kkt_end_over_a0",
    "kkt_unreg_start_over_a0",
    "kkt_converged_at_start",
    "kkt_converged",
    "relinearisations",
    "bounded_solves",
    "line_search_failures",
    "line_search_theta_min",
)


@ti.kernel
def _copy_phi_snapshot_kernel(dst: ti.template(), src: ti.template()):
    """Copy a scalar Taichi phi field into a same-shaped snapshot field."""
    for I in ti.grouped(src):
        dst[I] = src[I]


@ti.kernel
def _scalar_stagger_metrics_kernel(
    now: ti.template(),
    previous: ti.template(),
    out: ti.template(),
):
    """Device-reduce ``(delta_sq, value_sq, max_delta)`` of a scalar field into ``out[0:3]``."""
    out[0] = 0.0
    out[1] = 0.0
    out[2] = 0.0
    for I in ti.grouped(now):
        delta = now[I] - previous[I]
        ti.atomic_add(out[0], delta * delta)
        ti.atomic_add(out[1], now[I] * now[I])
        ti.atomic_max(out[2], ti.abs(delta))


@ti.kernel
def _strain_stagger_metrics_kernel(
    now: ti.template(),
    previous: ti.template(),
    out: ti.template(),
):
    """Device-reduce ``(delta_sq, value_sq)`` of a 3x3 tensor field into ``out[0:2]``."""
    out[0] = 0.0
    out[1] = 0.0
    for I in ti.grouped(now):
        for i, j in ti.static(ti.ndrange(3, 3)):
            delta = now[I][i, j] - previous[I][i, j]
            ti.atomic_add(out[0], delta * delta)
            ti.atomic_add(out[1], now[I][i, j] * now[I][i, j])


class MacroStrainStrategy(SolveStrategyBase):
    """Macroscopic-strain control with optional phase-field coupling (wired by UnifiedSimManager).

    Args:
        loading_fn: ``loading_fn(step) -> applied_strain`` (total or increment per ``mech_step``).
        damage_solver_config: Outer stagger policy; ``None`` = single pass (routing path).
        phi_seed_fn: Lifts all-zero damage to a floor before FISTA (Lipschitz power iteration).
        gather_damage_fn: Copies FISTA full-lattice damage back to compact ``SimData.damage``.
        snapshot_damage_prev_fn: Pins ``phi_prev`` once per load step (and per relax cycle).
        step_accept_fn: ``(step, diagnostics)`` gate before commit; rejects by raising.
        begin_load_step_fn: With rollback/commit: required all-or-none transaction hooks.
        commit_accepted_step_fn: Without damage, promotes the state a converged load step
            leaves as a candidate (local-CZM interface damage) to its accepted value; runs once
            per converged step and never after a rejected one. The damage path commits through
            ``commit_load_step_fn`` instead.
        relaxation_increment_fn: ``(max_abs, relative_l2[, kkt_over_a0])`` of ``d - d_n``.
        slab: The :class:`~tifft.domains.slab_state.SlabState` of a run on x slabs. The increments
            that end a stagger are then those of the whole grid, equal on every rank, and the
            ranks compare their verdict on a load step before any of them commits it.
    """

    def __init__(
        self,
        *,
        analysis_type: str = "quasi_static",
        damage_model: str = "none",
        n_steps: int | None = None,
        loading_fn: LoadingFn | None = None,
        mech_step: MechStep | None = None,
        mech_reequilibrate: MechReequilibrate | None = None,
        pff_subsolver: "PFFSubSolver | None" = None,
        pff_state_provider: PFFStateProvider | None = None,
        field_provider: FieldProvider | None = None,
        damage_solver_config: "DamageSolverConfig | None" = None,
        phi_seed_fn: PhiSeedFn | None = None,
        gather_damage_fn: GatherDamageFn | None = None,
        snapshot_damage_prev_fn: SnapshotDamagePrevFn | None = None,
        begin_load_step_fn: LoadStepTransactionFn | None = None,
        rollback_load_step_fn: LoadStepTransactionFn | None = None,
        commit_load_step_fn: LoadStepTransactionFn | None = None,
        commit_accepted_step_fn: LoadStepTransactionFn | None = None,
        step_accept_fn: StepAcceptFn | None = None,
        energy_diagnostics_provider: EnergyDiagnosticsProvider | None = None,
        secondary_damage_solve_fn: "Callable[[int], dict] | None" = None,
        dt: float = 1.0,
        output_manager: "TifftOutputManager | None" = None,
        grid: "GridMetadata | None" = None,
        collect_stagger_diagnostics: bool = False,
        stagger_progress_fn: "Callable[[int, dict], None] | None" = None,
        coupled_correction_fn: "Callable[[int, int], Any] | None" = None,
        viscous_step_fn: "Callable[[Any], dict] | None" = None,
        relaxation_increment_fn: "Callable[[], tuple[float, float]] | None" = None,
        viscosity_diagnostics_fn: "Callable[[], dict | None] | None" = None,
        mark_coupled_state_fn: "Callable[[], None] | None" = None,
        coupled_state_changes_fn: "Callable[[], dict] | None" = None,
        mechanical_certificate_fn: "Callable[[], dict] | None" = None,
        anderson_controller: "AndersonCoupledController | None" = None,
        slab: Any = None,
    ) -> None:
        super().__init__(output_manager=output_manager, grid=grid)
        self.analysis_type = analysis_type
        self.damage_model = damage_model
        self.stagger_progress_fn = stagger_progress_fn
        self.coupled_correction_fn = coupled_correction_fn
        self.n_steps = n_steps
        self.loading_fn = loading_fn
        self.mech_step = mech_step
        self.mech_reequilibrate = mech_reequilibrate
        self.pff_subsolver = pff_subsolver
        self.pff_state_provider = pff_state_provider
        self.field_provider = field_provider
        self.damage_solver_config = damage_solver_config
        self.phi_seed_fn = phi_seed_fn
        self.gather_damage_fn = gather_damage_fn
        self.snapshot_damage_prev_fn = snapshot_damage_prev_fn
        self.begin_load_step_fn = begin_load_step_fn
        self.rollback_load_step_fn = rollback_load_step_fn
        self.commit_load_step_fn = commit_load_step_fn
        self.commit_accepted_step_fn = commit_accepted_step_fn
        self.step_accept_fn = step_accept_fn
        self.energy_diagnostics_provider = energy_diagnostics_provider
        # Secondary (fiber) channels are solved after the primary field each stagger; their max
        # increment folds into the phase criterion.
        self.secondary_damage_solve_fn = secondary_damage_solve_fn
        # Opt-in per-stagger records in ``pff_payload['stagger_history']`` (read-only).
        self.collect_stagger_diagnostics = bool(collect_stagger_diagnostics)
        self.viscous_step_fn = viscous_step_fn
        self.relaxation_increment_fn = relaxation_increment_fn
        self.viscosity_diagnostics_fn = viscosity_diagnostics_fn
        # KKT gate consistency: a pass certifies only if its History update left the mark/compare
        # contact and cohesive inputs unchanged.
        self.mark_coupled_state_fn = mark_coupled_state_fn
        self.coupled_state_changes_fn = coupled_state_changes_fn
        self.mechanical_certificate_fn = mechanical_certificate_fn
        self.anderson_controller = anderson_controller
        self.dt = dt
        self._slab = slab
        self._phi_snapshot_field: Any | None = None
        self._phi_snapshot_shape: tuple[int, ...] | None = None
        self._phi_metrics: Any | None = None
        self._strain_snapshot_field: Any | None = None
        self._strain_snapshot_shape: tuple[int, ...] | None = None
        self._strain_metrics: Any | None = None
        self._previous_macro_stress = np.zeros((3, 3), dtype=np.float64)
        self._cumulative_external_work = 0.0

    @property
    def damage_enabled(self) -> bool:
        """True when the strategy is configured for a non-trivial damage model."""
        return self.damage_model not in ("none", "")

    @staticmethod
    def _is_taichi_field(phi: Any) -> bool:
        """Return True for Taichi fields while leaving numpy test doubles alone."""
        return hasattr(phi, "snode") and hasattr(phi, "shape")

    def _ensure_phi_buffers(self, phi: Any) -> None:
        """Allocate reusable Taichi buffers for the outer-stagger phi reduction."""
        shape = tuple(int(v) for v in phi.shape)
        if self._phi_snapshot_shape == shape and self._phi_snapshot_field is not None:
            return

        # One FieldsBuilder, no root SNode mid-session. see lesson L235
        self._phi_snapshot_field = ti.field(dtype=phi.dtype)
        self._phi_metrics = ti.field(dtype=resolve_reduce_dtype(phi.dtype))
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(*range(len(shape))), shape).place(self._phi_snapshot_field)
        builder.dense(ti.i, 3).place(self._phi_metrics)
        builder.finalize()
        self._phi_snapshot_shape = shape

    def _ensure_strain_buffers(self, strain: Any) -> None:
        """Allocate reusable device buffers for the tensor strain snapshot."""
        shape = tuple(int(v) for v in strain.shape)
        if self._strain_snapshot_shape == shape and self._strain_snapshot_field is not None:
            return
        self._strain_snapshot_field = ti.Matrix.field(3, 3, dtype=strain.dtype)
        self._strain_metrics = ti.field(dtype=resolve_reduce_dtype(strain.dtype))
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(*range(len(shape))), shape).place(self._strain_snapshot_field)
        builder.dense(ti.i, 2).place(self._strain_metrics)
        builder.finalize()
        self._strain_snapshot_shape = shape

    def _snapshot_phi(self, phi: Any) -> Any:
        """Snapshot phi: device copy for Taichi fields, NumPy copy for test doubles."""
        if self._is_taichi_field(phi):
            self._ensure_phi_buffers(phi)
            _copy_phi_snapshot_kernel(self._phi_snapshot_field, phi)
            return self._phi_snapshot_field
        return np.asarray(phi).copy()

    def _snapshot_strain(self, strain: Any) -> Any:
        """Snapshot current strain without moving live Taichi fields to NumPy."""
        if strain is None:
            # Overrides may expose no strain; the criterion is then reported unavailable.
            # see lesson L221
            return None
        if self._is_taichi_field(strain):
            self._ensure_strain_buffers(strain)
            _copy_phi_snapshot_kernel(self._strain_snapshot_field, strain)
            return self._strain_snapshot_field
        array = np.asarray(strain)
        if not np.issubdtype(array.dtype, np.number):
            raise TypeError(
                "MacroStrainStrategy requires numeric strain state for a configured "
                "outer stagger convergence check."
            )
        return array.copy()

    @staticmethod
    def _unavailable_energy_diagnostics(reason: str) -> dict[str, Any]:
        """Return the stable public shape for an unsupported energy model."""
        return {
            "elastic_energy": None,
            "fracture_energy": None,
            "total_energy": None,
            "external_work": None,
            "external_work_increment": None,
            "available": False,
            "reason": reason,
        }

    def _collect_energy_diagnostics(self, step_idx: int, applied_strain: Any) -> dict[str, Any]:
        """Collect accepted-state energies and integrate ``dW_ext = V 0.5 (S_n + S_n+1) : dE``.

        Called after commit, so a rejected step never advances the work integral.
        """
        if self.energy_diagnostics_provider is None:
            return self._unavailable_energy_diagnostics(
                "No energy diagnostics provider is wired for this execution path."
            )

        raw = self.energy_diagnostics_provider(step_idx)
        if not isinstance(raw, dict):
            return self._unavailable_energy_diagnostics(
                "The energy diagnostics provider returned a non-dictionary payload."
            )
        if not bool(raw.get("available", False)):
            return self._unavailable_energy_diagnostics(
                str(raw.get("reason", "The active model has no supported energy functional."))
            )

        required_scalars = ("elastic_energy", "fracture_energy", "total_energy", "volume")
        try:
            values = {name: float(raw[name]) for name in required_scalars}
            macro_stress = np.asarray(raw["macro_stress"], dtype=np.float64)
            delta_macro_strain = np.asarray(applied_strain, dtype=np.float64)
        except (KeyError, TypeError, ValueError) as exc:
            return self._unavailable_energy_diagnostics(
                f"The energy diagnostics provider returned an incomplete payload: {exc}."
            )
        if macro_stress.shape != (3, 3) or delta_macro_strain.shape != (3, 3):
            return self._unavailable_energy_diagnostics(
                "Energy work integration requires 3x3 macro stress and strain-increment tensors."
            )
        finite_values = [*values.values(), *macro_stress.ravel(), *delta_macro_strain.ravel()]
        if not np.all(np.isfinite(finite_values)) or values["volume"] <= 0.0:
            return self._unavailable_energy_diagnostics(
                "The energy diagnostics provider returned non-finite values or non-positive volume."
            )

        work_increment = values["volume"] * float(
            np.einsum(
                "ij,ij->",
                0.5 * (self._previous_macro_stress + macro_stress),
                delta_macro_strain,
            )
        )
        self._cumulative_external_work += work_increment
        self._previous_macro_stress = macro_stress.copy()

        diagnostics = {
            "elastic_energy": values["elastic_energy"],
            "fracture_energy": values["fracture_energy"],
            "total_energy": values["total_energy"],
            "external_work": self._cumulative_external_work,
            "external_work_increment": work_increment,
            "available": True,
            "reason": None,
        }
        for name in ("model", "gradient_scheme"):
            if name in raw:
                diagnostics[name] = raw[name]
        return diagnostics

    @staticmethod
    def _relative_l2(delta_sq: float, value_sq: float, floor: float = 1.0e-30) -> float:
        """Return a stable relative L2 norm for an already-reduced field."""
        return float(np.sqrt(delta_sq) / max(np.sqrt(value_sq), floor))

    def _phi_stagger_metrics(self, phi_now: Any, phi_previous: Any) -> tuple[float, float]:
        """Return ``(relative_l2, max_abs)`` with device reductions for Taichi."""
        if self._is_taichi_field(phi_now):
            if not self._is_taichi_field(phi_previous):
                raise TypeError("Taichi phi requires a Taichi stagger snapshot.")
            if tuple(phi_now.shape) != tuple(phi_previous.shape):
                raise ValueError("Phase-field snapshot shape changed across staggers.")
            if self._phi_metrics is None:
                self._ensure_phi_buffers(phi_now)
            _scalar_stagger_metrics_kernel(phi_now, phi_previous, self._phi_metrics)
            delta_sq, value_sq, max_delta = (float(v) for v in self._phi_metrics.to_numpy())
            if math.isnan(delta_sq):
                # The device maximum drops a NaN entry; the sum keeps it.
                max_delta = float("nan")
            if self._slab is not None:
                delta_sq, value_sq = self._slab.sum(delta_sq, value_sq)
                (max_delta,) = self._slab.max(max_delta)
            return (self._relative_l2(delta_sq, value_sq), max_delta)
        now = np.asarray(phi_now)
        previous = np.asarray(phi_previous)
        if now.shape != previous.shape:
            raise ValueError("Phase-field snapshot shape changed across staggers.")
        delta = now - previous
        return (
            self._relative_l2(float(np.vdot(delta, delta).real), float(np.vdot(now, now).real)),
            float(np.max(np.abs(delta))) if delta.size else 0.0,
        )

    def _strain_relative_l2(self, strain_now: Any, strain_previous: Any) -> float:
        """Return the device-reduced relative L2 increment of the strain field."""
        if self._is_taichi_field(strain_now):
            if not self._is_taichi_field(strain_previous):
                raise TypeError("Taichi strain requires a Taichi stagger snapshot.")
            if tuple(strain_now.shape) != tuple(strain_previous.shape):
                raise ValueError("Strain snapshot shape changed across staggers.")
            if self._strain_metrics is None:
                self._ensure_strain_buffers(strain_now)
            _strain_stagger_metrics_kernel(strain_now, strain_previous, self._strain_metrics)
            delta_sq, value_sq = (float(v) for v in self._strain_metrics.to_numpy())
            if self._slab is not None:
                delta_sq, value_sq = self._slab.sum(delta_sq, value_sq)
            return self._relative_l2(delta_sq, value_sq)
        now = np.asarray(strain_now)
        previous = np.asarray(strain_previous)
        if now.shape != previous.shape:
            raise ValueError("Strain snapshot shape changed across staggers.")
        delta = now - previous
        return self._relative_l2(float(np.vdot(delta, delta).real), float(np.vdot(now, now).real))

    @staticmethod
    def _damage_kkt_status(pff_diag: Any, secondary_diag: Any) -> tuple[float | None, bool]:
        """``(max kkt_start_over_a0, every channel certified at entry)`` of one pass."""
        values: list[float] = []
        certified: list[bool] = []

        def _fold(diag: Any) -> None:
            if not isinstance(diag, dict):
                certified.append(False)
                return
            v = diag.get("kkt_start_over_a0")
            certified.append(
                bool(diag.get("kkt_converged_at_start", False))
                and v is not None
                and math.isfinite(float(v))
                and float(v) >= 0.0
                and int(diag.get("iterations", 0)) == 0
            )
            if v is not None:
                values.append(float(v))

        _fold(pff_diag)
        if isinstance(secondary_diag, dict):
            for ch_diag in (secondary_diag.get("channels") or {}).values():
                _fold(ch_diag)
        finite = [v for v in values if math.isfinite(v)]
        worst = max(values) if values else None
        if worst is not None and len(finite) != len(values):
            worst = float("nan")
        return worst, bool(certified) and all(certified)

    def _resolve_max_stagger(self) -> int:
        """Outer stagger cap; 1 without ``damage_solver_config``."""
        if self.damage_solver_config is None:
            return 1
        return int(self.damage_solver_config.max_stagger)

    def _resolve_stagger_config(self) -> tuple[float, float, str, bool]:
        """Outer stagger tolerances; ``+inf`` (one pass) without ``damage_solver_config``."""
        if self.damage_solver_config is None:
            return float("inf"), float("inf"), "both", False
        cfg = self.damage_solver_config
        return (
            float(cfg.stagger_phi_tol),
            float(cfg.stagger_strain_tol),
            str(cfg.stagger_norm),
            bool(cfg.require_inner_convergence),
        )

    def _resolve_on_stagger_failure(self) -> str:
        """``solver.damage.on_stagger_failure``; ``raise`` without ``damage_solver_config``."""
        if self.damage_solver_config is None:
            return "raise"
        return str(getattr(self.damage_solver_config, "on_stagger_failure", "raise"))

    def _agree_on_step(self, step_idx: int, *verdict: Any) -> None:
        """Raise on every rank when the ranks do not accept a load step with the same ``verdict``.

        They decide on equal numbers, so this fails only if one of them read a value of its own.
        Raised inside the transaction, it rolls the step back everywhere; without it some ranks
        would commit a state that the others do not have.
        """
        if self._slab is not None:
            same = repr(verdict)  # as text a NaN equals itself
            self._slab.build(f"the decision on load step {step_idx}", lambda: None, same=same)

    def _check_phase_solves(
        self, step_idx: int, stagger_pass: int, pff_diag: Any, secondary_diag: Any
    ) -> None:
        """Apply ``on_stagger_failure`` to the phase solves of one stagger pass.

        A pass fails when the primary phase solve or a fiber channel's solve reports
        ``phase_solve_converged`` False. ``raise`` raises inside the load-step transaction, so
        the caller rolls the whole step back and nothing of it is committed or written;
        ``accept_last`` warns and records the failure in ``self._step_phase_failures``.
        """
        failures: list[dict[str, Any]] = []
        if isinstance(pff_diag, dict) and pff_diag.get("phase_solve_failure") is not None:
            failures.append({"field": "phase field", **pff_diag["phase_solve_failure"]})
        if isinstance(secondary_diag, dict):
            for name, channel in (secondary_diag.get("channels") or {}).items():
                if isinstance(channel, dict) and channel.get("phase_solve_failure") is not None:
                    failures.append(
                        {"field": f"fiber channel {name}", **channel["phase_solve_failure"]}
                    )
        if not failures:
            return
        level = np.asarray(self._step_macro_level, dtype=np.float64)
        voigt = (("xx", 0, 0), ("yy", 1, 1), ("zz", 2, 2), ("xy", 0, 1), ("yz", 1, 2), ("zx", 2, 0))
        if level.shape == (3, 3):
            parts = [f"eps_{n}={level[i, j]:.4e}" for n, i, j in voigt if level[i, j] != 0.0]
            macro = ", ".join(parts) or "0"
        else:
            macro = np.array2string(level, precision=4)
        where = f"step {step_idx} (macro strain {macro}) in stagger pass {stagger_pass}"
        causes = "; ".join(
            f"{f['field']}: {f['solver']} stopped after {f['iterations']} iterations "
            f"(maxiter {f['maxiter']}, {f['stop_reason']}), {f['test']}: "
            f"{f['residual']:.3e} against {f['tolerance']:.3e}"
            for f in failures
        )
        policy = self._resolve_on_stagger_failure()
        if policy == "raise":
            raise RuntimeError(
                f"Phase-field solve did not converge at {where}: {causes}. The step is not "
                "committed and the run stops (solver.damage.on_stagger_failure: raise). Use a "
                "smaller load step (more solver.time.n_steps) or a larger "
                "solver.damage.phi_solver.maxiter; for a law below the onset-convexity floor "
                "(allow_pfczm_nonconvex_onset: true), use coefficients that meet it, such as "
                "the quadratic set m = 2, a1 = 2, a2 = -0.5. Set "
                "solver.damage.on_stagger_failure: accept_last to keep the unconverged iterate."
            )
        warnings.warn(
            f"Phase-field solve did not converge at {where}: {causes}. The unconverged "
            "iterate is kept (solver.damage.on_stagger_failure: accept_last).",
            RuntimeWarning,
            stacklevel=2,
        )
        for failure in failures:
            self._step_phase_failures.append({"stagger_pass": int(stagger_pass), **failure})

    def execute(self) -> Iterator[StepResult]:
        """Run the loading sequence and yield one :class:`StepResult` per accepted step.

        Raises:
            RuntimeError: Unwired strategy, missing damage hooks, or a rejected step.
        """
        if self.n_steps is None or self.loading_fn is None or self.mech_step is None:
            raise RuntimeError(
                "MacroStrainStrategy.execute requires n_steps, loading_fn, "
                "and mech_step to be wired at construction time. The "
                "orchestrator dispatch path constructs the strategy with "
                "routing context only; UnifiedSimManager is "
                "responsible for the live wiring."
            )
        if self.damage_enabled and (self.pff_subsolver is None or self.pff_state_provider is None):
            raise RuntimeError(
                f"damage_model={self.damage_model!r} requires both a "
                "pff_subsolver and a pff_state_provider to be wired."
            )
        if self.damage_enabled:
            # No silent fallback without re-equilibration and transaction hooks.
            # see lesson L135
            required_atomic_hooks = {
                "mech_reequilibrate": self.mech_reequilibrate,
                "begin_load_step_fn": self.begin_load_step_fn,
                "rollback_load_step_fn": self.rollback_load_step_fn,
                "commit_load_step_fn": self.commit_load_step_fn,
            }
            missing_atomic_hooks = [
                name for name, hook in required_atomic_hooks.items() if hook is None
            ]
            if missing_atomic_hooks:
                raise RuntimeError(
                    "damage-enabled execution requires fixed-load "
                    "re-equilibration and whole-step transaction hooks. Missing: "
                    f"{', '.join(missing_atomic_hooks)}."
                )

        # Each execute() is a fresh loading history for the work integral.
        self._previous_macro_stress.fill(0.0)
        self._cumulative_external_work = 0.0
        # Committed macro strain (sum of accepted increments), for failure messages.
        committed_macro = np.zeros((3, 3), dtype=np.float64)
        for step_idx in range(self.first_step):
            committed_macro += np.asarray(self.loading_fn(step_idx), dtype=np.float64)

        max_stagger = self._resolve_max_stagger()
        (
            stagger_phi_tol,
            stagger_strain_tol,
            stagger_norm,
            require_inner_convergence,
        ) = self._resolve_stagger_config()
        # ``None``: unregularised, no relax keys and no viscous hooks.
        visc_cfg = (
            getattr(self.damage_solver_config, "viscosity", None)
            if self.damage_solver_config is not None
            else None
        )
        relax_active = (
            visc_cfg is not None
            and bool(visc_cfg.relax_to_stationary)
            and self.relaxation_increment_fn is not None
        )
        max_relax_cycles = int(visc_cfg.max_relax_cycles) if relax_active else 1
        record_viscosity = visc_cfg is not None and self.viscosity_diagnostics_fn is not None
        # KKT criterion: converge when every channel certifies its entry state of the freshly built
        # system; increment tests are still reported but no longer decide.
        kkt_tol = (
            getattr(self.damage_solver_config, "kkt_tol", None)
            if self.damage_solver_config is not None
            else None
        )
        kkt_criterion = kkt_tol is not None
        aa_wanted = anderson_config_enabled(self.damage_solver_config)
        if aa_wanted and self.anderson_controller is None:
            raise RuntimeError(
                "damage_solver.anderson.enabled requires an AndersonCoupledController "
                "to be wired (UnifiedSimManager constructs it from the schema)."
            )
        aa_enabled = aa_wanted and self.anderson_controller is not None
        if aa_enabled and relax_active:
            raise RuntimeError(
                "Anderson acceleration cannot run with viscosity.relax_to_stationary."
            )

        for step_idx in range(self.first_step, self.n_steps):
            applied_strain = self.loading_fn(step_idx)
            # The macro strain this step reaches, and the phase solves it kept unconverged.
            self._step_macro_level = committed_macro + np.asarray(applied_strain, dtype=float)
            self._step_phase_failures: list[dict[str, Any]] = []
            mech_diag: dict | None = None
            pff_diag: dict | None = None
            stagger_iters = 0
            relax_cycle = 0
            relax_cycles_run = 1
            relax_converged: bool | None = None
            relax_exhausted = False
            relax_kkt_over_a0: float | None = None
            relax_history: list[dict[str, Any]] = []
            phi_delta: float | None = None
            phi_relative_l2: float | None = None
            strain_relative_l2: float | None = None
            strain_converged: bool | None = None
            strain_metric_available: bool | None = None
            strain_metric_reason: str | None = None
            strain_criterion_satisfied: bool | None = None
            phase_relative_l2_converged: bool | None = None
            phase_max_abs_converged: bool | None = None
            phase_converged: bool | None = None
            phase_inner_converged: bool | None = None
            mechanics_inner_converged: bool | None = None
            outer_stagger_converged = False
            max_stagger_exhausted = False
            damage_kkt_over_a0: float | None = None
            damage_kkt_converged: bool | None = None
            coupled_state_consistent: bool | None = None
            coupled_state_changes: dict[str, Any] | None = None
            stagger_history: list[dict[str, Any]] = []
            # Records returned by ``coupled_correction_fn`` (``None`` returns are not kept).
            correction_records: list[Any] = []

            if not self.damage_enabled:
                mech_diag = self.mech_step(step_idx, applied_strain, self.dt)
                if (
                    isinstance(mech_diag, dict)
                    and "converged" in mech_diag
                    and not bool(mech_diag["converged"])
                ):
                    # The bridge already rolled back. see lesson L133
                    raise RuntimeError(
                        "MacroStrainStrategy: mechanical step "
                        f"{step_idx} did not converge; the rejected increment was "
                        "rolled back and the load schedule was stopped. "
                        f"Diagnostics: {mech_diag!r}"
                    )
                if self.commit_accepted_step_fn is not None:
                    self.commit_accepted_step_fn()
            else:
                assert self.begin_load_step_fn is not None
                assert self.rollback_load_step_fn is not None
                assert self.commit_load_step_fn is not None
                assert self.mech_reequilibrate is not None
                self.begin_load_step_fn()
                try:
                    # Pin damage_prev inside the transaction (rollback restores it).
                    if self.snapshot_damage_prev_fn is not None:
                        self.snapshot_damage_prev_fn()
                    # Viscous pseudo-time from the increment: mu_c = tau a0_c / dt.
                    if self.viscous_step_fn is not None:
                        self.viscous_step_fn(applied_strain)
                    if kkt_criterion and self.mark_coupled_state_fn is not None:
                        self.mark_coupled_state_fn()

                    secondary_diag = None
                    anderson_payload: dict[str, Any] | None = None
                    if aa_enabled:
                        assert self.anderson_controller is not None
                        aa_out = run_anderson_coupled_step(
                            self,
                            self.anderson_controller,
                            step_idx=step_idx,
                            applied_strain=applied_strain,
                            max_stagger=max_stagger,
                            kkt_tol=kkt_tol,
                            measure_outer_convergence=self.damage_solver_config is not None,
                            stagger_phi_tol=stagger_phi_tol,
                            stagger_strain_tol=stagger_strain_tol,
                            stagger_norm=stagger_norm,
                            require_inner_convergence=require_inner_convergence,
                            record_stagger=self.collect_stagger_diagnostics,
                            record_viscosity=record_viscosity,
                        )
                        mech_diag = aa_out["mech_diag"]
                        pff_diag = aa_out["pff_diag"]
                        secondary_diag = aa_out["secondary_diag"]
                        stagger_iters = aa_out["stagger_iters"]
                        stagger_history = aa_out["stagger_history"]
                        outer_stagger_converged = aa_out["outer_stagger_converged"]
                        damage_kkt_over_a0 = aa_out["damage_kkt_over_a0"]
                        damage_kkt_converged = aa_out["damage_kkt_converged"]
                        coupled_state_changes = aa_out["coupled_state_changes"]
                        coupled_state_consistent = aa_out["coupled_state_consistent"]
                        phi_delta = aa_out["phi_delta"]
                        phi_relative_l2 = aa_out["phi_relative_l2"]
                        strain_relative_l2 = aa_out["strain_relative_l2"]
                        strain_converged = aa_out["strain_converged"]
                        strain_metric_available = aa_out["strain_metric_available"]
                        strain_metric_reason = aa_out["strain_metric_reason"]
                        strain_criterion_satisfied = aa_out["strain_criterion_satisfied"]
                        phase_relative_l2_converged = aa_out["phase_relative_l2_converged"]
                        phase_max_abs_converged = aa_out["phase_max_abs_converged"]
                        phase_converged = aa_out["phase_converged"]
                        phase_inner_converged = aa_out["phase_inner_converged"]
                        mechanics_inner_converged = aa_out["mechanics_inner_converged"]
                        max_stagger_exhausted = aa_out["max_stagger_exhausted"]
                        anderson_payload = dict(aa_out.get("anderson") or {})
                        if self.anderson_controller is not None:
                            anderson_payload["memory"] = dict(
                                self.anderson_controller.memory_report
                            )
                    else:
                        # ``while``: a relaxation cycle restarts at the same load.
                        stag = 0
                        while stag < max_stagger:
                            stagger_iters += 1
                            state = self.pff_state_provider(step_idx)
                            # Snapshot both coupled fields before mechanics (on device for Taichi).
                            measure_outer_convergence = self.damage_solver_config is not None
                            prev_phi_snapshot = (
                                self._snapshot_phi(state["phi"])
                                if measure_outer_convergence
                                else None
                            )
                            prev_strain_snapshot = (
                                self._snapshot_strain(state["strain"])
                                if measure_outer_convergence
                                else None
                            )

                            # Increment applied once per step; later staggers re-equilibrate.
                            if stagger_iters == 1:
                                mech_diag = self.mech_step(step_idx, applied_strain, self.dt)
                            else:
                                mech_diag = self.mech_reequilibrate(step_idx, self.dt)
                            if (
                                isinstance(mech_diag, dict)
                                and "converged" in mech_diag
                                and not bool(mech_diag["converged"])
                            ):
                                # see lessons L133 and L134
                                raise RuntimeError(
                                    "MacroStrainStrategy: mechanical step "
                                    f"{step_idx} did not converge during stagger "
                                    f"{stagger_iters}; the entire load step was "
                                    "rolled back and the load schedule was stopped. "
                                    f"Diagnostics: {mech_diag!r}"
                                )
                            mechanics_inner_converged = bool(
                                isinstance(mech_diag, dict) and mech_diag.get("converged", True)
                            )
                            # Re-read: post-Newton hooks may update History.
                            state = self.pff_state_provider(step_idx)

                            # Seed after the provider, whose scatter would overwrite it.
                            # see lesson L021
                            if self.phi_seed_fn is not None:
                                self.phi_seed_fn()

                            pff_diag = self.pff_subsolver.solve(**state)

                            # Gather FISTA damage into compact SimData.damage.
                            if self.gather_damage_fn is not None:
                                self.gather_damage_fn()

                            # Fiber channels: same frozen mechanics and history.
                            secondary_diag = None
                            if self.secondary_damage_solve_fn is not None:
                                secondary_diag = self.secondary_damage_solve_fn(step_idx)
                            self._check_phase_solves(
                                step_idx, stagger_iters, pff_diag, secondary_diag
                            )

                            # No-config route: one pass, no metrics (orchestrator compatibility).
                            if not measure_outer_convergence:
                                outer_stagger_converged = True
                                break

                            # Re-read so compact and full-lattice damage agree.
                            post_state = self.pff_state_provider(step_idx)
                            phi_relative_l2, phi_delta = self._phi_stagger_metrics(
                                post_state["phi"], prev_phi_snapshot
                            )
                            if secondary_diag is not None:
                                # Maximum phase increment across all channels.
                                phi_relative_l2 = max(
                                    phi_relative_l2, float(secondary_diag["relative_l2"])
                                )
                                phi_delta = max(phi_delta, float(secondary_diag["max_abs"]))
                            if prev_strain_snapshot is None or post_state.get("strain") is None:
                                strain_relative_l2 = None
                                strain_converged = None
                                strain_metric_available = False
                                strain_metric_reason = (
                                    "The caller-owned PFF state provider does not expose numeric "
                                    "strain; the strain criterion is neutral for this override path."
                                )
                                strain_criterion_satisfied = True
                            else:
                                strain_relative_l2 = self._strain_relative_l2(
                                    post_state["strain"], prev_strain_snapshot
                                )
                                strain_converged = strain_relative_l2 < stagger_strain_tol
                                strain_metric_available = True
                                strain_metric_reason = None
                                strain_criterion_satisfied = strain_converged
                            phase_relative_l2_converged = phi_relative_l2 < stagger_phi_tol
                            phase_max_abs_converged = phi_delta < stagger_phi_tol
                            if stagger_norm == "max_abs":
                                phase_converged = phase_max_abs_converged
                            elif stagger_norm == "relative_l2":
                                phase_converged = phase_relative_l2_converged
                            else:
                                phase_converged = (
                                    phase_relative_l2_converged or phase_max_abs_converged
                                )
                            phase_inner_converged = bool(
                                isinstance(pff_diag, dict)
                                and pff_diag.get(
                                    "solver_converged", pff_diag.get("converged", False)
                                )
                            )
                            if secondary_diag is not None:
                                phase_inner_converged = bool(
                                    phase_inner_converged and secondary_diag.get("converged", False)
                                )
                            inner_converged = mechanics_inner_converged and phase_inner_converged
                            if kkt_criterion:
                                damage_kkt_over_a0, damage_kkt_converged = self._damage_kkt_status(
                                    pff_diag, secondary_diag
                                )
                                if self.coupled_state_changes_fn is not None:
                                    coupled_state_changes = dict(self.coupled_state_changes_fn())
                                    coupled_state_consistent = bool(
                                        coupled_state_changes.get("consistent", False)
                                    )
                                else:
                                    coupled_state_changes = None
                                    coupled_state_consistent = None
                                # Measure equilibrium only if every channel certified at entry.
                                if self.mechanical_certificate_fn is not None:
                                    certificate = (
                                        dict(self.mechanical_certificate_fn())
                                        if damage_kkt_converged
                                        else {"converged": False, "evaluated": False}
                                    )
                                    coupled_state_changes = coupled_state_changes or {}
                                    coupled_state_changes["mechanical_certificate"] = certificate
                                    coupled_state_consistent = bool(
                                        certificate.get("converged", False)
                                        and coupled_state_changes.get("contact_flips", 0) == 0
                                        and coupled_state_changes.get("nonfinite_count", 0) == 0
                                    )
                                    coupled_state_changes["consistent"] = coupled_state_consistent
                                outer_stagger_converged = bool(
                                    mechanics_inner_converged
                                    and damage_kkt_converged
                                    and coupled_state_consistent is not False
                                )
                            else:
                                outer_stagger_converged = bool(
                                    strain_criterion_satisfied
                                    and phase_converged
                                    and (inner_converged or not require_inner_convergence)
                                )
                            if (
                                self.collect_stagger_diagnostics
                                or self.stagger_progress_fn is not None
                            ):
                                # Diagnostics-only copy; never feeds back into the solve.
                                stagger_record: dict[str, Any] = {
                                    "stagger_iter": stagger_iters,
                                    "mech": (
                                        dict(mech_diag) if isinstance(mech_diag, dict) else {}
                                    ),
                                    "phase_iterations": (
                                        pff_diag.get("iterations")
                                        if isinstance(pff_diag, dict)
                                        else None
                                    ),
                                    "phase_stop_reason": (
                                        pff_diag.get("stop_reason")
                                        if isinstance(pff_diag, dict)
                                        else None
                                    ),
                                    "phase_inner_converged": phase_inner_converged,
                                    "mechanics_inner_converged": mechanics_inner_converged,
                                    "secondary": secondary_diag,
                                    "phi_relative_l2": phi_relative_l2,
                                    "phi_delta": phi_delta,
                                    "strain_relative_l2": strain_relative_l2,
                                    "outer_stagger_converged": outer_stagger_converged,
                                    "relax_cycle": relax_cycle,
                                }
                                if kkt_criterion:
                                    stagger_record["damage_kkt_over_a0"] = damage_kkt_over_a0
                                    stagger_record["damage_kkt_converged"] = damage_kkt_converged
                                    stagger_record["coupled_state_consistent"] = (
                                        coupled_state_consistent
                                    )
                                    stagger_record["coupled_state_changes"] = coupled_state_changes
                                if isinstance(pff_diag, dict) and (
                                    "kkt_start_over_a0" in pff_diag
                                    or "line_search_failures" in pff_diag
                                ):
                                    # Present only with kkt_tol / line_search configured.
                                    for key in _PFF_CERTIFICATE_KEYS:
                                        stagger_record[f"phase_{key}"] = pff_diag.get(key)
                                if record_viscosity:
                                    stagger_record["viscosity"] = self.viscosity_diagnostics_fn()
                                if self.collect_stagger_diagnostics:
                                    stagger_history.append(stagger_record)
                                if self.stagger_progress_fn is not None:
                                    self.stagger_progress_fn(step_idx, stagger_record)
                            if (
                                not outer_stagger_converged
                                and stagger_iters < max_stagger
                                and self.coupled_correction_fn is not None
                            ):
                                # A correction is a trial; a later pass must certify it.
                                record = self.coupled_correction_fn(step_idx, stagger_iters)
                                if record is not None:
                                    correction_records.append(record)
                            if outer_stagger_converged:
                                if not relax_active:
                                    break
                                # Relaxation at fixed load: stationarity is certified on the hook's
                                # KKT residual mu |d - d_n| / a0 against relax_kkt_tol (else the
                                # increment phase test, which certifies only the damped map);
                                # otherwise re-anchor d_n <- d and solve again.
                                assert self.relaxation_increment_fn is not None
                                relax_out = self.relaxation_increment_fn()
                                relax_max_abs = float(relax_out[0])
                                relax_rel_l2 = float(relax_out[1])
                                relax_kkt_over_a0 = (
                                    float(relax_out[2]) if len(relax_out) > 2 else None
                                )
                                if relax_kkt_over_a0 is not None:
                                    relax_tol = getattr(visc_cfg, "relax_kkt_tol", None)
                                    relax_tol = (
                                        float(relax_tol)
                                        if relax_tol is not None
                                        else stagger_phi_tol
                                    )
                                    relax_stationary = relax_kkt_over_a0 < relax_tol
                                else:
                                    relax_rel_ok = relax_rel_l2 < stagger_phi_tol
                                    relax_max_ok = relax_max_abs < stagger_phi_tol
                                    if stagger_norm == "max_abs":
                                        relax_stationary = relax_max_ok
                                    elif stagger_norm == "relative_l2":
                                        relax_stationary = relax_rel_ok
                                    else:
                                        relax_stationary = relax_rel_ok or relax_max_ok
                                relax_history.append(
                                    {
                                        "relax_cycle": relax_cycle,
                                        "max_abs": relax_max_abs,
                                        "relative_l2": relax_rel_l2,
                                        "kkt_over_a0": relax_kkt_over_a0,
                                        "stationary": bool(relax_stationary),
                                    }
                                )
                                if relax_stationary:
                                    relax_converged = True
                                    break
                                if relax_cycle + 1 >= max_relax_cycles:
                                    relax_converged = False
                                    relax_exhausted = True
                                    break
                                if self.snapshot_damage_prev_fn is not None:
                                    self.snapshot_damage_prev_fn()
                                relax_cycle += 1
                                relax_cycles_run += 1
                                outer_stagger_converged = False
                                stag = 0
                                continue
                            stag += 1

                    # A cycle whose stagger did not converge ends the step (no re-anchor).
                    max_stagger_exhausted = not outer_stagger_converged

                    # Acceptance gate: raising routes through the rollback arm.
                    if self.step_accept_fn is not None:
                        accept_diag: dict[str, Any] = {
                            "mech": mech_diag if mech_diag is not None else {},
                            "pff": pff_diag,
                            "secondary": secondary_diag,
                            "stagger_iterations": stagger_iters,
                            "phi_delta": phi_delta,
                            "phi_relative_l2": phi_relative_l2,
                            "strain_relative_l2": strain_relative_l2,
                            "strain_converged": strain_converged,
                            "strain_metric_available": strain_metric_available,
                            "strain_metric_reason": strain_metric_reason,
                            "strain_criterion_satisfied": strain_criterion_satisfied,
                            "phase_converged": phase_converged,
                            "phase_inner_converged": phase_inner_converged,
                            "mechanics_inner_converged": mechanics_inner_converged,
                            "stagger_converged": outer_stagger_converged,
                            "max_stagger_exhausted": max_stagger_exhausted,
                        }
                        if kkt_criterion:
                            accept_diag["stagger_criterion"] = "kkt"
                            accept_diag["damage_kkt_over_a0"] = damage_kkt_over_a0
                            accept_diag["damage_kkt_converged"] = damage_kkt_converged
                            accept_diag["coupled_state_consistent"] = coupled_state_consistent
                            accept_diag["coupled_state_changes"] = coupled_state_changes
                            accept_diag["coupled_state_checked"] = (
                                self.coupled_state_changes_fn is not None
                            )
                        if visc_cfg is not None:
                            accept_diag["relax_cycles"] = relax_cycles_run
                            accept_diag["relax_converged"] = relax_converged
                            accept_diag["relax_exhausted"] = relax_exhausted
                            accept_diag["relax_kkt_over_a0"] = relax_kkt_over_a0
                        if anderson_payload is not None:
                            accept_diag["anderson"] = anderson_payload
                        self.step_accept_fn(step_idx, accept_diag)
                    if (
                        kkt_criterion
                        and self.mechanical_certificate_fn is not None
                        and (not outer_stagger_converged or relax_exhausted)
                    ):
                        raise RuntimeError(
                            f"MacroStrainStrategy: coupled step {step_idx} did not converge; "
                            "candidate rejected before commit. "
                            f"damage_kkt={damage_kkt_over_a0}, state={coupled_state_changes}"
                        )
                    self._agree_on_step(
                        step_idx,
                        stagger_iters,
                        outer_stagger_converged,
                        phi_delta,
                        phi_relative_l2,
                        strain_relative_l2,
                        damage_kkt_over_a0,
                    )
                except BaseException:
                    if aa_enabled and self.anderson_controller is not None:
                        self.anderson_controller.reset()
                    self.rollback_load_step_fn()
                    raise
                else:
                    self.commit_load_step_fn()
            committed_macro = self._step_macro_level

            fields = self.field_provider(step_idx) if self.field_provider is not None else {}
            diagnostics: dict[str, Any] = {"mech": mech_diag if mech_diag is not None else {}}
            if pff_diag is not None:
                pff_payload: dict[str, Any] = dict(pff_diag) if isinstance(pff_diag, dict) else {}
                pff_payload["stagger_iterations"] = stagger_iters
                pff_payload["phi_delta"] = phi_delta
                pff_payload["phi_max_abs_delta"] = phi_delta
                pff_payload["phi_relative_l2"] = phi_relative_l2
                pff_payload["strain_relative_l2"] = strain_relative_l2
                pff_payload["strain_converged"] = strain_converged
                pff_payload["strain_metric_available"] = strain_metric_available
                pff_payload["strain_metric_reason"] = strain_metric_reason
                pff_payload["strain_criterion_satisfied"] = strain_criterion_satisfied
                pff_payload["phase_relative_l2_converged"] = phase_relative_l2_converged
                pff_payload["phase_max_abs_converged"] = phase_max_abs_converged
                pff_payload["phase_converged"] = phase_converged
                pff_payload["phase_inner_converged"] = phase_inner_converged
                pff_payload["mechanics_inner_converged"] = mechanics_inner_converged
                pff_payload["require_inner_convergence"] = require_inner_convergence
                pff_payload["stagger_norm"] = stagger_norm
                pff_payload["stagger_converged"] = outer_stagger_converged
                pff_payload["max_stagger_exhausted"] = max_stagger_exhausted
                if kkt_criterion:
                    # Present only with ``kkt_tol`` so the legacy payload stays key-identical.
                    pff_payload["stagger_criterion"] = "kkt"
                    pff_payload["damage_kkt_over_a0"] = damage_kkt_over_a0
                    pff_payload["damage_kkt_converged"] = damage_kkt_converged
                    pff_payload["coupled_state_consistent"] = coupled_state_consistent
                    pff_payload["coupled_state_checked"] = self.coupled_state_changes_fn is not None
                    pff_payload["coupled_state_changes"] = coupled_state_changes
                if visc_cfg is not None:
                    # Present only with the viscosity block.
                    pff_payload["relax_cycles"] = relax_cycles_run
                    pff_payload["relax_converged"] = relax_converged
                    pff_payload["relax_exhausted"] = relax_exhausted
                    pff_payload["relax_kkt_over_a0"] = relax_kkt_over_a0
                    pff_payload["relax_history"] = relax_history
                pff_payload["energy_diagnostics"] = self._collect_energy_diagnostics(
                    step_idx, applied_strain
                )
                if self.collect_stagger_diagnostics:
                    pff_payload["stagger_history"] = stagger_history
                if anderson_payload is not None:
                    pff_payload["anderson"] = anderson_payload
                if correction_records:
                    pff_payload["coupled_corrections"] = correction_records
                if self._step_phase_failures:
                    # Present only when accept_last kept an unconverged phase solve.
                    pff_payload["phase_solve_failures"] = list(self._step_phase_failures)
                diagnostics["pff"] = pff_payload

            result = StepResult(
                step=step_idx,
                time=(step_idx + 1) * self.dt,
                fields=fields,
                diagnostics=diagnostics,
            )
            self._emit(result)
            yield result


__all__ = ["MacroStrainStrategy"]

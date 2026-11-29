"""Drive the configured fixed-strain damage corrections from the stagger's correction hook.

``MacroStrainStrategy`` calls the driver after every unconverged outer pass (inside the load-step
transaction). The driver runs the reduced cohesive correction, then one reduced fiber correction
per selected channel, on the passes the ``every`` settings pick. Each correction opens and
closes its own candidate checkpoint, so a rejected attempt leaves the state exactly as it was.
The returned record lands in the step's ``pff`` diagnostics; :meth:`summary` feeds the manifest.
"""

from __future__ import annotations

from typing import Any

from tifft.Sim_managers.wiring.reduced_cohesive_correction import ReducedCohesiveCorrection
from tifft.Sim_managers.wiring.reduced_fiber_correction import ReducedFiberCorrection

#: Keys of a correction result kept in the per-pass record (the rest are bulky certificates).
_KEPT_KEYS = (
    "accepted",
    "reason",
    "scope",
    "channel",
    "before",
    "after",
    "evaluations",
    "damage_correction_applied",
    "fixed_strain_damage_progress",
    "mechanics_only_fallback",
    "support_size",
)


def _brief(result: dict[str, Any]) -> dict[str, Any]:
    return {key: result[key] for key in _KEPT_KEYS if key in result}


class CoupledCorrectionDriver:
    """Callable ``(step, stagger_iter) -> record | None`` for ``coupled_correction_fn``."""

    def __init__(self, bridge: Any, pff_subsolver: Any, config: Any, *, dt: float) -> None:
        self._dt = float(dt)
        self._cohesive_cfg = config.reduced_cohesive
        self._fiber_cfg = config.reduced_fiber
        self.cohesive: ReducedCohesiveCorrection | None = None
        if self._cohesive_cfg is not None:
            c = self._cohesive_cfg
            self.cohesive = ReducedCohesiveCorrection(
                bridge,
                pff_subsolver,
                max_evaluations=c.max_evaluations,
                krylov=c.krylov,
                yarn_material_ids=tuple(c.yarn_material_ids),
                include_composites=c.include_composites,
                support_enter=c.support_enter,
                support_exit=c.support_exit,
            )
        self.fibers: list[ReducedFiberCorrection] = []
        if self._fiber_cfg is not None:
            f = self._fiber_cfg
            channels = {channel.name: channel for channel in bridge.fiber_channels}
            names = list(channels) if f.channels is None else list(f.channels)
            unknown = sorted(set(names) - set(channels))
            if unknown or not names:
                raise ValueError(
                    "solver.damage.coupled_correction.reduced_fiber.channels: unknown or empty "
                    f"{unknown or names}; the deck builds {sorted(channels)}."
                )
            self.fibers = [
                ReducedFiberCorrection(
                    bridge,
                    pff_subsolver,
                    channels[name],
                    max_evaluations=f.max_evaluations,
                    fd_epsilon=f.fd_epsilon,
                    rms_tolerance=f.rms_tolerance,
                )
                for name in names
            ]
        self._counts: dict[str, dict[str, int]] = {}

    def _count(self, scope: str, accepted: bool) -> None:
        entry = self._counts.setdefault(scope, {"attempted": 0, "accepted": 0})
        entry["attempted"] += 1
        entry["accepted"] += int(bool(accepted))

    def __call__(self, step_idx: int, stagger_iter: int) -> dict[str, Any] | None:
        attempts: list[dict[str, Any]] = []
        if self.cohesive is not None and stagger_iter % self._cohesive_cfg.every == 0:
            result = self.cohesive.attempt(
                step_idx,
                self._dt,
                mechanics_only=self._cohesive_cfg.mechanics_only,
                collect_history=self._cohesive_cfg.collect_history,
            )
            brief = {"scope": "fixed_strain_cohesive_primary", **_brief(result)}
            self._count("reduced_cohesive", brief.get("accepted", False))
            attempts.append(brief)
        if self.fibers and stagger_iter % self._fiber_cfg.every == 0:
            for correction in self.fibers:
                result = correction.attempt(
                    step_idx, self._dt, collect_history=self._fiber_cfg.collect_history
                )
                brief = {
                    "scope": "fixed_strain_fiber_family",
                    "channel": correction.channel.name,
                    **_brief(result),
                }
                self._count(
                    f"reduced_fiber:{correction.channel.name}", brief.get("accepted", False)
                )
                attempts.append(brief)
        if not attempts:
            return None
        return {"step": step_idx, "stagger_iter": stagger_iter, "attempts": attempts}

    def summary(self) -> dict[str, dict[str, int]]:
        """``{correction: {"attempted": n, "accepted": k}}`` over the run so far."""
        return {key: dict(value) for key, value in self._counts.items()}


__all__ = ["CoupledCorrectionDriver"]

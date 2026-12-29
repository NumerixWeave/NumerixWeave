"""Rank programs for the ``output.mode: time_interval`` schedule of an x-slab run.

A time-interval dump is decided from the model time ``t = (step + 1) * dt`` on every rank
alone, and a dump is collective. The decision is the same on every rank because ``dt`` is:
the manager sets every rank's step limit to the global minimum before the first step
(:func:`tipf.parallel.slab.agree_on_timestep`). These programs start rank 1 one ulp off,
record every rank's decisions and the ``dt`` each rank steps with, and optionally take the
agreement away.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from tipf_slab_programs import scenario_config

NAME = "2d_periodic_f64"
STEPS = 4


def _model_dt(ctx: Any, root: Path) -> float:
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config(NAME, root / "probe", n_steps=STEPS)
    manager = UnifiedSimManager(SimConfig.model_validate(raw), context=ctx)
    return float(manager._legacy_model.dt[None])


def _config(root: Path, interval: float, decomposition: str = "x_slab") -> Any:
    from tipf.Sim_managers.config.schema import SimConfig

    raw = scenario_config(NAME, root, decomposition=decomposition, n_steps=STEPS)
    raw["output"].update({"mode": "time_interval", "time_interval": interval})
    return SimConfig.model_validate(raw)


def _run_recorded(config: Any, context: Any) -> dict[str, Any]:
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    manager = UnifiedSimManager(config, context=context)
    writer = manager._viz_output_manager
    decide = writer.should_dump
    decisions: list[tuple[int, str, bool]] = []

    def recorded(step: int, t: float | None = None) -> bool:
        answer = bool(decide(step, t))
        decisions.append((int(step), float(t).hex(), answer))
        return answer

    writer.should_dump = recorded
    manager.run()
    return {
        "decisions": decisions,
        "dt": float(manager._legacy_model.dt[None]).hex(),
        "directory": str(config.output.directory),
    }


def _manifest_steps(directory: str) -> list[int] | None:
    found = sorted(Path(directory).rglob("shards_manifest.json"))
    if not found:
        return None
    manifest = json.loads(found[0].read_text())
    return [int(entry["step"]) for entry in manifest["steps"]]


def rank_time_interval(
    ctx: Any, root: str, intervals_in_dt: float, agree: bool = True
) -> dict[str, Any]:
    """Run the binary case with ``time_interval = intervals_in_dt * dt``, rank 1 one ulp off.

    ``agree=False`` leaves each rank's ``dt`` as it computed it (the agreement disabled).
    Rank 0 also runs the serial case with the same interval.
    """
    import tipf.parallel.slab as slab

    root_path = Path(root)
    dt = _model_dt(ctx, root_path)
    interval = intervals_in_dt * dt
    original = slab.agree_on_timestep
    local: dict[str, str] = {}

    def offset_then_agree(context: Any, fields: Any) -> dict[str, float]:
        field = fields["dt"]
        if context.rank == 1:
            field[None] = math.nextafter(float(field[None]), math.inf)
        local["dt"] = float(field[None]).hex()
        if agree:
            return original(context, fields)
        return {name: float(f[None]) for name, f in fields.items()}

    slab.agree_on_timestep = offset_then_agree
    try:
        result = _run_recorded(_config(root_path / "x_slab", interval), ctx)
    finally:
        slab.agree_on_timestep = original
    result["rank"] = ctx.rank
    result["local_dt"] = local["dt"]
    result["interval"] = interval
    if ctx.rank == 0:
        result["manifest_steps"] = _manifest_steps(result["directory"])
        serial = _run_recorded(_config(root_path / "serial", interval, "none"), None)
        result["serial"] = serial["decisions"]
    return result


__all__ = ["STEPS", "rank_time_interval"]

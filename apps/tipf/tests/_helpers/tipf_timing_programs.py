"""Rank programs for the opt-in timers (``NW_TIPF_TIMING``) on x-slab runs.

Each runs a scenario through :func:`tipf.parallel.launch.run_x_slab` inside
:func:`tidist.testing.run_ranks` and returns this rank's run record and the manager's
timings. The children inherit the parent's environment, so the test switches the timers on
or off with ``monkeypatch.setenv`` before starting the ranks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tipf_imex_slab_programs import imex_config
from tipf_slab_programs import scenario_config


def _run(ctx: Any, raw: dict[str, Any]) -> dict[str, Any]:
    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig

    manager = run_x_slab(SimConfig.model_validate(raw), context=ctx)
    out = Path(raw["output"]["directory"]) / raw["name"]
    record = json.loads((out / f"parallel_rank{ctx.rank:04d}.json").read_text())
    return {"rank": ctx.rank, "record": record, "timings": manager.timings()}


def rank_explicit_timed(ctx: Any, name: str, root: str, n_steps: int) -> dict[str, Any]:
    """An explicit binary scenario of :mod:`tipf_slab_programs` for ``n_steps`` steps."""
    return _run(ctx, scenario_config(name, Path(root) / "x_slab", n_steps=n_steps))


def rank_imex_timed(ctx: Any, name: str, root: str, n_steps: int) -> dict[str, Any]:
    """An ``imex_fd`` scenario of :mod:`tipf_imex_slab_programs` for ``n_steps`` steps."""
    return _run(ctx, imex_config(name, Path(root) / "x_slab", n_steps=n_steps))


__all__ = ["rank_explicit_timed", "rank_imex_timed"]

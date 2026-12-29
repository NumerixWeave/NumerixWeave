"""Rank programs of the TiPF restart: an uninterrupted run against a stopped and resumed one.

The functions named ``rank_*`` run inside :func:`tidist.testing.run_ranks` children and must
stay importable by module name. Every run goes through ``UnifiedSimManager.run()``. The runs
from the initial state start from a perturbed one, which the resumed run is not given: it can
only have it from the checkpoint.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import tipf_cubic_programs as cubic
import tipf_imex_slab_programs as imex
import tipf_implicit_slab_programs as implicit
import tipf_kks_implicit_programs as kks_implicit
import tipf_kks_slab_programs as kks
import tipf_slab_programs as binary

#: Steps of the uninterrupted run, steps before the stop, and steps between two dumps. The
#: dumps are at the step indices 0 and 2, so the resumed run writes the second one.
STEPS, CUT, FREQUENCY = 4, 2, 2


def _imex(linear: str, scenario: str = "imex_2d_dirichlet_x_f64") -> Callable[..., dict]:
    # A tolerance well above round-off: the iteration count depends on where a solve starts.
    return lambda d, dec: imex.imex_config(
        scenario, d, decomposition=dec, linear=linear, tol=1.0e-8
    )


def _kks_implicit(scenario: str, update: str, krylov: str = "gmres") -> Callable[..., dict]:
    return lambda d, dec: kks_implicit.kks_implicit_config(
        scenario, d, decomposition=dec, update=update, krylov=krylov
    )


#: Case -> ``build(directory, decomposition)``, the raw config; ``_f32`` cases need that
#: ``default_fp``. Together they cover every admitted model, strategy and linear solver.
CASES: dict[str, Callable[[Path, str], dict[str, Any]]] = {
    # At R = 3 the slabs own 2, 1 and 1 planes.
    "binary_explicit": lambda d, dec: binary.scenario_config(
        "2d_dirichlet_x_f64", d, decomposition=dec
    ),
    "binary_explicit_f32": lambda d, dec: binary.scenario_config(
        "3d_mixed_f32", d, decomposition=dec
    ),
    "binary_imex_minres": _imex("minres"),
    "binary_imex_gmres": _imex("gmres"),
    "binary_imex_fgmres": _imex("fgmres", "imex_3d_mixed_f64"),
    "binary_implicit_gmres": lambda d, dec: implicit.implicit_config(
        "implicit_2d_dirichlet_x", d, decomposition=dec
    ),
    "binary_implicit_fgmres": lambda d, dec: implicit.implicit_config(
        "implicit_2d_width1", d, decomposition=dec, krylov="fgmres"
    ),
    "kks_explicit": lambda d, dec: kks.scenario_config("mixed_policies_2d", d, decomposition=dec),
    "kks_explicit_f32": lambda d, dec: kks.scenario_config(
        "mixed_dirichlet_3d_f32", d, decomposition=dec
    ),
    "kks_cubic": lambda d, dec: cubic.cubic_config("cubic_case5_2d", d, decomposition=dec),
    "kks_implicit": _kks_implicit("mixed_policies_2d", "explicit"),
    "kks_implicit_subcycled": _kks_implicit("neumann_2d", "subcycled", "fgmres"),
    "kks_implicit_linear_c": _kks_implicit("reservoir_2d", "linearly_implicit"),
}


def _manager(raw: dict[str, Any], context: Any) -> Any:
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(SimConfig.model_validate(raw), context=context)


def _perturb(case: str, manager: Any) -> None:
    if case.startswith("binary_imex"):
        imex._perturb_and_seed(manager)
    elif case.startswith("binary"):
        binary._Views(manager).perturb()
    elif case.startswith("kks_implicit"):
        kks.Views(manager).perturb(kks_implicit.AMPLITUDES)
    else:
        kks.Views(manager).perturb()


def run(
    case: str,
    context: Any,
    directory: Path,
    *,
    n_steps: int,
    perturb: bool,
    file_format: str = "npz",
    frequency: int = FREQUENCY,
    fields: list[str] | None = None,
    restart: dict[str, Any] | None = None,
    time: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ``case`` to ``n_steps``: every step's result and the state at the end."""
    raw = CASES[case](directory, "none" if context is None else "x_slab")
    raw["time"].update({"n_steps": n_steps, **(time or {})})
    raw["output"].update(frequency=frequency, format=file_format)
    if fields is not None:
        raw["output"]["fields"] = fields
    raw["restart"] = dict(restart or {})
    raw["allow_experimental"] = True
    manager = _manager(raw, context)
    if perturb:
        _perturb(case, manager)
    results: list[dict[str, Any]] = []
    step = manager._strategy.step

    def recorded(index: int) -> Any:
        result = step(index)
        results.append(asdict(result))
        return result

    manager._strategy.step = recorded
    manager.run()
    views = kks.Views(manager)
    fields = manager._legacy_model.restart_fields()
    return {
        "steps": results,
        "state": {name: views.get(field) for name, field in fields.items()},
        "directory": str(directory / raw["name"]),
    }


def _from(directory: str) -> dict[str, Any]:
    return {"restart_from": f"{directory}/checkpoints", "restart_step": CUT}


def _stop_and_resume(
    case: str, context: Any, root: Path, first_steps: int, file_format: str
) -> dict[str, Any]:
    split = root / "split"
    start = {"perturb": True, "file_format": file_format}
    whole = run(case, context, root / "whole", n_steps=STEPS, **start)
    restart: dict[str, Any] = {"checkpoint_frequency": CUT}
    first = run(case, context, split, n_steps=first_steps, restart=restart, **start)
    start["perturb"] = False
    restart = _from(first["directory"])
    resumed = run(case, context, split, n_steps=STEPS, restart=restart, **start)
    return {"whole": whole, "resumed": resumed}


def rank_stop_and_resume(
    ctx: Any,
    cases: list[str],
    root: str,
    serial: bool = False,
    first_steps: int = CUT,
    file_format: str = "npz",
) -> dict[str, dict[str, Any]]:
    """Every case run whole, and run to ``first_steps`` and resumed from the checkpoint of
    :data:`CUT` steps in the same output folder."""
    context = None if serial else ctx
    return {
        case: _stop_and_resume(case, context, Path(root) / case, first_steps, file_format)
        for case in cases
    }


def rank_serial_then_slab(ctx: Any, case: str, root: str) -> dict[str, dict[str, Any]]:
    """A serial run whole, and a serial run stopped and resumed as x_slab on one rank."""
    path = Path(root)
    whole = run(case, None, path / "whole", n_steps=STEPS, perturb=True)
    restart: dict[str, Any] = {"checkpoint_frequency": CUT}
    first = run(case, None, path / "serial", n_steps=CUT, perturb=True, restart=restart)
    restart = _from(first["directory"])
    resumed = run(case, ctx, path / "slab", n_steps=STEPS, perturb=False, restart=restart)
    return {"whole": whole, "resumed": resumed}


def rank_go_back(ctx: Any, root: str, serial: bool) -> dict[str, Any]:
    """A run of :data:`STEPS` steps with a checkpoint after each is continued from step 1 for one
    step, then once more without naming a step. Return the first step of that last run and the
    checkpoint files it found."""
    context, case, path = None if serial else ctx, "binary_explicit", Path(root)
    every: dict[str, Any] = {"checkpoint_frequency": 1}
    whole = run(case, context, path, n_steps=STEPS, perturb=True, restart={**every, "keep_last": 9})
    folder = Path(whole["directory"]) / "checkpoints"
    again = {**every, "restart_from": str(folder), "keep_last": 2}
    run(case, context, path, n_steps=2, perturb=False, restart={**again, "restart_step": 1})
    ctx.transport.barrier()
    found = sorted(file.name for file in folder.glob("*.json"))
    ctx.transport.barrier()
    last = run(case, context, path, n_steps=STEPS, perturb=False, restart=again)
    return {"found": found, "steps": last["steps"], "whole": whole["steps"]}


def rank_folders(ctx: Any, root: str, serial: bool) -> dict[str, list[str]]:
    """The manifests of two folders with the checkpoints of the steps 1, 2 and 3: after a restart
    from step 1 of the first that writes to the second, after a restart that writes none, and
    after a new run of one step that writes to the second."""
    context, case, path = None if serial else ctx, "binary_explicit", Path(root)
    every: dict[str, Any] = {"checkpoint_frequency": 1, "keep_last": 9}
    first = run(case, context, path / "a", n_steps=3, perturb=True, restart=every)
    source, other = Path(first["directory"]) / "checkpoints", path / "other"
    if ctx.rank == 0:
        shutil.copytree(source, other)

    def manifests(folder: Path) -> list[str]:
        ctx.transport.barrier()
        names = sorted(file.name for file in folder.glob("*.json"))
        ctx.transport.barrier()
        return names

    copied = manifests(other)
    read = {"restart_from": str(source), "restart_step": 1}
    write = {**every, "checkpoint_directory": str(other)}
    run(case, context, path / "b", n_steps=2, perturb=False, restart={**write, **read})
    found = {"copied": copied, "read": manifests(source), "written": manifests(other)}
    read["checkpoint_directory"] = str(source)
    run(case, context, path / "c", n_steps=2, perturb=False, restart=read)
    found["no checkpoints"] = manifests(source)
    run(case, context, path / "d", n_steps=1, perturb=True, restart=write)
    return {**found, "new run": manifests(other)}


def rank_other_frequency(ctx: Any, root: str, recorded: bool) -> list[str]:
    """A serial VTI run of three steps that dumps each one, resumed after :data:`CUT` steps
    with a dump every fourth step; without ``recorded`` its dump manifest is removed first.
    Return the files the time series lists."""
    import xml.etree.ElementTree as ET

    path, start = Path(root), {"file_format": "vti", "frequency": 1}
    restart: dict[str, Any] = {"checkpoint_frequency": CUT}
    first = run("kks_explicit", None, path, n_steps=3, perturb=True, restart=restart, **start)
    folder = Path(first["directory"])
    if not recorded:
        (folder / "dumps_manifest.json").unlink()
    start["frequency"] = 4
    restart = _from(first["directory"])
    run("kks_explicit", None, path, n_steps=5, perturb=False, restart=restart, **start)
    series = ET.parse(next(folder.glob("*.pvd"))).getroot().iter("DataSet")
    return [entry.attrib["file"] for entry in series]


def rank_other_run(ctx: Any, root: str, serial: bool, recorded: bool) -> dict[str, Any]:
    """Run A writes a checkpoint, run B with half its time step writes into another folder.
    Then A is resumed into the folder of B: the error, and whether B's files are as they were.
    Without ``recorded`` the manifest of B does not say which run it is of."""
    context, path = None if serial else ctx, Path(root)
    restart: dict[str, Any] = {"checkpoint_frequency": CUT}
    case = "binary_explicit"
    a = run(case, context, path / "a", n_steps=CUT, perturb=True, restart=restart)
    other = {"dt": a["steps"][0]["dt"] / 2}
    b = Path(run(case, context, path / "b", n_steps=3, perturb=True, time=other)["directory"])
    if ctx.rank == 0 and not recorded:
        manifest = b / ("dumps_manifest.json" if serial else "shards_manifest.json")
        body = json.loads(manifest.read_text())
        del body["identity"]
        manifest.write_text(json.dumps(body))
    ctx.transport.barrier()
    before = _files(b)
    ctx.transport.barrier()
    try:
        restart = _from(a["directory"])
        run(case, context, path / "b", n_steps=STEPS, perturb=False, restart=restart)
        error = None
    except Exception as exc:
        error = (type(exc).__name__, str(exc))
    ctx.transport.barrier()
    return {"error": error, "untouched": _files(b) == before}


def rank_record_fails(ctx: Any, root: str, name: str) -> tuple[str, str] | None:
    """A run in whose folder ``name``, a run record, is a directory: what this rank raised."""
    from tipf.Sim_managers.config.schema import SimConfig

    case, path = "binary_explicit", Path(root)
    blocked = path / SimConfig.model_validate(CASES[case](path, "x_slab")).name / name
    if ctx.rank == 0:
        blocked.mkdir(parents=True)
    ctx.transport.barrier()
    try:
        run(case, ctx, path, n_steps=1, perturb=False)
    except Exception as exc:
        return type(exc).__name__, str(exc)
    return None


def rank_write(ctx: Any, case: str, root: str) -> str:
    """Three steps with a checkpoint after each, two kept; return the output folder."""
    restart = {"checkpoint_frequency": 1, "keep_last": 2}
    return run(case, ctx, Path(root), n_steps=3, perturb=True, restart=restart)["directory"]


def _files(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def rank_refused(
    ctx: Any, case: str, root: str, folder: str, changes: dict[str, Any]
) -> dict[str, Any]:
    """Resume from ``folder`` with ``changes`` to :func:`run`'s arguments: the error, and
    whether the earlier run's output is as it was."""
    arguments = {"n_steps": STEPS, "perturb": False, **changes}
    arguments["restart"] = {"restart_from": folder, **changes.get("restart", {})}
    before = _files(Path(folder).parent)
    ctx.transport.barrier()
    try:
        run(case, ctx, Path(root), **arguments)
        error = None
    except Exception as exc:
        error = (type(exc).__name__, str(exc))
    ctx.transport.barrier()
    return {"error": error, "untouched": _files(Path(folder).parent) == before}


__all__ = [
    "CASES",
    "CUT",
    "FREQUENCY",
    "STEPS",
    "rank_folders",
    "rank_go_back",
    "rank_other_frequency",
    "rank_other_run",
    "rank_record_fails",
    "rank_refused",
    "rank_serial_then_slab",
    "rank_stop_and_resume",
    "rank_write",
    "run",
]

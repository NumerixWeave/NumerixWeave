"""Rank programs for the x-slab output tests (sharded dumps, VTI pieces, handoff, recovery).

The functions named ``rank_*`` run inside :func:`tidist.testing.run_ranks` children and must
stay importable by module name. Each runs a whole x-slab config through the distributed
entry point; rank 0 then also runs the same config serially, so the reference comes from the
same Taichi build. Comparisons happen in the test process, on the files.

Cases are the binary scenarios of :mod:`tipf_slab_programs` and a shrunk KKS demo config
(01a, CASE_2); :func:`case_admitted` says whether this tree admits a case under x_slab, so
KKS cases skip until the distributed KKS route exists.

While the slab run executes, every ``to_numpy`` call on a Taichi field is recorded with its
element count and whether the output code issued it, to show that no rank stages a
global-size array.
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tipf_slab_programs import scenario_config

_DEMOS = Path(__file__).resolve().parents[4] / "examples" / "pf" / "demos"
KKS_DEMO = _DEMOS / "01a_three_phase_liquid_layer_gb_2d" / "config.yaml"

#: Output tests run these cases; ``kks_2d`` needs the distributed KKS route.
CASES = ("2d_periodic_f64", "3d_dirichlet_x_f64", "2d_periodic_f32", "kks_2d")

#: Dumped steps of every case: frequency 2 over 5 steps.
N_STEPS = 5
FREQUENCY = 2


def case_config(
    case: str,
    directory: str | Path,
    *,
    decomposition: str = "x_slab",
    file_format: str = "npz",
    handoff: str = "both",
) -> dict[str, Any]:
    """The raw config of ``case`` writing to ``directory``, dumping every second step."""
    if case.startswith("kks"):
        raw = yaml.safe_load(KKS_DEMO.read_text(encoding="utf-8"))
        raw["name"] = case
        # 25 x 13 points; a 4-cell interface keeps the CASE_2 layers resolved.
        raw["grid"]["physical_domain"] = [24.0e-9, 12.0e-9]
        raw["grid"]["n_cells_interface"] = 4
        raw["time"]["n_steps"] = N_STEPS
        raw["output"].update(directory=str(directory), frequency=FREQUENCY)
        raw["output"]["fields"] = ["phis", "c", "T"]
        if decomposition != "none":
            raw["parallel"] = {"decomposition": decomposition}
            raw["allow_experimental"] = True
    else:
        raw = scenario_config(
            case,
            directory,
            decomposition=decomposition,
            n_steps=N_STEPS,
            frequency=FREQUENCY,
        )
    raw["output"]["format"] = file_format
    raw["output"]["handoff"] = handoff
    return raw


def case_precision(case: str) -> str:
    """The working precision of ``case``; its ranks need this Taichi ``default_fp``."""
    return case_config(case, "/nonexistent").get("optimization", {}).get("ti_type", "f64")


def case_admitted(case: str) -> bool:
    """Whether this tree runs ``case`` as x_slab (KKS needs the distributed KKS route)."""
    from tipf.parallel.admission import x_slab_refusals
    from tipf.Sim_managers.config.schema import SimConfig

    try:
        cfg = SimConfig.model_validate(case_config(case, "/nonexistent"))
    except ValueError:
        return False
    return not x_slab_refusals(cfg)


class _ToNumpyRecorder:
    """Wraps ``to_numpy`` of Taichi scalar and matrix fields and records each call."""

    def __init__(self) -> None:
        from taichi.lang.field import ScalarField
        from taichi.lang.matrix import MatrixField

        self.calls: list[dict[str, Any]] = []
        self._patched = [(cls, cls.to_numpy) for cls in (ScalarField, MatrixField)]
        for cls, original in self._patched:
            cls.to_numpy = self._wrap(original)

    def _wrap(self, original: Any) -> Any:
        recorder = self

        def to_numpy(field: Any, *args: Any, **kwargs: Any) -> Any:
            value = original(field, *args, **kwargs)
            files = [frame.filename for frame in traceback.extract_stack()]
            recorder.calls.append(
                {
                    "elements": int(np.asarray(value).size),
                    "from_output": any(
                        f.endswith(("parallel/output.py", "parallel/export.py", "staging.py"))
                        for f in files
                    ),
                }
            )
            return value

        return to_numpy

    def restore(self) -> None:
        for cls, original in self._patched:
            cls.to_numpy = original


def _global_points(manager: Any) -> int:
    return int(np.prod(manager._grid.global_size))


def rank_output_run(
    ctx: Any,
    case: str,
    root: str,
    file_format: str,
    chunk_bytes: int,
    handoff: str = "both",
) -> dict[str, Any]:
    """Run ``case`` as x_slab with a ``chunk_bytes`` staging budget; rank 0 also serially."""
    from tipf.parallel.launch import run_x_slab
    from tipf.parallel.staging import CHUNK_BYTES_ENV
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    os.environ[CHUNK_BYTES_ENV] = str(chunk_bytes)
    raw = case_config(case, Path(root) / "x_slab", file_format=file_format, handoff=handoff)
    recorder = _ToNumpyRecorder()
    try:
        manager = run_x_slab(SimConfig.model_validate(raw), context=ctx)
    finally:
        recorder.restore()
    from tidist import pack

    model = manager._legacy_model
    global_bytes = {
        name: _global_points(manager)
        * int(np.prod(pack.component_shape(f)))
        * pack.field_dtype(f).itemsize
        for name in ("phis", "c", "T")
        if (f := getattr(model, name, None)) is not None
    }
    result = {
        "rank": ctx.rank,
        "owned": [manager._grid.owned_start, manager._grid.owned_stop],
        "global_points": _global_points(manager),
        "storage_points": int(np.prod(manager._grid.d_size)),
        "to_numpy": recorder.calls,
        "staging": manager._output.staging_records(),
        "global_bytes": global_bytes,
    }
    if ctx.rank == 0:
        serial = case_config(
            case,
            Path(root) / "serial",
            decomposition="none",
            file_format=file_format,
            handoff=handoff,
        )
        UnifiedSimManager(SimConfig.model_validate(serial)).run()
    return result


def rank_label_ties(ctx: Any, root: str, values: np.ndarray) -> dict[str, Any]:
    """Write the handoff of a crafted three-phase field ``values`` through the slab path."""
    import taichi as ti

    from tipf.parallel.output import SlabOutputContext, write_slab_handoff
    from tipf.parallel.slab import scatter_owned
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config("2d_periodic_f64", Path(root) / "build")
    manager = UnifiedSimManager(SimConfig.model_validate(raw), context=ctx)
    grid = manager._grid
    assert tuple(values.shape[:-1]) == tuple(grid.global_size)
    phis = ti.Vector.field(values.shape[-1], ti.f64, shape=grid.d_size)
    scatter_owned(phis, grid, values[grid.owned_start : grid.owned_stop])
    output = SlabOutputContext(ctx, grid, Path(root) / "ties", chunk_bytes=64)
    write_slab_handoff(output, {"phis": phis}, step=3, t=4.0, dt=1.0, configured_dt=1.5)
    return {"rank": ctx.rank}


def _listing(directory: Path) -> list[str]:
    if not directory.exists():
        return []
    return sorted(str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file())


def rank_interrupted(ctx: Any, root: str, where: str) -> dict[str, Any]:
    """Fail one write on one rank, report what every rank raised and what the directory holds.

    ``where``: ``first_dump`` / ``second_dump`` (rank 1's dump shard of step 0 / step 2 dies
    half-written), ``handoff`` (rank 1's label shard dies), ``export`` (rank 0's
    serial-format export dies while it writes the continuous archive, after the label
    archive is complete; rank 0 then runs the offline export, unpatched). Then rank 0 plants
    the leftovers of a hard crash (temporaries, shards of a larger run, a stale manifest and
    the file it published), and the same config runs again, unpatched, in the same directory.
    """
    import json

    from tipf.parallel import export as export_module
    from tipf.parallel import output as output_module
    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig

    name = "2d_periodic_f64"
    raw = case_config(name, Path(root) / "run")
    out = Path(root) / "run" / name
    original_member = output_module.write_npy_member
    original_labels = output_module.phase_labels
    original_concatenate = export_module._concatenate

    def dying_member(archive: Any, key: str, shape: Any, dtype: Any) -> Any:
        from contextlib import contextmanager

        step = int(archive.fp.name.split("_t")[-1][:6]) if "_t" in str(archive.fp.name) else -1

        @contextmanager
        def member() -> Any:
            with original_member(archive, key, shape, dtype) as write:

                def write_then_die(chunk: Any) -> None:
                    write(chunk)
                    if step == (0 if where == "first_dump" else 2):
                        raise OSError("injected: disk full while writing a dump shard")

                yield write_then_die

        return member()

    def dying_labels(block: Any) -> Any:
        raise OSError("injected: disk full while writing the label shard")

    def dying_concatenate(out: Any, key: str, *args: Any) -> None:
        if "continuous" in str(getattr(out.fp, "name", "")):
            raise OSError("injected: disk full while exporting the handoff")
        original_concatenate(out, key, *args)

    if where in ("first_dump", "second_dump") and ctx.rank == 1:
        output_module.write_npy_member = dying_member
    elif where == "handoff" and ctx.rank == 1:
        output_module.phase_labels = dying_labels
    elif where == "export" and ctx.rank == 0:
        export_module._concatenate = dying_concatenate

    result: dict[str, Any] = {"rank": ctx.rank}
    try:
        run_x_slab(SimConfig.model_validate(raw), context=ctx)
    except Exception as exc:
        result["type"] = type(exc).__name__
        result["message"] = str(exc)
    else:
        result["type"] = None
    finally:
        output_module.write_npy_member = original_member
        output_module.phase_labels = original_labels
        export_module._concatenate = original_concatenate
    ctx.transport.barrier()
    result["after_failure"] = _listing(out)
    manifest = out / "shards_manifest.json"
    result["dump_manifest"] = json.loads(manifest.read_text()) if manifest.exists() else None
    handoff = out / "handoff_manifest.json"
    result["handoff_manifest"] = json.loads(handoff.read_text()) if handoff.exists() else None
    if where == "export" and ctx.rank == 0:
        # The fallback the failure names: the offline export, in place.
        export_module.main([str(out), "--handoff"])
        result["after_fallback"] = _listing(out)
        result["fallback_manifest"] = json.loads(handoff.read_text())
    ctx.transport.barrier()

    if ctx.rank == 0:
        (out / "shards" / f".{name}_t000004_rank0007.npz.partial").write_bytes(b"junk")
        (out / "shards" / f"{name}_t000004_rank0007.npz").write_bytes(b"junk")
        (out / ".shards_manifest.json.partial").write_text("{")
        (out / "stale_export.npz").write_bytes(b"junk")
        (out / "handoff_manifest.json").write_text('{"published": ["stale_export.npz"]}')
    ctx.transport.barrier()
    run_x_slab(SimConfig.model_validate(raw), context=ctx)
    ctx.transport.barrier()
    result["after_rerun"] = _listing(out)
    return result


def rank_slow_export(ctx: Any, root: str, delay: float) -> dict[str, Any]:
    """Run a binary case whose handoff export on rank 0 takes ``delay`` seconds longer.

    Nothing runs after the run: a rank that finished must not wait for rank 0's export.
    """
    import time

    from tipf.parallel import export as export_module
    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig

    original = export_module.export_handoff

    def slow_export(*args: Any, **kwargs: Any) -> Any:
        time.sleep(delay)
        return original(*args, **kwargs)

    if ctx.rank == 0:
        export_module.export_handoff = slow_export
    raw = case_config("2d_periodic_f64", Path(root) / "run")
    started = time.monotonic()
    try:
        run_x_slab(SimConfig.model_validate(raw), context=ctx)
    finally:
        export_module.export_handoff = original
    return {"rank": ctx.rank, "seconds": time.monotonic() - started}


__all__ = [
    "CASES",
    "FREQUENCY",
    "KKS_DEMO",
    "N_STEPS",
    "case_admitted",
    "case_config",
    "case_precision",
    "rank_interrupted",
    "rank_label_ties",
    "rank_output_run",
    "rank_slow_export",
]

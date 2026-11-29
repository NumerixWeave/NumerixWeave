#!/usr/bin/env python3
"""Run every NumerixWeave example demo in sequence.

Discovers the canonical demo drivers — each ``run.py`` that sits directly
inside an ``examples/.../demos/<demo>/`` directory (plus the
``examples/damage_seeding/`` walkthroughs and the PF handoff pipeline slot) —
and runs them one at a time via ``uv run python run.py`` with each demo's
co-located default config.

Nested helper drivers (``variants/``, ``reproduction/``) are skipped by
default; pass ``--include-variants`` to run those too. Demos listed in
``examples/retired_demos.toml`` are not validated for the current release and
are skipped unless ``--include-retired`` is given.

Each demo's combined stdout/stderr is streamed to the console and tee'd to a
per-demo log file under ``--log-dir``. Failures do not stop the sweep unless
``--stop-on-error`` is given; a summary table (status + wall-clock) is printed
at the end and the process exits non-zero if any demo failed.

Examples
--------
    # list what would run
    python tools/run_all_demos.py --list

    # run everything on CPU (default)
    python tools/run_all_demos.py

    # GPU backend, only the FEM demos, 20-minute per-demo cap
    python tools/run_all_demos.py --backend cuda --filter fem --timeout 1200

    # just demos 00 and 14, stop at the first failure
    python tools/run_all_demos.py --filter 00_ --filter 14_ --stop-on-error
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_ROOT = REPO_ROOT / "examples"
RETIRED_MANIFEST = EXAMPLES_ROOT / "retired_demos.toml"
VALID_BACKENDS = ("cpu", "cuda", "metal", "vulkan")


@dataclass
class Demo:
    """One runnable demo driver."""

    demo_id: str  # e.g. "fem/00_elastic_smoke"
    run_py: Path  # absolute path to its run.py
    args: tuple[str, ...] = ()
    expected_returncodes: tuple[int, ...] = (0,)
    expected_output: str | None = None


@dataclass
class Result:
    demo_id: str
    status: str  # "ok" | "fail" | "timeout"
    returncode: int | None
    duration_s: float
    log_path: Path


def discover_demos(include_variants: bool) -> list[Demo]:
    """Find every demo ``run.py`` under ``examples/``.

    Canonical demos live one level below a ``demos/`` directory, or directly
    under ``examples/damage_seeding/``. The PF app also carries one top-level
    handoff pipeline slot and one alternate BinaryAllenCahn config that are
    first-class graduation demos. Nested ``run.py`` files (variants,
    reproduction studies) are excluded unless ``include_variants`` is set.
    """
    demos: list[Demo] = []
    for run_py in sorted(EXAMPLES_ROOT.rglob("run.py")):
        rel = run_py.relative_to(EXAMPLES_ROOT)
        parts = rel.parts  # e.g. ("fem", "demos", "00_elastic_smoke", "run.py")

        # Canonical: <suite>/demos/<demo>/run.py  -> depth 4 with "demos" at idx 1
        is_canonical = len(parts) == 4 and parts[1] == "demos"
        # Walkthroughs: damage_seeding/<demo>/run.py -> depth 3
        is_walkthrough = len(parts) == 3 and parts[0] == "damage_seeding"
        # PF handoff pipeline: pf/04_grain_structure_to_fft_elasticity/run.py
        is_pf_pipeline = len(parts) == 3 and parts[0] == "pf" and parts[1].startswith("04_")

        if is_canonical:
            suite = parts[0]
            demo_id = f"{suite}/{parts[2]}"
            if demo_id == "pf/03_three_phase_three_species_solidification_3d":
                demos.append(
                    Demo(
                        demo_id=demo_id,
                        run_py=run_py,
                        expected_returncodes=(1,),
                        expected_output="Physics parameters for demo 03 have not been supplied",
                    )
                )
                continue
            demos.append(Demo(demo_id=demo_id, run_py=run_py))
            if demo_id == "pf/01a_three_phase_liquid_layer_gb_2d":
                binary_ac = run_py.parent / "config_binary_ac.yaml"
                if binary_ac.exists():
                    demos.append(
                        Demo(
                            demo_id="pf/01a_three_phase_liquid_layer_gb_2d_binary_ac",
                            run_py=run_py,
                            args=(binary_ac.name,),
                        )
                    )
            continue
        elif is_walkthrough:
            demo_id = f"damage_seeding/{parts[1]}"
        elif is_pf_pipeline:
            demo_id = f"pf/{parts[1]}"
        elif include_variants:
            # Anything deeper / off-pattern, surfaced only on request.
            demo_id = str(rel.parent)
        else:
            continue

        demos.append(Demo(demo_id=demo_id, run_py=run_py))
    return demos


def retired_demos(manifest: Path = RETIRED_MANIFEST) -> dict[str, dict]:
    """Return ``{demo_id: entry}`` for demos retired from the current release."""
    if not manifest.is_file():
        return {}
    with manifest.open("rb") as fh:
        entries = tomllib.load(fh).get("retired", [])
    return {entry["id"]: entry for entry in entries}


def matches(demo: Demo, filters: list[str]) -> bool:
    """True if no filters given, or any filter is a substring of the demo id."""
    if not filters:
        return True
    return any(f in demo.demo_id for f in filters)


def regenerate_mesh(demo: Demo, h_mm: float) -> None:
    """Regenerate a covered FEM demo's mesh at target element size ``h_mm``.

    Only FEM demos whose numeric prefix is registered in
    ``tools/gen_fem_meshes.py`` are regenerated (00-18 minus the bespoke
    geometries). FFT/PF demos and the own-generator FEM demos (19/20/21,
    demo_RMT) keep the mesh their own ``run.py`` builds.
    """
    suite, _, name = demo.demo_id.partition("/")
    if suite != "fem":
        return
    demo_id = name.split("_", 1)[0]  # "00_elastic_smoke" -> "00"

    import gen_fem_meshes  # sibling module in tools/; pulls in gmsh lazily

    if demo_id not in gen_fem_meshes.GEOMETRY_BY_DEMO:
        print(f"  [mesh] {demo.demo_id}: no parametric generator — running its default mesh")
        return
    out = gen_fem_meshes.regenerate(demo_id, h_mm)
    print(f"  [mesh] {demo.demo_id}: regenerated @ h={h_mm}mm -> {out.name}")


def run_demo(demo: Demo, env: dict[str, str], log_dir: Path, timeout: float | None) -> Result:
    """Run one demo, tee output to a log file, and return its result."""
    safe_name = demo.demo_id.replace("/", "__")
    log_path = log_dir / f"{safe_name}.log"
    cmd = ["uv", "run", "python", "run.py", *demo.args]

    header = (
        f"\n{'=' * 78}\n"
        f"  RUN  {demo.demo_id}\n"
        f"  cmd  {' '.join(cmd)}  (cwd={demo.run_py.parent})\n"
        f"  log  {log_path}\n"
        f"{'=' * 78}"
    )
    print(header, flush=True)

    start = time.monotonic()
    status = "ok"
    returncode: int | None = None
    output_lines: list[str] = []
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(header + "\n")
        log_file.flush()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=demo.run_py.parent,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_file.write(line)
                    output_lines.append(line)
                returncode = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                status = "timeout"
                returncode = None
                msg = f"\n[run_all_demos] TIMEOUT after {timeout}s — killed.\n"
                sys.stdout.write(msg)
                log_file.write(msg)
        except Exception as exc:  # record and keep sweeping
            status = "fail"
            msg = f"\n[run_all_demos] launch error: {exc!r}\n"
            sys.stdout.write(msg)
            log_file.write(msg)

    duration = time.monotonic() - start
    if status == "ok":
        output = "".join(output_lines)
        expected_code = returncode in demo.expected_returncodes
        expected_output = demo.expected_output is None or demo.expected_output in output
        if expected_code and expected_output:
            if returncode != 0:
                msg = (
                    "\n[run_all_demos] expected non-zero scaffold guard observed "
                    f"for {demo.demo_id}.\n"
                )
                sys.stdout.write(msg)
                with log_path.open("a", encoding="utf-8") as log_file:
                    log_file.write(msg)
        else:
            status = "fail"
    return Result(
        demo_id=demo.demo_id,
        status=status,
        returncode=returncode,
        duration_s=duration,
        log_path=log_path,
    )


def fmt_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:d}m{s:02d}s" if m else f"{s:d}s"


def print_summary(results: list[Result]) -> None:
    print(f"\n{'=' * 78}\n  SUMMARY\n{'=' * 78}")
    width = max((len(r.demo_id) for r in results), default=10)
    icon = {"ok": "PASS", "fail": "FAIL", "timeout": "TIME"}
    for r in results:
        rc = "" if r.returncode is None else f" rc={r.returncode}"
        print(f"  [{icon[r.status]}] {r.demo_id:<{width}}  {fmt_duration(r.duration_s):>7}{rc}")
    n_ok = sum(r.status == "ok" for r in results)
    n_bad = len(results) - n_ok
    total = sum(r.duration_s for r in results)
    print(f"{'-' * 78}")
    print(
        f"  {n_ok}/{len(results)} passed, {n_bad} failed/timed-out  |  total {fmt_duration(total)}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run all NumerixWeave example demos in sequence.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default=os.environ.get("TI_BACKEND", "cpu"),
        help="Taichi backend (sets TI_BACKEND). Default: cpu (or current TI_BACKEND).",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        metavar="SUBSTR",
        help="Only run demos whose id contains SUBSTR. Repeatable (OR semantics).",
    )
    parser.add_argument(
        "--include-variants",
        action="store_true",
        help="Also run nested run.py drivers (variants/, reproduction/, ...).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SEC",
        help="Per-demo wall-clock timeout in seconds. Default: none.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Abort the sweep at the first failing demo.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for per-demo logs. Default: examples/_run_logs/<timestamp>/.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the demos that would run, then exit.",
    )
    parser.add_argument(
        "--include-retired",
        action="store_true",
        help="Also run demos retired from the current release (examples/retired_demos.toml).",
    )
    parser.add_argument(
        "--element-size",
        type=float,
        default=None,
        metavar="H_MM",
        help=(
            "Regenerate each covered FEM demo's mesh at target edge length H_MM (mm) "
            "before running it, via tools/gen_fem_meshes.py. Overwrites the generated mesh "
            ".inp files (tools/gen_all_meshes.py --force restores the defaults). No effect "
            "on FFT/PF or bespoke-mesh demos."
        ),
    )
    args = parser.parse_args(argv)

    demos = [d for d in discover_demos(args.include_variants) if matches(d, args.filter)]
    retired = retired_demos()
    skipped = [d for d in demos if d.demo_id in retired]
    if not args.include_retired:
        demos = [d for d in demos if d.demo_id not in retired]
        if skipped:
            print(
                f"Skipping {len(skipped)} retired demo(s) (see examples/retired_demos.toml; "
                "--include-retired runs them).",
                file=sys.stderr,
            )
    if not demos:
        print("No demos matched.", file=sys.stderr)
        return 1

    if args.list:
        print(f"{len(demos)} demo(s):")
        for d in demos:
            suffix = f" {' '.join(d.args)}" if d.args else ""
            if d.demo_id in retired:
                suffix += f"  [retired: issue #{retired[d.demo_id]['issue']}]"
            print(f"  {d.demo_id}{suffix}")
        return 0

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = args.log_dir or (EXAMPLES_ROOT / "_run_logs" / stamp)
    log_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["TI_BACKEND"] = args.backend

    note = f" | element-size={args.element_size}mm" if args.element_size else ""
    print(f"Running {len(demos)} demo(s) | backend={args.backend}{note} | logs -> {log_dir}")

    results: list[Result] = []
    try:
        for demo in demos:
            if args.element_size:
                regenerate_mesh(demo, args.element_size)
            result = run_demo(demo, env, log_dir, args.timeout)
            results.append(result)
            if result.status != "ok" and args.stop_on_error:
                print(
                    f"\n[run_all_demos] --stop-on-error: aborting after {demo.demo_id}", flush=True
                )
                break
    finally:
        if args.element_size:
            import gmsh  # lazy: only loaded when meshes were regenerated

            if gmsh.isInitialized():
                gmsh.finalize()

    print_summary(results)
    return 0 if all(r.status == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

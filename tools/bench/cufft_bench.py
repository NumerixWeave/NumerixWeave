"""Time complete warm load increments. Put public/{apps,libs}/*/src on PYTHONPATH."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import taichi as ti
import torch

import tifft
from tifft.Sim_managers.config.loader import load_config
from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager


def run(case, grid, backend, device, steps, directory):
    public = Path(tifft.__file__).resolve().parents[4]
    demo = public / "examples/fft/demos/01_elastic_pff_random_spheres/config.yaml"
    deck = load_config(demo).model_dump(exclude_unset=True)
    damage = case == "frozen_demo"
    if not damage:
        deck["physics"]["damage"] = {"enabled": False}
        for material in deck["materials"]:
            material.pop("PF_model")
    deck["grid"]["dims"] = [grid] * 3
    deck["microstructure"]["params"]["dims"] = [grid] * 3
    deck["optimization"].update(ti_type="f64", torch_device=device)
    deck["output"].update(directory=directory, format="npz", fields=["strain", "stress"])
    deck["solver"]["time"].update(n_steps=2 * steps, dt=1 / (2 * steps))
    native = backend != "pytorch"
    if native:
        os.environ["NW_TIFFT_CUFFT_FENCE"] = "1" if backend == "cufft_fields" else "0"
    fft = "cufft" if native else "pytorch"
    deck["solver"]["fft"].update(
        backend=fft,
        mechanical_backend="cufft_fields" if native else "legacy",
        phase_backend="cufft_fields" if native and damage else "legacy",
    )

    arch = ti.cuda if device == "cuda" else ti.cpu
    ti.init(arch=arch, default_fp=ti.f64, enable_fallback=False, offline_cache=False)

    # Device-wide readings include other processes, so the GPU must be otherwise idle.
    def used_memory():
        free, total = torch.cuda.mem_get_info()
        return total - free

    mem_base = used_memory() if device == "cuda" else None
    mem_steady = mem_peak = None
    stop = Event()

    def sample_memory():
        peak = used_memory()
        while not stop.wait(0.005):
            peak = max(peak, used_memory())
        return peak

    manager = UnifiedSimManager(SimConfig.model_validate(deck))
    if (
        manager.fft_backend.backend_name != fft
        or manager._field_fft != native
        or manager._phase_field_fft != (native and damage)
    ):
        raise RuntimeError("manager did not select the requested FFT route")

    # Keep manager.run()'s normal diagnostics and plan cleanup. Time only its
    # second N step yields on the same fields and compiled specializations.
    strategy = manager.strategy
    strategy.output_manager = None
    execute = strategy.execute
    elapsed = 0
    compiled_count = ti.lang.impl.get_runtime().get_num_compiled_functions

    fence = []

    def timed_steps():
        nonlocal elapsed, mem_steady, mem_peak
        iterator = execute()
        sampler = pool.submit(sample_memory) if device == "cuda" else None
        for _ in range(steps):
            yield next(iterator)
        sd = manager._bridge.sim_data
        calls = sd.mechanical_cufft_calls if native else 0
        before = compiled_count()
        ti.sync()
        if sampler is not None:
            mem_steady = used_memory()
        projector = getattr(sd, "_field_projector", None)
        for key in ("fence_mode", "fence_reason"):
            if hasattr(projector, key):
                fence.append(f"{key}={getattr(projector, key)}")
        start = perf_counter_ns()
        for _ in range(steps):
            yield next(iterator)
        ti.sync()
        elapsed = perf_counter_ns() - start
        if sampler is not None:
            stop.set()
            mem_peak = max(mem_steady, sampler.result())
        if native and sd.mechanical_cufft_calls == calls:
            raise RuntimeError("no mechanical field cuFFT calls in the timed increments")
        if compiled_count() != before:
            raise RuntimeError("Taichi compiled kernels during timing; increase --steps")
        yield from iterator

    with ThreadPoolExecutor(max_workers=1) as pool, patch.object(strategy, "execute", timed_steps):
        try:
            results = manager.run()
        finally:
            stop.set()
    if len(results) != 2 * steps:
        raise RuntimeError(f"unexpected number of load increments: {len(results)}")
    mechanics = [result.diagnostics["mech"] for result in results]
    if any(row.get("converged") is False for row in mechanics):
        raise RuntimeError("mechanical solve failed to converge")
    counts = []
    for key in ("krylov_iterations", "newton_iterations"):
        if all(key in row for row in mechanics[steps:]):
            counts.append(f"{key}/step={np.mean([row[key] for row in mechanics[steps:]]):g}")
    sd = manager._bridge.sim_data
    fields = [sd.strain.to_numpy(), sd.stress.to_numpy()]
    if any(a.dtype != np.float64 or not np.isfinite(a).all() for a in fields):
        raise RuntimeError("expected finite f64 final fields")
    stats = [f"us/step={elapsed / (1000 * steps):.1f}", f"steps={steps}", *counts, *fence]
    for key, value in (("mem_base", mem_base), ("mem_steady", mem_steady), ("mem_peak", mem_peak)):
        stats.append(f"{key}=NA" if value is None else f"{key}={value / 2**20:.2f}MiB")
    return " ".join(stats), fields


def compare(ref_fields, fields):
    diffs = []
    passed = True
    for name, ref, actual in zip(("strain", "stress"), ref_fields, fields):
        if actual.shape != ref.shape:
            raise ValueError(f"{name} shape mismatch: {actual.shape} vs {ref.shape}")
        error = np.max(np.abs(actual - ref))
        tol = np.sqrt(np.finfo(ref.dtype).eps) * max(np.max(np.abs(ref)), 1e-12)
        diffs.append(f"max_abs_{name}={error:.6g} tol_{name}={tol:.6g}")
        passed &= error <= tol
    return " ".join(diffs) + (" check=pass" if passed else " check=FAIL"), passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("--grids", default="32,64,128")
    parser.add_argument("--steps", type=int, default=5, help="increments per warm or timed half")
    parser.add_argument(
        "--one", nargs=3, metavar=("CASE", "GRID", "BACKEND"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.one:
        case, grid, backend = args.one
        stats, fields = run(case, int(grid), backend, args.device, args.steps, str(Path.cwd()))
        np.save("fields.npy", fields)
        Path("stats.json").write_text(json.dumps(stats))
        return 0
    try:
        grids = [int(n) for n in args.grids.split(",")]
    except ValueError:
        parser.error("--grids requires comma-separated integers")
    if min(grids) < 1 or args.steps < 1:
        parser.error("grid sizes and steps must be positive")
    passed = True
    for case in ("elastic", "frozen_demo"):
        for grid in grids:
            for backend in ("pytorch", "cufft_fields", "cufft_fields_unfenced"):
                label = f"case={case} grid={grid} backend={backend}"
                if args.device == "cpu" and backend != "pytorch":
                    print(
                        f"{label} SKIP requires CUDA mem_base=NA mem_steady=NA mem_peak=NA",
                        flush=True,
                    )
                    continue
                with TemporaryDirectory() as directory:
                    command = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        args.device,
                        "--steps",
                        str(args.steps),
                        "--one",
                        case,
                        str(grid),
                        backend,
                    ]
                    result = subprocess.run(command, cwd=directory)
                    if result.returncode:
                        raise SystemExit(f"{label} failed (exit {result.returncode})")
                    fields = np.load(Path(directory) / "fields.npy")
                    stats = json.loads((Path(directory) / "stats.json").read_text())
                if backend == "pytorch":
                    reference = fields
                    comparison = "check=reference" if args.device == "cuda" else "check=unpaired"
                else:
                    comparison, ok = compare(reference, fields)
                    passed &= ok
                print(label, stats, comparison, flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

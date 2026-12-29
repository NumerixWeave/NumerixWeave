"""Run the Yld2004 block deck once with cfg_optimization forced on or off; time it.

Usage:
  python run_prod.py --cfg on|off --n N --steps S [--strain 0.10] --out DIR [--src WORKSPACE]

WORKSPACE is the workspace root (default: NW_PUBLIC_ROOT, else the root this file sits in).
Nothing in the product is edited. What it changes in this process:
  * TI_CFG_OPTIMIZATION is set to 1/0 and TI_ADVANCED_OPTIMIZATION / TI_OPT_LEVEL are
    removed (Taichi defaults: advanced on, opt_level 1, the combination the guard refuses);
    taichi.init (and taichi.lang.misc.init) is wrapped so that EVERY ti.init in the
    process gets cfg_optimization=<requested> and offline_cache=False;
  * --cfg on only: FiniteStrainMechanicalIntegrator._require_safe_cfg_optimization (the
    refusal, FE_integrator_Disp_Plastic.py) is replaced by a no-op. --cfg off leaves the guard live, so the off arm also proves the guard passed.
  * Program.compile_kernel / launch_kernel and Kernel.launch_kernel are wrapped to time
    compiles and first launches (rows: test phase kernel seconds run wall), and SolveStrategyBase._advance_execution_step is wrapped to time each load step
    with ti.sync() before both clock reads.
The simulation itself is the product's own path, the same calls as tifem's
capabilities/support/runner_subprocess.py and the demo run.py scripts: ti.init(arch, f64),
ConfigLoader.load(deck), UnifiedSimManager(config), manager.run().

Writes into DIR: deck_used.yaml, mesh.inp, ktimes.tsv, steps.csv (per load step: wall,
compile and first-launch time inside it, Newton iterations, convergence, top reaction),
solver_iterations.csv and step_diagnostics.csv (the product's own CSVs), final_fields.npz,
run_info.json (phases, effective Taichi config, memory). Exit code 0 only if the run
completed and every step converged.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

EDGE_MM = 25.0  # gen_mesh.DEFAULT_EDGE, the demo 00/10 block
FIELDS = ("position", "Displacement", "Stress", "Force", "ep_t", "PEEQ")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cfg", choices=("on", "off"), required=True)
    p.add_argument("--n", type=int, required=True, help="elements per cube edge (n^3 HEX8)")
    p.add_argument("--steps", type=int, required=True, help="load increments over the ramp")
    p.add_argument("--strain", type=float, default=0.10, help="nominal strain at the ramp end")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--src",
        type=Path,
        default=Path(os.environ.get("NW_PUBLIC_ROOT", Path(__file__).resolve().parents[3])),
    )
    p.add_argument(
        "--deck", type=Path, default=Path(__file__).resolve().with_name("deck_yld2004_block.yaml")
    )
    return p.parse_args()


def set_env(cfg_on):
    for key in ("TI_ADVANCED_OPTIMIZATION", "TI_OPT_LEVEL"):
        os.environ.pop(key, None)
    os.environ["TI_CFG_OPTIMIZATION"] = "1" if cfg_on else "0"
    os.environ["TI_OFFLINE_CACHE"] = "0"
    os.environ.setdefault("TI_BACKEND", "cuda")
    os.environ.setdefault("TI_ARCH", os.environ["TI_BACKEND"])


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_mesh(src, n, out):
    import meshio

    gen = load_module(src / "examples/fem/demos/00_elastic_smoke/gen_mesh.py", "_prodcfg_gen_mesh")
    mesh = gen.build(n, EDGE_MM)
    path = out / "mesh.inp"
    meshio.write(str(path), mesh, file_format="abaqus")
    return path


def write_deck(template, out, mesh, n_steps, strain):
    import yaml

    text = template.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    raw["mesh"]["file"] = str(mesh)
    for bc in raw["boundary_conditions"]["dirichlet"]:
        if bc["region"] == "top":
            bc["value"]["end"] = float(strain) * EDGE_MM
            bc["value"]["t_end"] = float(n_steps)
    raw["solver"]["time"].update(total=float(n_steps), n_steps=int(n_steps), dt=1.0)
    raw["output"]["directory"] = str(out / "fields")
    raw["debug"]["solver_iteration_csv"] = str(out / "solver_iterations.csv")
    raw["debug"]["step_diagnostics_csv"] = str(out / "step_diagnostics.csv")
    path = out / "deck_used.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path, hashlib.sha256(text.encode()).hexdigest()


def cuda_free():
    try:
        from tifem.utils._cuda_memory import cuda_memory_info

        info = cuda_memory_info()
        return None if info is None else info[0]
    except Exception:
        return None


def vm_hwm_mb():
    try:
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


class Recorder:
    """Compile / first-launch timer: one row per compile and per first launch."""

    def __init__(self, path):
        # Open for the whole run; line-buffered so a killed run keeps its rows.
        self.fh = open(path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115
        if self.fh.tell() == 0:
            self.fh.write("test\tphase\tkernel\tseconds\trun\twall\n")
        self.phase = "import"
        self.kernel = None
        self.compiled = None
        self.compile_s = 0.0
        self.first_launch_s = 0.0
        self.n_compiles = 0

    def row(self, phase, name, seconds):
        self.fh.write(f"{self.phase}\t{phase}\t{name}\t{seconds:.6f}\t1\t{time.time():.3f}\n")

    def install(self, ti):
        from taichi._lib import core
        from taichi.lang import kernel_impl

        rec = self
        prog_cls, kern_cls = core.Program, kernel_impl.Kernel
        orig_compile, orig_launch = prog_cls.compile_kernel, prog_cls.launch_kernel
        orig_py_launch = kern_cls.launch_kernel

        def name_of(kernel):
            func = getattr(kernel, "func", None)
            return "?" if func is None else f"{func.__module__}.{func.__qualname__}"

        def py_launch(self, *a, **k):
            outer, rec.kernel = rec.kernel, self
            try:
                return orig_py_launch(self, *a, **k)
            finally:
                rec.kernel = outer

        def compile_kernel(self, *a, **k):
            t0 = time.perf_counter()
            data = orig_compile(self, *a, **k)
            dt = time.perf_counter() - t0
            if dt >= 1e-3:  # shorter calls are hits on an already compiled kernel
                rec.compile_s += dt
                rec.n_compiles += 1
                rec.compiled = (id(data), name_of(rec.kernel))
                rec.row("compile", rec.compiled[1], dt)
            return data

        def launch_kernel(self, data, *a, **k):
            first = rec.compiled is not None and rec.compiled[0] == id(data)
            name = rec.compiled[1] if first else None
            rec.compiled = None
            if not first:
                return orig_launch(self, data, *a, **k)
            # First launch of a just compiled kernel: PTX/module load + first execution.
            self.synchronize()
            t0 = time.perf_counter()
            result = orig_launch(self, data, *a, **k)
            self.synchronize()
            dt = time.perf_counter() - t0
            rec.first_launch_s += dt
            rec.row("first_launch", name, dt)
            return result

        prog_cls.compile_kernel = compile_kernel
        prog_cls.launch_kernel = launch_kernel
        kern_cls.launch_kernel = py_launch


def main():
    args = parse_args()
    cfg_on = args.cfg == "on"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    set_env(cfg_on)
    info = {
        "cfg_requested": args.cfg,
        "n": args.n,
        "steps": args.steps,
        "strain": args.strain,
        "n_elements": args.n**3,
        "n_nodes": (args.n + 1) ** 3,
        "n_dof": 3 * (args.n + 1) ** 3,
        "argv": sys.argv,
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("TI_")},
    }
    t_start = time.perf_counter()

    mesh = write_mesh(args.src, args.n, out)
    deck, info["deck_template_sha256"] = write_deck(args.deck, out, mesh, args.steps, args.strain)

    import taichi as ti

    rec = Recorder(out / "ktimes.tsv")
    rec.install(ti)

    # Every ti.init in this process gets the requested cfg and no offline cache.
    orig_init = ti.init
    init_calls = []

    def forced_init(*a, **k):
        k["cfg_optimization"] = cfg_on
        k["offline_cache"] = False
        init_calls.append(sorted(k))
        return orig_init(*a, **k)

    ti.init = forced_init
    try:
        import taichi.lang.misc as _misc

        _misc.init = forced_init
    except Exception:
        pass

    import tifem.FE_integrators.FE_integrator_Disp_Plastic as plastic_mod
    from tifem.Sim_managers.config.loader import ConfigLoader
    from tifem.Sim_managers.strategies.base import SolveStrategyBase
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    guards = [
        name
        for name, obj in vars(plastic_mod).items()
        if isinstance(obj, type) and "_require_safe_cfg_optimization" in vars(obj)
    ]
    if cfg_on:
        for name in guards:
            getattr(plastic_mod, name)._require_safe_cfg_optimization = staticmethod(
                lambda *a, **k: None
            )
        if not guards:
            print("run_prod: no class defines _require_safe_cfg_optimization; refusing", flush=True)
            return 3
    info["guard"] = {"classes": guards, "disabled": bool(cfg_on)}

    backend = {"cuda": ti.cuda, "cpu": ti.cpu, "x64": ti.x64}[os.environ["TI_BACKEND"].lower()]
    rec.phase = "init"
    t0 = time.perf_counter()
    ti.init(arch=backend, default_fp=ti.f64)
    ti.sync()
    info["init_s"] = time.perf_counter() - t0
    cfg = ti.lang.impl.current_cfg()
    eff = {
        "cfg_optimization": bool(cfg.cfg_optimization),
        "advanced_optimization": bool(cfg.advanced_optimization),
        "opt_level": int(cfg.opt_level),
        "offline_cache": getattr(cfg, "offline_cache", None),
        "fast_math": getattr(cfg, "fast_math", None),
        "arch": str(cfg.arch),
    }
    info["effective_cfg_after_init"] = eff
    print(f"run_prod: effective after ti.init: {json.dumps(eff)}", flush=True)
    if eff["cfg_optimization"] != cfg_on or eff["offline_cache"]:
        print("run_prod: effective config differs from the request; refusing", flush=True)
        (out / "run_info.json").write_text(json.dumps(info, indent=2))
        return 3
    mem = {"free_after_init": cuda_free()}

    rec.phase = "setup"
    t0 = time.perf_counter()
    config = ConfigLoader.load(deck)
    manager = UnifiedSimManager(config=config)
    ti.sync()
    info["setup_s"] = time.perf_counter() - t0
    mem["free_after_setup"] = cuda_free()
    info["nelm"] = int(getattr(manager, "NELM", -1))
    info["nnodes"] = int(getattr(manager, "Nnodes", -1))
    for attr in ("ngp", "NGP", "n_gp"):
        if isinstance(getattr(manager, attr, None), int):
            info["ngp_per_element"] = getattr(manager, attr)
    print(
        f"run_prod: nelm={info['nelm']} nnodes={info['nnodes']} "
        f"ngp={info.get('ngp_per_element', '?')} strategy={type(manager.strategy).__name__}",
        flush=True,
    )

    pos = manager.position.to_numpy()
    top = pos[:, 2] > pos[:, 2].max() - 1e-9 * EDGE_MM

    steps = []
    min_free = [mem["free_after_setup"]]
    orig_adv = SolveStrategyBase._advance_execution_step

    def timed_advance(self, step):
        rec.phase = f"step{step}"
        c0, f0, n0 = rec.compile_s, rec.first_launch_s, rec.n_compiles
        ti.sync()
        t0 = time.perf_counter()
        result = orig_adv(self, step)
        ti.sync()
        wall = time.perf_counter() - t0
        row = {
            "step": step,
            "wall_s": wall,
            "compile_s": rec.compile_s - c0,
            "first_launch_s": rec.first_launch_s - f0,
            "n_compiles": rec.n_compiles - n0,
            "converged": bool(result.converged),
            "iterations": int(result.iterations),
            "residual_norm": float(result.residual_norm),
        }
        try:
            row["top_uz"] = float(manager.Displacement.to_numpy()[top, 2].mean())
            row["top_force_z"] = float(manager.Force.to_numpy()[top, 2].sum())
        except Exception:
            row["top_uz"] = row["top_force_z"] = float("nan")
        free = cuda_free()
        if free is not None:
            min_free[0] = free if min_free[0] is None else min(min_free[0], free)
        steps.append(row)
        print(
            "run_prod: "
            + " ".join(
                f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
            ),
            flush=True,
        )
        with open(out / "steps.csv", "a", encoding="utf-8") as fh:
            if fh.tell() == 0:
                fh.write(",".join(row) + "\n")
            fh.write(
                ",".join(repr(v) if isinstance(v, float) else str(v) for v in row.values()) + "\n"
            )
        return result

    SolveStrategyBase._advance_execution_step = timed_advance

    rc = 0
    t0 = time.perf_counter()
    try:
        manager.run()
    except Exception:
        traceback.print_exc()
        rc = 1
    ti.sync()
    info["run_s"] = time.perf_counter() - t0
    info["total_process_s"] = time.perf_counter() - t_start

    # Phases. compile/first launch are summed over the whole process; "steady" is the step
    # wall time minus the compile and first-launch time spent inside those steps.
    info["compile_total_s"] = rec.compile_s
    info["n_compiles"] = rec.n_compiles
    info["first_launch_total_s"] = rec.first_launch_s
    info["compile_in_steps_s"] = sum(r["compile_s"] for r in steps)
    info["first_launch_in_steps_s"] = sum(r["first_launch_s"] for r in steps)
    info["steps_done"] = len(steps)
    info["steps_wall_s"] = sum(r["wall_s"] for r in steps)
    info["steady_s"] = (
        info["steps_wall_s"] - info["compile_in_steps_s"] - info["first_launch_in_steps_s"]
    )
    clean = [r for r in steps if r["n_compiles"] == 0]
    info["steady_clean_steps"] = len(clean)
    info["steady_clean_s"] = sum(r["wall_s"] for r in clean)
    newton = sum(r["iterations"] for r in steps)
    info["newton_total"] = newton
    info["steady_s_per_step"] = info["steady_s"] / max(len(steps), 1)
    info["steady_s_per_newton"] = info["steady_s"] / max(newton, 1)
    info["all_converged"] = bool(steps) and all(r["converged"] for r in steps)
    mem["min_free_during_steps"] = min_free[0]
    mem["vm_hwm_mb"] = vm_hwm_mb()
    if mem["free_after_init"] is not None and min_free[0] is not None:
        mem["device_growth_after_init_mb"] = (mem["free_after_init"] - min_free[0]) / 2**20
    info["memory"] = mem
    info["ti_init_calls"] = init_calls
    cfg = ti.lang.impl.current_cfg()
    info["effective_cfg_at_end"] = {
        "cfg_optimization": bool(cfg.cfg_optimization),
        "advanced_optimization": bool(cfg.advanced_optimization),
        "opt_level": int(cfg.opt_level),
    }

    arrays = {}
    for name in FIELDS:
        try:
            arrays[name] = getattr(manager, name).to_numpy()
        except Exception:
            pass
    import numpy as np

    np.savez(out / "final_fields.npz", **arrays)
    info["final_fields"] = {
        k: {
            "shape": list(v.shape),
            "sha256": hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest(),
        }
        for k, v in arrays.items()
    }
    if rc == 0 and not info["all_converged"]:
        rc = 2
    info["rc"] = rc
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
    print(
        f"run_prod: rc={rc} init={info['init_s']:.1f}s setup={info['setup_s']:.1f}s "
        f"compile={info['compile_total_s']:.1f}s first_launch={info['first_launch_total_s']:.1f}s "
        f"steady={info['steady_s']:.1f}s ({info['steady_s_per_step']:.3f} s/step, "
        f"{info['steady_s_per_newton']:.3f} s/Newton) cfg_end={info['effective_cfg_at_end']}",
        flush=True,
    )
    return rc


if __name__ == "__main__":
    sys.exit(main())

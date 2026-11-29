#!/usr/bin/env python
"""Time the quad8 face solve of the rigid-wall contact inside a full HEX20 impact run.

Wraps ``RigidWallContact.enforce_velocity``, ``RigidWallContact._compressive_on_faces`` and the
face solve (``Quad8FaceMass.solve`` for ``--solver pcg``, a SciPy ``splu`` of the assembled
``M_c`` for ``--solver splu``) with ``time.perf_counter``, counts the solves against the steps
(``ExplicitDynamicStrategy._apply_velocity_bcs`` runs once per stagger iteration, so the time
steps are counted from the step-diagnostics CSV) and the PCG iterations
(``Quad8FaceMass.last_info``), and stores the wall's normal-velocity history and the final
displacement so two solvers can be compared.

Usage (from this directory; set TI_BACKEND=cuda for the GPU)::

    python make_hex20_mesh.py
    python measure_contact.py --solver pcg  --out results/pcg
    python measure_contact.py --solver splu --out results/splu
    python measure_contact.py --solver pcg --check-splu --out results/pcg_check
    python measure_contact.py --compare results/pcg results/splu   (same-window runs)

The explicit run (threaded atomics in the assembly, damage stagger and erosion events) is not
bitwise reproducible: two identical runs differ from about 1 us after the wall activates, so
solver agreement is checked in situ (``--check-splu``) rather than on the final displacements.

Writes ``<out>/contact_timing.json`` and ``<out>/contact_history.npz``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent


def _compare(a: Path, b: Path) -> int:
    ha, hb = np.load(a / "contact_history.npz"), np.load(b / "contact_history.npz")
    ja = json.loads((a / "contact_timing.json").read_text())
    jb = json.loads((b / "contact_timing.json").read_text())
    for key in ("wall_vn", "disp"):
        x, y = ha[key], hb[key]
        if key == "wall_vn" and x.shape != y.shape:  # different windows: compare the common prefix
            n = min(x.shape[0], y.shape[0])
            x, y = x[:n], y[:n]
            print(f"wall_vn: comparing the first {n} calls")
        if x.shape != y.shape:
            print(f"{key}: shape differs {x.shape} vs {y.shape}")
            continue
        scale = max(float(np.abs(x).max()), 1e-300)
        print(
            f"{key}: bitwise={np.array_equal(x, y)}  max|diff|/max|x|={np.abs(x - y).max() / scale:.3e}"
        )
    print(f"total wall: {ja['total_wall_s']:.2f} s vs {jb['total_wall_s']:.2f} s")
    print(
        f"steps: {ja['steps']} vs {jb['steps']}; solves: {ja['face_solves']} vs {jb['face_solves']}"
    )
    print(f"solve ms/call: {ja['solve_ms_per_call']:.3f} vs {jb['solve_ms_per_call']:.3f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--solver", choices=("pcg", "splu"), default="pcg")
    ap.add_argument("--total", type=float, default=None, help="simulated time [s] (config default)")
    ap.add_argument("--out", default=str(HERE / "results" / "measure"))
    ap.add_argument(
        "--check-splu", action="store_true",
        help="pcg only: also solve every right-hand side with a SciPy splu of M_c (untimed) and "
        "report the largest relative difference; end-to-end histories of two runs are not "
        "comparable (the explicit run is not bitwise reproducible, see the docstring)",
    )  # fmt: skip
    ap.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"))
    args = ap.parse_args()
    if args.compare:
        return _compare(Path(args.compare[0]), Path(args.compare[1]))

    import taichi as ti

    backend = os.environ.get("TI_BACKEND", "cpu").lower()
    ti.init(
        arch={"cpu": ti.cpu, "cuda": ti.cuda}.get(backend, ti.cpu),
        default_fp=ti.f64,
        log_level=ti.CRITICAL,
        fast_math=False,
        offline_cache=True,
    )
    from tifem.bc_loads import contact as C
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg_dir = Path(args.config).resolve().parent
    raw["mesh"]["file"] = str((cfg_dir / raw["mesh"]["file"]).resolve())
    if args.total is not None:
        raw["solver"]["time"]["total"] = args.total
    raw["output"]["directory"] = str(out / "fields")
    raw["output"]["time_interval"] = 1.0e-5  # few snapshots: keep I/O out of the timing
    raw.setdefault("debug", {})["step_diagnostics_csv"] = str(out / "step_diagnostics.csv")
    config = SimConfig(**raw)

    st = {
        "bc_calls": 0, "enforce_calls": 0, "enforce_s": 0.0, "face_calls": 0, "face_s": 0.0,
        "solve_s": 0.0, "iters": [], "wall_vn": [], "wall_n": set(), "contact": None,
    }  # fmt: skip

    def timed(fn, key_s, key_n=None):
        def wrapper(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                st[key_s] += time.perf_counter() - t0
                if key_n:
                    st[key_n] += 1

        return wrapper

    orig_enforce = C.RigidWallContact.enforce_velocity

    def enforce(self, velocity_field, acceleration_field):
        st["contact"] = self
        t0 = time.perf_counter()
        orig_enforce(self, velocity_field, acceleration_field)
        st["enforce_s"] += time.perf_counter() - t0
        st["enforce_calls"] += 1
        # Erosion appends every live node to the wall (_extend_contacts); the original
        # impact-face nodes stay first, so the history is kept for those only.
        st.setdefault("n0", self.nodes.shape[0])
        st["wall_n"].add(self.nodes.shape[0])
        st["wall_vn"].append(velocity_field.to_numpy()[self.nodes[: st["n0"]], self.comp].copy())

    C.RigidWallContact.enforce_velocity = enforce
    C.RigidWallContact._compressive_on_faces = timed(
        C.RigidWallContact._compressive_on_faces, "face_s", "face_calls"
    )

    def build_splu(op):
        import scipy.sparse as sp
        from scipy.sparse.linalg import factorized

        local = np.asarray(op._local.to_numpy(), dtype=np.int64)
        me = np.einsum(
            "fq,qa,qb->fab", op._da.to_numpy(), op._shape.to_numpy(), op._shape.to_numpy()
        )
        rows = np.repeat(local, 8, axis=1).ravel()
        cols = np.tile(local, (1, 8)).ravel()
        return factorized(sp.csc_matrix((me.ravel(), (rows, cols)), shape=(op.n, op.n)))

    st["check_max_rel"] = 0.0
    if args.solver == "pcg":
        orig_solve = C.Quad8FaceMass.solve

        def solve(self, rhs):
            t0 = time.perf_counter()
            try:
                x = orig_solve(self, rhs)
            finally:
                st["solve_s"] += time.perf_counter() - t0
                if self.last_info is not None:
                    st["iters"].append(int(self.last_info[1]))
            if args.check_splu and np.any(rhs):
                if not hasattr(self, "_lu"):
                    self._lu = build_splu(self)
                ref = self._lu(np.asarray(rhs, dtype=np.float64))
                st["check_max_rel"] = max(
                    st["check_max_rel"], float(np.abs(x - ref).max() / np.abs(ref).max())
                )
            return x

        C.Quad8FaceMass.solve = solve
    else:
        orig_set = C.RigidWallContact._set_quad8_faces

        def set_faces(self, faces, xyz):
            orig_set(self, faces, xyz)
            self._face_solve = timed(build_splu(self._face_op), "solve_s")

        C.RigidWallContact._set_quad8_faces = set_faces

    orig_bcs = ExplicitDynamicStrategy._apply_velocity_bcs

    def bcs(self):
        st["bc_calls"] += 1
        return orig_bcs(self)

    ExplicitDynamicStrategy._apply_velocity_bcs = bcs

    manager = UnifiedSimManager(config=config)
    t0 = time.perf_counter()
    manager.run()
    total = time.perf_counter() - t0
    disp = manager.strategy._sim.Displacement.to_numpy()
    wall_vn = np.array(st["wall_vn"])
    np.savez(out / "contact_history.npz", wall_vn=wall_vn, disp=disp)

    csv_rows = (out / "step_diagnostics.csv").read_text().strip().splitlines()[1:]
    steps = int(csv_rows[-1].split(",")[0]) if csv_rows else 0
    it = np.array(st["iters"], dtype=float)
    rec = {
        "backend": backend, "solver": args.solver, "total_wall_s": total, "steps": steps,
        "wall_per_step_ms": 1e3 * total / max(steps, 1), "bc_calls": st["bc_calls"],
        "enforce_calls": st["enforce_calls"], "enforce_s": st["enforce_s"],
        "face_solves": st["face_calls"], "face_test_s": st["face_s"], "solve_s": st["solve_s"],
        "solves_avoided": st["enforce_calls"] - st["face_calls"],
        "solve_ms_per_call": 1e3 * st["solve_s"] / max(st["face_calls"], 1),
        "face_solves_per_step": st["face_calls"] / max(steps, 1),
        "pcg_solves_nonzero_rhs": int((it > 0).sum()),
        "pcg_iters_mean_nonzero": float(it[it > 0].mean()) if (it > 0).any() else None,
        "pcg_iters_mean": float(it.mean()) if it.size else None,
        "pcg_iters_max": int(it.max()) if it.size else None,
        "pcg_iters_total": int(it.sum()) if it.size else None,
        "contact_nodes_initial": st.get("n0", 0),
        "contact_nodes_final": int(st["contact"].nodes.shape[0]) if st["contact"] else 0,
        "face_nodes": int(st["contact"].face_nodes.shape[0]) if st["contact"] else 0,
    }  # fmt: skip
    if args.check_splu:
        rec["check_splu_max_rel_diff"] = st["check_max_rel"]
    rec["enforce_frac_of_wall"] = rec["enforce_s"] / total
    rec["solve_frac_of_wall"] = rec["solve_s"] / total
    (out / "contact_timing.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Replay Demo 11 on CPU and compare constrained Newmark tangents on converged states.

Run with ``uv run python tools/check_demo11_tangent.py --steps 1 60 --output /tmp/tangent.json``.
The comparison occurs before thermal advancement and history archival. All tangent
variants (``symmetric``, ``exact``, ``consistent`` and the stress-terms-off control) use the
same displacement, predictor, mass and start-of-step material history.

``--start smooth`` replaces the demo's displacement ramp from rest by a table with the same
final rate that starts at zero rate, so the Newmark start is consistent; the shipped ramp
excites a growing acceleration oscillation that is unrelated to the tangent.
``--local-tol`` tightens the return-map tolerance of every material block, which separates
a missing derivative from the residual the local solve stops at.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import taichi as ti
import yaml

from tifem.bc_loads import BCContext, RadiationBC
from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.unified_manager import UnifiedSimManager

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/fem/demos/11_impdyn_tl_evp_thermorad"


def geometric_action(sim, direction):
    """Apply the initial-stress tangent with independent NumPy contractions."""
    conn = sim.ICON.to_numpy()
    x = sim.position.to_numpy()[conn]
    u = sim.Displacement.to_numpy()[conn]
    dxi = sim.element.dN_qp.to_numpy()
    jacobian = np.einsum("eai,gaj->egij", x, dxi)
    gradients = np.einsum("gai,egij->egaj", dxi, np.linalg.inv(jacobian))
    F = np.eye(3) + np.einsum("eai,egaj->egij", u, gradients)
    inverse = np.linalg.inv(F)
    stress = sim.Stress.to_numpy()
    sigma = stress[..., [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]
    S = np.linalg.det(F)[..., None, None] * (inverse @ sigma @ inverse.swapaxes(-1, -2))
    dF = np.einsum("eai,egaj->egij", direction[conn], gradients)
    weights = sim.Vol0.to_numpy() * sim.element.GPs.to_numpy()[:, 3]
    local = np.einsum("egij,egjk,egak,eg->eai", dF, S, gradients, weights)
    result = np.zeros_like(direction)
    np.add.at(result, conn, local)
    return result


def probe(strategy, variants, stepsizes):
    """Restore all mechanical state after centered residual probes at fixed history."""
    sim, sub = strategy._sim, strategy._mech_sub
    op = sub._operator
    owners = getattr(op, "group_operators", (op,))
    originals = [owner.integrator for owner in owners]
    scratch = [
        (field, field.to_numpy().copy())
        for original in originals
        for field in (original._tl_Cmat, original._tl_Spk2, original._tl_Apk1)
        if field is not None
    ]
    names = [*strategy._cutback_state_names(), "Force", "Ktangent", "GlobalDiag"]
    saved = {
        name: getattr(sim, name).to_numpy().copy()
        for name in dict.fromkeys(names)
        if hasattr(getattr(sim, name, None), "to_numpy")
    }
    u = saved["Displacement"]
    constraints = sub._get_constraints("displacement")
    kwargs = {
        "inv_beta_dt2": 1.0 / (strategy.config.solver.newmark.beta * strategy.dt**2),
        "mass": sub._lumped_mass_ti,
        "constraints": constraints,
    }
    v, out = sub._work_v, sub._work_du
    work_saved = (v.to_numpy().copy(), out.to_numpy().copy())
    x = sim.position.to_numpy().reshape(u.shape)
    directions = {
        "axial": x * np.array([0.0, 0.0, 1.0]),
        "random": np.random.default_rng(11).standard_normal(u.shape),
    }
    rows = []

    def restore():
        for name, value in saved.items():
            getattr(sim, name).from_numpy(value)

    def residual(value):
        restore()
        sim.Displacement.from_numpy(value)
        sub._assemble_implicit_dynamic_residual(**kwargs)
        for name, value in saved.items():
            if name.endswith("0"):
                np.testing.assert_array_equal(getattr(sim, name).to_numpy(), value)
        return sim.Force.to_numpy().copy()

    try:
        reference = residual(u)
        np.testing.assert_allclose(residual(u), reference, rtol=1e-12, atol=1e-8)
        for direction_name, direction in directions.items():
            v.from_numpy(np.ascontiguousarray(direction))
            if constraints is not None:
                constraints.project_free(v, v)
            direction = v.to_numpy()
            direction /= np.max(np.abs(direction))
            products = {}
            residual(u)
            for name, integrators in variants.items():
                for owner, integrator in zip(owners, integrators, strict=True):
                    owner.integrator = integrator
                op.update_operator(sim)
                v.from_numpy(direction)
                sub._implicit_dynamic_projected_jvp(out, v, **kwargs)
                products[name] = out.to_numpy().copy()
            for owner, original in zip(owners, originals, strict=True):
                owner.integrator = original
            # Zeroing the material modulus isolates the production geometric contraction
            # (the stretch-tangent contraction, whichever variant the trajectory runs).
            sim.Ktangent.fill(0.0)
            for original, legacy in zip(originals, variants["symmetric"], strict=True):
                original._tl_Cmat.fill(0.0)
                legacy._tl_contract_kernel()
            mass_product = kwargs["inv_beta_dt2"] * sub._lumped_mass.reshape(u.shape) * direction
            v.from_numpy(direction)
            sub._implicit_dynamic_projected_jvp(out, v, **kwargs)
            assembled_geo = out.to_numpy() - mass_product
            v.from_numpy(geometric_action(sim, direction))
            if constraints is not None:
                constraints.project_free(v, v)
            numpy_geo = v.to_numpy()
            geo_error = float(np.linalg.norm(assembled_geo - numpy_geo) / np.linalg.norm(numpy_geo))
            if geo_error > 1e-10:
                raise AssertionError(f"Geometric tangent disagrees with NumPy: {geo_error}")
            for h in stepsizes:
                derivative = (residual(u + h * direction) - residual(u - h * direction)) / (2 * h)
                mass_product = (
                    kwargs["inv_beta_dt2"] * sub._lumped_mass.reshape(u.shape) * direction
                )
                row = {"direction": direction_name, "h_m": h, "geometric_relative_error": geo_error}
                for name, product in products.items():
                    error = np.linalg.norm(derivative - product)
                    row[name] = {
                        "effective_relative_error": float(error / np.linalg.norm(product)),
                        "static_relative_error": float(
                            error / np.linalg.norm(product - mass_product)
                        ),
                    }
                row["symmetric_exact_relative_difference"] = float(
                    np.linalg.norm(products["symmetric"] - products["exact"])
                    / np.linalg.norm(products["exact"])
                )
                rows.append(row)
    finally:
        for owner, original in zip(owners, originals, strict=True):
            owner.integrator = original
        restore()
        for field, value in scratch:
            field.from_numpy(value)
        v.from_numpy(work_saved[0])
        out.from_numpy(work_saved[1])
    return {
        "step": strategy.step_count,
        "time": strategy.time + strategy.dt,
        "max_peeq": float(saved["PEEQ"].max()),
        "rows": rows,
    }


def smooth_start_table(end, t_end, dt, blend_steps=10):
    """Displacement table reaching the ramp's rate ``end / t_end`` quadratically over ``blend_steps`` steps."""
    rate, t_blend = end / t_end, blend_steps * dt
    times = np.arange(0.0, t_end + t_blend + dt / 2, dt)
    values = np.where(
        times < t_blend, 0.5 * rate * times**2 / t_blend, rate * (times - 0.5 * t_blend)
    )
    return [[float(t), float(v)] for t, v in zip(times, values, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, nargs="+", default=[1, 60])
    parser.add_argument("--h", type=float, nargs="+", default=[1e-7, 1e-8, 1e-9])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--trajectory", choices=["default", "exact", "consistent"], default="default"
    )
    parser.add_argument("--start", choices=["ramp", "smooth"], default="ramp")
    parser.add_argument("--local-tol", type=float, default=None)
    args = parser.parse_args()
    if min(args.steps) < 1 or min(args.h) <= 0:
        parser.error("steps and perturbation sizes must be positive")
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False, offline_cache=True, log_level=ti.ERROR)
    raw = yaml.safe_load((DEMO / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(DEMO / raw["mesh"]["file"])
    raw["debug"] = {"print_solver_diagnostics": False}
    raw["output"]["directory"] = str(args.output.resolve().parent / "demo11-probe-output")
    if args.trajectory != "default":
        raw["physics"]["mechanics"]["tl_tangent"] = args.trajectory
        raw["solver"]["mechanical"].update(linear_solver="gmres", preconditioner="diagonal")
    if args.start == "smooth":
        for bc in raw["boundary_conditions"]["dirichlet"]:
            value = bc["value"]
            if isinstance(value, dict) and value["type"] == "ramp":
                table = smooth_start_table(
                    value["end"], value["t_end"], raw["solver"]["time"]["dt"]
                )
                bc["value"] = {"type": "tabular", "table": table}
    manager = UnifiedSimManager(config=SimConfig(**raw))
    if args.local_tol is not None:
        # Read when the constitutive kernels compile, on the first assembly.
        blocks = getattr(manager.components.fe_operators["mechanical"], "group_operators", None)
        owners = blocks or (manager.components.fe_operators["mechanical"],)
        for owner in owners:
            owner.integrator._constit._tol_res_default = args.local_tol
    spec = importlib.util.spec_from_file_location("demo11_driver", DEMO / "run.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    thermal = driver._get_thermal_operator(manager)
    mesh = manager.components.mesh
    radiation = RadiationBC(n_faces=driver._n_faces_on_surface(mesh, "outer_surface"), dtype=ti.f64)
    radiation.set_bc_from_surface(
        mesh, "outer_surface", emissivity=0.8, T_ambient=293.15, view_factor=1.0
    )
    radiation.compute_face_areas(thermal.sim.position)
    existing = thermal.bc_context
    thermal.bc_context = BCContext(
        constraints=existing.constraints if existing else None,
        loads=[*(existing.loads or []), radiation] if existing else [radiation],
    )
    strategy = manager.strategy
    strategy.initialize()
    op = strategy._mech_sub._operator
    owners = getattr(op, "group_operators", (op,))
    variants = {}
    for name in ("symmetric", "exact", "consistent", "material_only"):
        variants[name] = []
        for owner in owners:
            original = owner.integrator
            if original._finite_strain_state_hist or original._formulation != "total_lagrangian":
                raise ValueError("This diagnostic requires the corotational TL integrator")
            # Distinct instances bind the static switches before JIT; scratch fields are shared serially.
            integrator = copy.copy(original)
            integrator._tl_tangent_consistent = False
            integrator._tl_tangent_symmetric = name != "exact"
            integrator._geometric_stiffness = name != "material_only"
            if name == "consistent":
                integrator.enable_consistent_tl_tangent(original._tl_Apk1)
            variants[name].append(integrator)
    report = {
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "backend": "cpu",
        "precision": "f64",
        "trajectory": args.trajectory,
        "start": args.start,
        "local_tolerance": args.local_tol,
        "config": raw,
        "random_seed": 11,
        "requested_steps": args.steps,
        "probes": [],
        "converged_steps": [],
    }
    solve = strategy._solve_mechanical

    def checked_solve(time=None):
        result = solve(time=time)
        if not result.converged:
            raise RuntimeError(f"Mechanical solve failed at step {strategy.step_count}")
        report["converged_steps"].append(strategy.step_count)
        if strategy.step_count in args.steps:
            report["probes"].append(probe(strategy, variants, args.h))
        print(f"converged step {strategy.step_count}", flush=True)
        return result

    strategy._solve_mechanical = checked_solve
    try:
        for step in range(1, max(args.steps) + 1):
            strategy._step_count = step
            result = strategy._advance()
            if not result.converged:
                raise RuntimeError(f"Coupled step {step} failed")
            strategy._time = result.time
        report["status"] = "completed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

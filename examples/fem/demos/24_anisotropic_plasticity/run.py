"""Probe real single-HEX8 FEM assembly with prescribed affine nodal data.

This is an assembly/history demonstrator, not a completed quasi-static solve or
explicit dynamics trajectory. Every selected constitutive update is owned by
ticonstit. The repository independent references remain test support.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import meshio
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
CASES = ("legacy_control", "finite_strain", "generalized_gtn")
RAW_VOIGT_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")
POINTS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=float,
)


def load_reference(name, relative, support="libs/ticonstit/tests"):
    """Load existing independent repository evidence, without changing it.

    ``support`` is the test root whose ``_helpers`` package the reference imports.
    ticonstit and tifem each ship a ``_helpers`` package, so only one can be importable
    per process; every case runs in its own process.
    """
    support = str(ROOT / support)
    if support not in sys.path:
        sys.path.insert(0, support)
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def raw_tensor(tensor):
    return tensor[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]


def make_config(case, output):
    """Build a genuine SimConfig from the named probe's published material card."""
    from tifem.Sim_managers.config.schema import SimConfig

    case_data = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="utf-8"))[
        "probes"
    ][case]
    output.mkdir(parents=True, exist_ok=True)
    mesh_path = output / "hex.inp"
    meshio.Mesh(
        POINTS.copy(),
        [("hexahedron", np.arange(8, dtype=np.int32).reshape(1, 8))],
        cell_sets={"0": [np.array([0], dtype=np.int32)]},
    ).write(mesh_path)
    explicit = case_data["analysis_type"] == "explicit_dynamic"
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": case_data["formulation"],
            "analysis_type": case_data["analysis_type"],
        }
    }
    if explicit:
        physics["damage"] = {"enabled": True, "model": "gtn"}
    # A probe may opt in to the non-convex PF-CZM onset override (see config.yaml).
    overrides = {}
    if case_data.get("allow_pfczm_nonconvex_onset"):
        overrides["allow_pfczm_nonconvex_onset"] = True
    config = SimConfig.model_validate(
        {
            **overrides,
            "name": f"aniso_assembly_{case}",
            "mesh": {"file": str(mesh_path), "element_type": "hex8", "dim": 3},
            "physics": physics,
            "materials": [case_data["material"]],
            "boundary_conditions": {"dirichlet": []},
            "solver": {
                "time": {"total": 1.0, "dt": 1.0, "n_steps": 1},
                "mechanical": {"type": "explicit_central_diff" if explicit else "newton_krylov"},
            },
            "output": {"directory": str(output / "fields"), "frequency": 1, "format": "vtu"},
            "optimization": {"ti_type": "f64"},
        }
    )
    return config, case_data


def run_probe(case, output):
    """Caller initializes Taichi; this function assembles one prescribed state."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    config, data = make_config(case, output)
    manager = UnifiedSimManager(config=config)
    operator = manager.components.fe_operators["mechanical"]
    sim = operator.sim
    F = np.array(data["F"], dtype=float)
    sim.dt = 1.0
    sim.Displacement0.fill(0.0)
    sim.Stress0.fill(0.0)
    sim.Displacement.from_numpy(np.ascontiguousarray(POINTS @ (F - np.eye(3)).T))
    if case == "generalized_gtn":
        integrator = operator.integrator
        if getattr(sim.Constit, "contract", None) != "SpatialPorousBehaviour_v1":
            raise AssertionError("Expected registered spatial porous behaviour")
        sim.PEEQ.fill(0.25)
        sim.VolFrc.fill(0.04)
        sim.El_Temp.fill(293.0)
        integrator.set_committed_damage(data["old_damage"]["shear"], data["old_damage"]["tension"])
        integrator.Update()
        sim.Force.fill(0.0)
        integrator.Force_update()
        reference = load_reference(
            "_p11_5_gtn_reference",
            "apps/tifem/tests/integration/gtn/test_generalized_gtn_explicit.py",
            support="apps/tifem/tests",  # it imports _helpers.gtn_single_element
        )
        rotation = sim.R_palette.to_numpy()[int(sim.orient_id[0])]
        hist = dict(
            reference.orc.make_hist(
                alpha=0.25,
                f=0.04,
                alphadot=0.0,
                chi_max=reference.g(0.15, 1.0) * 300.0,
                isnuc=0,
            ),
            T=293.0,
        )
        expected_history, sigma, _ = reference.reference_step(
            hist, np.eye(3), F, np.eye(3), rotation
        )
        expected_P = np.linalg.det(F) * reference.orc.to_tensor(sigma) @ np.linalg.inv(F).T
        scalar = integrator._history.to_numpy()["alpha"]
        np.testing.assert_allclose(scalar, expected_history["alpha"], rtol=2e-9, atol=1e-10)
        pre = integrator._sigma_pre.to_numpy()
        np.testing.assert_allclose(
            pre, np.broadcast_to(expected_history["sig"], pre.shape), rtol=2e-9, atol=1e-8
        )
        if np.linalg.norm(pre - sim.Stress.to_numpy()) <= 1.0:
            raise AssertionError("Expected pre-output-split history distinct from degraded stress")
        reference_peeq = expected_history["alpha"]
    else:
        operator.assemble_residual(x=None, state=None, out_r=None)
        if case == "finite_strain":
            groups = getattr(sim, "_constitutive_groups", ())
            blocks = [group.constitutive for group in groups] if groups else [sim.Constit]
            if not all(
                getattr(block, "contract", None) == "FiniteStrainBehaviour_v1" for block in blocks
            ):
                raise AssertionError("Expected registered finite-strain behaviour")
            oracle = load_reference(
                "_p11_5_hill_reference", "libs/ticonstit/tests/_helpers/aniso_sym_ref.py"
            )
            rotation = sim.R_palette.to_numpy()[int(sim.orient_id[0])]
            hill = data["material"]["HyperElastic"]
            coeffs = tuple(hill["Criterion"][key] for key in ("F", "G", "H", "L", "M", "N"))
            expected_P, _, _, reference_peeq = oracle.HillReferenceHencky(
                hill["K"],
                hill["mu"],
                hill["Plastic"]["K"],
                hill["Plastic"]["sigma0"],
                coeffs,
                R=rotation,
            ).constitutive(F, np.eye(3), np.eye(3), 0.0)
            sigma = raw_tensor(expected_P @ F.T / np.linalg.det(F))
            scalar = sim.ep_t.to_numpy()
            np.testing.assert_allclose(scalar, reference_peeq, rtol=1e-8, atol=1e-10)
            if not reference_peeq > 0.0:
                raise AssertionError("Expected a plastically engaged finite-strain reference")
        else:
            # Independent linear-elastic control; not an anisotropic FEM return.
            elastic = data["material"]["Elastic"]
            E, nu = elastic["E"], elastic["nu"]
            mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
            strain = (F + F.T) / 2 - np.eye(3)
            expected_P = lam * np.trace(strain) * np.eye(3) + 2 * mu * strain
            sigma = raw_tensor(expected_P)
            scalar = sim.PEEQ.to_numpy()
            reference_peeq = 0.0
            np.testing.assert_allclose(scalar, 0.0, atol=1e-12)
    stress = sim.Stress.to_numpy()
    expected_stress = np.broadcast_to(sigma, stress.shape)
    expected_force = (expected_P @ (2 * POINTS - 1).T / 4).T
    force = sim.Force.to_numpy()
    np.testing.assert_allclose(stress, expected_stress, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(force, expected_force, rtol=1e-8, atol=1e-8)
    if not np.isfinite(force).all() or np.linalg.norm(force) <= 0.0:
        raise AssertionError("Expected finite nonzero assembled force")
    report = {
        "case": case,
        "kind": "prescribed single-HEX8 assembly probe",
        "global_solve_completed": False,
        "backend": "cpu",
        "dtype": "f64",
        "raw_voigt_order": RAW_VOIGT_ORDER,
        "stress_error_inf": float(np.max(np.abs(stress - expected_stress))),
        "force_error_inf": float(np.max(np.abs(force - expected_force))),
        "peeq_error_inf": float(np.max(np.abs(scalar - reference_peeq))),
        "peeq_max": float(np.max(scalar)),
        "force_norm": float(np.linalg.norm(force)),
        "qualification": "demonstrator; CUDA qualification met by the release gate",
    }
    np.savez(
        output / "assembled.npz",
        stress=stress,
        force=force,
        peeq=scalar,
        expected_stress=expected_stress,
        expected_force=expected_force,
    )
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="legacy_control")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Probe output directory (default: results/<case>/ next to this script).",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(__file__).resolve().parent / "results" / args.case
    import taichi as ti

    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        fast_math=False,
        offline_cache=False,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    print(json.dumps(run_probe(args.case, args.output.resolve())))


if __name__ == "__main__":
    main()

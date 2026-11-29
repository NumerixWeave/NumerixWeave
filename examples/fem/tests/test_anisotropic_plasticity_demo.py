"""Run each FEM assembly probe in an isolated uncapped process."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
DEMO = ROOT / "examples/fem/demos/24_anisotropic_plasticity"


@pytest.mark.integration
@pytest.mark.parametrize("case", ["legacy_control", "finite_strain", "generalized_gtn"])
def test_real_fem_assembly_probe_matches_reference(case, tmp_path, record_property):
    env = os.environ.copy()
    sources = [ROOT / p for p in ("apps/tifem/src", "libs/ticonstit/src", "libs/tisolvers/src")]
    env["PYTHONPATH"] = (
        os.pathsep.join(str(p) for p in sources) + os.pathsep + env.get("PYTHONPATH", "")
    )
    completed = subprocess.run(
        [sys.executable, str(DEMO / "run.py"), "--case", case, "--output", str(tmp_path)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    (tmp_path / "stdout.log").write_text(completed.stdout)
    (tmp_path / "stderr.log").write_text(completed.stderr)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((tmp_path / "summary.json").read_text())
    record_property(f"p11_5_{case}_receipt", json.dumps(report))
    print(f"P11-5 {case} receipt: {tmp_path}")
    print(json.dumps(report))
    assert report["case"] == case
    assert report["kind"] == "prescribed single-HEX8 assembly probe"
    assert report["global_solve_completed"] is False
    assert report["backend"] == "cpu" and report["dtype"] == "f64"
    assert report["raw_voigt_order"] == ["xx", "yy", "zz", "xy", "xz", "yz"]
    assert report["stress_error_inf"] < 1e-5
    assert report["force_error_inf"] < 1e-5
    assert report["peeq_error_inf"] < 1e-8
    assert report["force_norm"] > 0.0
    if case == "legacy_control":
        assert report["peeq_max"] == 0.0
    else:
        assert report["peeq_max"] > 0.0
    with np.load(tmp_path / "assembled.npz") as fields:
        np.testing.assert_allclose(
            fields["stress"], fields["expected_stress"], rtol=1e-8, atol=1e-8
        )
        np.testing.assert_allclose(fields["force"], fields["expected_force"], rtol=1e-8, atol=1e-8)
        assert np.isfinite(fields["stress"]).all()
        assert np.isfinite(fields["force"]).all()
        # An internal-force assembly must balance for the isolated HEX8.
        np.testing.assert_allclose(fields["force"].sum(axis=0), 0.0, atol=1e-8)
        if case == "legacy_control":
            # Independent test-side Hooke oracle from the published card.
            probe = yaml.safe_load((DEMO / "config.yaml").read_text(encoding="utf-8"))["probes"][
                case
            ]
            F = np.array(probe["F"])
            elastic = probe["material"]["Elastic"]
            E, nu = elastic["E"], elastic["nu"]
            strain = (F + F.T) / 2 - np.eye(3)
            stress = E * nu / ((1 + nu) * (1 - 2 * nu)) * np.trace(strain) * np.eye(3)
            stress += E / (1 + nu) * strain
            expected = stress[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]
            np.testing.assert_allclose(
                fields["stress"],
                np.broadcast_to(expected, fields["stress"].shape),
                rtol=1e-10,
                atol=1e-10,
            )


def _load_demo_runner():
    spec = importlib.util.spec_from_file_location("_fem24_run", DEMO / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_published_modes_preserve_registered_and_legacy_boundaries(tmp_path):
    # Validate through run.make_config, the SimConfig construction run.py itself
    # uses, so the published cards and the run path cannot drift apart (#953).
    runner = _load_demo_runner()
    probes = yaml.safe_load((DEMO / "config.yaml").read_text(encoding="utf-8"))["probes"]
    assert tuple(probes) == runner.CASES
    materials = {
        key: runner.make_config(key, tmp_path / key)[0].materials[0] for key in runner.CASES
    }
    assert materials["legacy_control"].Criterion is None
    assert materials["legacy_control"].Behaviour is None
    assert materials["finite_strain"].HyperElastic.model == "log_strain_associative"
    assert materials["finite_strain"].HyperElastic.Criterion.model == "hill48"
    assert materials["generalized_gtn"].Behaviour.model == "GeneralizedAnisotropicGTN"
    assert materials["generalized_gtn"].Behaviour.options["mode"] == "explicit"
    # Perfectly plastic Voce row: the reference integrator in run.py uses h = 0.
    assert materials["generalized_gtn"].Plastic.Q_inf == 0.0
    assert probes["generalized_gtn"]["analysis_type"] == "explicit_dynamic"
    assert probes["generalized_gtn"]["old_damage"] == {"shear": 0.15, "tension": 0.25}


@pytest.mark.unit
def test_invalid_porous_orientation_is_rejected_on_host():
    from tifem.Sim_managers.config.schema import MaterialConfig

    material = yaml.safe_load((DEMO / "config.yaml").read_text(encoding="utf-8"))["probes"][
        "generalized_gtn"
    ]["material"]
    material["orientation"]["palette"] = [
        {"input_form": "explicit_R", "R": [[1, 0, 0], [0, 2, 0], [0, 0, 1]]}
    ]
    # The unmodified card validates (see above), so this must fail on the rotation alone.
    with pytest.raises(ValueError, match="orthonormal"):
        MaterialConfig.model_validate(material)

"""The anisotropic material-point example runs, matches an independent reference, and its
reference check rejects finite-but-wrong results."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[5]
EXAMPLE = ROOT / "examples/constit/04_anisotropic_material_point.py"


@pytest.fixture(scope="module")
def demo():
    # Loading exposes host assembly/check helpers; main owns Taichi initialization.
    return runpy.run_path(str(EXAMPLE))


@pytest.fixture(scope="module")
def receipt(tmp_path_factory):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "libs/ticonstit/src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        [sys.executable, str(EXAMPLE), "--json"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    artifacts = tmp_path_factory.mktemp("material_point_receipt")
    (artifacts / "stdout.log").write_text(completed.stdout)
    (artifacts / "stderr.log").write_text(completed.stderr)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    records = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(records) == 1
    (artifacts / "summary.json").write_text(json.dumps(records[0], indent=2) + "\n")
    print(f"material-point example receipt: {artifacts}")
    print(json.dumps(records[0]))
    return records[0]


def test_registered_hill_demo_matches_independent_tensor_reference(receipt, record_property):
    record_property("material_point_receipt", json.dumps(receipt))
    assert receipt["backend"] == "cpu"
    assert receipt["dtype"] == "f64"
    assert receipt["raw_voigt_order"] == ["xx", "yy", "zz", "xy", "xz", "yz"]
    assert receipt["behaviour"] == "AssociativeAnisotropicPlasticity"
    assert receipt["criterion"] == "hill48"
    assert [case["name"] for case in receipt["cases"]] == ["identity", "rotated"]
    for case in receipt["cases"]:
        assert case["peeq"] > 0.13
        assert np.all(np.isfinite(case["stress"]))
        assert case["stress_error_inf"] < 1e-7
        assert case["peeq_error"] < 1e-9
        assert case["tangent_error_inf"] < 1e-4
    assert (
        np.linalg.norm(
            np.array(receipt["cases"][0]["stress"]) - receipt["cases"][1]["stress"],
        )
        > 1.0
    )


@pytest.mark.parametrize("component", ["stress", "peeq", "tangent"])
def test_finite_but_wrong_result_is_rejected_by_reference_check(demo, component):
    # Deliberately independent host fixture: the reference is never generated
    # from the production stress/tangent being checked.
    stress = np.array([130.0, 20.0, -10.0, 7.0, -4.0, 2.0])
    peeq = 0.2
    tangent = np.eye(6) * 160.0
    reference = {
        "sigma": demo["tensor_from_raw"](stress),
        "p": peeq,
        "Cep": tangent.copy(),
        "converged": True,
        "plastic": True,
    }
    demo["check_reference"](stress, peeq, tangent, reference)
    if component == "stress":
        stress[3] *= 2.0  # engineering shear masquerading as tensorial shear
    elif component == "peeq":
        peeq = 0.13  # discarded plastic history
    else:
        tangent[4, 4] *= 0.5
    with pytest.raises(AssertionError):
        demo["check_reference"](stress, peeq, tangent, reference)


def test_external_raw_rotation_and_operator_preserve_tensorial_shear(demo):
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    vector = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    expected = np.array([2.0, 1.0, 3.0, -4.0, -6.0, 5.0])
    np.testing.assert_array_equal(demo["rotate_raw"](vector, rotation), expected)
    np.testing.assert_array_equal(demo["rotate_raw"](expected, rotation.T), vector)
    # Distinct shear/normal diagonals detect swapped coordinate axes.
    operator = np.diag([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    transformed = demo["push_tangent"](operator, rotation)
    np.testing.assert_array_equal(transformed, np.diag([20.0, 10.0, 30.0, 40.0, 60.0, 50.0]))

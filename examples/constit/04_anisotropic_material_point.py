"""CPU/f64 Hill material point: registered brick, harness and tensor oracle.

Run from a NumerixWeave checkout; the constitutive_harness and independent
reference are repository test support, not installed ticonstit APIs. No return
map or hardening equation is implemented here. Orientation is external data.
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import taichi as ti

# Repository-only harness/reference support used by existing certification tests.
TEST_SUPPORT = Path(__file__).resolve().parents[2] / "libs/ticonstit/tests"
sys.path.insert(0, str(TEST_SUPPORT))
from _helpers.aniso_sym_ref import HillReference, R_from_axis_angle
from constitutive_harness.harness import MaterialPointDriver
from constitutive_harness.taichi_behaviour_adapter import TaichiBehaviourAdapter

from ticonstit import registry
from ticonstit.bricks.behaviour_factory import build_evp_behaviour
from ticonstit.criteria import Hill48Criterion
from ticonstit.Stress_models.PlasticityModels import PowerLawSimp

RAW_VOIGT_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")
# DELTA_EPS is a deliberately large synthetic small-strain constitutive
# verification increment, not an engineering-valid small-strain loading
# recommendation. Same coefficients, elasticity, strength and path as the existing direct
# behaviour/parity certification. Stress units may be read as MPa consistently.
HILL = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
LAM, MU = 120.0, 80.0
SIGMA0, HARDENING = 120.0, 35.0
PEEQ0 = 0.13
DELTA_EPS = np.array([0.9, -0.35, -0.1, 0.12, -0.07, 0.16])
ELASTIC_RAW = np.array(
    [
        [280, 120, 120, 0, 0, 0],
        [120, 280, 120, 0, 0, 0],
        [120, 120, 280, 0, 0, 0],
        [0, 0, 0, 160, 0, 0],
        [0, 0, 0, 0, 160, 0],
        [0, 0, 0, 0, 0, 160],
    ],
    dtype=float,
)


def tensor_from_raw(v):
    """Pack tensorial shear once for host orientation/assembly only."""
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


def raw_from_tensor(tensor):
    return tensor[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)]


def rotate_raw(v, rotation):
    return raw_from_tensor(rotation @ tensor_from_raw(v) @ rotation.T)


def push_tangent(tangent, rotation):
    """Apply the raw operator to six spatial basis strains: T C T^-1."""
    basis = np.eye(6)
    return np.column_stack(
        [rotate_raw(tangent @ rotate_raw(basis[j], rotation.T), rotation) for j in range(6)],
    )


def make_adapter():
    """Allocate one registered behaviour and its reusable harness fields."""
    law = PowerLawSimp({"sigma0": SIGMA0, "K": HARDENING, "n": 1.0})
    elastic = SimpleNamespace(raw_voigt_matrix=lambda: ELASTIC_RAW.copy())
    behaviour = build_evp_behaviour(
        {
            "Criterion": {"model": "hill48"},
            "Behaviour": {
                "model": "AssociativeAnisotropicPlasticity",
                "options": {"rel_tol": 1e-12, "abs_tol": 1e-12},
            },
        },
        stress_model=SimpleNamespace(elastic=elastic, plastic=law),
        criterion=Hill48Criterion(HILL),
        context=SimpleNamespace(ti_type=ti.f64),
    )
    if type(behaviour) is not registry.get("brick", "AssociativeAnisotropicPlasticity").cls:
        raise AssertionError("The factory did not consume the registered behaviour")
    return TaichiBehaviourAdapter(behaviour, criterion_params=0.0, temperature=300.0)


def check_reference(stress, peeq, tangent, reference):
    """Reject finite but wrong stress, history or tangent with independent data."""
    if not reference["converged"] or not reference["plastic"]:
        raise AssertionError("Independent Hill reference did not converge plastically")
    expected_stress = raw_from_tensor(reference["sigma"])
    np.testing.assert_allclose(stress, expected_stress, rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(peeq, reference["p"], rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(tangent, reference["Cep"], rtol=4e-7, atol=4e-7)
    if not peeq > PEEQ0:
        raise AssertionError("Expected plastic history to advance")
    return {
        "stress_error_inf": float(np.max(np.abs(stress - expected_stress))),
        "peeq_error": float(abs(peeq - reference["p"])),
        "tangent_error_inf": float(np.max(np.abs(tangent - reference["Cep"]))),
    }


def run_case(adapter, rotation, name):
    state = adapter.initial_state()
    state["peeq"] = PEEQ0
    # One pull of the spatial increment; the material-frame criterion owns no R.
    local_increment = rotate_raw(DELTA_EPS, rotation.T)
    output = MaterialPointDriver(adapter, dt=1.0).run(
        [local_increment],
        state0=state,
        tangent=True,
    )
    stress = rotate_raw(output.sigma_history[-1], rotation)
    tangent = push_tangent(output.tangent_history[-1], rotation)
    peeq = float(output.iv_history["peeq"][-1])
    # The independent reference rotates its full fourth-order Hill metric (A3),
    # unlike the production external rotate-in/rotate-out path (A2).
    reference = HillReference(
        LAM,
        MU,
        HILL,
        hardening=lambda p: (SIGMA0 + HARDENING * p, HARDENING),
        R=rotation,
    ).return_map(tensor_from_raw(DELTA_EPS), PEEQ0)
    errors = check_reference(stress, peeq, tangent, reference)
    return {"name": name, "stress": stress.tolist(), "peeq": peeq, **errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="Print a machine-readable final receipt"
    )
    args = parser.parse_args()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False)
    adapter = make_adapter()  # Allocate before the first kernel; never in a step loop.
    cases = [
        run_case(adapter, np.eye(3), "identity"),
        run_case(adapter, R_from_axis_angle([0.3, -0.7, 0.5], 0.61), "rotated"),
    ]
    if np.linalg.norm(np.array(cases[0]["stress"]) - cases[1]["stress"]) <= 1.0:
        raise AssertionError("Expected a nontrivial anisotropic orientation contrast")
    receipt = {
        "backend": "cpu",
        "dtype": "f64",
        "raw_voigt_order": RAW_VOIGT_ORDER,
        "behaviour": "AssociativeAnisotropicPlasticity",
        "criterion": "hill48",
        "reference": "independent full-tensor HillReference",
        "cases": cases,
        "qualification": "demonstrator; CUDA qualification met by the release gate",
    }
    if args.json:
        print(json.dumps(receipt))
    else:
        for case in cases:
            print(
                f"{case['name']:8s}: stress={np.round(case['stress'], 6)}, "
                f"peeq={case['peeq']:.8f}, "
                f"stress error={case['stress_error_inf']:.3e}, "
                f"tangent error={case['tangent_error_inf']:.3e}",
            )
        print(receipt["qualification"])


if __name__ == "__main__":
    main()

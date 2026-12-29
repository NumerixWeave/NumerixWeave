"""Write the derived files of the example packages, or a set of broken packages.

Hand-written: device code, manifests (except their ``sha256`` maps), spec files and
``pyproject.toml`` under ``good/``. Written here: reference files and element tables from
``evaluator.py``, and the ``sha256`` maps. Needs numpy and nothing else.

    python make_fixtures.py                  update good/ beside this file
    python make_fixtures.py --broken DIR     write one broken package per defect into DIR
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import evaluator

E, NU = 200.0e9, 0.3
SWIFT_CASES = [
    {"sigma0": 250.0e6, "K": 600.0e6, "n": 0.25, "p0": 0.002},
    {"sigma0": 100.0e6, "K": 1.2e9, "n": 0.5, "p0": 1e-08},
]
P_MAX = 10.0
# Voce radius and two backstresses; every value differs between the two sets.
CHABOCHE_CASES = [
    {"sigma0": 200.0e6, "Q": 100.0e6, "b": 10.0, "C1": 60.0e9, "gamma1": 600.0, "C2": 2.0e9,
     "gamma2": 10.0},
    {"sigma0": 300.0e6, "Q": 50.0e6, "b": 25.0, "C1": 30.0e9, "gamma1": 300.0, "C2": 5.0e9,
     "gamma2": 20.0},
]  # fmt: skip
# Steps of each path whose tangent is stored: elastic and plastic ones, and both sides of
# the change of direction after step 11.
TANGENT_STEPS = (0, 4, 11, 12, 16, 23)
EVALUATOR = {"name": "target_v1/evaluator.py (numpy)", "precision": 15}

HARDENING = "good/swift_hardening/src/nw_example_swift"
RESIDUAL = "good/swift_residual/src/nw_example_residual"
ELEMENTS = "good/solid_elements/src/nw_example_elements"
CHABOCHE = "good/chaboche_residual/src/nw_example_chaboche"
J2_STRESS = "good/j2_stress_residual/src/nw_example_j2_stress"


def dumps(value, indent=0) -> str:
    """JSON with arrays and objects of scalars on one line when they fit."""
    pad = "  " * indent
    if isinstance(value, (dict, list)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        scalar = all(not isinstance(v, (dict, list)) for _, v in items)
        flat = json.dumps(value, allow_nan=False, separators=(", ", ": "))
        if (scalar and len(flat) + len(pad) <= 100) or not value:
            return flat
        inner = "  " * (indent + 1)
        if isinstance(value, dict):
            body = [f"{inner}{json.dumps(k)}: {dumps(v, indent + 1)}" for k, v in value.items()]
            return "{\n" + ",\n".join(body) + "\n" + pad + "}"
        body = [f"{inner}{dumps(v, indent + 1)}" for v in value]
        return "[\n" + ",\n".join(body) + "\n" + pad + "]"
    return json.dumps(value, allow_nan=False)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(value) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rehash(package: Path) -> None:
    """Set each item's ``sha256`` map to the files it names."""
    manifest_path = package / "nw_target.json"
    manifest = read_json(manifest_path)
    for item in manifest["items"]:
        if "table" in item:
            files = [item["table"], item["spec"]]
        else:
            files = [item["device"].split(":")[0], item["spec"], item["reference"]]
        item["sha256"] = {f: sha256(package / f) for f in sorted(files)}
    write_json(manifest_path, manifest)


def hardening_reference():
    p = [0.0, *np.logspace(-6.0, 1.0, 23)[:-1].tolist(), P_MAX]
    cases = []
    for params in SWIFT_CASES:
        R, dR = evaluator.swift(p, params["sigma0"], params["K"], params["n"], params["p0"])
        cases.append({"parameters": params, "p": p, "R": R.tolist(), "dR": dR.tolist()})
    return {"item": "SwiftJ2", "version": "1", "evaluator": EVALUATOR, "cases": cases}


def residual_paths():
    steps = 24
    uniaxial = [[2.5e-4, 0.0, 0.0, 0.0, 0.0, 0.0]] * steps
    out = [3.0e-4, -1.2e-4, -1.2e-4, 0.0, 0.0, 0.0]
    reversal = [out] * 12 + [[-v for v in out]] * 12
    first = np.array([1.0, -0.3, -0.2, 0.4, -0.25, 0.15]) * 2.0e-4
    second = np.array([-0.5, 0.8, -0.1, -0.3, 0.6, -0.2]) * 2.0e-4
    turning = [first.tolist()] * 12 + [second.tolist()] * 12
    return [uniaxial, reversal, turning]


def _residual_case(params, path, sigma, state, C):
    return {
        "E": E,
        "nu": NU,
        "parameters": params,
        "dt": [1.0e-3] * len(path),
        "d_eps": path,
        "sigma": [s.tolist() for s in sigma],
        "state": [list(map(float, np.atleast_1d(v))) for v in state],
        "tangent": [{"step": i, "C": C[i].tolist()} for i in TANGENT_STEPS],
    }


def residual_reference():
    """The three paths, the parameter sets taken in turn so that each parameter varies."""
    cases = []
    for k, path in enumerate(residual_paths()):
        params = SWIFT_CASES[k % len(SWIFT_CASES)]
        row = [params["sigma0"], params["K"], params["n"], params["p0"]]
        sigma, p, C = evaluator.j2_swift_path(path, E, NU, row)
        cases.append(_residual_case(params, path, sigma, p, C))
    return {"item": "J2SwiftResidual", "version": "1", "evaluator": EVALUATOR, "cases": cases}


def chaboche_reference(item):
    """Chaboche with two backstresses; the same numbers serve every item of that law."""
    cases = []
    for k, path in enumerate(residual_paths()):
        params = CHABOCHE_CASES[k % len(CHABOCHE_CASES)]
        sigma, state, C = evaluator.chaboche_path(path, E, NU, params)
        cases.append(_residual_case(params, path, sigma, state, C))
    return {"item": item, "version": "1", "evaluator": EVALUATOR, "cases": cases}


def build_good(root: Path) -> None:
    write_json(root / HARDENING / "reference/swift.json", hardening_reference())
    write_json(root / RESIDUAL / "reference/j2_swift.json", residual_reference())
    write_json(root / CHABOCHE / "reference/chaboche.json", chaboche_reference("ChabocheResidual"))
    write_json(
        root / J2_STRESS / "reference/j2_stress.json", chaboche_reference("J2StressResidual")
    )
    write_json(root / ELEMENTS / "elements/hex8_table.json", evaluator.hex8_table())
    write_json(root / ELEMENTS / "elements/wedge6.json", evaluator.wedge6_table())
    for package in (HARDENING, RESIDUAL, ELEMENTS, CHABOCHE, J2_STRESS):
        rehash(root / package)


def _edit_text(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise ValueError(f"{old!r} not found in {path}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")


def _edit_json(path: Path, change) -> None:
    value = read_json(path)
    change(value)
    write_json(path, value)


def _item(manifest, name):
    return next(i for i in manifest["items"] if i["name"] == name)


def _hourglass_gradient(table):
    """Add to one point's xi-gradient the field xi eta zeta at the nodes, times 0.01.

    Its nodal values sum to zero and are orthogonal to every linear field, so a patch test
    still passes."""
    h = [x * y * z for x, y, z in table["node_coords"]]
    for a, value in enumerate(h):
        table["rules"]["stiffness"]["dN"][0][a][0] += 0.01 * value


def _mass_on_two_corners(table):
    """A degree-one mass rule at two opposite corners, weight 4 each, with its zeros of N
    written as 1e-16. The basis gives exact zeros there, so six nodes get no mass."""
    points = [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]
    shapes = [evaluator.hex8_shape(point) for point in points]
    table["rules"]["mass"] = {
        "points": points,
        "weights": [4.0, 4.0],
        "exact_degree": 1,
        "N": [[v if v != 0.0 else 1e-16 for v in N.tolist()] for N, _ in shapes],
        "dN": [dN.tolist() for _, dN in shapes],
    }


def _scale_reference_value(reference):
    reference["cases"][0]["R"][5] *= 1.0 + 1e-6


# name: (package, file, change, rehash, detected_by, start of each expected message).
# ``detected_by`` is "static", or "run" when the device code has to be evaluated.
BROKEN = {
    "wrong_hash": (
        HARDENING,
        "spec/swift.yaml",
        lambda p: _edit_text(p, "p_max: 10.0\n", "p_max: 10.0\n# edited after hashing\n"),
        False,
        "static",
        ["SwiftJ2: sha256: file 'spec/swift.yaml' has sha256"],
    ),
    "unknown_key": (
        HARDENING,
        "nw_target.json",
        lambda p: _edit_json(p, lambda m: m["items"][0].update(colour="red")),
        False,
        "static",
        ["SwiftJ2: colour: unknown key"],
    ),
    "unknown_kind": (
        HARDENING,
        "nw_target.json",
        lambda p: _edit_json(p, lambda m: m["items"][0].update(kind="hardening/2")),
        False,
        "static",
        ['SwiftJ2: kind: unknown value "hardening/2"; allowed:'],
    ),
    "unknown_revision": (
        HARDENING,
        "nw_target.json",
        lambda p: _edit_json(p, lambda m: m.update(revision=2)),
        False,
        "static",
        ["nw_target.json: revision: unknown value 2; expected 1"],
    ),
    "missing_licence": (
        HARDENING,
        "nw_target.json",
        lambda p: _edit_json(p, lambda m: m["items"][0].pop("licence")),
        False,
        "static",
        ["SwiftJ2: licence: missing"],
    ),
    "missing_parameter_unit": (
        HARDENING,
        "nw_target.json",
        lambda p: _edit_json(p, lambda m: m["items"][0]["parameters"][1].pop("units")),
        False,
        "static",
        ["SwiftJ2: parameters[1].units: missing"],
    ),
    "bare_float_constant": (
        RESIDUAL,
        "j2_swift.py",
        lambda p: _edit_text(
            p, "(q_tr - ti.f64(3.0) * el[1] * x[0] - R)", "(q_tr - 3.0 * el[1] * x[0] - R)"
        ),
        True,
        "static",
        ["J2SwiftResidual: device: j2_swift.py:49: bare floating constant 3.0; write ti.f64(3.0)"],
    ),
    "forbidden_import": (
        HARDENING,
        "swift.py",
        lambda p: _edit_text(
            p, "import taichi as ti\n", "import taichi as ti\nfrom taichi.nw import solvers\n"
        ),
        True,
        "static",
        ["SwiftJ2: device: swift.py:3: forbidden import 'taichi.nw.solvers'"],
    ),
    "missing_temporary": (
        HARDENING,
        "swift.py",
        lambda p: _edit_text(p, "        base = p + row[3]\n", ""),
        True,
        "static",
        ["SwiftJ2: device: swift.py:9: name 'base' is used but never assigned (missing temporary)"],
    ),
    "wrong_gradient_keeps_linear_fields": (
        ELEMENTS,
        "elements/hex8_table.json",
        lambda p: _edit_json(p, _hourglass_gradient),
        True,
        "static",
        ["hex8_table: table.rules.stiffness.dN: dN[0]["],
    ),
    "wrong_vtk_order": (
        ELEMENTS,
        "elements/wedge6.json",
        lambda p: _edit_json(p, lambda t: t["vtk"].update(permutation=[0, 2, 1, 3, 5, 4])),
        True,
        "static",
        [
            "wedge6: table.vtk.permutation: position 1 is local node 2 at [0.0, 1.0, -1.0], "
            "expected [1.0, 0.0, -1.0]"
        ],
    ),
    "inward_face": (
        ELEMENTS,
        "elements/hex8_table.json",
        lambda p: _edit_json(p, lambda t: t["faces"][0].update(nodes=[0, 1, 2, 3])),
        True,
        "static",
        ["hex8_table: table.faces[0]: corners [0, 1, 2, 3] are clockwise seen from outside"],
    ),
    "mass_rule_on_two_corners": (
        ELEMENTS,
        "elements/hex8_table.json",
        lambda p: _edit_json(p, _mass_on_two_corners),
        True,
        "static",
        ["hex8_table: table.rules.mass: lumped mass (HRZ) of node 1 is not positive"],
    ),
    "wrong_reference_value": (
        HARDENING,
        "reference/swift.json",
        lambda p: _edit_json(p, _scale_reference_value),
        True,
        "run",
        [],
    ),
    # The defects below need the device code of a local_residual/1 item evaluated.
    "wrong_jacobian": (
        RESIDUAL,
        "j2_swift.py",
        lambda p: _edit_text(
            p, "m1x1(-(ti.f64(3.0) * el[1] + dR) / row[0])", "m1x1(-(ti.f64(3.0) * el[1]) / row[0])"
        ),
        True,
        "run",
        [],
    ),
    "wrong_r_eps": (
        RESIDUAL,
        "j2_swift.py",
        lambda p: _edit_text(
            p,
            "r_eps[0, b] = ti.f64(2.0) * two_g * N[b] / row[0]",
            "r_eps[0, b] = two_g * N[b] / row[0]",
        ),
        True,
        "run",
        [],
    ),
    "guess_outside_bounds": (
        RESIDUAL,
        "j2_swift.py",
        lambda p: _edit_text(p, "return v1(hair)", "return v1(-hair)"),
        True,
        "run",
        [],
    ),
}


def build_broken(target: Path, good: Path = HERE) -> None:
    """Write ``target/<name>`` for every entry of ``BROKEN``: a copy of a package from
    ``good`` with one defect, and ``expected.json``."""
    for name, (package, rel, change, needs_rehash, detected_by, messages) in BROKEN.items():
        source = (good / package).parents[1]
        project = target / name
        shutil.copytree(source, project, ignore=shutil.ignore_patterns("__pycache__"))
        broken = project / (good / package).relative_to(source)
        change(broken / rel)
        if needs_rehash:
            rehash(broken)
        expected = {"file": rel, "detected_by": detected_by, "messages": messages}
        write_json(project / "expected.json", expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Example packages of numerixweave-target/1")
    parser.add_argument("--broken", metavar="DIR", type=Path, help="write the broken packages here")
    arguments = parser.parse_args()
    if arguments.broken:
        build_broken(arguments.broken)
    else:
        build_good(HERE)

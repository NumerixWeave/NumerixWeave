"""Write the reference values and the hashes of the package. Run it after every change:

    python update_package.py

The reference values come from the formula below, evaluated with 30 digits, never from the
device code: a reference taken from the code it is meant to test proves nothing.
"""

import hashlib
import json
from pathlib import Path

import mpmath
import numpy as np

# The one package under src/, whatever its name.
(MANIFEST,) = (Path(__file__).resolve().parent / "src").glob("*/nw_target.json")
PACKAGE = MANIFEST.parent
DIGITS = 30

# At least two parameter sets, each inside the ranges of the manifest. Every parameter must
# take two different values, neither of them 0 or 1: such a value can hide the parameter.
CASES = [
    {"sigma0": 250.0e6, "Q1": 120.0e6, "b1": 40.0, "Q2": 200.0e6, "b2": 2.5},
    {"sigma0": 90.0e6, "Q1": 60.0e6, "b1": 15.0, "Q2": 30.0e6, "b2": 0.5},
]


def radius(p, sigma0, Q1, b1, Q2, b2):
    """The law: yield radius R(p) in Pa."""
    return sigma0 + Q1 * (1 - mpmath.exp(-b1 * p)) + Q2 * (1 - mpmath.exp(-b2 * p))


def reference(item):
    """``R`` and ``dR`` for every case, at points dense enough to follow the slope."""
    points = [0.0, *np.geomspace(1.0e-5, item["p_max"], 60)[:-1].tolist(), item["p_max"]]
    cases = []
    with mpmath.workdps(DIGITS):
        for case in CASES:
            exact = {name: mpmath.mpf(value) for name, value in case.items()}

            def law(p, exact=exact):
                return radius(p, **exact)

            R = [float(law(mpmath.mpf(p))) for p in points]
            dR = [float(mpmath.diff(law, mpmath.mpf(p))) for p in points]
            cases.append({"parameters": case, "p": points, "R": R, "dR": dR})
    evaluator = {"name": "mpmath", "precision": DIGITS}
    return {
        "item": item["name"],
        "version": item["version"],
        "evaluator": evaluator,
        "cases": cases,
    }


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for item in manifest["items"]:
        text = json.dumps(reference(item), indent=1) + "\n"
        (PACKAGE / item["reference"]).write_text(text, encoding="utf-8", newline="\n")
        files = [item["device"].split(":")[0], item["spec"], item["reference"]]
        item["sha256"] = {f: hashlib.sha256((PACKAGE / f).read_bytes()).hexdigest() for f in files}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

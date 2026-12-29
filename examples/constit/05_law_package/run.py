"""Pull one material point with the installed law and compare it with the formula.

    python run.py

Needs the package installed (see README.md). The name of the law comes from the manifest,
parameters and formula from ``update_package.py``, so this file needs no change for another
law. The same name and parameters go into the ``Law`` block of a tifem card.
"""

import json

import numpy as np
import taichi as ti
from update_package import CASES, MANIFEST, radius

from ticonstit.registry import get_law

NU = 0.3


def main():
    name = json.loads(MANIFEST.read_text(encoding="utf-8"))["items"][0]["name"]
    params = CASES[0]
    # Stiff enough for any yield radius: first yield at a strain of 0.1 %.
    elastic = {"E": 1.0e3 * float(radius(0.0, **params)), "nu": NU}
    law = get_law(name).resolve(elastic, {"rho": 7850.0}, {**params, "backstress": []})
    origin = law.provenance
    print(f"{law.name} {law.version} from {origin.distribution} {origin.distribution_version}")

    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.ERROR)
    from ticonstit.user_law.driver import run_uniaxial_stress

    path = run_uniaxial_stress(law, np.full(100, 1.0e-3))
    stress, p = path.stress[1:, 0], path.state_var("p")[1:]
    formula = np.array([float(radius(v, **params)) for v in p])
    for i in range(9, 100, 30):
        print(f"strain {path.strain[i + 1, 0]:.3f}  p {p[i]:.5f}  stress {stress[i] / 1e6:.3f} MPa")
    plastic = p > 0.0
    error = np.abs(stress / formula - 1.0)[plastic].max()
    print(f"largest relative difference from R(p): {error:.1e}")
    assert plastic.any() and error < 1.0e-8


if __name__ == "__main__":
    main()

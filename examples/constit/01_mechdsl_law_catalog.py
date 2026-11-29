"""Demo 1 — the MechDSL → ``ticonstit.generated`` → registry consumption seam.

Feature highlighted:  the ``ticonstit.registry`` law seam (cycle 0) and the
hand-authored / MechDSL-emitted hardening-law *catalog* (cycle 2).

``ticonstit`` provides a name-keyed constitutive-law registry
(:mod:`ticonstit.registry`) so laws register themselves and are discovered by
name (an idea also found in behaviour-generation frameworks such as MFront).
Hardening laws are authored *outside* NumerixWeave in the MechDSL repo, compiled
by ``mechdsl-lawgen`` into plain Taichi modules, and **committed** under
``ticonstit/generated/`` (with a ``source_hash`` in ``generated/_manifest.json``).
NumerixWeave never imports ``mechdsl`` or ``sympy`` at runtime — the committed
files are the whole contract.  Simply ``import ticonstit`` auto-registers every
generated carrier from the manifest; this demo discovers them and evaluates two
of the isotropic-hardening flow curves R(p).

Run:
    uv run python examples/constit/01_mechdsl_law_catalog.py
"""

# NOTE: no ``from __future__ import annotations`` — PEP 563 would stringize the
# ``ti.template()`` kernel annotations and Taichi rejects string type hints.
# %%
import numpy as np

# %%
import taichi as ti

import ticonstit  # noqa: F401 (import side effect: auto-registers generated laws)
from ticonstit import registry

# %%


@ti.kernel
def _eval_flow_curve(
    law: ti.template(),
    peeq: ti.template(),
    out: ti.template(),
    npts: ti.i32,
):
    """R(p) for a registered hardening carrier at each tabulated ``peeq``."""
    for i in range(npts):
        out[i] = law.get_R(peeq[i])


# %%
def main() -> None:
    ti.init(arch=ti.cpu, default_fp=ti.f64)

    # --- 1. Discover what MechDSL/lawgen shipped, straight from the registry ---
    print("Registered plasticity laws (import ticonstit auto-loaded these):")
    for name in registry.list_laws("plasticity"):
        spec = registry.get("plasticity", name)
        tag = "generated" if spec.generated else "hand-written"
        src = f"  source_hash={spec.source_hash[:12]}…" if spec.source_hash else ""
        contract = f"  contract={spec.contract}" if spec.contract else ""
        print(f"  - {name:22s} [{tag}]{contract}{src}")
    print()

    # --- 2. Instantiate two GENERATED isotropic-hardening carriers by name -----
    # Swift-Voce: Voce saturation + Swift power-law term (Pa).
    swift_voce = registry.get("plasticity", "SwiftVoce").cls(
        {"sigma0": 250.0e6, "Q_inf": 150.0e6, "b": 12.0, "K": 300.0e6, "n": 0.3}
    )
    # Johnson-Cook (generated): R = A + B·p^n_JC (isotropic part; the log-rate and
    # thermal-softening factors live in get_H/get_Q and are not swept here).
    johnson_cook = registry.get("plasticity", "JohnsonCookGenerated").cls(
        {
            "A": 300.0e6,
            "B": 500.0e6,
            "n_JC": 0.35,
            "C_JC": 0.02,
            "m_JC": 1.0,
            "T_ref": 293.15,
            "T_melt": 1800.0,
            "edot_ref": 1.0,
        }
    )

    # --- 3. Evaluate the flow curves R(p) through a tiny Taichi kernel ---------
    peeq_vals = np.linspace(0.0, 0.10, 6)
    npts = peeq_vals.size
    peeq_f = ti.field(ti.f64, shape=npts)
    out_f = ti.field(ti.f64, shape=npts)
    peeq_f.from_numpy(peeq_vals)

    print(f"{'peeq':>8} | {'SwiftVoce R [MPa]':>18} | {'JohnsonCook R [MPa]':>20}")
    print("-" * 54)
    _eval_flow_curve(swift_voce, peeq_f, out_f, npts)
    sv = out_f.to_numpy() / 1.0e6
    _eval_flow_curve(johnson_cook, peeq_f, out_f, npts)
    jc = out_f.to_numpy() / 1.0e6
    for p, a, b in zip(peeq_vals, sv, jc):
        print(f"{p:8.3f} | {a:18.2f} | {b:20.2f}")

    # Sanity: isotropic hardening must be monotone non-decreasing in p.
    assert np.all(np.diff(sv) >= -1e-9) and np.all(np.diff(jc) >= -1e-9)
    print(
        "\nBoth flow curves harden monotonically — catalog laws consumed via the "
        "registry with no MechDSL/SymPy runtime dependency."
    )


if __name__ == "__main__":
    main()

# %%

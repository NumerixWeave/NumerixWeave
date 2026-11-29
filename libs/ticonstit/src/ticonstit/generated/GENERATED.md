# `ticonstit.generated` — committed build artifacts (do not hand-edit)

Everything under this directory (`plasticity/swift_voce.py`, `_manifest.json`,
and the generated test in `tests/`) is produced by MechDSL's
`mechdsl-lawgen compile` law generator from a YAML law spec (e.g.
`laws/plasticity/swift_voce.yaml`), then **committed here as plain files** —
NumerixWeave never invokes MechDSL as part of its own build or CI. This is
the committed-artifacts seam that lets `ticonstit` depend on MechDSL-authored
laws without ever taking MechDSL (or SymPy) as a runtime or workspace
dependency: `tools/check_dependency_graph.py` cannot see a cross-repo CLI
invocation, so the contract is enforced instead by these committed files plus
the `source_hash` recorded per-law in `_manifest.json`. The full release
sequence is: compile in the generator's own environment, commit the artifacts
here, then verify in NumerixWeave CI. The generator is not yet published, so
the committed generated laws are what ships. MechDSL's public home page is
<https://github.com/CEmM2/MechDSL>.

Do not hand-edit files under `generated/` — if a law needs to change, update
its YAML source and re-run the compile step, so the emitted file
here stays in sync with `source_hash`. The one exception is the
transitional `plasticity/swift_voce.py`: it is currently a **hand-authored
transitional carrier** matching the MechDSL lawgen carrier contract (see its
module docstring and the
`"generated_by": "hand-authored transitional carrier (contract: mechdsl-lawgen)"`
entry in `_manifest.json`), pending the `mechdsl-lawgen` emitter superseding it. Generated
code here must import only Taichi and the Python standard library — never
`mechdsl` or `sympy` — which is verified both by `rg` and by
`tools/check_dependency_graph.py`.

## Hand-authored hardening carriers

**Five** more plasticity carriers sit alongside `swift_voce.py`.
Like the SwiftVoce exception above, these are **hand-authored**
rather than emitted, because MechDSL's frozen `PlasticityCarrierSpec`
ships only `swift_voce.yaml` and has **no backstress role** for kinematic
hardening. Each is stamped
`# HAND-AUTHORED TRANSITIONAL CARRIER — not machine-generated` with
`"generated_by": "hand-authored transitional carrier (contract: mechdsl-lawgen)"` in
`_manifest.json`, and its authoritative expression source lives in-tree at
`laws/plasticity/*.yaml`. The MechDSL YAML-backfill debt (five laws + a
kinematic-carrier contract) is logged on Project #3.

* **Isotropic** (`R·H·Q` surface, mirroring SwiftVoce):
  * `johnson_cook.py` — Johnson–Cook `R = A + B·p^n_JC`, log rate factor,
    homologous-temperature softening. Registered under the **distinct** name
    `JohnsonCookGenerated` to avoid colliding with the hand-written
    `ticonstit.Stress_models.PlasticityModels.JohnsonCook` (`JohnsonCook`); the
    auto-register loop is idempotent by name-guard, so a reused name would
    silently *skip* the generated carrier.
    Its constructor applies the `constraints` listed in `johnson_cook.yaml`
    (the hand-written law's bounds), so a regenerated carrier must keep them.
  * `tabulated_isotropic.py` — piecewise-linear `R(p)` over a `(p, sigma_y)`
    table; `get_dR` returns the local segment slope (flat outside the range).
  * `zerilli_armstrong.py` — BCC/FCC dislocation-mechanics flow stress. Its
    coupled thermal-rate kinetics do **not** factorise into `H(edot)·Q(T)`, so
    the full stress is folded into `get_R(peeq, edot, T)` (extended arity;
    `eval_components` keeps the shared signature) with neutral `H = Q = 1`.
    Contract `IsotropicHardeningCoupled_v1`.
* **Kinematic** (net-new backstress surface, contract `KinematicHardening_v1`):
  * `armstrong_frederick.py` — single-backstress AF (`get_X`/`get_dX` closed
    form + incremental `get_backstress_increment`), constant `sigma0` yield
    radius.
  * `chaboche.py` — superposition of `n_back ≥ 2` AF backstresses with a Voce
    isotropic yield radius.

The catalog is pinned by `tests/unit/generated/test_hardening_catalog.py` (imports,
re-exports, registration, source-hash consistency).

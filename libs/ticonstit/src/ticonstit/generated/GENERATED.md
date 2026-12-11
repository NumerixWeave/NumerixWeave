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
code here must import only Taichi, the Python standard library and
`ticonstit.param_rows` (the typed parameter rows of the carrier contract) — never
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
  * `johnson_cook.py` — Johnson–Cook `R = A + B·p^n_JC`, smooth log rate factor
    `1 + C_JC·ln(1 + edot/edot_ref)`, homologous-temperature softening. Registered as
    `JohnsonCookGenerated`. It **owns** the Johnson–Cook formulas:
    `ticonstit.Stress_models.PlasticityModels.JohnsonCook` (registry name `JohnsonCook`,
    keys `n`, `C`, `edot0`, `m`) is a deprecated subclass that only renames keys and has no
    formula of its own; a test pins the two bitwise. The auto-register loop is idempotent by
    name guard, so the two names must stay distinct.
    Its constructor applies the `constraints` listed in `johnson_cook.yaml`, and it carries
    the typed-row interface of `ticonstit.param_rows` (`PARAM_NAMES` in the fixed order
    `A, B, n_JC, C_JC, edot_ref, m_JC, T_ref, T_melt`, `make_params`, `default_param_row`,
    `default_params`, device `eval_components_params`), which the GTN palette, the generalized
    GTN adapters, the Full palette and the anisotropic blocks read. Every parameter must be
    finite. A regenerated carrier must keep all of this.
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

The hardening regularisation of the hand-authored carriers `johnson_cook.py`,
`zerilli_armstrong.py` and `swift_voce.py` was edited in place to match the generator's
current rule: a fractional power of the plastic strain uses the base
`(ti.max(p + c, 0.0) + 1e-12)`, and `get_dR` is the exact derivative of `get_R`. Their
`source_hash` stamps are unchanged; they fingerprint the law formula, not the file.

The rate factors of `johnson_cook.py` and `swift_voce.py` were also edited in place, to the
rule the hand-written laws in `Stress_models/PlasticityModels.py` follow: with
`x = edot/edot_ref`, the log law uses `1 + C·ln(1 + x)` and the power law `(1 + x)^m`, so
the factor is 1 at `edot = 0`, never below 1 and smooth for `edot >= 0`, and `get_dH` is
its exact derivative. `johnson_cook.yaml` states the new `H`; `swift_voce.yaml` declares
`H = 1` and does not describe the carrier's optional rate factor, so its stamp (the SHA-256
of `"R = " + R`) is unchanged. The stamp of `johnson_cook.py` is the SHA-256 of the spec's
three role expressions, `"R = <R>; H = <H>; Q = <Q>"`, and was recomputed from the new `H`
(the same recipe reproduces the `tabulated_isotropic.py` stamp).

### What "generated" means for `johnson_cook.py`

The emitter cannot reproduce this carrier today (the spec's `kind`, `constraints` and the
carrier's clamps, typed rows and finite checks are outside what it emits). Until it can, the
source of truth is `laws/plasticity/johnson_cook.yaml` together with the committed
`johnson_cook.py`, and every hand edit to the carrier is recorded in this file in the commit
that makes it. The typed-row interface and the finite checks were added by hand on
2026-11-30; they import `ticonstit.param_rows`, the one package module a generated carrier
may import besides Taichi and the standard library. The rule that the hand-written
Johnson–Cook law and its generated twin change in the same pull request is now: the
`JohnsonCook` alias has no formula of its own.

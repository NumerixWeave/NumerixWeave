# Third-party provenance and prior-art acknowledgements

This file records external work that **informed the design** of NumerixWeave,
and states precisely what NumerixWeave does and does not incorporate from it.
It exists so that the relationship between NumerixWeave and the prior art is
transparent and cannot be misread as reproduction.

## Summary

NumerixWeave is an **independent implementation** written in Python and
[Taichi](https://www.taichi-lang.org/). It does **not** vendor, copy, link
against, or require any third-party constitutive-modelling framework at build
time or at runtime. Where a component was inspired by prior art, that prior art
is acknowledged below as a source of *ideas and standard algorithms*, not of
source code.

## TFEL / MFront

[TFEL/MFront](https://thelfer.github.io/tfel/web/index.html) (T. Helfer et al.)
is a mature C++ framework for generating mechanical-behaviour integrators. It is
distributed by its authors under the GPL and CeCILL-A licences.

**How it relates to NumerixWeave.** During development, parts of the
`ticonstit` constitutive-law architecture and the companion `MechDSL` law
generator were informed by TFEL/MFront — specifically the general *ideas* of:

- registering constitutive laws by name and discovering them at import time
  (analogous in purpose to MFront's `BehaviourBrickFactory`);
- offering a menu of standard local root-finding algorithms for an implicit
  material-point return map (analogous in purpose to MFront's `ImplicitDSL`
  algorithm keywords — the underlying methods are the standard
  Newton / dogleg / Broyden / Levenberg–Marquardt algorithms from the
  numerical-analysis literature, not MFront-specific);
- driving a single material point along a prescribed strain path for testing
  (analogous in purpose to MFront's `MTest`);
- expressing a constitutive law compactly and emitting runtime integration code
  from that description (the general idea behind an MFront-style behaviour DSL);
- the Méric–Cailletaud single-crystal plasticity model, which is itself a
  published model (Méric, Poubanne & Cailletaud, *J. Eng. Mater. Technol.*
  113 (1991) 162–170), independent of any one implementation.

**What NumerixWeave does NOT do.** NumerixWeave and MechDSL:

- do **not** contain, vendor, or link against any TFEL/MFront source code;
- do **not** parse, translate, or transpile TFEL/MFront (`.mfront`) sources;
- do **not** implement or accept the MFront DSL syntax; MechDSL defines its own
  YAML law schema with a restricted SymPy expression parser and a
  Taichi-lowering backend targeting the `ticonstit` carrier contract, and its
  CLI accepts only the `ticonstit` target — there is no MFront target or MFront
  input path;
- do **not** reproduce the C++ code generators, class structure, or
  file-for-file layout of TFEL/MFront.

Because no TFEL/MFront code is incorporated, the TFEL GPL/CeCILL licence terms
do not extend to NumerixWeave. The acknowledgement above is made in the spirit
of good scholarly and engineering attribution.

**Independent NumerixWeave / MechDSL implementation sources:**

- `libs/ticonstit/src/ticonstit/registry.py` — name-keyed constitutive-law
  registry (Python dataclasses / dictionaries).
- `libs/ticonstit/src/ticonstit/bricks/` — Taichi/NumPy material-point bricks
  (J2 small-strain return map, local substepping, local-solver dispatch,
  multi-mechanism Mises flow, single-crystal plasticity).
- `libs/ticonstit/src/ticonstit/generated/` — committed constitutive-law
  carriers (currently hand-authored transitional carriers matching the
  `mechdsl-lawgen` contract).
- `libs/ticonstit/tests/constitutive_harness/` — the material-point test
  harness.
- MechDSL (`packages/mechdsl-core/src/mechdsl/lawgen/`, separate repository) —
  the YAML → restricted-SymPy → Taichi law generator; see its
  `lawgen/README.md` for the scope-and-prior-art statement.

**Sources consulted:** the public TFEL/MFront documentation and source
repository (`github.com/thelfer/tfel`) were reviewed by the NumerixWeave
maintainers as prior art during design. No source text was copied.

## Numerical-analysis references

The local root-finding algorithms exposed by
`ticonstit.bricks.local_solvers` are standard methods; primary references are
cited in that module's docstring (Dennis & Schnabel 1996; Nocedal & Wright
2006; Powell 1970; Broyden 1965; Levenberg 1944; Marquardt 1963).

# Example packages of `numerixweave-target/1`

`numerixweave-target/1` is the file format in which a generator such as MechDSL hands laws
and element tables to NumerixWeave. The packages in `good/` must pass the static check
`ticonstit.user_law.target_package.check_package`; a generator can copy this directory
together with the schemas in `ticonstit/user_law/schemas/` and test its own output without
NumerixWeave. All kinds are candidates. `hardening/1` and `local_residual/1` laws can be
installed and run; an installed element can be chosen by name in a tifem configuration with
Law cards. There is no example of `hyperelastic/1`.

**The check protects against mistakes of the generator. It is no security boundary.** An
installed law is trusted code and runs with the rights of the user, like any other Python
package. Read a law before installing it if you do not trust its source.

## Files

| Path | Content |
|---|---|
| `good/swift_hardening` | `hardening/1`: the Swift radius `R = sigma0 + K ((p + p0)^n - p0^n)` |
| `good/swift_residual` | `local_residual/1`: J2 plasticity with the Swift radius and one unknown `delta_p` |
| `good/chaboche_residual` | `local_residual/1`: Voce radius and two backstresses, eliminated, with one unknown `delta_p` |
| `good/j2_stress_residual` | `local_residual/1`: the same law with seven unknowns, the stress over `sigma0` and `delta_p` |
| `good/solid_elements` | `element/1`: `hex8_table` (8 nodes, 2x2x2 Gauss points) and `wedge6` (6 points, Abaqus C3D6 node order) |
| `evaluator.py` | numpy evaluator for the reference values and element tables |
| `make_fixtures.py` | writes the reference files, the element tables and the hashes, and the broken packages |

Each package has a `pyproject.toml` with one entry point per item, and
`src/<package>/` with an empty `__init__.py`, the manifest `nw_target.json` and the files the
manifest names.

Device code, spec files, `pyproject.toml` and the manifests apart from their `sha256` maps are
written by hand. The rest comes from `evaluator.py`, which shares no code with the device files
or with `ticonstit`: the J2 step is a radial return with the classical consistent tangent, the
Chaboche step solves the backward-Euler equations in all unknowns with a tangent from complex
steps, and the element shape functions are the closed forms of each cell, not the monomial
basis. The two Chaboche packages share one set of reference values. Both
scripts need numpy and nothing else.

```
python make_fixtures.py                  # after editing a hand-written file
python make_fixtures.py --broken DIR     # write one broken package per defect into DIR
```

The last digits of the reference values depend on the platform's mathematics library, so
compare regenerated numbers with a relative tolerance (the test uses 1e-9) and leave out the
hashes derived from them.

A plain JSON reader turns `1e999` into infinity, which a JSON Schema cannot refuse. A generator
that tests with the schemas alone should also check that every number is finite.

## Broken packages

`make_fixtures.py --broken` copies a good package, makes one defect and writes `expected.json`
beside it: whether the defect is found statically or needs a run, and the start of every message.
The check must report these messages and no others.

| Package | Defect | Found | Message |
|---|---|---|---|
| `wrong_hash` | `spec/swift.yaml` edited after hashing | static | `SwiftJ2: sha256: file 'spec/swift.yaml' has sha256 ...` |
| `unknown_key` | item key `colour` | static | `SwiftJ2: colour: unknown key` |
| `unknown_kind` | `kind: hardening/2` | static | `SwiftJ2: kind: unknown value "hardening/2"; allowed: ...` |
| `unknown_revision` | `revision: 2` | static | `nw_target.json: revision: unknown value 2; expected 1` |
| `missing_licence` | no `licence` | static | `SwiftJ2: licence: missing` |
| `missing_parameter_unit` | no `units` for `K` | static | `SwiftJ2: parameters[1].units: missing` |
| `bare_float_constant` | `3.0` instead of `ti.f64(3.0)` | static | `J2SwiftResidual: device: j2_swift.py:49: bare floating constant 3.0; ...` |
| `forbidden_import` | `from taichi.nw import solvers` | static | `SwiftJ2: device: swift.py:3: forbidden import 'taichi.nw.solvers'; ...` |
| `missing_temporary` | the line defining `base` dropped | static | `SwiftJ2: device: swift.py:9: name 'base' is used but never assigned (missing temporary)` |
| `wrong_gradient_keeps_linear_fields` | `xi eta zeta` at the nodes added to one point's `dN` | static | `hex8_table: table.rules.stiffness.dN: dN[0][...] ... differs from the basis value ...` |
| `wrong_vtk_order` | the wedge's VTK permutation of VTK before 9.7 (the tables hold the order of VTK 9.7) | static | `wedge6: table.vtk.permutation: position 1 is local node 2 at [0.0, 1.0, -1.0], expected [1.0, 0.0, -1.0]` |
| `inward_face` | first face of the hex reversed | static | `hex8_table: table.faces[0]: corners [0, 1, 2, 3] are clockwise seen from outside; ...` |
| `wrong_reference_value` | one `R` changed by 1e-6 relative | run | none; `python -m ticonstit.user_law.check` reports `R against the reference file` |
| `wrong_jacobian` | `dR` left out of the residual law's Jacobian | run | none; the check reports `jacobian against differences` |
| `wrong_r_eps` | the factor 2 of the shear entries of `r_eps` left out | run | none; the check reports `r_eps against differences` |
| `guess_outside_bounds` | the guess below the lower bound | run | none; the check reports `guess strictly inside the bounds` |

## What is detected when

| Subject | Static check | Needs a compile or a run |
|---|---|---|
| JSON files | syntax, duplicate keys, closed key sets, types, forms of names and paths, numbers outside f64 | |
| Package | hashes, UTF-8 with LF, empty `__init__.py`, entry points, `.py` files no item uses, an empty spec, one class per item | |
| Names | duplicates, Python keywords, NumerixWeave's own law and element names, a name shared by parameter and state | clashes between installed packages |
| Parameters | ranges, defaults inside them, `less_than` for defaults and reference cases | |
| Reference files | sizes; `p` from 0 to `p_max`, `R` positive and never falling, `dR` within the slopes of `R`; distinct cases, for `hardening/1` two values of every parameter besides 0 and 1, nonzero tangents, a state that changes in every case; a uniaxial path, a reversal, and a path with all six components that turns | whether the values are right |
| Constants in device code | bare floats, quotients and negative powers of integers, `ti` maths of integers, `float()`, `ti.f32`, `ti.f16`, a real value stored in an integer name, constants outside a function | the same result with either default precision |
| Names in device code | imports, attributes of `ti` and `ops` outside the allowed lists, calls of unknown names, names used before they are assigned | |
| Structure of device code | licence line, one `@ti.data_oriented` class per item, `@ti.func` on every function, one `return` at the end, no `while`, `break`, `continue`, `raise` or recursion | that a `for` loop is not an iterative solve |
| Interface | methods and arguments, number of results, shapes, types and constant indices where the text shows them | the shapes the text does not show |
| Derivatives and guards | | derivatives against differences, guards applied before differentiating, a guard entry for every clamp |
| Parameters in the kernel | | that a new value compiles no new kernel |
| Element tables | everything: basis, `N` and `dN`, points inside the cell, weights, `exact_degree`, faces, edges, VTK and Abaqus node order, lumped mass and rigid-body modes of a distorted element | |

The rule that every parameter varies over the cases applies to both law kinds.

A material value written as a constant cannot be told from a coefficient of the formula, so the
static check accepts it. An integer power of -1 to -4 is accepted as well.

Supported cells are the 4- and 10-node tetrahedron, the 8- and 20-node hexahedron and the 6-node
wedge. The 15-node wedge (VTK type 26, Abaqus C3D15) is refused for now, because VTK's own
definitions of its node order disagree.

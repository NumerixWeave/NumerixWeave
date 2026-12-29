# Tangent without stored element matrices

An implicit solve applies the tangent `K` to a vector once per Krylov iteration. By default
tifem stores one dense matrix per element (`Sim.Ktangent`) and multiplies with it. With
`physics.mechanics.element_tangent: quadrature` no element matrix is allocated, and every
application is evaluated at the quadrature points from the nodal fields. The option is
experimental ([API stability](../api/stability.md)).

```yaml
allow_experimental: true
physics:
  mechanics:
    element_tangent: quadrature   # default: stored
```

Choose it when the element matrices do not fit in memory. When they fit, `stored` is the
default and the reference; no timing of the two forms has been recorded yet.

## What an application computes

For a nodal vector `v`, with `D = dN/dxi` at a point, `J = X^T D` and `V0` the reference
volume weight:

```
dH = (v^T D) J^-1
small strain:      dP = C : sym(dH)
total Lagrangian:  dP = F (C : sym(F^T dH)) + dH S,     F = I + (U^T D) J^-1
dP/dF kept (81 values below):           dP = (dP/dF) : dH
f_a = sum over points of  V0 (dP J^-T) D_a
```

The term `dH S` is left out with `geometric_stiffness: false`, as in the stored tangent. With
`mesh.hourglass_control` the one point uses the mean gradients, and the stabilisation is
applied from its factors ([HEX8 hourglass control](hourglass-control.md)).

The result, the diagonal for `preconditioner: diagonal` and the nodal 3x3 blocks for
`block_jacobi` equal those of the stored tangent to round-off, not bit for bit. The tangent is
that of the last update: under total Lagrangian the displacement of the update is kept, because
a line search or `tangent_update_freq` moves the displacement while the tangent is held. Under
small strain a stiffness field is read from the law in every application, so refill it between
solves and not within one; the next update then renews the diagonal.

The tangent of a plastic, GTN or `log_strain_*` card is the one the stored form assembles for the
same `tl_tangent`. Its law is evaluated once per tangent update, with one return map per point, and
never in an application. A run may still take one Newton iteration more or less than the stored
form: without rate dependence a flowing point starts a step on its yield surface, and round-off
decides between the elastic and the plastic tangent of the first iterate. A change of the load by
`1e-13` has the same effect on the stored form.

The `log_strain_*` laws keep their checks. A `log_strain_j2` or `log_strain_hill` update commits the
history of every point or of none, and raises when a point is rejected. A `log_strain_associative`
law that serves the whole mesh raises when a return map fails. With several such laws a failure
sets the flag of its card, which the solve reads with the residual norm before it cuts the step
back; until then that card adds nothing to the product and to the diagonal, as in the stored form.
A residual at another displacement, as in a line search, does not change the kept tangent, also
when that residual is rejected. The
`log_strain_associative` route refuses to start with Taichi's control-flow optimization in either
form; set `TI_CFG_OPTIMIZATION=0` ([anisotropic plasticity](../anisotropic-plasticity.md)).

## Memory

Bytes per element in f64. The stored form keeps `(3 n)^2` values for `n` nodes.

| Element | Points | `stored` | `quadrature`, constant stiffness | 27 values per point | 42 values | 81 values |
|---|---|---|---|---|---|---|
| HEX8, full integration | 8 | 4608 | 0 | 1728 | 2688 | refused (5184) |
| HEX8, one point | 1 | 4608 | 0 | 216 | 336 | 648 |
| HEX20 | 8 | 28800 | 0 | 1728 | 2688 | 5184 |
| TET4 | 1 | 1152 | 0 | 216 | 336 | 648 |
| TET10 | 4 | 7200 | 0 | 864 | 1344 | 2592 |

- *Constant stiffness*: small strain, a stiffness field under small strain (read from the law),
  and St. Venant-Kirchhoff without an eigenstrain.
- *27 values*: the stress (6) and the symmetric stiffness (21) of each point, so the law is
  evaluated once per tangent update and not once per application. Hyperelastic, oriented or
  field laws under total Lagrangian, St. Venant-Kirchhoff with an eigenstrain, and plastic and
  GTN cards under small strain or with `tl_tangent: symmetric`.
- *42 values*: the stress and the whole stiffness (36). Plastic cards with `tl_tangent: exact` and
  geometric stiffness, whose stretch term is not symmetric; the `log_strain_*` laws, whose
  stiffness loses its symmetry once an anisotropic criterion flows. GTN cards have no such form:
  with `exact` they keep the tangent of `symmetric` and its 27 values, as in the stored form.
- *81 values*: `dP/dF`. Plastic and GTN cards with `tl_tangent: consistent`; `log_strain_j2` and
  `log_strain_hill` with `tl_tangent: exact` and geometric stiffness. On HEX8 with full integration
  these values take more room than the element matrix, so the combination is refused. The stored
  form of this tangent allocates 81 values for every point of the mesh beside its matrices.
- With several cards each keeps the values of its own elements only, so an elastic card beside a
  plastic one adds none where its stiffness is constant.
- The stored form of a plastic or GTN card under total Lagrangian also keeps 360 bytes per point
  of assembly scratch (`symmetric`, `exact`), which `quadrature` does not allocate. The stored form
  of a `log_strain_*` card keeps the stress and the moduli of each point as well; `quadrature` keeps
  that stress, which the residual reads (72 bytes per point, 120 for `log_strain_j2` and
  `log_strain_hill`), and not the moduli (288 bytes, or 648 with `exact`).
- Total Lagrangian adds 24 bytes per node for the displacement of the last update, except with
  81 values. With
  `mesh.hourglass_control` it also adds 72 bytes per element for the rotation of the mean
  deformation gradient, so the polar decomposition runs once per update.

The factors of the hourglass stabilisation are stored in both forms and are not counted here.

## What is accepted

An implicit analysis (`quasi_static` or `implicit_dynamic`) on one element type, with one or
several cards: stateless elastic or hyperelastic, rate-form plastic (`PowerLawModel`,
`JohnsonCook` and the other `Plastic` cards) with every `tl_tangent`, classical GTN, or one of the
logarithmic-strain laws `log_strain_j2`, `log_strain_hill` and `log_strain_associative` (criteria
`j2`, `hill48`, `yld2004_18p`, `yld2011_27p`), in the mixtures the stored form runs. Orientation
palettes apply as in the stored form. One `log_strain_*` law serves the whole mesh. It may stand on
several cards that differ in their regions, orientations and densities only; these run as one card. Cards of
`log_strain_associative` with different parameters run side by side on full HEX8 in a quasi-static
analysis, with J2 and `PowerLawModel` hardening and without an orientation. A cohesive interface
runs beside one bulk card. The preconditioner is `none`, `diagonal` or `block_jacobi`, in a
decomposed run also `block_jacobi_coarse`.
`SimConfig` refuses the following and lists every problem at once:

| Setting | Reason |
|---|---|
| `analysis_type: explicit_dynamic` | no tangent is applied |
| `physics.damage` other than `model: gtn` | the phase-field integrators store their tangent |
| `tl_tangent: consistent` with a plastic or GTN card on HEX8 with `integration: full` | its values take more memory than the element matrix |
| `tl_tangent: exact` with a `log_strain_j2` or `log_strain_hill` card on HEX8 with `integration: full` | the same |
| `composite_boxel`, `mesh.element_type: mesh` | their elements store their tangent |
| `Behaviour` and `Law` cards | their integrators store their tangent |
| `preconditioner: hp_multigrid`, `additive_schwarz`; `linear_solver: direct` | need element matrices |
| `mesh.hourglass_tangent: factored` | the stabilisation is already applied from its factors |
| `output.element_dump` | recomputes the stored tangent |

Both forms of the tangent, and explicit runs, refuse a `log_strain_*` card beside a card of another
model, `log_strain_j2` or `log_strain_hill` cards with different parameters, and these laws under
`formulation: small_strain`. No route gives each region its own law there, and the laws have no
small-strain form. Only cards that own elements count, so the check runs once the mesh is read; the
message names the cards. The models are compared by name: `log_strain_hill` with the coefficients of
J2 counts as another law than `log_strain_j2`.

Under total Lagrangian only one triangle of a point's stiffness is kept. A stiffness field
(`Elastic.model: field`) whose entries `C_ij` and `C_ji` differ by more than
`1e-12 sqrt(C_ii C_jj)` (about `1e-6` in f32) is therefore refused at the next tangent update.
The stored form takes it as it is.

## On the pieces of a decomposed mesh

A decomposed implicit run
([Implicit runs on several GPUs](entrypoints.md#implicit-runs-on-several-gpus)) takes either form of
the tangent. It binds the operator as described here; code that builds its own operators does the
same.

`MechanicalOperatorPartial.bind_exchange(nodes)` completes the nodal sums of one rank's piece
through a tidist node schedule, with either form of the tangent. One application refreshes the
ghost rows of the input, runs the local element loop and adds the ghost rows of the result into
their owners: two exchanges and no status collective. Only the owned rows of the result are
complete, so dots and norms take the owned rows (tisolvers `CollectiveSpace`). With one rank
nothing is exchanged and the bits are those of the serial operator.

Under small strain an update that finds the tangent current assembles nothing. With a stiffness
field the ranks first agree on that with one gather, so a field refilled on one rank makes all of
them assemble. A tangent assembled before the binding is not reused.

With a stateless card under total Lagrangian the binding also turns on a check of every point. A
point with a nonpositive or nonfinite Jacobian, or a nonfinite response, sets the device flag
`kinematic_failure` of `trial_state_fields()` on the rank that holds it, and nothing raises. The
caller must:

1. bind before the first residual or tangent (the checks are compiled into the kernels) and
   before it builds a strategy, which reads the list of flags once;
2. reset the flags at the start of a trial;
3. agree on them over the ranks with each residual norm, before it accepts or rejects the trial.
   `CollectiveSpace.norm_checked(force, flags)`, with the space built for that number of flags,
   does this in the reduction of the norm: every rank gets the same norm, or the same
   `InvalidResidual`. The flag stays set until the caller resets it, also after a state that was
   only tried out, such as a line-search trial.

A plastic card needs no such check: its law sets `return_map_failure` where a local return fails, and
the caller agrees on it in the same way. The two fields after it in `trial_state_fields()` count the
failures and are no flags. With a classical GTN card `accepted_return_failed()` agrees on the flag
of the state the solve ended on. `local_failure_report()` counts the failed points of all ranks with
a plastic card and is empty with a GTN card. The last two are gathers, which every rank makes.

`bind_exchange(nodes, blocks=...)` with a schedule of 3x3 node rows also completes the block-Jacobi
blocks; without it they are refused. These blocks and the lumped mass are complete on the ghost rows
too. `log_strain_*` cards, cohesive elements, grouped materials, plastic laws without a failure flag,
loads with a tangent, thermal eigenstrains (the nodal temperature is not exchanged) and the residual scale are not
implemented on several ranks and are refused.

## Verification

| Case | Test |
|---|---|
| Action, diagonal and nodal blocks against the stored tangent on a distorted mesh (relative 1e-10), for every element family, law and stabilisation above | `tests/integration/elements/test_quadrature_tangent.py` |
| The tangent stays that of the last update; no element matrix is allocated; a static solve ends at the same solution | same |
| The kept hourglass rotation; an asymmetric stiffness field is refused; a refilled field replaces the held tangent | same |
| Plastic cards: the same three operators at yielding, unloaded and mixed states for every element family, `tl_tangent`, one-point HEX8 with hourglass control, an eigenstrain, and elastic and plastic cards side by side; one law launch per update; load cycles with equal Newton iterations, quasi-static and implicit dynamic | `tests/integration/elements/test_quadrature_tangent_plastic.py` |
| GTN cards: flowing, elastic and coalesced points, cards of several families on compact rows, and a sheared cube with equal Newton iterations | `tests/integration/gtn/test_quadrature_tangent_gtn.py` |
| `log_strain_j2` and `log_strain_hill` cards: the same three operators at yielding, unloaded and mixed states for every element family, with turned elements and both forms of the tangent; two cards of one law; a cohesive interface beside the card; one law evaluation per update; a rejected return and a rejected residual; load cycles with equal Newton iterations, quasi-static and implicit dynamic | `tests/integration/elements/test_quadrature_tangent_log_strain.py` |
| `log_strain_associative` cards with every criterion, one card, two cards of one law and two different ones; a failed return map in one of two cards; a step cut back after one; load cycles with equal Newton iterations | `tests/integration/elements/test_quadrature_tangent_associative.py` |
| A field refilled on one rank, an inverted point on one rank, and what a binding refuses | `tests/integration/fe_operators/test_mechanical_operator_ranks.py` |
| One, two and three ranks with unequal pieces against the whole mesh: residual, diagonal, action, a difference quotient of the force, and a conjugate-gradient solve | `tests/integration/fe_operators/test_mechanical_operator_ranks.py` |
| Plastic and GTN cards on three ranks: load cycles against the serial run, the action at a yielding step, a return map that fails on one rank | `tests/integration/time_integration/test_parallel_implicit_plastic.py` |
| Default, opt-in, refusals and checkpoint identity | `tests/unit/config/test_quadrature_tangent_schema.py` |

The tests run on the CPU in f64.

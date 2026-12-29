# Block systems and bounded Newton

`tisolvers.nonlinear` solves one nonlinear system of several fields together, with bounds on
some of them.

!!! warning "Experimental"
    `BlockField`, `BlockLayout`, `BlockVector`, `BlockOperator`, `BoundedBlockNewton`,
    `BlockNewtonSettings`, `BlockNewtonResult`, `BlockFallback` and `BlockFallbackReport` are in
    the Experimental tier
    ([stability](api/stability.md)). They run in f64 on one rank.

## The parts

| Class | Role |
|---|---|
| `BlockField` | name, grid shape and components of one field |
| `BlockLayout` | place of every value in one flat vector, field after field or interleaved by point |
| `BlockVector` | one Taichi field per block |
| `BlockOperator` | residual, product with each block of the tangent, optional assembled matrix |
| `BoundedBlockNewton` | the solver |
| `BlockFallback` | what follows a coupled solve that failed |

The classes know no equation and no mesh. The caller supplies kernels on its own fields. A
matrix is needed only for `SparseDirectSolver`; a Krylov solver uses the block products.

```python
from tisolvers.linear import GMRESSolver
from tisolvers.nonlinear import (
    BlockField, BlockLayout, BlockNewtonSettings, BlockOperator, BlockVector, BoundedBlockNewton,
)

layout = BlockLayout([BlockField("c", (nx, ny)), BlockField("mu", (nx, ny))])
operator = BlockOperator(
    layout,
    residual=write_residual,          # write_residual(R, x), both a BlockVector
    linearize=store_coefficients,     # optional
    blocks={("c", "c"): k_cc, ("c", "mu"): k_cm, ("mu", "c"): k_mc, ("mu", "mu"): k_mm},
)
newton = BoundedBlockNewton(
    operator,
    GMRESSolver(layout.flat_layout(), dtype=ti.f64),
    settings=BlockNewtonSettings(rtol={"c": 1e-8, "mu": 1e-8}),
)
result = newton.solve(x)              # x is a BlockVector, changed in place
```

`set_bounds(name, lower, upper)` bounds a field and `set_fixed(name, mask, values)` prescribes
values. Call them again whenever the bounds or the prescribed values change.
`residual_norms(x)` measures any state, also one that another method found, as the tolerances do.
The result depends on `x`, the bounds and the prescribed values, not on earlier solves, and costs
one evaluation of the residual.

## When a state is accepted

For a bounded field the solver looks for `R = 0` strictly between the bounds, `R >= 0` at the
lower bound and `R <= 0` at the upper one. The projected residual `P` is what is left to do:

| Value | `P` |
|---|---|
| strictly between its bounds, or without bounds | `R` |
| at its lower bound | `min(R, 0)` |
| at its upper bound | `max(R, 0)` |
| prescribed, or with bounds that leave no room | 0 |

A field has converged when the Euclidean norm of its `P` is at most
`max(atol, rtol * reference)`. All fields must have converged. The test needs the residual only,
no matrix. A value held at a bound is the bound itself; a value a little inside counts with its
whole residual.

**Reference.** `solve(..., references=...)` gives it by field. For a field left out it is the norm
of `P` at the plain start: the given `x` with the prescribed values at their targets and nothing
else moved. This is what the solve has to bring into balance, the load increment. Reactions do not
count: they measure the whole load, and a small increment would pass without being solved.

**Hold.** When nothing changes there is no increment to compare with. Pass the `tolerances` of the
last result as `accepted`: when no prescribed value moves, a plain start within them is accepted without a
linear solve. A field with a given reference is compared with its own tolerance.

```python
accepted = {}
for load in loads:
    newton.set_fixed("u", mask, load * shape)
    result = newton.solve(x, accepted=accepted)
    accepted = result.tolerances
```

`atol` is zero unless you set it, so the choice of units does not change the result.
`result.residual_norms`, `result.tolerances` and `result.references` say what was compared.

**What the test does not see.**

- *Large stiffness contrast.* A norm of forces does not resolve values that hang on a stiffness
  below `rtol` times that of the loaded part, for example a fragment that a crack has cut off.
  Their error can be as large as the tolerance divided by their stiffness.
- *Tolerances below rounding.* A residual cannot fall much below 1e-13 of the internal forces. When
  `rtol` times the reference is smaller, as for a very small increment at a large load, the solve
  fails although its state is as good as f64 allows. Smaller steps make it worse. Set `atol`. The
  same happens to a solve that starts at its solution without `accepted`, and to a field that is in
  balance at the plain start and not later; give that field a reference or `atol`.
- *Strongly graded meshes.* The norm adds over all points, and the residual of a point grows with
  the volume around it. Where the smallest elements are much smaller than the rest, an error there
  counts little. Use a smaller `rtol`.

## Method

If a prescribed value is not at its target, one linear step moves the prescribed values first, with
the bounded fields kept where they are. It only gives a better start. One iteration then is:

1. The matrix is assembled at the present state.
2. The residual and the distance to the bounds sort the values: `R > c (x - lower)` holds a
   value at its lower bound, `R < c (x - upper)` at its upper one, and the rest is free.
3. The rows and columns of the held and the prescribed values leave the linear system. Their
   known steps go to the right-hand side. Stored zeros stay, so the pattern never changes.
4. One linear solve gives the step of all free values of all fields.
5. The step is put back between the bounds and halved until the merit falls. The merit is the sum
   over the fields of `(s |F|)²` with `F = max(c (x - upper), min(R, c (x - lower)))` and `s` the
   scale of the field. A full step puts a held value on the bound itself.

**Weights.** `c` compares a distance with a residual. With a direct solver it is
`c = max(1 / s², |K_ii|)`, with the diagonal of the matrix of this iteration. Without a matrix it is
`c = 1 / s²`; choose `s` so that `1 / s²` is not below the diagonal of the matrix. The weights stay
fixed within one line search. A poor weight can slow the iteration or send it round in a circle, but
it cannot make it accept a state. Such a solve ends at `max_iters`.

**Cost.** One evaluation of the residual at the start (two when prescribed values move), one per
trial of a line search, and one more when no trial lowers the merit. One assembly per
factorisation. A hold costs one evaluation.

**Scales.** The linear system is that of `x / s`, with the matrix `s_i K_ij s_j`.
`BlockOperator.diagonal_scales()` returns scales that give every diagonal block a mean diagonal
of one. Tolerances always refer to the residual without scales.

**Outcome.** `result.status` is `converged`, `max_iters`, `line_search`, `linear_solve`, `nonfinite`
or, with a fallback, `fallback_failed`. A matrix that is not finite gives `linear_solve`. `x` holds
the last finite iterate; the caller decides whether to keep it. An exception in one of the caller's
kernels passes through; the next solve starts afresh.

## Staggered fallback

Newton's method needs a solution near its start. When the solution jumps, for example because a
crack runs through a part at once, there is none: the line search ends in a minimum of the
residual that is no solution, and shorter steps end there too. Solving for one field at a time can
get through, because each field alone is a simpler problem.

```python
from tisolvers.nonlinear import BlockFallback

newton = BoundedBlockNewton(
    operator, linear_solver, settings=settings, fallback=BlockFallback(kind="staggered")
)
result = newton.solve(x)
if result.fallback is not None:       # it ran
    print(result.fallback.describe())
```

| Setting | Default | Meaning |
|---|---|---|
| `kind` | `"none"` | `"staggered"` switches the fallback on |
| `max_passes` | 500 | largest number of passes |
| `tol` | 1e-6 | the passes have settled when one pass changes no value of a field by more than this times the largest value of the field |
| `order` | `None` | every field once, in the order of a pass; `None` is the order of the layout |
| `resume` | 1e-2 | try the coupled solve once the scaled residual, `sqrt(sum (s abs(P))²)`, is at most this times its largest value over the passes; 0 waits for `tol` |

What it does:

1. **Start.** Any failed status starts it: `line_search`, `max_iters`, `nonfinite` or
   `linear_solve`. With a fallback the coupled solve also gives up early, with the trigger
   `stalled`: when it returns to its best iterate, or finds no lower scaled residual in 15
   iterations. The iterates of the failed solve are dropped. The passes start from the given
   `x` after the linear step that moves the prescribed values. If that step failed, they start
   from the plain start. A plain start whose residual is not finite is returned as `nonfinite`
   without a fallback.
2. **Pass.** The fields are solved one after the other. All other fields are held like prescribed
   values. The matrix keeps its pattern and has identity rows for them, or, with `field_solver`,
   only the rows and columns of the field are solved. Bounds and prescribed values hold as before.
   The solve of one field reduces its residual by a factor of 10 or to the tolerance of the coupled
   system, with `max_iters` and the line search of the settings. The next field changes it again, so
   a tighter solve rarely saves a pass. Every iteration assembles its own matrix.
3. **Coupled solve.** After the passes have settled, or when the scaled residual has dropped by
   `resume`, the coupled solve goes on from there. If it fails, the passes continue from the state
   before it, with `tol` and `resume` divided by ten.
4. **Acceptance.** A state is accepted after a pass or after the coupled solve, by the same
   projected residual and the same tolerances as without a fallback. The settings of the fallback
   cannot loosen them.
5. **End without a solution.** The status is `fallback_failed`, and `result.fallback.reason` is
   `max_passes`, `no_progress` (the state of this pass is that of one of the last two) or
   `field_failed`, with the field and the status of its solve.

`result.fallback` also has what started it (`trigger`), the passes, the Newton iterations by
field, the linear solves, the factorisations, the coupled solves tried (`resumes`) and the seconds.
`as_dict()` returns plain values for the metadata of a run. `result.iterations` counts the coupled
iterations only, `result.linear_solves` everything.

**Cost.** Every iteration of a single-field solve is one linear solve and, with a direct solver, one
factorisation. As long as no field is within its tolerance, a pass over two fields takes at least
two. Without `field_solver` each has the full size: the full matrix with identity rows for the held
fields. The fallback works with every linear solver, direct or not.

**A matrix per field.** With a direct solver, `field_solver` lets a pass factorise the matrix of one
field alone:

```python
newton = BoundedBlockNewton(
    operator, SparseDirectSolver(layout.flat_layout()), fallback=BlockFallback(kind="staggered"),
    field_solver=lambda name, field_layout: SparseDirectSolver(field_layout),
)
```

- `field_solver(name, layout)` returns a new direct solver on `layout`, a scalar layout with the
  number of values of that field. A solver that is not direct, has another size or already serves
  another matrix is refused. With an iterative `linear_solver` the argument is not used.
- It is called once per field when the first pass starts, so a fallback that never runs costs no
  memory. A refusal therefore comes from `solve`, not from the constructor. The solvers stay for
  later solves.
- The full matrix is still assembled in every iteration. Weights and sorting come from it, and an
  entry that is not finite anywhere in it ends the solve. The entries of the field are copied out of
  it, on the device when the matrix is a device source. Their positions are found and the matrix is
  analysed once per pattern.
- The iterates are those without `field_solver` up to rounding, and the counts mean the same.

**In an application.** `tisolvers.block_fallback` holds the settings and their checks and does not
import Taichi, so a configuration schema can use it. The solver knows the fields only by name and
needs no equation of the application.

## Limits

- f64 and one rank. Every norm and count goes through a `CollectiveSpace` per field.
- With `SparseDirectSolver` every row of the matrix must store its diagonal entry.
- A singular tangent is reported as `linear_solve`; there is no regularisation.

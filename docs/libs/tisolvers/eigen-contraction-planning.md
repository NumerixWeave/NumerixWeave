# Contraction order in the LOBPCG iteration

This page records an analysis of the contraction order inside one LOBPCG
iteration. It describes a candidate that is **not implemented**: the explicit
and the cached-image paths of `LOBPCGSolver` use the current order below.

For a full-rank trial block with `n=12,312`, eigenvector block size `b=4` and
trial capacity `c=12`:

| Contraction | Current order | Candidate order |
|---|---|---|
| Projected Gram | `AU=images Q`, then `U^T AU` | `(U^T images) Q` |
| Next operator image | `AU Z` | `images (Q Z)` |

`U` is the compressed trial basis, `images=[AX,AW,AP]`, and `Q` is the
orthogonalizer's transform. `Q Z` is the Ritz coefficient matrix. Counting one
multiplication and one addition per term, these contractions (including the
shared `Q Z`) cost **8,274,816 operations in the current order and 4,732,416
in the candidate order**, 42.8 % fewer. The count leaves out the application
of `A`, orthogonalization, the projected eigensolve, refreshes and
certificates, so it is not an iteration-wide saving and not a measured speedup.

Not materializing `AU` would skip a write of 1,181,952 bytes at this size; the
`U`-first Gram intermediate has 1,152 bytes. The `AU` field also serves
callback staging, initialization and refreshes, so it stays allocated either
way. Rank-deficient trials do less work than the full-rank count.

The two-operand `AU=images Q` has one contraction path, so reordering cannot
speed it up. An isolated `next_AX=images(Q Z)` does not pay either while `AU`
is still built for the Gram matrix: removing that intermediate means changing
both consumers together.

Equal algebra does not give equal floating-point certificates. The alternative
`Q^T(S^T images)Q`, written with the raw trial block `S`, passes the
conditioning of `S` through the product twice and loses accuracy on
ill-conditioned trial blocks, so it should not be chosen from the operation
count alone. The `U`-first candidate would still need compensated device
reductions and the projected-symmetry and residual tests of the solver before
it could replace the current order. Host contractions or numerical downloads
inside an iteration are not allowed in either order.

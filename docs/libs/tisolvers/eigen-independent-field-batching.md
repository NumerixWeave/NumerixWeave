# Independent field batches

`BatchedLOBPCGSolver` (`tisolvers.eigen`) and `BatchedBandOperator`
(`tisolvers.linear`) are an experimental f64 route on CPU and CUDA. They solve
several independent eigenproblems of the form `L^T D_f L` side by side, one per
field `f`, instead of one eigenproblem with a larger eigenvector block. No test
in this repository exercises the two classes; `LOBPCGSolver` is the tested
solver.

Each eigensolver kernel indexes `(field, row, column)`. Each field owns its
orthonormal basis, rank compression, Ritz matrix and cyclic Jacobi decomposition,
recurrence, residuals, iteration count and terminal status. A terminal field stops
updating while its neighbors continue. Final operator applications explicitly
recompute residuals; optional final reorthogonalization recomputes Rayleigh
quotients too. Nonfinite values, rank breakdown and projected-algebra failure
belong to their originating field. The constructor accepts a batch of one to
four fields, a block of one to four columns and `nev` up to the block size. The
metric is the identity and there is no preconditioner: generalized pencils are
not batched.

`BatchedBandOperator` owns one immutable packed `L` and separate field-indexed
CSR values `D`. Concatenating the independent columns inside the shared
triangular multiplications streams `L` once for all fields; the CSR
multiplication selects each field's own `D`, and unpacking restores the field
dimension before any orthogonalization or Ritz algebra. The workspace is
allocated for the requested batch capacity and checked against
`memory_budget_bytes`, including the separately reserved starting block.
Accumulators use explicit f64 even when the ambient Taichi default is f32.
Uploading a partial batch clears the unused `D` slots.

Packed kernels with many concatenated trial columns may raise register pressure
and compile time; no GPU speedup is established for this route.

`reuse_operator_images=True` is opt-in. It requires
`set_operator(..., fixed_linear=True)`, computes `AW`, carries `[AX, AW, AP]`
through the orthogonalization transform, updates search images directly, and
refreshes the full trial image every `image_refresh_interval` iterations
(default 20), including an explicit search-image refresh. With the optional
`set_operator(..., masked_callback=...)`, a failed projected solve on a
carried-image step triggers at most one fresh-image retry for the failed
fields, followed by a fresh search image. The masked callback must apply
exactly the same linear operator and preserve inactive outputs. Neighboring
accepted projected state is preserved; rank and nonfinite failures remain
terminal, and the original projected gate is reapplied. Without a masked
callback a failed projected solve stays a failure. Final residuals always use
fresh operator images. The default schedule applies the operator to the whole
compressed trial basis every iteration.

`operator_count` counts consumed column actions per active field, in the unit
of the scalar solver; `operator_callback_count` counts that field's active
callbacks. Retry columns are charged. The ordinary unmasked callback may still
do work for terminal or unused slots, so these per-field counters do not
replace a measured wall time.

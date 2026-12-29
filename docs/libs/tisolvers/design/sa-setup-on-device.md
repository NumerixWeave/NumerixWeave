# Smoothed-aggregation setup on device (design note)

Status: design note. Of the stages below only the fine-level block-Gershgorin
bound (S0) is implemented.
Scope: what it takes to move the smoothed-aggregation (SA) setup of
`tisolvers.linear` into Taichi kernels for large tifem grids, and what should stay
on the host. Constraints: Taichi only (no torch, cupy or raw CUDA); every
test also runs on CPU and Metal; no host round trips inside a solve.

## Where the setup runs today

| Step | Code | Runs on | Host traffic per level |
|---|---|---|---|
| Strength graph | `strength_of_connection`, `block_strength_of_connection` (`_block_frobenius_csr` count/fill kernels), `supernode_strength_of_connection` (numpy COO) | Taichi kernels + numpy compaction | CSR down and up |
| Aggregation | `_aggregate_csr` (serial greedy two-pass, Python loop) | host | the whole graph |
| Tentative prolongator | `tentative_prolongator_nullspace`, `supernode_tentative_prolongator` (one `np.linalg.qr` per aggregate in a Python loop) | host | `B` and `T` |
| Smoothing `P = (I - w D^-1 A_f) T` | `_strength_filter_kernel` (Taichi), `D^-1` and Gershgorin `w` (numpy), `A_f @ T` (`spgemm_csr`); supernode and vector coarse levels: `estimate_jacobi_lambda_max` (numpy Lanczos, dense `n x steps` basis) | mixed | `A`, `T`, `A_f T` |
| Galerkin `A_c = P^T (A P)` | `galerkin_rap` -> two `spgemm_csr` calls + host `_csr_transpose` | Taichi kernels, numpy staging | every operand and result |
| Level staging | `AMGLevel`, `_TransferOp` (`ti.field` per level) | upload | `A_l`, `P_l`, `R_l` |
| Coarsest inverse | `_CoarseDirectSolve` (`numpy.linalg.inv` per build or refresh; refused above 4000 unknowns) | host | `A_c` (tiny) |
| Fine smoother bound | `_block_gershgorin_lambda_max` | device (S0) | one scalar |

Every function boundary is an `NpCSR` on the host, so each level crosses the host
three or four times. `spgemm_csr` stages its inputs into fresh `ti.field`s on every
call. Taichi never frees a `ti.field`, so the numeric refresh that tifem runs at each
Newton re-linearisation (`TaichiRAPNumericRefresh`) leaks device memory on every
refresh. The `NumericRefreshBackend` seam in `linear/base.py` was built so that a
device backend can replace that refresh without changing the preconditioner surface.

## Data layout

* **Device CSR container.** `indptr` (i32, `n + 1`), `indices` (i32), `data` (f64)
  as `ti.ndarray`s, with columns sorted inside each row, owned by the level and
  released when the level is rebuilt. `ti.ndarray` rather than `ti.field`, because
  fields are never freed. The container must apply the compile guard from S0:
  Taichi 1.7 keeps the arguments of a compiling launch in a reference cycle, and
  an ndarray that the cyclic GC collects after `ti.reset()` frees a live allocation
  of the new program. i32 indices limit `nnz` to `2^31`. A 3-D hex8 fine level has
  about 81 nonzeros per scalar row, so the limit is reached at about 2.6e7 DOF;
  `indptr` must move to i64 before that.
* **Block storage.** The fine level keeps the BSR `B x B` view (`BSR3Operator`).
  Supernode SA coarse levels are block-structured with block size `m` (the number
  of near-null-space modes, 6 in 3-D) whenever every aggregate has full rank.
  When that holds, store them as `m x m` BSR. Otherwise fall back to scalar CSR.
* **Aggregation.** `agg` (i32 per node) plus a member list `agg_ptr` / `agg_nodes`
  built by a counting sort (histogram, scan, scatter, then a per-aggregate sort so
  the member order is deterministic).
* **Near-null space.** `B` as an `(ndof, m)` f64 ndarray. `B_c` is written per
  aggregate at the column offsets that a scan over the ranks produces.

## Kernels per step

1. **Strength.** One thread per block row computes the block Frobenius norms (the
   existing count/fill kernels) and the threshold mask. The output is compacted in
   two passes: count, exclusive scan, fill. The symmetrisation `S | S^T` needs a
   device transpose (column histogram with atomics, scan, scatter, per-row sort).
   The sort restores a deterministic order after the atomic scatter. Taichi's
   `PrefixSumExecutor` supports only CUDA and Vulkan in 1.7.4, so a block-wise scan
   kernel of our own is needed for CPU and Metal.
2. **Aggregation.** Replace the serial greedy sweep with parallel MIS(2)
   aggregation (Bell, Dalton and Olson 2012). Priorities come from a fixed hash of
   the node id, and the updates are Jacobi-style with double-buffered state, so the
   result is a pure function of the graph and does not depend on thread scheduling.
   Roots take their strong neighbours. A leftover node joins its strongest adjacent
   aggregate, with ties broken by index. The partition differs from the serial
   greedy one, which today's goldens pin (`_aggregate_csr` docstring), so this
   needs re-qualification.
3. **Tentative prolongator.** One thread per aggregate runs a thin QR of `B_a`
   (at most about `27 * 3 = 81` rows by `m <= 6`) using classical Gram-Schmidt with
   one reorthogonalisation (CGS2). It works in place in global memory, because 81 x
   6 doubles do not fit in registers. The rank test is the current one
   (`|R_kk| > rank_tol max |R_kk|`). Because the rank varies, column offsets come
   from a scan over ranks: one pass counts ranks, a second pass fills. `T`'s
   pattern follows directly from `agg_ptr`. Each column sign is forced to LAPACK's
   convention (the sign of `R_kk`), so `P` matches the host path rather than
   differing by a `+-1` diagonal similarity.
4. **Smoothing.** Keep the existing strength-filter kernel. Compute `D^-1` and the
   Gershgorin `w` in one row-sum kernel, as in S0. Run the supernode Lanczos `rho`
   on device with the level mat-vec. Only `alpha_k` and `beta_k` are read back, and
   the tridiagonal eigenproblem (`k <= 40`) is solved on the host.
   `estimate_lambda_max` in `tisolvers.eigen.preconditioners` already follows this
   pattern for power iteration. The product `A_f T` uses device SpGEMM on
   device-resident operands.
5. **Galerkin product.** Keep the two-phase Gustavson SpGEMM (symbolic, then
   numeric, one owner per output row, no float atomics), but take and return the
   device container instead of staging numpy arrays. Stage one computes
   `P^T (A P)` with a device transpose. Stage two fuses the triple product row by
   coarse row, so `A P` is never stored. The current dense `W x n_cols` stamp
   workspace is replaced by a per-row hash table sized from the symbolic counts.
   The hash table makes the per-row accumulation order depend on the hash, not on
   `A`'s order, so keep accumulation order-fixed: insert in `A`'s row order, then
   sort. Without that, the result is not bitwise-reproducible.
6. **Numeric refresh.** The symbolic data (strength, aggregates, `T`, and the
   patterns of `P`, `A P` and `A_c`) is kept per level. A refresh reruns only the
   numeric kernels (filter values, `P` values, RAP values) into existing buffers.
   It is the device `NumericRefreshBackend`, and it is the largest practical gain,
   because tifem refreshes at every Newton step.

## What stays on the host and why

* **Level loop and stopping tests.** Coarse size, coarsening stall and
  `max_levels`. These are a few scalars per level. Sizing each allocation needs
  one read-back per pass (nnz count, rank total), which is inherent to two-pass
  sparse construction.
* **Coarsest factorisation.** At most a few thousand DOF, done once with
  `numpy.linalg.inv` and uploaded once. A device dense Cholesky gains nothing at
  that size.
* **Lanczos tridiagonal eigenproblem.** At most 40 x 40.
* **Rigid-body modes from coordinates.** O(n) and computed once. Moving them is
  trivial, but there is no gain.

## Risks

* **Determinism.** Atomics are allowed only for counting and for scatters whose
  rows are re-sorted afterwards. Float values are never summed atomically: each
  output row is owned by one thread with a fixed accumulation order. MIS uses hash
  priorities, never races. CPU and CUDA results agree only to rounding. Fast math
  changes reduction rounding (lesson L396), so golden tolerances must say which
  backend produced them.
* **Memory.** For a 3-D hex8 fine level with 3e6 DOF, `nnz(A)` is about 2.4e8
  (about 2.9 GB in f64 + i32). `A P` with 6 modes has about 160 nonzeros per row,
  so `nnz(A P)` is about 4.9e8 (about 5.8 GB). That fits on an 80 GB A100 but not
  next to everything else on smaller cards. The fused RAP (stage two) removes it.
  The hash-table workspace is bounded by the symbolic row counts. Buffers are
  ndarrays: they free on release, but only behind the compile guard described
  above.
* **Precision on Metal.** Metal has no f64, so setup in f32 builds a different
  hierarchy. Metal is a test target only: run the same kernels in f32 there with
  looser tolerances, and pin goldens on CPU in f64.
* **Quality.** Parallel aggregation changes coarse spaces. Condition numbers and
  iteration counts, including the tifem demo iteration counts, must be measured
  again before it becomes the default.
* **Compile time.** Template kernels specialised per field instance recompile for
  every new operator object. Device containers passed as ndarrays compile once per
  `(dtype, block size)`. That is one more reason to use ndarrays.

## Stages

S0 is implemented; S1 to S5 are not.

* **S0 (implemented).** The fine-level block-Gershgorin bound
  runs on device for every block size. It reads the fine `BSR3Operator` fields
  directly, uses ndarray work buffers, allocates no per-call SNode tree, and has
  the compile guard.
* **S1. Device CSR container and SpGEMM I/O.** `spgemm_csr` / `galerkin_rap` accept
  and return the container; host adapters stay for goldens. Acceptance: RAP equal to the
  host goldens (rtol 1e-10) and tifem demo iteration counts unchanged.
* **S2. Device numeric refresh** (a `NumericRefreshBackend`). Gates: refresh equals
  rebuild to rounding, and the SNode tree count and device memory stay flat across
  refreshes.
* **S3. Device strength graph and tentative prolongator** (CGS2 with LAPACK signs).
  Gates: `T B_c == B` to 1e-12, and `P` equal to the host path to rounding on the
  same aggregation.
* **S4. Parallel MIS(2) aggregation**, opt-in until qualified. Acceptance: condition number
  and iterations within a stated band on fixed test matrices, and identical
  aggregates from two runs and from CPU vs CUDA.
* **S5. Fused RAP and device Lanczos `rho`**, with a memory and wall-time benchmark
  on the largest tifem grid.

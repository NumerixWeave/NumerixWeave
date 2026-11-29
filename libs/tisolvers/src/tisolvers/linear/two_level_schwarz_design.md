# Production multilevel preconditioner — design

Status: **design / not yet built.** Companion to `two_level_schwarz.py` (v1), the
validated small-problem spectral reference. This doc specifies the version that
scales to the real workloads — **3-D FEM tangents with ~1.5M nodes / 4.5M DOF**,
matrix-free, nonlinear (tangent changes every Newton step), on NVIDIA A100/H100
and shared-memory multicore CPU.

## Why v1 does not scale (the constraints this design must satisfy)

| v1 setup step | cost at 4.5M DOF | verdict |
|---|---|---|
| dense coarse inverse `np.linalg.inv(A0)`, `ncoarse×ncoarse` | coarsen 2/dim ⇒ ncoarse≈560k ⇒ **2.5 TB** dense, O(ncoarse³) flops | hard wall |
| dense inverse per subdomain | 4³-node blocks ⇒ ~23k × 192² × 8B ≈ **7 GB**, 23k-iter Python loop | won't scale in 3-D |
| requires assembled CSR | ~81 nnz/row ⇒ **4.4 GB** just to hold A | apps are matrix-free |
| `assemble()` is a no-op (fixed operator) | FEM tangent changes per Newton step | setup must be cheap + repeatable |

So the design must be: **multilevel** (no single huge coarse solve), **sparse**
coarse operators, **matvec-only smoothing** (no stored inverses), **cheap
per-Newton re-setup**, and a **fully on-device V-cycle apply** (the hot-path rule
from v1 still holds: no host↔device transfer per CG iteration).

## Architecture: matrix-free Chebyshev-smoothed multigrid (symmetric V-cycle)

At scale, "two-level Schwarz with the scaling fixes" converges to aggregation
multigrid: aggregate-based coarsening = the subdomains, a matvec smoother
replaces exact local solves, and recursion replaces the single dense coarse
solve. We build that.

**Levels** `L0 (fine) … Lc (coarsest)`. Per level `l`:
- **Operator action** `A_l`: L0 is the app's matrix-free `set_operator` matvec;
  `A_{l+1}` is the **sparse Galerkin** product `R_l A_l P_l`, assembled once per
  setup (sparse → scales; coarse levels are small).
- **Smoother**: **Chebyshev(degree d≈2–4)** — needs only `A_l` matvecs and a
  `λ_max(A_l)` estimate (a few power iterations at setup). No stored inverses,
  embarrassingly parallel, GPU-friendly. (Jacobi/`diag(A_l)` is the fallback when
  a diagonal is available but bounds are not.)
- **Transfer** `R_l` (restrict), `P_l = R_lᵀ` (prolong): **smoothed aggregation**
  (aggregate fine DOFs, tentative piecewise-constant prolongator, one Jacobi
  smoothing pass) for matrix-aware; **geometric** (coarsen structured grid by 2)
  when grid topology is supplied. Stored as sparse CSR per level.
- **Coarsest** `Lc`: recurse until DOF ≲ a few thousand, then one **direct**
  factorization (dense/sparse LU), applied on device (small).

**Symmetric V-cycle apply** (all Taichi kernels on staged device fields):
pre-smooth → restrict residual → recurse → prolong+correct → post-smooth, with
pre/post symmetric so `M⁻¹` is SPD for CG (v1's symmetry invariant carries over;
the symmetry unit test generalizes).

## Setup (host, once per Newton tangent — must be cheap)

1. Build/refresh transfer operators `R_l` (aggregation is the expensive-ish part;
   for geometric it is fixed across Newton steps → build once).
2. Sparse Galerkin `A_{l+1}=R_l A_l P_l` down the hierarchy (sparse triple
   products; standard MG operator-complexity ≈ 1.3–1.5× the fine nnz).
3. `λ_max(A_l)` per level via ~5–10 power iterations (matvecs).
4. Factorize the tiny coarsest operator.
5. Stage all per-level sparse operators (CSR), transfer operators, Chebyshev
   coefficients, and the coarsest factor into Taichi fields.

For a fixed-topology nonlinear solve, steps 1 (and the symbolic part of 2/4) are
reused across Newton steps; only numeric Galerkin + λ refresh per tangent.

## Matrix interface / matrix-free question

The fine smoother is matrix-free (uses the app matvec). The hierarchy
(Galerkin + coarsest factor) needs a **sparse representation of the fine
operator** to bootstrap. Options, in order of preference for tifem FEM:
1. **Sparse tangent provided** (FEM assembles it anyway for many workflows) —
   the 4.4 GB is the real, unavoidable AMG-setup memory cost; the hierarchy on
   top is sparse and modest. *Primary path.*
2. **Element-matrix / stencil callback** — assemble the sparse fine operator from
   element contributions inside the preconditioner.
3. **Geometric rediscretization** — re-form the operator on each coarse grid from
   the PDE (app-specific; cheapest memory, needs app cooperation).

Note: **tifft** (FFT/Green-operator) is a different preconditioning regime
(reference-medium / Eyre–Milton) — this multigrid targets **tifem FEM**; tifft
keeps its spectral preconditioner.

## Scaling budget at 4.5M DOF (path 1)

- sparse fine tangent ≈ 4.4 GB; full hierarchy ≈ +30–50% ⇒ ~6–7 GB operators.
- Chebyshev work vectors: a few per level ⇒ ~tens of MB.
- coarsest direct solve: trivial.
- per-tangent setup: sparse Galerkin + ~10 matvecs/level + tiny factor ⇒ small
  vs the linear solve it accelerates.
All scalable; fits A100/H100 80 GB with room for the FEM state.

## Phasing (each phase verifiable on its own)

- **P1 — Chebyshev smoother** (matrix-free, λ via power iteration) as a
  standalone `PreconditionerBase`. Verify it beats Jacobi as a PCG preconditioner;
  no stored inverses. *Replaces v1's dense local solve.*
- **P2 — two-level, sparse coarse**: P1 smoother + sparse Galerkin coarse +
  on-device sparse coarse solve. Verify flattening at large n **without** any
  dense inverse (kills the 2.5 TB wall).
- **P3 — recursive multilevel V-cycle** to a tiny coarsest level. Verify
  near-n-independent iteration counts; measure operator complexity.
- **P4 — vector / 3-D layouts**, `assemble()` per-Newton re-setup, integration
  with `NewtonKrylov` and the tifem solver factory.
- **P5 — GPU (CUDA) validation on A100/H100** + benchmark-adapter wiring (the
  suite currently only exercises Jacobi-PCG); record real GPU timing/memory
  (closes the Tier-3 "zero GPU data" gap).

## Relationship to v1

v1 stays as the **small-problem spectral reference**: it proved the two-level
idea (~30× fewer PCG iters than Jacobi), the **classical-symmetric-AS** invariant
(restricted-AS stalls CG), and provides the symmetry/convergence test harness the
production version reuses. Production replaces dense-local + dense-coarse with
**Chebyshev + sparse-multilevel**, keeping the SPD/symmetry guarantees.

# GMRES Implementation Comparison

This document describes the existing fixed-preconditioner GMRES implementations in `tisolvers/linear/`, with the new flexible variant summarized below.

## Flexible GMRES

`FGMRESSolver` in `fgmres.py` is a separate right-flexible implementation.
It retains `Z[j] = M_j(V[j])`, uses two-pass classical Gram–Schmidt, and
forms candidates with `x + Z y`. All numerical decisions, including true
residual acceptance and signed triangular back-substitution, are on device.
By default (`host_stop_check=True`) the only host read during the launch
schedule is one `i32` flag between restart blocks, so a solve stops launching
further blocks once it reads clear — `maxiter` bounds the work rather than
fixing it. `host_stop_check=False` opts back into the fully device-resident,
fixed `maxiter` launch schedule. Either way, one compact diagnostic is
exported at the end. Verification occurs once per restart block, including a
partial final block. Legacy callbacks may still execute on sanitized zero
input after useful work ends, within the remainder of the current block by
default or through the whole schedule when `host_stop_check=False`.

This doubles the leading basis storage relative to ordinary GMRES, and a
fixed schedule can cost more than early host termination for expensive
unmasked operators. It is opt-in; the existing variants are unchanged.
See `docs/libs/tisolvers/fgmres.md` for the exact contracts.

## Overview

| Implementation | File | Status | Best For |
|----------------|------|--------|----------|
| `GMRESSolver` | `gmres.py` | Production | Stability, small restart values |
| `GMRESSolverFused` | `gmres_fused.py` | Production | Performance with large restart |
| `GMRESSolverFusedV2` | `gmres_fused_v2.py` | Production | Minimal GPU-CPU sync overhead |

There is also `GMRESSolverFast` in `gmres_fast.py` which is **experimental** and not exported.

---

## Architecture Comparison

### Memory Layout

| Aspect | GMRESSolver | GMRESSolverFused | GMRESSolverFusedV2 |
|--------|-------------|------------------|-------------------|
| V basis layout | Restart-major `V[k, i, j]` | Spatial-major `V[i, j, k]` | Spatial-major `V[i, j, k]` |
| H matrix | Python `List[List[float]]` | Python `List[List[float]]` | **GPU `ti.field`** |
| Givens (cs, sn) | Python `List[float]` | Python `List[float]` | **GPU `ti.field`** |
| g vector | Python `List[float]` | Python `List[float]` | **GPU `ti.field`** |
| y coefficients | Python `List[float]` | Python `List[float]` | **GPU `ti.field`** |

### Orthogonalization

| Aspect | GMRESSolver | GMRESSolverFused | GMRESSolverFusedV2 |
|--------|-------------|------------------|-------------------|
| Algorithm | Modified Gram-Schmidt | Classical GS (fused) | Classical GS (fused) |
| Dot products | Sequential kernels | **Single fused kernel** | **Single fused kernel** |
| Reorth default | `False` | `True` | `True` |

### CPU-GPU Synchronization

| Aspect | GMRESSolver | GMRESSolverFused | GMRESSolverFusedV2 |
|--------|-------------|------------------|-------------------|
| Syncs per inner iter | O(j) | O(1) | 2 |
| Syncs per restart | **O(m²)** | **O(m)** | **O(2m)** |
| Sync cause | Dot product reads | `h_device.to_numpy()` | h_next + residual |

---

## Detailed Implementation Notes

### GMRESSolver (`gmres.py`)

**Orthogonalization:**
```python
def orthonormalize_mgs(self, j, H):
    for i in range(j + 1):
        hij = self._dot_V(i, self.w)  # Sync here!
        H[i][j] = hij
        self._axpy_V(i, -hij, self.w)
    h_next = self.norm2(self.w)  # Another sync
    return h_next
```

**Key characteristics:**
- Uses Modified Gram-Schmidt (more numerically stable)
- Each dot product requires a GPU-CPU sync
- Givens rotations run on CPU (Python)
- Back-solve runs on CPU (Python)

**When to use:**
- When numerical stability is critical
- Small restart values (≤15)
- Debugging/verification

---

### GMRESSolverFused (`gmres_fused.py`)

**Orthogonalization:**
```python
def orthonormalize_cgs(self, j, H):
    # All dot products in ONE kernel
    self._fused_cgs_dot_atomic(j, self.w)
    self._fused_cgs_update(j, self.w)

    # Single sync to get all h values
    h_vals = self.h_device.to_numpy()
    for i in range(j + 1):
        H[i][j] = h_vals[i]
```

**Key characteristics:**
- Fused CGS reduces kernel launches by ~50x
- Spatial-major layout for better cache locality
- Still uses CPU for Givens/back-solve
- Optional two-phase reduction (avoids atomics)

**When to use:**
- Large restart values (20-50)
- Performance-critical applications
- When atomic contention is acceptable

---

### GMRESSolverFusedV2 (`gmres_fused_v2.py`)

**Orthogonalization + Givens (all GPU):**
```python
# In solve() hot path:
self._fused_cgs_dot_atomic(j, self.w)
self._fused_cgs_update(j, self.w)
self._copy_h_to_H_column(j)  # GPU-only
self._compute_w_norm_and_store(j, self.w)

# Check breakdown - first sync point
h_next = float(self.res_norm[None])

# Givens rotations on GPU
self._apply_previous_givens(j)
self._generate_and_apply_new_givens(j)

# Convergence check - second sync point
res = float(self.res_norm[None])
```

**Key characteristics:**
- H, g, cs, sn stored as GPU fields (correct sizes: H=(m+1,m), g=m+1, cs/sn=m, y=m)
- Givens rotations run as serialized GPU kernels
- Back-solve runs on GPU
- Solution accumulation fused into single kernel
- 2 syncs per iteration (h_next for breakdown, residual for convergence)

**When to use:**
- Maximum performance
- Large problems where sync latency dominates
- GPU with high kernel launch overhead

---

## Sync Analysis

For restart value `m` and one restart cycle:

| Implementation | Sync Count | Formula |
|----------------|------------|---------|
| GMRESSolver | 210+ | `Σ(j+1) for j=0..m-1 = m(m+1)/2` |
| GMRESSolverFused | 20 | `m` (one `to_numpy()` per iter) |
| GMRESSolverFusedV2 | 40 | `2m` (h_next + residual per iter) |

With `m=20`, GMRESSolver has **5-10x more syncs** than the fused versions.

---

## Known Issues

### GMRESSolver & GMRESSolverFast

**Redundant sync in `_dot_V`:**
```python
def _dot_V(self, k, w):
    # ...
    ti.sync()                        # Redundant!
    return float(self.dot_acc[None]) # Already syncs
```

### GMRESSolverFused

**Two-phase reduction issue:**
Tests for `use_two_phase=True` are skipped due to Taichi nested `struct_for` bug.

### GMRESSolverFusedV2

**Taichi 1.7.4 compiler bug workaround:**
Vector/matrix fields require explicit component loops to avoid store-to-load forwarding bug:
```python
# Bug pattern (crashes):
val = ti.Vector.zero(...)
val = self.V[i, j, k]
# ... use val ...

# Workaround:
for c in ti.static(range(vec_dim)):
    # Access components directly
    self.V[i, j, k][c] *= alpha
```

---

## Performance Recommendations

1. **Small problems (N < 1000):** Use `GMRESSolver` - sync overhead negligible
2. **Medium problems:** Use `GMRESSolverFused` - good balance
3. **Large problems / GPU:** Use `GMRESSolverFusedV2` - minimal sync overhead
4. **Ill-conditioned:** Use `GMRESSolver` with MGS for stability

---

## API Compatibility

All three implementations share the same interface:

```python
solver = GMRESSolver*(layout, dtype=ti.f64, restart=20, ...)
solver.set_operator(A_kernel)
solver.set_preconditioner(precond)  # optional
solver.finalize()
info, iters, rnorm = solver.solve(b, x, rtol=1e-8, atol=1e-12, maxiter=500)
```

Return values:
- `info=0`: Converged
- `info=1`: Max iterations reached
- `info=2`: Breakdown (NaN)
- `info=-1`: Operator not set

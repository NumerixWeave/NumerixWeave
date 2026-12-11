# f32 Production Profile

> **Status**: f32 is supported **on the CPU backend**, validated at `rtol=1e-5`
> against the f64 reference (the f32 test lanes run `arch=ti.cpu`). **CUDA** is
> expected to work through the same code path; no CUDA f32 run is part of any lane.
> **Apple Metal** is experimental and f32 only: an opt-in Metal smoke lane covers
> tipf, tiprpo and the tisolvers Krylov/NewtonKrylov solvers, while tifem, tifft and
> the ticonstit laws are not supported on Metal. **Vulkan** has no lane. The
> per-member table is in [backend and precision support](../backend_support.md).  
> **Tolerance baseline**: `rtol=1e-5` (workspace-established f32 tolerance;
> `rtol=1e-10` for f64 reference checks, the workspace numerical convention).  
> **Test lanes**: `apps/tifem/tests/integration/manager/test_mixed_precision_f32_lane.py`,
> `libs/ticonstit/tests/integration/evp/test_evp_uni_dtype_support.py`.

---

## 1. Supported Configurations

The following configuration combinations have been validated at `rtol=1e-5` against
the f64 reference on the CPU backend:

| Component | f32 config key | Notes |
|-----------|---------------|-------|
| `ticonstit.EVP_Uni` | `ti_type=ti.f32` | Dtype-generic; struct types and local-Newton tolerances follow `ti_type` |
| `tifem` constitutive | `build_material_objects(..., ti_type=ti.f32)` | Production path for FE integrators |
| `tifft` constitutive | `OptimizationConfig(ti_type='f32')` | Flows to `SimData` / `FFTBackendFactory` |
| `tifft` torch device | `OptimizationConfig(torch_device='cpu')` | Validated config in the test lanes. With `ti_type='f32'`, `auto` may resolve to the torch MPS device for the FFT; that is a separate setting from the Taichi backend, which must be CPU or CUDA for tifft (§3) |
| tisolvers reduction | `reduction_mode` (`'kahan'` or `'pairwise'`) | The default is `'kahan'` in `LinearSolverBase` and `ConstrainedDamageBase`; `'pairwise'` is selectable |

### 1.1 The Reduction Mode

`reduction_mode='kahan'` is the default of the tisolvers solver constructors
(`LinearSolverBase`, `ConstrainedDamageBase`, and their subclasses: `CGPCGSolver`,
`GMRESSolver`, `BiCGSTABSolver`, `MINRESSolver`, `FISTASolver`, `PDASCGSolver`, etc.)
and of the `reduction_mode` fields in the tifem and tifft config schemas.
`'pairwise'` is selectable.

The `PhiSolverConfig.reduction_mode` field (schema default: `'kahan'`) forwards the
damage-solver reduction mode from the YAML config to the damage solver.

**What "pairwise" means here**: `LinearSolverBase._dot_pairwise` is a flat parallel
`ti.atomic_add` into a single accumulator, **not** an `O(log N · ε_f32)`
tree-reduction algorithm. Its accuracy comes from the accumulator *dtype*
(`resolve_reduce_dtype`: f64 on CPU/CUDA, f32 on Metal/Vulkan), so on CPU/CUDA the
dot is high-accuracy regardless of `reduction_mode`; the mode is load-bearing only
on Metal/Vulkan where the accumulator is f32 and summation ordering governs
accuracy. See §5.2 and §5.2.1.

**Verification**: `libs/tisolvers/tests/unit/nonlinear/test_newton_krylov.py`
(`test_newton_krylov_propagates_the_mode_to_its_inner_solver`) pins the
solver's `reduction_mode` default and that `'pairwise'` stays selectable. The ~124×
pairwise-vs-naive f32 summation margin (§5.2) is a measured numpy `float32` figure,
not a repository test. No test asserts the solver dot on CPU, because at the f64
accumulator that would prove nothing about f32 reduction ordering.

---

## 2. Established Tolerances

### 2.1 Primary tolerance: `rtol=1e-5`

The stress tensor from the f32 `EVP_Uni.constitutive_model`
(`Closest_Point_Projection`, `Cut_Plane_Visco`) matches the f64 reference at
`rtol=1e-5` across elastic, plastic, and PF-coupled loading paths:

| Field | Tolerance | Rationale |
|-------|-----------|-----------|
| Stress tensor (6-component Voigt), undamaged | `rtol=1e-5` | Primary accuracy metric; ~7 significant figures at f32 |
| Stress tensor, PF-degraded (`d_s > 0`) | `rtol=3e-5` | One additional scalar multiply (the `ws` degradation factor) introduces ~1 extra ULP; observed worst case ~2e-5 at `d_s=0.3`, GPa scale |
| Displacement (tifem FE solution) | `rtol=1e-5` | Inherits constitutive tolerance through assembly |
| Homogenized stress (tifft FFT) | `rtol=1e-5` | Same constitutive path |

### 2.2 Per-field relaxed tolerance for derived scalar invariants

Two derived scalar invariants use a documented relaxed tolerance `rtol=3e-5`:

| Invariant | Tolerance | Rationale |
|-----------|-----------|-----------|
| Von Mises stress (VM) | `rtol=3e-5` | VM = √(1.5 sᵢⱼ:sᵢⱼ); the square-root operation at GPa stress scale amplifies round-off; worst-case undamaged VM measured on the multiaxial state is ~1.1e-5 relative error (§5.1), within 3e-5 |
| Equivalent plastic strain (peeq) | `rtol=3e-5` | Accumulated via return-map scalar; similar round-off channel as VM |

These relaxed tolerances are **not** a global f32 tolerance loosening; they apply only
to the specific VM/peeq scalar outputs. The stress tensor, which is the primary field,
always uses `rtol=1e-5`.

### 2.3 Local Newton tolerances in EVP_Uni (f32)

The CPP local-Newton stopping criteria are dtype-conditional:

| Tolerance | f64 value | f32 value | Rationale |
|-----------|-----------|-----------|-----------|
| `tol_res` | `1e-6` | `1e-5` | Relative to the flow stress. The f32 residual cannot fall below about `5e-7` of it (a few f32 epsilons), so `1e-5` stays reachable. After the stop the return takes one more Newton update, so the returned stress is continuous to round-off in both precisions |
| `tol_inc` | `1e-10` | `1e-7` | Kept for the struct layout; the return map does not read it |

These are set in `EVP_Uni.constitutive_model.__init__` and validated against the
f64 reference at `rtol=1e-5` in
`libs/ticonstit/tests/integration/evp/test_evp_uni_dtype_support.py`.

---

## 3. Per-Hardware Expectations

The gains below are engineering estimates, **not** measurements. **Only the CPU
row is validated end-to-end** by the f32 test lanes (`arch=ti.cpu`, f64 reference).
The other rows carry an explicit validation status.

| Target | f32 config | Validation status | Expected gain (projected) |
|--------|------------|-------------------|---------------------------|
| **CPU (dev / CI)** | `ti_type=f32`, `torch_device='cpu'` | ✅ **Validated** at `rtol=1e-5`; the f32 lanes run here | ~1.2–1.5x (SIMD); host-dependent |
| CUDA (A6000 / RTX 5090) | `ti_type=f32`, `torch_device='cuda'` | ⚠️ **Expected, unbenchmarked** — same code path as CPU, but no GPU CI runner exercises it | about 2x end to end and half the field memory |
| Apple Metal (M-series) | `default_fp=ti.f32` | ⛔ **Experimental, f32 only.** Covered by the opt-in Metal smoke lane for tipf, tiprpo and the tisolvers Krylov/NewtonKrylov solvers. **Not supported for tifem, tifft and the ticonstit laws**: both managers raise `UnsupportedBackendError` on a Metal runtime, and the §4.4 limitation is open | f64 is unsupported on Metal, so f32 is the *required* dtype |
| Vulkan | `ti_type=f32` | ⛔ **Not validated.** No `arch=ti.vulkan`, `default_fp=ti.f32` lane exists | similar to CUDA in principle; `resolve_reduce_dtype` demotes f64 accumulators on Vulkan |

---

## 4. Known-Bad Cases

### 4.1 PF f32 Accumulation: the history `max` is benign; the energy sum is the known-bad case

**The `max(H, ψ)` history update is NOT a known-bad f32 case.** The phase-field
fracture history field `H_n = max(H_{n-1}, ψ_n)` only ever *selects* one of its two
already-rounded f32 arguments — `max` never adds them, so it cannot lose precision
through cancellation. A monotone loading ramp therefore produces essentially zero
f32-vs-f64 drift in `H`. Measured (100-step ramp, `ψ₀=0.1`, `dψ/step=0.005`):
`|H_f32 − H_f64| / H_f64 ≈ 4.0e-8` — one f32 ULP on the final value, benign.

**The genuine f32 known-bad case is the running energy/residual sum.** Quantities
integrated step-by-step as `E_{n+1} = E_n + dE_n` — accumulated driving energy,
dissipated energy, or a residual accumulator — *do* drift at f32: once the running
sum grows large, each small signed increment's low-order bits fall below the f32 ULP
of the accumulator and are lost. Measured (200 signed increments, mean +50, the
accumulator climbing to ~1e4): f32 drift `≈ 3.2e-7` vs an f64 drift of `≈ 5e-16` —
the f32 path is ~10⁹× less accurate. Oscillatory loading (load → partial unload →
reload work increments) makes the cancellation worse because increments change sign.

**Recommended mitigation** (in order of preference):

1. **Keep the accumulating quantity in f64** even when the rest of the simulation
   runs at f32. This is the lowest-cost fix: energy/residual accumulators are scalar
   (`NELM × nGP` floats), so a f64 accumulator in an otherwise f32 sim costs ≤5%
   memory overhead and eliminates the running-sum drift entirely.

2. **Periodic recompute / compensated summation**: every `N_recompute` steps,
   recompute the accumulator from a checkpoint, or use a Kahan-compensated sum, to
   stop error from accumulating over long sequences.

3. **Accept and document**: for short runs where the accumulator stays small
   relative to its increments, the `~3e-7` drift per ~200 steps is within the
   `rtol=1e-5` f32 tolerance and acceptable.

**Measurement**: the max-history ramp drift is benign (`< 1e-6`), while the running
energy-sum f32 drift is materially worse than f64 (`> 100×`) and falls in the band
`(1e-7, 1e-6)` for a 200-step accumulator. These are plain numpy float measurements;
no repository test pins them.

### 4.2 f32-only backends (Metal, Vulkan)

f64 is **not supported** on Metal or Vulkan. Any `ti_type=f64` simulation targeting
those backends will error at the Taichi kernel compile step, so f32 is the required
dtype there. In tifft, `resolve_torch_device(allow_mps=...)` and
`assert_precision_invariant` keep the torch FFT device and the Taichi precision
consistent at manager construction time.

### 4.3 MPS + f64 explicitly rejected

`OptimizationConfig` rejects `torch_device='mps'` with `ti_type='f64'` at validation
time (`_reject_mps_f64` validator). The `UnifiedSimManager` also checks before any
torch allocation. Do not attempt to combine f64 and MPS.

### 4.4 MechBase/plasticity helpers are not pure f32

Some `MechBase` helper methods and plasticity model computations
(e.g. `PlasticityModels.JohnsonCook`, `ThermalIsotropic`) may still use Python-level
`float` literals in their Taichi kernels. These silently promote to `default_fp`
(f64 in the standard runtime) rather than `ti_type`. This does not affect the constitutive stress
tensor accuracy at `rtol=1e-5` because `default_fp=f64` handles the intermediate
computation, but it does mean those paths are not "pure f32", which is one reason
the ticonstit laws, tifem and tifft are not supported on Metal (§3).

---

## 5. f32 vs f64 Deviation Data for Reference Problems

The following deviation data was recorded on CPU
(`arch=ti.cpu`, arm64 macOS). Values are `rtol = |f32 - f64| / max(|f64|, 1)`.

### 5.1 EVP stress update (CPP, Johnson-Cook steel, E=210 GPa, ν=0.3)

Measured on `arch=ti.cpu` (arm64 macOS) by the f32 test lanes. `rtol` is the
max-componentwise `|σ_f32 − σ_f64|` over the stress scale `max(VM_f64, 1)` for the
stress column; VM/peeq columns are `|x_f32 − x_f64| / max(|x_f64|, 1)`. These are
four of the loading states exercised in
`libs/ticonstit/tests/integration/evp/test_evp_uni_dtype_support.py`
(`test_f32_update_tracks_f64_reference`):

| Case | stress rtol | VM rtol | peeq rtol |
|------|-------------|---------|-----------|
| elastic sub-yield | ~1.2e-8 | 0 (exact) | 0 (exact) |
| plastic uniaxial (σ₀=900 MPa) | ~1.3e-6 | ~1.9e-6 | ~3e-9 |
| multiaxial shear+normal | ~4.7e-6 | ~1.1e-5 | ~1.9e-8 |
| PF-coupled (d_s=0.3) | ~5.1e-5 | ~7.7e-5 | ~8.1e-8 |

**Worst-case undamaged scalar**: VM on the multiaxial state, ~1.1e-5 → within
`rtol_scalar=3e-5`. The PF-coupled (`d_s=0.3`) case is the worst overall: stress
~5.1e-5 and VM ~7.7e-5 on a pure-relative metric; the lane asserts these with
`np.testing.assert_allclose(rtol, atol=rtol*scale)` at the documented per-field
PF tolerances (stress 3e-5, VM 1e-4), which the combined rtol+atol envelope
satisfies. There is no "unload from plastic state" case — the lanes do not run one.

### 5.2 f32 summation ordering: pairwise (tree) vs naive sequential

`_dot_pairwise` itself is a flat `ti.atomic_add` into a single accumulator; its
accuracy comes from the **accumulator dtype**, not from any tree-reduction
algorithm (see §1.1 and §5.2.1 below). To measure the actual numerical *principle*
that pairwise/tree ordering wins **at f32**, a plain NumPy measurement (no
repository test pins it) sums an
N=1,000,000 array of `float32` squared values (~1.0 ± perturbation) three ways:

| Method | f32 accumulator? | relative error vs f64 reference |
|--------|------------------|---------------------------------|
| naive sequential (`float32` running sum) | yes | ~8.8e-7 (measured) |
| pairwise/tree (`numpy float32 .sum()`) | yes | ~7.1e-9 (measured) |

Pairwise beats naive by ~**124×** on this host.

#### 5.2.1 What `_dot_pairwise` actually does

`LinearSolverBase._dot_pairwise` is **not** an `O(log N · ε_f32)` tree reduction.
It is a flat parallel `ti.atomic_add` of each element product into one accumulator
`out[None]` whose dtype is `resolve_reduce_dtype(self.dtype)`:

- on **CPU/CUDA** the accumulator is **f64** → the dot is high-accuracy (~1e-9)
  regardless of `reduction_mode`, so on those backends the *mode* does not change
  accuracy;
- on **Metal/Vulkan** the accumulator demotes to **f32** (no SPIR-V f64) → there the
  reduction becomes round-off sensitive. Note `_dot_pairwise` is itself a flat,
  order-*nondeterministic* `ti.atomic_add` (not a deterministic tree), so it does not
  deliver the exact pairwise ordering the numpy demo above measures; the practical
  benefit on f32 GPU backends is bounded and `reduction_mode` is a coarse knob rather
  than a guarantee, not a precision contract.

A CPU host therefore cannot exercise the f32-accumulator ordering through the
solver; the table above measures the principle directly.

### 5.3 PF f32 accumulation: max-history (benign) vs energy-sum (known-bad)

Measured with plain NumPy float32 (no repository test pins it):

| Pattern | f32 drift vs f64 | classification |
|---------|------------------|----------------|
| `H_n = max(H_{n-1}, ψ_n)`, 100-step monotone ramp | ~4.0e-8 | **benign** — `max()` selects, never sums, so it cannot cancel |
| running energy sum `E_{n+1}=E_n+dE_n`, 200 signed steps | ~3.2e-7 (f64: ~5e-16) | **known-bad** — addends fall below the f32 ULP of the growing accumulator |

The max-based history update is benign at f32. The genuine f32 known-bad case is the
**running driving-energy/residual sum**, whose f32 drift is ~10⁹× the f64 drift; its
mitigation is an f64 accumulator (see §4.1).

# MaterialDomainManager — User Guide

`apps/tifft/src/tifft/domains/material_domain_manager.py`

---

## 1. Architecture overview

The construction chain for every tifft simulation runs through five objects in
a fixed order: the YAML config is loaded into a `SimConfig`, which feeds
`MaterialFactory` (produces constitutive-model objects) and supplies the
`material_configs` list that `MaterialDomainManager` consumes. The domain
manager partitions the voxel lattice by material id, builds per-material
parameter fields, and emits compact DOF maps that `SimData` needs to allocate
partial-DOF fields (damage, History, peeq, …). Finally, `SimManager` wraps
`SimData` and runs the Newton solve. The bridge object — `SimDataBridge` —
orchestrates the entire chain, enforcing the exact construction order required
by Taichi's per-`ti.init` global SNode tree.

```
YAML config
    │
    ├─► MaterialFactory ──────────────────────────────► constitutive models
    │                                                     (dict[int, model])
    ├─► MicrostructureFactory ───────────────────────► phases: (nx, ny, nz) int32
    │
    ▼
MaterialDomainManager(phases, material_configs)
    │  allocates per-material parameter fields (K, mu, Gc, lc, …)
    │  + mat_id_ti / phys_id_ti (full-lattice)
    │
    ├─► build_domains()          one VoxelDomain per unique mat_id
    ├─► build_pff_dof_map()      compact DOF map for PFF voxels
    └─► build_plastic_dof_map()  compact DOF map for plastic voxels
    │
    ▼
SimData(domain_manager, materials, GOps, …)
    │  allocates full-lattice fields (stress, strain, b_mech, b_pf, Ap_pf, …)
    │  + partial-DOF fields (damage, History, peeq, El_Temp, d_s, d_t)
    │
    ▼
SimManager(sim_data, solver, tol_newton, max_newton)
    │  allocates _correction on a dedicated FieldsBuilder
    │
    ▼  (bridge-owned fields allocated last, after SimManager is sealed)
SimDataBridge exposes:
    loading_fn / mech_step / field_provider
    pff_state_provider / pff_operator_builder / pff_rhs_builder
```

`SimDataBridge` is the single object that constructs all four collaborators in
sequence and raises `RuntimeError` if any step is attempted out of order.
See `apps/tifft/src/tifft/Sim_managers/wiring/sim_data_bridge.py` for the
implementation; section 4 of this document describes the lifecycle contract.

---

## 2. Bit-flag table

The `PHYS_*` constants are copied verbatim from
the `DomainManager.PHYS_*` class constants in
`apps/tifem/src/tifem/Mesh/DomainManager.py`. The exact
hexadecimal values are part of the public contract: kernels and downstream
code encode these values as integer literals, so renumbering them would
silently break callers.

| Constant | Hex value | Meaning |
|---|---|---|
| `PHYS_ELASTIC` | `0x01` | Material has an elastic constitutive response (always set). |
| `PHYS_PLASTIC` | `0x02` | Material has a history-dependent plastic law: set when the material has a `Plastic` block or its `type` is `LogStrainHill`. It allocates the per-voxel plastic history. |
| `PHYS_EOS` | `0x04` | Material has an equation-of-state response. Never set by tifft. |
| `PHYS_SPALL` | `0x08` | Material has spall-mode phase-field fracture (`pf_type in {"spall", "coupled"}`). Drives ψ from volumetric tensile energy. |
| `PHYS_ASB` | `0x10` | Material has adiabatic-shear-band phase-field fracture (`pf_type in {"asb", "coupled"}`). Drives ψ from deviatoric stress energy. |
| `PHYS_PFF` | `0x20` | Material has any phase-field fracture model. Set whenever `MaterialConfig.PF_model` is not `None`. |

**Canonical source:** `apps/tifem/src/tifem/Mesh/DomainManager.py` (`DomainManager.PHYS_*`).

The constants are re-exported on the class for ergonomic use by callers that
already hold a manager reference (`mgr.PHYS_PFF`, etc.) and are also available
as module-level symbols for kernel code that cannot hold an object reference.

---

## 3. `VoxelDomain` field reference

```python
@dataclass(frozen=True)
class VoxelDomain:
    domain_id: int
    mat_id:    int
    phys_flags: int
    n_voxels:  int
    voxel_indices: ti.Field      # ti.field(i32, shape=(n_voxels,))
    pf_assembly: Literal["hom", "het", "none"] = "none"
```

| Attribute | Type | Meaning |
|---|---|---|
| `domain_id` | `int` | Zero-based sequential index, ascending `mat_id` order. Stable across calls to `build_domains()` on the same phase array. |
| `mat_id` | `int` | Material identifier — matches `MaterialConfig.id` and the integer values in the phase array. Indexes `K_by_mat`, `mu_by_mat`, `Gc_by_mat`, etc. |
| `phys_flags` | `int` | Bitmask of `PHYS_*` constants for this material. Test membership with `(domain.phys_flags & PHYS_PFF) != 0`. |
| `n_voxels` | `int` | Number of lattice voxels assigned to this domain. |
| `voxel_indices` | `ti.Field` | `ti.field(i32, shape=(n_voxels,))` of flat C-order lattice indices: `flat_idx = i * ny * nz + j * nz + k`. Allocated on a dedicated `ti.FieldsBuilder` per domain. Pass as `ti.template()` to a kernel — Taichi JIT-specialises one kernel version per distinct field. |
| `pf_assembly` | `Literal["hom", "het", "none"]` | Phase-field assembly hint (see below). |

### `pf_assembly` — how `build_domains()` chooses it

`build_domains()` inspects all PFF-flagged materials (those with
`PHYS_PFF` set) and applies a single tag to all of them:

- **`"hom"`** — all PFF materials share the same `(Gc, lc)` pair. The
  homogeneous PF LHS assembler (`SimData.PF_LHS_Hom`, which calls
  `Make_LHS_pf`) handles this case with a single scalar
  `k0 = (2 * Gc * lc) / c_alpha` (gradient energy coefficient; the factor
  of 2 matches `SimData.py:1338` and `tifem/_pf_base.py:69`).
- **`"het"`** — at least one PFF material differs in `Gc` or `lc`. The
  heterogeneous assembler (`SimData.PF_LHS_Het`, which calls
  `Make_LHS_pf_Het`) reads per-voxel `(Gc, lc)` via the domain manager fields.
- **`"none"`** — the material has no `PF_model`; it is not involved in PF assembly.

Because the tag is a property of the entire PFF set (not of individual
materials), all PFF domains in a single `MaterialDomainManager` instance
carry the same `pf_assembly` value (`"hom"` or `"het"`). Non-PFF domains
always get `"none"`.

### Phase-field parameter upload

Pure phases support the existing `xi = 1` family and Wu PF-CZM with `xi = 2`.
The schema rejects `xi = 0` and arbitrary intermediate values. For every PFF
material, `MaterialDomainManager` sends the user-facing PF block through
`ticonstit.PFF.normalize_pf_params`, uploads the normalized `a1/a2/a3`, and
obtains `c_alpha = 4 * ∫₀¹ √α(d) dd` from
`ticonstit.PFF.UniPF_Frac.compute_c_alpha`'s host-side quadrature. A positive
`c_alpha` explicitly supplied by an advanced canonical deck is preserved.

`model: wu_pfczm` requires `ft`; ticonstit combines it with the phase's scalar
Young's modulus, `Gc`, and `ell` to perform the cohesive calibration. Isotropic
`{E, nu}` and `{K, G}` elastic blocks provide that modulus. An anisotropic
`C_voigt` block has no unique scalar `E`, so Wu PF-CZM on such a pure phase is
rejected rather than calibrated from an implicit projection.

Composite-boxel PF chooses its family independently of the pure voxels
(`composite_boxel.pf.model`): the canonical `xi = 1` interface surface,
`wu_pfczm` (which takes the calibration modulus `E` explicitly on the deck
because a homogenized anisotropic stiffness defines no per-phase scalar `E`),
or `smeared_cohesive`. The last one uses the ticonstit mixed-mode
cohesive law as the *interface* degradation of each composite **pair** boxel:
the runtime slots are stamped with the Wu-shaped reference argpack (exactly
`wu_pfczm` at `ft = sigma_n`, which is what multiphase junctions run), while
every pair domain additionally carries a `CompositeCohesiveDomainData` record
— per-boxel interface area density `eta_Gamma` (from the per-axis grid
spacing), penalty stiffnesses `K_n`/`K_s`, the transactional mode-mix history
`B_hist`/`H_env` (committed + trial), the frozen contact switch, and the
derived per-boxel PF coefficients `gc_scale`/`a1` that the `*_local` PF kernels
read. Its mechanics is the closed-form series condensation
`C_box(phi, contact)` instead of `g(phi) C_eff`. The family requires the
`"het"` PF assembly (a per-boxel gradient coefficient cannot ride the
homogeneous `k0 |q|^2` path) and is fenced from the anisotropic-`ell` ratio.

A **pure** PFF domain can carry the same family as a fixed fiber-parallel
crack plane inside the material (ADR §7, yarn transverse cracking): a
`YarnCohesiveDomainData` record, attached by
`tifft.domains.yarn_cohesive_fields.attach_yarn_cohesive_fields` when the
material's `PF_model.params.yarn_cohesive` block is set. It holds only the
transactional history, the contact switch and the per-voxel `gc_scale`/`a1`;
the plane itself is NOT stored per voxel. The kernels make one call,
`plane_at(I)`, which returns `(n, eta, A_L, K_n, K_s)` from the providers
`normal_at(I)` / `eta_at(I)` and a compile-time switch `normal_varies`: with a
fixed normal (default) the plane's operators are per-material constants baked
once on the device through those providers (two stiffness contractions per
voxel, the composite family's cost); with `normal_varies=True` (curved weaves)
they are rebuilt per voxel from the bound law's `apply_C`. The two branches
are bit-identical. Either way the stiffness stays the exact (anisotropic) `C`
off the plane. `eta_Gamma = 1/crack_spacing` is a
per-domain modeling constant (default: one plane per voxel across the voxel
extent along the normal). `SimData._pf_cohesive_for` serves either record to
the phase-field seams; the mechanics and History seams stay family-specific.

---

## 4. FieldsBuilder lifecycle

Taichi's SNode tree is per-`ti.init` global. Allocating a field on a
`ti.FieldsBuilder` that has already been finalized, or finalizing builders
out of order, causes either a silent stale-field read or a runtime SNode-tree
corruption that is extremely hard to diagnose. `SimDataBridge.__init__`
enforces the following four-step ordering and raises `RuntimeError` if any
step is reached before its predecessor completes.

```
Step 1  MaterialDomainManager.__init__()
        ├─ per-mat parameter fields (K_by_mat, mu_by_mat, Gc_by_mat, …)
        ├─ mat_id_ti, phys_id_ti  (full-lattice)
        └─ build_domains()        per-domain voxel_indices fields,
                                  one dedicated FieldsBuilder per domain

Step 2  MaterialDomainManager.build_pff_dof_map()
        MaterialDomainManager.build_plastic_dof_map()
        └─ compact voxel_to_dof lookup fields, one builder each

Step 3  SimData.__init__(domain_manager=dm, …)
        ├─ full-lattice fields: stress, strain, b_mech, b_pf, Ap_pf,
        │                        Xis, Xis_imag
        ├─ partial-DOF fields:  damage, History, peeq, El_Temp, d_s, d_t
        └─ dedicated FieldsBuilder; finalized before returning

Step 4  SimManager.__init__(sim_data, …)
        └─ _correction on its own dedicated FieldsBuilder; finalized
           before returning  ← verified via _correction_snode attribute

Post-4  SimDataBridge._build_bridge_fields()
        └─ damage_full, damage_prev_full, damage_prev
           on a bridge-owned FieldsBuilder; allocated after step 4
           so the SimManager SNode tree is sealed first
```

**Rationale for the ordering:**

- Steps 1 and 2 must precede step 3 because `SimData.__init__` reads the
  domain manager's DOF maps to determine partial-field sizes.
- Step 3 must precede step 4 because `SimManager` takes a fully-initialized
  `SimData` instance. Constructing `SimManager` while `SimData` fields are
  still on an unfinalised builder would corrupt the SNode tree.
- The bridge-owned fields are allocated after step 4 so the `_correction`
  SNode tree is sealed before any further `FieldsBuilder.finalize()` calls
  (Taichi rejects new fields on a builder whose SNode subtree is already
  referenced by a finalized tree).

The defensive `_stepN_done` flags in `SimDataBridge.__init__` turn ordering
violations into a `RuntimeError` at construction time rather than a silent
stale-field read inside a kernel — catching regressions at the earliest
possible moment.

---

## 5. Performance breakeven

**Rule of thumb.** Per-domain dispatch is cheap when:

```
n_domains × kernel_launch_cost  <<  kernel_body_cost
```

A Taichi CUDA kernel launch costs approximately 10 µs. A full-lattice FFT at
64³ takes tens of µs (order of O(N log N) flops). The regime where per-domain
dispatch is cost-free is therefore:

```
n_domains × 10 µs  <<  FFT body time (~50–100 µs at 64³)
```

**Worked example — 64³ grid (262 144 voxels):**

| Materials | Voxels/domain | Launch overhead | Verdict |
|---|---|---|---|
| 2 | ~131 000 | 2 × 10 µs = 20 µs | Negligible (≈20–40 % of FFT cost at most) |
| 4 | ~65 500 | 4 × 10 µs = 40 µs | Still acceptable; within FFT body cost |
| 32 | ~8 000 | 32 × 10 µs = 320 µs | Likely at or past breakeven — profile before using |

At 32 materials on a 64³ grid the per-domain launch overhead approaches or
exceeds the FFT body time. For such microstructures, consider merging materials
with identical physics flags into a single domain (the bit-flag partitioning
already merges by `mat_id`, not by `phys_flags`, so this would require an
explicit grouping step at the Python layer).

**Note on tiny grids.** Test grids (4³ or 8³) intentionally pay launch
overhead — they exist to assert correctness, not throughput. The per-domain
kernel infrastructure is correct and deterministic regardless of grid size;
the breakeven concern only applies to production workloads: per-domain
kernel launch overhead can exceed the savings.

---

## 6. Adding a new physics flag (e.g. `PHYS_THERMAL`)

The bitmask design is open for extension. Adding a new flag requires changes
in exactly six places; existing `PHYS_PFF` filtering is unaffected because
the bitmask is a partition (each bit is independent).

1. **Add the bit constant** in
   `apps/tifft/src/tifft/domains/material_domain_manager.py`, after the
   existing `PHYS_PFF = 0x20`:

   ```python
   PHYS_THERMAL = 0x40   # next available bit after PHYS_PFF
   ```

   Also add the class-level re-export in `MaterialDomainManager`:

   ```python
   PHYS_THERMAL = PHYS_THERMAL
   ```

2. **Update `_compute_phys_bitmask`** to set the bit when the material
   config declares a thermal model:

   ```python
   if mat.thermal is not None:
       flags |= PHYS_THERMAL
   ```

3. **Add per-material parameter fields** for any thermal constants you need
   per voxel (e.g. conductivity `k` and heat capacity `cp`), mirroring the
   pattern for `Gc_by_mat` / `lc_by_mat`:

   ```python
   self.k_by_mat  = ti.field(ti_type, shape=(n_materials,))
   self.cp_by_mat = ti.field(ti_type, shape=(n_materials,))
   ```

   Populate them in the `__init__` loop that already fills `Gc_by_mat`.

4. **Filter domains by the new bitmask** in any new thermal dispatch loop,
   mirroring the PFF dispatch pattern in `SimDataBridge.update_history_for_domain`:

   ```python
   for domain in dm.domains:
       if not (domain.phys_flags & PHYS_THERMAL):
           continue
       k  = float(dm.k_by_mat[domain.mat_id])
       cp = float(dm.cp_by_mat[domain.mat_id])
       self._update_temperature_domain(domain.voxel_indices, k, cp, sd)
   ```

5. **Add a test** in
   `apps/tifft/tests/unit/domains/test_material_domain_manager.py` that asserts:
   - `PHYS_THERMAL` is set on domains whose `MaterialConfig.thermal` is
     non-None.
   - `PHYS_PFF` dispatch is unchanged (regression check).

6. **No changes to existing dispatch.** The PFF kernel loop gates on
   `domain.phys_flags & PHYS_PFF`; adding `PHYS_THERMAL` to the bitmask of
   a material that also has `PF_model` will set both bits, and both dispatch
   loops will fire independently as expected.

---

## 7. Cross-references

| Reference | Purpose |
|---|---|
| `apps/tifem/src/tifem/Mesh/DomainManager.py` | Canonical FEM analogue. The `PHYS_*` constants of `DomainManager` are the source of truth; the contiguous-range partition pattern (`start`, `end`) is the tifem equivalent of `voxel_indices`. |
| `apps/tifem/src/tifem/Sim_managers/allocation/mat_phys_id_builder.py` | Source of the `_compute_phys_bitmask` pattern adapted into `tifft/domains/material_domain_manager.py`. |
| `apps/tifem/src/tifem/FE_integrators/_pf_base.py` | Per-domain PF residual loop pattern (FEM side). The tifft analogue is `SimData.Make_LHS_pf` / `Make_LHS_pf_Het` dispatched through `pff_operator_builder`. |
| `apps/tifem/src/tifem/Sim_managers/factories/component_factory.py` | Per-material parameter field pattern (FEM side). The tifft analogue is the `K_by_mat`, `mu_by_mat`, `Gc_by_mat`, … fields built in `MaterialDomainManager.__init__`. |
| `apps/tifft/src/tifft/Sim_managers/wiring/sim_data_bridge.py` | The bridge that orchestrates the four-step FieldsBuilder lifecycle and exposes the callable surface the strategies use. |
| `apps/tifft/docs/PROVIDERS.md` | Override-path contract for research extensions; subclassing / delegation pattern for `SimDataBridge`. |

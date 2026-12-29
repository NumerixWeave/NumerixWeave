# DomainManager Usage Guide

> **Design Rationale:** For implementation details, design principles, and performance expectations, see [DomainManager_README.md](DomainManager_README.md)

## Overview

The `DomainManager` class manages element partitioning, permutation, and DOF mapping for finite element assembly when physics varies across the mesh. It eliminates runtime branching in GPU kernels by pre-partitioning elements into domains with uniform properties.

## Key Concepts

### 1. Element Domains

A **domain** is a contiguous range of elements with uniform:
- Element type (e.g., HEX8, TET10)
- Material ID
- Physics flags (e.g., plastic, EOS, spall)

### 2. Element Permutation

When enabled, permutation groups elements by key during initialization:
- Original indexing: User's input mesh order
- Permuted indexing: Internal solver order (by domain)
- **Nodes are NEVER renumbered** - connectivity always uses global node IDs

With permutation disabled, domains follow maximal contiguous runs of equal keys in the
original mesh. Morton sorting is disabled in this mode.

### 3. Compact DOF Maps

When a field doesn't exist everywhere (e.g., phase-field φ only in spall regions):
- Build a compact node→DOF map
- Precompute element-local DOF connectivity
- Avoid wasted memory allocation

### 4. Morton Sorting

Within each domain, elements can be sorted by **Morton (Z-order) keys** computed from element centroids to improve cache locality during assembly.

---

## Basic Usage Workflow

### Step 1: Prepare Element Metadata

```python
import numpy as np
from tifem.Mesh.DomainManager import DomainManager

# Per-type connectivity (supports mixed meshes: hex8+hex20, tet4+tet10)
# Each key is an integer etype_id, each value is (n_elems_of_type, nverts_of_type)
conn_per_type = mesh.get_connectivity_per_type()  # {0: (100, 8), 1: (50, 10)}

# Element metadata (all arrays length NELM)
etype_id = mesh.get_etype_id_array()    # (NELM,) - element type per element
mat_id = np.zeros(NELM, dtype=np.int32) # (NELM,) - material per element
phys_id = np.zeros(NELM, dtype=np.int32)# (NELM,) - physics bitmask

# Optional: centroids for Morton sorting
centroids = mesh.compute_centroids()    # (NELM, 3)
```

### Step 2: Define Physics Flags

```python
# Define physics flags as bitmasks
PHYS_ELASTIC = 0x01
PHYS_PLASTIC = 0x02
PHYS_EOS = 0x04
PHYS_SPALL = 0x08
PHYS_ASB = 0x10
PHYS_PFF = 0x20  # Phase-field fracture

# Assign to elements
phys_id = np.full(NELM, PHYS_ELASTIC, dtype=np.int32)
phys_id[plastic_region] |= PHYS_PLASTIC
phys_id[spall_region] |= PHYS_SPALL | PHYS_PFF
phys_id[eos_region] |= PHYS_EOS
```

### Step 3: Create DomainManager

```python
dm = DomainManager(
    conn_per_type=conn_per_type,
    etype_id=etype_id,
    mat_id=mat_id,
    phys_id=phys_id,
    centroids=centroids,
    enable_permutation=True,      # Permute elements by domain
    enable_morton_sort=True,      # Sort within domains for locality
    morton_bits=16,               # Bits per dimension (16 = 65536 grid)
    min_domain_size=256,          # Warn if domain < 256 elements
    nnodes=mesh.Nnodes
)

# Or use the one-call bridge from MeshClass_base:
# dm = mesh.build_domain_manager(mat_id, phys_id)
```

### Step 4: Build Domains and Permutation

```python
dm.build_domains()

# Inspect results
dm.print_summary()
```

Output:
```
DomainManager: Building domains and element permutation...
  Applying Morton (Z-order) sort within domains...
  Domain permutation complete. 8 domains.
    Domain 0: etype=0, mat=0, phys=0x01, range=[     0,   1000), nelem=  1000
    Domain 1: etype=0, mat=1, phys=0x03, range=[  1000,   3000), nelem=  2000
    ...
```

### Step 5: Apply Permutation to Element Data

```python
# Permute any element-indexed arrays
vol0_perm = dm.permute_element_array(vol0_orig)               # (NELM,)
stress_perm = dm.permute_element_gp_array(stress_orig)        # (NELM, nGP, 6)

# Upload per-domain connectivity to Taichi
import taichi as ti

for domain in dm.domains:
    conn = dm.get_domain_conn(domain.did)  # (nelem, nverts_for_this_type)
    ICON = ti.field(ti.i32, shape=conn.shape)
    dm.upload_domain_conn_ti(domain.did, ICON)

Vol0 = ti.field(ti.f32, shape=NELM)
dm.upload_element_array_ti(Vol0, vol0_perm)
```

### Step 6: Build Compact DOF Maps for Partial Fields

```python
# Phase-field φ only exists in spall domains
dofmap_phi = dm.build_dof_map(
    field_name='phi',
    domain_predicate=lambda d: d.has_physics(PHYS_PFF),
    create_ti_fields=True
)

print(f"Phase-field: {dofmap_phi.ndof} DOFs / {dm.Nnodes} nodes")

# Access maps
phi_nodes = dofmap_phi.nodes                    # (Ndof,) active node IDs
phi_node2dof = dofmap_phi.node2dof              # (Nnodes,) node→DOF (-1 if inactive)
phi_conn_dof = dofmap_phi.conn_dof_per_domain   # dict[did -> (nelem, nverts)] element→DOF

# Taichi fields (if create_ti_fields=True and there are active DOFs)
phi_node2dof_ti = dofmap_phi.node2dof_ti
phi_conn_ti = dofmap_phi.conn_dof_ti_per_domain  # dict[did -> ti.Field]
```

A selection with no active DOFs returns an empty host map with all node indices
marked inactive. The Taichi maps are omitted.

### Step 7: Schedule Kernels by Domain

```python
# Python-level domain dispatch (NO branching in kernels)
for domain in dm.domains:
    # Mechanical assembly (all domains)
    assemble_mechanical(domain.start, domain.end, ICON, Vol0, Stress)

    # Constitutive update (domain-specific)
    if domain.has_physics(PHYS_PLASTIC):
        update_plasticity(domain.start, domain.end, mat_id=domain.mat)

    if domain.has_physics(PHYS_EOS):
        update_eos(domain.start, domain.end, mat_id=domain.mat)

    if domain.has_physics(PHYS_PFF):
        update_phase_field(domain.start, domain.end, phi_conn_ti, phi)
```

### Step 8: Map Results Back to Original Ordering (Output)

```python
# After simulation, map results back to original element ordering
damage_perm = get_damage_from_solver()          # (NELM,)
damage_orig = dm.map_element_perm_to_orig(damage_perm)

# Export to VTK/ParaView
mesh.write_vtk("output.vtk", element_data={'damage': damage_orig})
```

### Step 9: Validate (Optional, Recommended)

```python
# Run validation checks
dm.validate_all()
```

---

## Advanced Usage

### Custom Physics Predicates

```python
# Complex predicate: plastic AND high-rate
dofmap_asb = dm.build_dof_map(
    'asb_temperature',
    lambda d: d.has_physics(PHYS_PLASTIC) and d.has_physics(PHYS_ASB)
)

# Multiple materials
dofmap_steel = dm.build_dof_map(
    'steel_only',
    lambda d: d.mat in [MAT_STEEL_A, MAT_STEEL_B]
)
```

### Querying Domains

```python
# Get every domain matching the exact key, including repeated runs
domains = dm.get_domains_by_key(etype=0, mat=1, phys=0x03)

# Get all domains with a physics flag
plastic_domains = dm.get_domains_with_physics(PHYS_PLASTIC)

for d in plastic_domains:
    print(f"Plastic domain {d.did}: {d.nelem} elements")
```

`get_domain_by_key` returns the unique match or `None` for an absent key.
It raises `ValueError` if the key has multiple domains.

### Element Sets in Permuted Space

```python
# Convert external element set to permuted space
boundary_elems_orig = get_boundary_elements()   # User's original indexing
boundary_elems_perm = dm.orig2perm[boundary_elems_orig]

# Apply BC in permuted space
apply_bc_kernel(boundary_elems_perm)
```

### Accessing Individual Elements

```python
# Get all elements in a domain
perm2orig, orig2perm = dm.get_perm_maps()

# Domain 5 elements (permuted space)
elems_perm = dm.get_elements_of_domain(did=5, space='perm')

# Domain 5 elements (original space)
elems_orig = dm.get_elements_of_domain(did=5, space='orig')
```

---

## Taichi Kernel Examples

### Assembly with Universal DOFs (Mechanical)

```python
@ti.kernel
def assemble_mechanical(start: ti.i32, end: ti.i32,
                        ICON: ti.template(), Force: ti.template()):
    """Mechanical assembly over a domain range"""
    for e in range(start, end):
        for gp in range(nGP):
            # ... compute stress, B-matrix, etc.

            for a in range(nverts):
                node_id = ICON[e, a]
                Force[node_id] += f_local[a]  # Atomic add
```

### Assembly with Compact DOFs (Phase-field)

```python
@ti.kernel
def assemble_phase_field(start: ti.i32, end: ti.i32,
                         phi_conn: ti.template(), R_phi: ti.template()):
    """Phase-field assembly using compact DOF map"""
    for e in range(start, end):
        for gp in range(nGP):
            # ... compute phase-field residual contribution

            for a in range(nverts):
                dof_idx = phi_conn[e, a]

                if dof_idx >= 0:  # Active DOF
                    R_phi[dof_idx] += r_local[a]  # Atomic add
```

### Domain-Specific Constitutive Update

```python
# Python scheduling
for domain in dm.domains:
    if domain.has_physics(PHYS_PLASTIC):
        if domain.mat == MAT_J2_PLASTIC:
            update_j2_plasticity(domain.start, domain.end)
        elif domain.mat == MAT_DRUCKER_PRAGER:
            update_drucker_prager(domain.start, domain.end)

@ti.kernel
def update_j2_plasticity(start: ti.i32, end: ti.i32):
    """J2 plasticity update - no branching inside kernel"""
    for e in range(start, end):
        for gp in range(nGP):
            # Pure J2 update, no material ID checks
            # ...
```

---

## Performance Considerations

### 1. Domain Granularity

**Problem**: Too many tiny domains cause kernel launch overhead.

**Solution**:
```python
dm = DomainManager(..., min_domain_size=256)
# Warns if domains < 256 elements
```

If necessary, merge domains manually or use element lists for micro-domains.

### 2. Morton Sorting

The sorted order reaches the compact thermal and phase-field storage and the sparse
assembly. The other element loops of TiFEM run in the order of the mesh file.

**When to enable**:
- Large domains (> 1000 elements)
- Memory bandwidth-limited kernels (assembly)
- Random element access patterns

**When to disable**:
- Small domains (overhead > benefit)
- Already spatially coherent meshes
- Compute-bound kernels (constitutive updates)

```python
dm = DomainManager(..., enable_morton_sort=True)  # Default: True if centroids provided
```

### 3. Compact vs Full DOF Maps

**Compact** (default):
- Memory efficient: O(active_nodes)
- Requires bounds check: `if dof_idx >= 0`
- Best for sparse fields (< 50% coverage)

**Full** (future hook):
- Memory wasteful: O(all_nodes)
- No bounds check needed
- Best for dense fields (> 80% coverage)

### 4. Hot/Cold Field Allocation

**Hot fields** (allocated globally):
```python
# All elements have these
Stress = ti.Vector.field(6, ti.f32, shape=(NELM, nGP))
Strain = ti.Vector.field(6, ti.f32, shape=(NELM, nGP))
```

**Cold fields** (allocated per-domain):
```python
# Only plastic domains need these
for domain in dm.get_domains_with_physics(PHYS_PLASTIC):
    nelem_local = domain.nelem
    PEEQ_local = ti.field(ti.f32, shape=(nelem_local, nGP))
    # Map: local_e = e_perm - domain.start
```

---

## Integration with Existing TiFEM Code

### Mesh Class Integration

```python
# In Mesh_base.py
from tifem.Mesh.DomainManager import DomainManager

class MeshClass_base:
    def __init__(self, ...):
        # ... existing code ...
        self.domain_manager = None

    def build_domain_manager(self, mat_id_array, phys_id_array, **kwargs):
        """Build DomainManager for this mesh"""
        self.domain_manager = DomainManager(
            conn_per_type=self.get_connectivity_per_type(),
            etype_id=self.get_etype_id_array(),
            mat_id=mat_id_array,
            phys_id=phys_id_array,
            centroids=self.compute_centroids(),
            nnodes=self.Nnodes,
            **kwargs,
        )
        self.domain_manager.build_domains()
        self.domain_manager.validate_all()
        return self.domain_manager
```

### Simulation Manager Integration

```python
# In Sim_EVP_PFF.py
class Sim_EVP_PFF:
    def __init__(self, mesh, ...):
        # Build DomainManager
        mat_id = self.assign_material_ids()
        phys_id = self.assign_physics_flags()
        self.dm = mesh.build_domain_manager(mat_id, phys_id)

        # Upload per-domain connectivity to Taichi
        self.ICON = {}
        for domain in self.dm.domains:
            conn = self.dm.get_domain_conn(domain.did)
            self.ICON[domain.did] = ti.field(ti.i32, shape=conn.shape)
            self.dm.upload_domain_conn_ti(domain.did, self.ICON[domain.did])

        # Build phase-field DOF map
        self.phi_dofmap = self.dm.build_dof_map(
            'phi',
            lambda d: d.has_physics(DomainManager.PHYS_PFF),
            create_ti_fields=True
        )

        # Allocate phase-field (compact)
        self.Phi = ti.field(ti.f32, shape=self.phi_dofmap.ndof)

    def assign_physics_flags(self):
        """Assign physics bitmask to each element"""
        phys_id = np.full(self.mesh.NELM, DomainManager.PHYS_ELASTIC, dtype=np.int32)

        # Example: plastic in high-stress region
        phys_id[stress_region] |= DomainManager.PHYS_PLASTIC

        # Example: phase-field in spall region
        phys_id[spall_region] |= DomainManager.PHYS_PFF

        return phys_id
```

---

## Checklist for New Users

### Build-time Setup
- [ ] Define physics flags as bitmasks
- [ ] Assign `etype_id`, `mat_id`, `phys_id` to all elements
- [ ] Create `DomainManager` instance
- [ ] Call `build_domains()`
- [ ] Verify domain count and sizes with `print_summary()`
- [ ] Apply permutation to all element-indexed arrays
- [ ] Build compact DOF maps for partial fields
- [ ] Run `validate_all()` to check consistency

### Runtime Usage
- [ ] Schedule kernels by domain (no in-kernel physics branching)
- [ ] Use `conn_perm` for mechanical assembly
- [ ] Use `conn_dof` for partial-field assembly
- [ ] Convert external element sets to permuted space if needed

### Output/Debugging
- [ ] Map element results back to original ordering for export
- [ ] Use `get_elements_of_domain(..., space='orig')` for visualization
- [ ] Verify permuted and original results match after mapping

---

## Common Pitfalls

### 1. Mixing Original and Permuted Indexing

**Problem**:
```python
# WRONG: Using original connectivity with permuted fields
for e_orig in range(NELM):
    node = conn_orig[e_orig, 0]
    stress = Stress_perm[e_orig, 0]  # Mismatch!
```

**Solution**:
```python
# RIGHT: Use per-domain connectivity
for domain in dm.domains:
    conn = dm.get_domain_conn(domain.did)
    for e_local in range(domain.nelem):
        node = conn[e_local, 0]
        stress = Stress_perm[domain.start + e_local, 0]
```

### 2. Forgetting to Permute Element Arrays

**Problem**:
```python
Vol0_ti.from_numpy(vol0_orig)  # WRONG: not permuted
```

**Solution**:
```python
vol0_perm = dm.permute_element_array(vol0_orig)
Vol0_ti.from_numpy(vol0_perm)  # Correct
```

### 3. Not Mapping Output Back to Original

**Problem**:
```python
mesh.write_vtk("output.vtk", element_data={'stress': stress_perm})  # Wrong order!
```

**Solution**:
```python
stress_orig = dm.map_element_perm_to_orig(stress_perm)
mesh.write_vtk("output.vtk", element_data={'stress': stress_orig})
```

### 4. Runtime Physics Branching in Kernels

**Problem**:
```python
@ti.kernel
def update_all():
    for e in range(NELM):
        if phys_id[e] & PHYS_PLASTIC:  # BAD: branching
            # plastic update
        if phys_id[e] & PHYS_EOS:      # BAD: branching
            # EOS update
```

**Solution**:
```python
# GOOD: Python-level dispatch
for domain in dm.domains:
    if domain.has_physics(PHYS_PLASTIC):
        update_plasticity_kernel(domain.start, domain.end)
    if domain.has_physics(PHYS_EOS):
        update_eos_kernel(domain.start, domain.end)
```

---

## Future Extensions (Hooks)

The DomainManager is designed with extension points for future needs:

### 1. Dynamic Domain Rebuild
```python
# Future: Rebuild domains during simulation (e.g., adaptive refinement)
dm.rebuild_domains(new_mat_id, new_phys_id)
```

### 2. Element Lists for Micro-Domains
```python
# Future: Use element lists instead of ranges for tiny domains
dm = DomainManager(..., use_elem_lists_for_small=True)
```

### 3. Hilbert Curve Sorting
```python
# Future: Better locality than Morton (more expensive to compute)
dm = DomainManager(..., locality_curve='hilbert')
```

### 4. Superset DOF Maps
```python
# Future: No branching in assembly (wastes memory)
dofmap = dm.build_dof_map(..., compact=False)  # Ndof = Nnodes
```

---

## References

- **Morton (Z-order) Curve**: [Wikipedia](https://en.wikipedia.org/wiki/Z-order_curve)
- **GPU Kernel Optimization**: Avoid divergent branches within warps/wavefronts
- **Compact DOF Maps**: Standard technique in mixed FE formulations (e.g., Stokes)

---

## Support

For issues or questions:
1. Check `dm.print_summary()` to inspect domain structure
2. Run `dm.validate_all()` to check for inconsistencies
3. Enable verbose output: `print(dm.domains)`
4. Verify permutation: `assert np.all(dm.orig2perm[dm.perm2orig] == np.arange(NELM))`

---

**Author**: Generated for TiFEM
**Version**: 1.0
**Date**: 2026-01-11

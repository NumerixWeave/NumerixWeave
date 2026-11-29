# Data Structures

## Variables on Grid 

- $\phi$ - N phase -> *vector field*
- $\mathbf{c}$ - Total concentration for each specie out of M species. -> *vector field*
- $\mathbf{c}_i^\alpha$ - concentration of specie i in phase $\alpha$ [N,M] -> *matrix field*
- $\mathbf{T}$ -> *scalar field*
- `D_phi_i`: Diffusion-phase product fields
- `phi_i_rate`: Phase field rates

### Optional Field 
- `antitrapping`: Anti-trapping vector field
- `energy_density`: Energy density field

## Functions

- $\mathbf{c}_i^{eq}$ - Calculate the equlibrium concentration of specie i. 
### From `Chem_fun` derived form sympy
- Newton 
- Driving_force
- [ ] Energy_density

### From `multiphase_fun`
- Functional_derivative_F_phi
- M_weighted_gibbs_simplex_3phases 
- prefactor
- antitrapping_liquid_solid
- [ ] M_weighted_gibbs_simplex_Nphases
- [ ] Mobility_correction
- 
## Operators 

### From grid object
- `lap_i`: Laplacian operator
- `grad_phi_i`: Gradient of phase fields



## Constants
- $t_{factor}$ ->  
- $t_f$: Time factor [seconds]
- $x_f$: Length factor [meters]
- $e_f$: Energy density factor [J/m³]
- $nu$: Number of phases
- $eps$: Interface width parameter
- `gas_constant`: Gas constant [J/(mol*K)]
- `molar_volume`: Molar volume [m³/mol]
- `Tm_pure`: Melting temperature of pure solvent [K]

### Dimensionless Constants
- `R`: Dimensionless gas constant
- `Vm`: Dimensionless molar volume
- `g_ij`: Interface energies matrix
- `M_ij`: Mobility matrix
- `D_i`: Diffusion coefficients
- `k_ij`: Gradient coefficients
- `omega_ij`: Multi-obstacle barrier coefficients
- `slop_i`: Solidus/liquidus slopes



## Control parameters
- `showFrameFrequency`: Frequency of frame display
- `writeImages`: Legacy flag, ignored by `UnifiedSimManager` (the `ti.GUI` image loop was removed together with `KKSModel.Execute()`)
- `save_npy`: Flag for saving NumPy arrays
- $steps$: Number of computational steps
- $steps`: Number of computational steps
- $dt`: Timestep (dimensionless)
- $dx`: Spatial step (dimensionless)
- `grid_size`: Total grid size
- `grid_size_no_boundary`: Grid size excluding boundary
- `dims`: Number of dimensions
- `grid`: Computational grid

---
# LeftOvers

## Variables and Parameters

### Initialization Parameters




### Grid and Computational Parameters
- `steps`: Number of computational steps
- `dt`: Timestep (dimensionless)
- `dx`: Spatial step (dimensionless)
- `grid_size`: Total grid size
- `grid_size_no_boundary`: Grid size excluding boundary
- `dims`: Number of dimensions
- `grid`: Computational grid

### Boundary Conditions
- `grid_points`: Field for grid point coordinates
- `gradient`: Gradient calculation method (depends on boundary condition type)



### Solver Parameters
- `iterations`: Newton solver iterations
- `tol_norm`: Norm tolerance
- `tol_res`: Residual tolerance

## Field Variables



### Derivative and Rate Fields
- `c_rate`: Concentration rate field

### Additional Fields




## Functions
- `Chem_fun`: Chemical function
- `multiphase_fun`: Multiphase function
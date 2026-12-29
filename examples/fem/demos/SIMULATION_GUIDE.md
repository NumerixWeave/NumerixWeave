# TiFEM Simulation Guide — Four Canonical Cases

This guide documents four simulation input files generated under `examples/demos/`,
spanning quasi-static, implicit-dynamic and explicit-dynamic analysis with
power-law and Johnson-Cook materials, optional thermo-mechanical coupling with
radiation, and two flavors of phase-field fracture (volumetric-driven and
coupled spall+ASB).

Every simulation is expressed as a `config.yaml` validated by the
`SimConfig` Pydantic v2 schema in
`src/tifem/Sim_managers/config/schema.py`, plus a thin `run.py` driver that
calls `UnifiedSimManager(config=config).run()`. The manager routes the sim
to the appropriate strategy based on `physics.mechanics.analysis_type`,
`physics.damage.enabled`, and `physics.thermal.enabled`.

| # | Directory | Analysis | Material | Coupling |
|---|-----------|----------|----------|----------|
| 1 | `10_qs_tl_powerlaw_plastic/` | Quasi-static, TL | PowerLawSimp | Single physics |
| 2 | `11_impdyn_tl_evp_thermorad/` | Implicit dynamic, TL | PowerLawRate | Thermo-mechanical (staggered) + radiation |
| 3 | `12_expdyn_tl_jc_coupled_pff/` | Explicit dynamic, TL | Johnson-Cook | Locally-adiabatic + coupled PFF (spall + ASB) |
| 4 | `13_qs_tl_powerlaw_volumetric_pff/` | Quasi-static, TL | PowerLawSimp | Volumetric-tensile phase-field fracture |

---

## Common Infrastructure

All four simulations share the same architecture:

```mermaid
flowchart LR
    A[config.yaml] --> B[SimConfig]
    B --> C[UnifiedSimManager]
    C --> D{analysis_type<br/>damage.enabled<br/>thermal.enabled}
    D -->|QS only| E1[QuasiStaticStrategy]
    D -->|Implicit dyn + thermal| E2[StaggeredMultiPhysicsStrategy]
    D -->|Explicit dyn + PFF| E3[ExplicitDynamicPFFStrategy]
    D -->|QS + PFF| E4[QuasiStaticStrategy<br/>+ PFFSubSolver]
    E1 --> F[Time loop<br/>strategy.execute]
    E2 --> F
    E3 --> F
    E4 --> F
    F --> G[VTU output]
```

**Strategy dispatch rules** (from `strategies/__init__.py::SolveStrategyOrchestrator`):

- `thermal.enabled=True` → short-circuits to `StaggeredMultiPhysicsStrategy` regardless of anything else
- `analysis_type="quasi_static"` → `QuasiStaticStrategy` (with PFF sub-solver if `damage.enabled`)
- `analysis_type="explicit_dynamic"` + `damage.enabled` → `ExplicitDynamicPFFStrategy`
- `analysis_type="implicit_dynamic"` → `ImplicitDynamicStrategy` (unless thermal overrides it)

**Driver script** (identical across sims 1, 3, 4; Sim 2 adds a radiation BC hook):

```python
import taichi as ti, yaml
from pathlib import Path
from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.unified_manager import UnifiedSimManager

ti.init(arch=ti.cpu, default_fp=ti.f64)
raw = yaml.safe_load(Path("config.yaml").read_text())
manager = UnifiedSimManager(config=SimConfig(**raw))
manager.run()
```

---

## Simulation 1 — Quasi-Static TL Elastic-Plastic (Power-Law Hardening)

**Directory:** `examples/demos/10_qs_tl_powerlaw_plastic/`

### Physics

- **Analysis type:** Quasi-static (pseudo-time load stepping)
- **Kinematics:** Total-Lagrangian with Green-Lagrange strain — rotationally
  invariant, so "small strain + large rotation" is handled automatically
- **Constitutive model:** Linear elasticity + `PowerLawSimp` isotropic
  hardening, rate- and temperature-independent:
  $$\sigma_y(\varepsilon_p) = \sigma_0 + K \left[(\varepsilon_p + p_0)^n - p_0^n\right]$$
  The shift $p_0$ (`p0`, default `1e-4`) keeps the slope finite at $\varepsilon_p = 0$. It
  lowers the curve against $\sigma_0 + K\varepsilon_p^n$ by about $K p_0^n$, which is
  50 MPa for the values below.
- **Solver stack:** Newton-Krylov (CG + diagonal preconditioner), Armijo line
  search, Eisenstat-Walker forcing-term choice for the inner Krylov tolerance
- **Coupling:** None (single physics)

### Flow diagram

```mermaid
flowchart TD
    A[Load config.yaml] --> B[Build mesh + fields]
    B --> C[Init PowerLawSimp material]
    C --> D[Apply Dirichlet BCs<br/>sym_x, sym_y, bottom, top ramp]
    D --> E[Time loop: 40 QS steps]
    E --> F[Newton-Krylov residual]
    F --> G{Converged?}
    G -- no --> H[CG solve K·du = -R<br/>Eisenstat-Walker eta]
    H --> I[Armijo line search]
    I --> F
    G -- yes --> J[Stress update<br/>radial return]
    J --> K[Output VTU?]
    K -- yes --> L[write displacement, stress,<br/>strain, peeq]
    K -- no --> M[advance pseudo-time]
    L --> M
    M --> E
    E -- done --> N[Finalize]
```

### Key parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `E` | 200 GPa | Young's modulus (mild steel) |
| `nu` | 0.29 | Poisson's ratio |
| `sigma0` | 250 MPa | Initial yield stress |
| `K` | 500 MPa | Hardening modulus |
| `n` | 0.25 | Hardening exponent |
| `p0` | 1e-4 (default) | Shift of the plastic strain |
| `n_steps` | 40 | Load steps |
| `top` ramp | 0 → 10 mm | 1% nominal strain over t ∈ [0, 1] |
| `rtol` / `atol` | 1e-8 / 1e-10 | Newton residual tolerances |

### How to run

```bash
cd examples/demos/10_qs_tl_powerlaw_plastic
uv run python run.py
# or override Taichi backend:
TI_BACKEND=cuda uv run python run.py
```

Output lands in `results/sim01_qs_tl_powerlaw_plastic/`.

### Caveats

- Mesh must have physical volume tag `0` and named point_sets
  `sym_x`, `sym_y`, `bottom`, `top`.
- `PowerLawSimp` has no temperature dependence; if you need thermal
  softening, switch to `PowerLawRate` (like Sim 2) or `JohnsonCook`.

---

## Simulation 2 — Implicit Dynamic TL Viscoplastic + Thermo-Mechanical + Radiation

**Directory:** `examples/demos/11_impdyn_tl_evp_thermorad/`

### Physics

- **Analysis type:** Implicit dynamic with Newmark average-acceleration
  (β=1/4, γ=1/2), unconditionally stable
- **Kinematics:** Total-Lagrangian
- **Constitutive model:** Linear elasticity + `PowerLawRate` EVP:
  $$\sigma_y = \sigma_0 \left(\tfrac{\varepsilon_p}{\varepsilon_0}\right)^n
  \left(1 + \tfrac{\dot{\varepsilon}}{\dot{\varepsilon}_0}\right)^m
  (1 - k\,T^*)$$
- **Coupling:** Full thermo-mechanical via `StaggeredMultiPhysicsStrategy`:
  - Plastic work drives adiabatic heating (Taylor-Quinney coefficient 0.9)
  - Constitutive update accumulates `El_Temp += QT·W_p/(ρ·C_p)` at each GP
    and publishes a heat source `Q = QT·σ_VM·ε̇_p` to the global heat field
  - Backward-Euler Fourier conduction solves the global temperature field
  - Stefan-Boltzmann radiation BC on the outer surface (linearized
    `h_rad = 4·ε·σ_SB·T³` for the tangent)
- **Solvers:** Newton-Krylov/CG for mechanics, CG for thermal

### Flow diagram

```mermaid
flowchart TD
    A[Load config.yaml] --> B[Build mesh + fields]
    B --> C[Create UnifiedSimManager]
    C --> C2[Attach RadiationBC<br/>to thermal operator in run.py]
    C2 --> D[Time loop: 500 steps, dt=1ms]
    D --> E[Predictor: Newmark avg accel]
    E --> F[Outer stagger loop]
    F --> G[Mechanical solve:<br/>Newton-Krylov + CG]
    G --> H[Constitutive update<br/>returns Heat_Source = QT·σVM·εdot]
    H --> I[Thermal solve:<br/>Backward-Euler Fourier<br/>+ radiation q = εσF·T⁴-T∞⁴]
    I --> J{max dField<br/>&lt; tol?}
    J -- no --> F
    J -- yes --> K[Corrector: update v, a]
    K --> L[Output VTU?]
    L -- yes --> M[write displacement, stress,<br/>temperature, peeq]
    L -- no --> N[advance t]
    M --> N
    N --> D
    D -- done --> O[Finalize]
```

### Key parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `E` / `nu` / `rho` | 200 GPa / 0.3 / 7850 | Mild steel |
| `sigma0` / `eps0` / `n` | 350 MPa / 1e-3 / 0.30 | Power-law base |
| `m` / `k` | 0.02 / 1.0 | Rate sensitivity / thermal softening |
| `T_ref` / `T_melt` | 293 K / 1793 K | Reference temperatures |
| `QT_factor` | 0.9 | Taylor-Quinney (90% of W_p → heat) |
| `conductivity` | 45 W/(m·K) | Fourier k |
| `specific_heat` | 460 J/(kg·K) | C_p |
| `initial_temperature` | 293.15 K | Starting T field |
| `dt` | 1e-3 s | Implicit step (cannot be `auto`) |
| `integrator` | `newmark_average_accel` | Unconditionally stable |
| **Radiation** | ε=0.8, T_∞=293.15 K, F=1.0 | Attached in `run.py` |

### How to run

```bash
cd examples/demos/11_impdyn_tl_evp_thermorad
uv run python run.py
```

### Caveats

- **Radiation is not wired through YAML.** The YAML BC factory only
  translates `displacement` Dirichlet and `traction`/`body_force` loads.
  `RadiationBC` is created in `run.py` and attached to
  `manager.components.fe_operators["thermal"].bc_context` post-construction.
  If the ComponentSet surface changes, update `_get_thermal_operator` in
  `run.py`.
- Mesh must have a face group named `outer_surface` (for the radiation BC)
  plus point_sets `sym_x`, `sym_y`, `sym_z`, `top_face`.
- **`implicit_dynamic` requires explicit `dt`** — `dt: auto` raises in
  `ImplicitDynamicStrategy.initialize`.
- Enabling `physics.thermal.enabled` routes through
  `StaggeredMultiPhysicsStrategy`; the mechanical branch inside it is
  implicit Newton-Krylov (explicit+thermal is not supported end-to-end).

---

## Simulation 3 — Explicit Dynamic TL Johnson-Cook + Adiabatic + Coupled PFF (Spall + ASB)

**Directory:** `examples/demos/12_expdyn_tl_jc_coupled_pff/`

### Physics

- **Analysis type:** Explicit dynamic, central difference with CFL-based
  adaptive `dt` (`dt: auto`, `cfl_factor: 0.6`)
- **Kinematics:** Total-Lagrangian
- **Constitutive model:** Johnson-Cook viscoplasticity with thermal softening:
  $$\sigma_y = (A + B\,\varepsilon_p^n)(1 + C\ln(1 + \dot{\varepsilon}/\dot{\varepsilon}_0))(1 - T^{*m})$$
- **Adiabatic heating:** Local-only. `physics.thermal.enabled` is
  deliberately **false**; temperature lives at each Gauss point via
  `El_Temp += QT·W_p/(ρ·C_p)` inside the constitutive update, feeding
  the JC thermal-softening factor. This mirrors `01_taylor_impact`
  and avoids the staggered-explicit combination that the current
  `StaggeredMultiPhysicsStrategy` does not support.
- **Phase-field fracture:** `pf_type: coupled` activates the `COUPLED`
  decomposition adapter in
  `thirdparty/ticonstit/.../PFF/decomposition_adapter.py`, which runs
  TWO drivers simultaneously on the same damage field:
  - `psi_drive_spall` — volumetric/tensile: `0.5·K·⟨tr(ε)⟩₊²`
  - `psi_drive_asb` — deviatoric/shear: `σ':σ'/(4μ²)`
- **PF solver:** Box-constrained FISTA (projected accelerated gradient)
  with irreversibility `d ≥ d_old`

### Flow diagram

```mermaid
flowchart TD
    A[Load config.yaml] --> B[Init Taichi f32]
    B --> C[Build mesh + JC material<br/>+ coupled PFF]
    C --> D[Time loop: t &lt; 50us]
    D --> E[Compute CFL dt = cfl·h/c]
    E --> F[Central diff predictor<br/>u_n+1 = u_n + dt·v + 0.5dt²a]
    F --> G[Apply displacement BCs]
    G --> H[JC constitutive update<br/>El_Temp += QT·Wp/ρCp]
    H --> I[Stagger loop]
    I --> J[Assemble f_int with<br/>degradation g·σ]
    J --> K[Corrector: a = -F/M<br/>v = v + dt·a]
    K --> L[Update history<br/>H_spall = max psi_vol+, H_old<br/>H_asb = max psi_dev, H_old]
    L --> M[PF solve: FISTA<br/>box-constrained d ≥ d_old]
    M --> N{max dphi<br/>&lt; tol?}
    N -- no --> I
    N -- yes --> O[Swap state]
    O --> P[Output VTU?]
    P -- yes --> Q[write disp, stress, phi,<br/>peeq, temperature]
    P -- no --> D
    Q --> D
    D -- done --> R[Finalize]
```

### Key parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| JC A, B, n, C, m | 792 MPa, 510 MPa, 0.26, 0.014, 1.03 | AISI 4340 steel |
| `T_ref` / `T_melt` | 293 K / 1793 K | Thermal softening bounds |
| `QT_factor` | 0.9 | Local adiabatic heating only |
| **Spall PF** | Gc=2.7 kJ/m², ell=0.5 mm | Tensile/volumetric |
| **ASB PF** | Gc=11 kJ/m², ell=0.5 mm | Deviatoric/shear |
| `dt` | auto (CFL) | `cfl_factor: 0.6` |
| `integrator` | `central_difference` | |
| `ti_type` | `f32` | Explicit benefits from f32 speed |
| `total` time | 50 µs | Impact time scale |

### How to run

```bash
cd examples/demos/12_expdyn_tl_jc_coupled_pff
uv run python run.py
# Or GPU:
TI_BACKEND=cuda uv run python run.py
```

### Caveats

- **No global heat PDE.** Sim 3 uses purely local adiabatic coupling —
  if you need conduction, you'd enable `physics.thermal.enabled` but then
  the orchestrator would force `StaggeredMultiPhysicsStrategy`, which is
  currently implicit-mechanics only. That combination is not supported
  end-to-end today.
- **Coupled PF params are a `CoupledPFParams` dict**, not a flat
  `PFParams` — validators enforce this:
  ```yaml
  PF_model:
    pf_type: coupled
    params:
      spall: {Gc, ell, ...}
      asb:   {Gc, ell, ...}
  ```
- Mesh must provide point_sets `impact_face`, `free_face` and
  physical volume tag `0`.
- `ell` should be at least `~2·h_min` — otherwise the phase field is
  under-resolved and you'll get mesh-dependent crack paths.

---

## Simulation 4 — Quasi-Static TL Elastic-Plastic + Volumetric Phase-Field Fracture

**Directory:** `examples/demos/13_qs_tl_powerlaw_volumetric_pff/`

### Physics

- **Analysis type:** Quasi-static, pseudo-time load stepping
- **Kinematics:** Total-Lagrangian
- **Constitutive model:** Linear elasticity + `PowerLawSimp` isotropic
  hardening (rate- and temperature-independent)
- **Phase-field fracture:** `pf_type: spall` activates the `SPALL`
  decomposition adapter, which drives the damage field with the tensile
  volumetric energy
  $$\psi^+_{\text{vol}}(\varepsilon) = \tfrac{1}{2}\,K\,\langle \operatorname{tr}(\varepsilon)\rangle_+^2$$
  — i.e., "phase field driven by the volumetric component" exactly as
  requested. Compressive hydrostatic stress does NOT drive damage.
- **Coupling:** Staggered alternating minimization:
  - Outer Newton-Krylov on displacement with degraded stiffness g(d)·σ
  - Inner box-constrained FISTA on phi with irreversibility d ≥ d_old
  - Stagger loop converges on `max|Δd| < stagger_tol`

### Flow diagram

```mermaid
flowchart TD
    A[Load config.yaml] --> B[Build mesh + fields]
    B --> C[Init PowerLawSimp<br/>+ spall PF params]
    C --> D[Apply BCs<br/>bottom clamp, top y-ramp]
    D --> E[Time loop: 100 QS steps]
    E --> F[Stagger outer loop]
    F --> G[Mechanical: Newton-Krylov<br/>K_eff · du = -R<br/>with g_d·sigma]
    G --> H{u converged?}
    H -- no --> G
    H -- yes --> I[Stress + plastic update<br/>radial return]
    I --> J[Update history<br/>H = max 0.5·K·trε₊², H_old]
    J --> K[Phase-field solve<br/>FISTA box-constrained<br/>d_old ≤ d ≤ 1]
    K --> L{max dphi<br/>&lt; stagger_tol?}
    L -- no --> F
    L -- yes --> M[Output VTU?]
    M -- yes --> N[write disp, stress,<br/>phase_field, peeq, strain]
    M -- no --> O[advance pseudo-time]
    N --> O
    O --> E
    E -- done --> P[Finalize]
```

### Key parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `E` / `nu` / `rho` | 210 GPa / 0.3 / 7850 | |
| `sigma0` / `K` / `n` | 250 MPa / 500 MPa / 0.25 | PowerLawSimp |
| `Gc` | 2.7 kJ/m² | Critical energy release rate |
| `ell` | 15 µm | Length scale — must satisfy `ell ≥ 2·h_min` |
| `xi` | 1.0 | AT2 model |
| `m` (PF) | 2.0 | Degradation exponent g(d)=(1-d)² |
| `n_steps` | 100 | Finer time resolution for load-drop capture |
| `max_stagger` | 10 | Outer stagger iterations per step |
| `stagger_tol` | 1e-6 | `max|Δd|` convergence |
| `phi_solver` | `fista` | Box-constrained projected gradient |

### How to run

```bash
cd examples/demos/13_qs_tl_powerlaw_volumetric_pff
uv run python run.py
```

### Caveats

- **"Volumetric-driven" means tensile hydrostatic only.** The `SPALL`
  adapter uses `⟨tr(ε)⟩₊²` — the Macaulay bracket on the positive part —
  so purely compressive / pure-shear loading will not drive the phase
  field. Load path matters.
- Mesh must have volume tag `0` and point_sets `bottom`, `top`.
- Choose `ell` carefully relative to your mesh resolution; too small
  → mesh-dependent, too large → smeared crack bands.
- Once damage localizes, Newton convergence can struggle — consider
  reducing `dt` (more load steps) or loosening `rtol` if the solver
  stalls near the peak load.

---

## Roller Contact and Path Following — Demos 29 and 30

Two delamination tests of a unidirectional laminate, loaded by rigid rollers and followed
through the load drop by arc length. They are not part of the four cases above and are
left out of the comparison tables below; each has its own README with the model, the
checks and their tolerances.

| # | Directory | Test | Configs |
|---|-----------|------|---------|
| 29 | `29_ilss_short_beam/` | Short-beam interlaminar shear, 3-point bending (ASTM D2344 proportions, span to thickness 4), cohesive midplane | `config.yaml` (intact), `config_indirect.yaml` (intact, indirect control only), `config_precrack.yaml` (midplane delaminated from one end) |
| 30 | `30_curved_beam_four_point/` | Curved laminate (elbow) in 4-point bending (ASTM D6415 style), cohesive interfaces between all plies | `config.yaml` (intact), `config_indirect.yaml` (intact, indirect control only), `config_precrack.yaml` (one interface delaminated around the apex) |

### Physics

- **Analysis type:** quasi-static path following, `solver.path: arc_length`. The load
  parameter lambda scales the travel of the loading rollers; a step is one arc-length
  increment, and `arc_length.max_steps` bounds the run instead of `solver.time`.
- **Kinematics:** total-Lagrangian (required by the anisotropic elastic card).
- **Bulk:** one orthotropic elastic card (`Elastic.model: anisotropic`, `C_voigt` in the
  material frame, component order 11, 22, 33, 12, 13, 23). Demo 30 rotates the material
  frame along the bend with `orientation.palette`, one entry per mesh region.
- **Interfaces:** zero-thickness cohesive elements with the mixed-mode `bk` law, on paired
  face sets named by `mesh.cohesive_block`; faces named by `mesh.precrack_block` start
  fully failed. The meshes are split with `tiprpo.pre.mesh.insert_cohesive_interface`.
- **Loading:** rigid frictionless rollers (`contact.rollers`), penalty contact on named node
  sets. A roller with `travel` is driven by lambda; one without is a fixed support.
- **Control:** an indirect arc-length constraint on a displacement difference between two
  node sets (`arc_length.control`), which keeps growing while the load and the roller
  displacement both go back: the mean slip over the whole midplane in demo 29, the mean
  opening of the ply interfaces over the bend in demo 30. The node sets must cover the
  region where the interface softens; a measure taken where it stays bonded (the beam
  ends of demo 29) does not move until the delamination arrives there. The shipped configs
  use `control.type: dissipation`: a start control until the interfaces dissipate, then
  the energy they dissipate per step, which follows the snap-back past the peak
  (`config_indirect.yaml` keeps the measure alone). Linear solves are the sparse direct LU
  (`linear_solver: direct`; on CUDA NW_Engine's cuDSS solver); see each README, Cost, for
  GMRES.
  `run.py --control roller_travel|point|interface_mean` sets the start control (on
  `config_indirect.yaml`, the control): plain roller displacement control
  (`type: load_factor`, which alone stops at the peak load), a measure on a few nodes
  (beam-end slip, apex thickness change) or the interface mean the configs are written
  with; the blocks are in each demo's `controls.yaml`.

### How to run

```bash
cd examples/fem/demos/29_ilss_short_beam      # or 30_curved_beam_four_point
uv run python run.py                          # intact, builds the mesh on first run
uv run python run.py config_precrack.yaml     # pre-existing delamination
uv run python run.py --control roller_travel  # another arc-length control (controls.yaml)
uv run python postprocess.py                  # print the checks of the last intact run
```

`run.py` writes `path_history.npz` (displacement, interface damage, constraint reactions
and solver work per accepted step) next to tifem's `roller_history.csv`, and ends with the
checks of `postprocess.py`, also after a failed step: reference, computed value, relative
difference and tolerance per check.

### Caveats

- Rollers, arc-length path following and the pre-crack block need
  `allow_experimental: true`.
- Beside rollers the mechanical solve is `gmres`, `fgmres` or `bicgstab` with the `none` or
  `diagonal` preconditioner; path following takes stateless elastic bulk cards only, and no
  restart.
- Every roller must touch the specimen at lambda = 0 (`seat: true` closes the gap to the
  nearest node line), and the rollers leave rigid modes that constant Dirichlet entries
  must remove; both configs list theirs.
- The GMRES basis of the path solver is `solver.mechanical.nk_krylov_restart` (30 unless
  set, at most 100); both demos set 100.
- Demo 29 takes about 5 s per step on a CPU before damage; the times after the first
  damage, and those of demo 30, have not been measured yet.

---

## Summary & Comparison

### Physics matrix

| Feature | Sim 1 | Sim 2 | Sim 3 | Sim 4 |
|---------|:-----:|:-----:|:-----:|:-----:|
| Quasi-static | ✓ |   |   | ✓ |
| Implicit dynamic |   | ✓ |   |   |
| Explicit dynamic |   |   | ✓ |   |
| Total Lagrangian | ✓ | ✓ | ✓ | ✓ |
| Rate sensitive |   | ✓ | ✓ |   |
| Thermal softening |   | ✓ | ✓ |   |
| Adiabatic heating |   | ✓ | ✓ (local) |   |
| Fourier conduction |   | ✓ |   |   |
| Radiation BC |   | ✓ |   |   |
| Phase-field fracture |   |   | ✓ | ✓ |
| Coupled spall+ASB |   |   | ✓ |   |
| Volumetric-only PFF |   |   |   | ✓ |

### Strategy and solver choice

| Sim | Strategy | Mech solver | Thermal solver | PF solver |
|-----|----------|-------------|----------------|-----------|
| 1 | `QuasiStaticStrategy` | Newton-Krylov + CG | — | — |
| 2 | `StaggeredMultiPhysicsStrategy` | Newton-Krylov + CG | Backward-Euler + CG | — |
| 3 | `ExplicitDynamicPFFStrategy` | explicit central diff | — | FISTA (box-constrained) |
| 4 | `QuasiStaticStrategy` + `PFFSubSolver` | Newton-Krylov + CG | — | FISTA (box-constrained) |

### Decision tree

```mermaid
flowchart TD
    Q{What physics?} --> R1{Fracture?}
    R1 -- no --> R2{Dynamic?}
    R2 -- no --> S1[Sim 1<br/>QS elastic-plastic]
    R2 -- yes --> R3{Thermal?}
    R3 -- yes --> S2[Sim 2<br/>Impdyn EVP + thermo-rad]
    R3 -- no --> SX[Use demo 04 GTN<br/>or strip Sim 2 thermal]
    R1 -- yes --> R4{Rate effects?}
    R4 -- yes --> S3[Sim 3<br/>Explicit JC + coupled PFF]
    R4 -- no --> S4[Sim 4<br/>QS power-law + volumetric PFF]
```

### Validation status

All four `config.yaml` files have been validated against the
`SimConfig` Pydantic schema:

```
OK  examples/demos/10_qs_tl_powerlaw_plastic/config.yaml
OK  examples/demos/11_impdyn_tl_evp_thermorad/config.yaml
OK  examples/demos/12_expdyn_tl_jc_coupled_pff/config.yaml
OK  examples/demos/13_qs_tl_powerlaw_volumetric_pff/config.yaml
```

### Running any of them

```bash
# From the repo root (or any worktree):
uv run python examples/demos/<dir>/run.py

# Override the Taichi backend:
TI_BACKEND=cuda uv run python examples/demos/<dir>/run.py
```

tifem is not supported on Apple Metal (no f64 there): on macOS run the demos on
CPU. See `docs/backend_support.md`.

### Global caveats (apply to all four)

1. **Meshes are placeholders.** Provide your own meshio-readable
   (`.msh`, `.vtu`, `.inp`, `.vtk`) mesh with physical volume tag `0`
   and the named point_sets referenced in each `config.yaml`.
2. **Element types are lowercase literals** — `hex8`, `hex20`, `tet4`,
   `tet10`. Uppercase fails validation.
3. **`extra="forbid"` is set on every schema model** — typos in YAML
   keys raise `ValidationError` at load time.
4. **Plastic + HyperElastic are mutually exclusive** per the MaterialConfig
   validator; EOS requires a Plastic block.
5. **Output format** is `vtu` or `npz` only — HDF5 is explicitly
   rejected by the schema.
6. **`updated_lagrangian` raises `NotImplementedError`** at build time —
   use `total_lagrangian` or `small_strain`.

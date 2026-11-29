# `tiprpo.pre.damage_seeding`

Pre-seeding the phase-field damage variable $d(\mathbf{x})$ (a.k.a. $\varphi$)
before a simulation starts. Two seeding families are exposed:

- **Gaussian blobs** — Taichi GPU kernels that paint anisotropic Gaussian
  defects onto an unstructured node field. Ideal for stochastic defect
  populations (porosity, inclusions, distributed microcracks).
- **Analytic patterns + FFT PF-CZM equilibrium** — closed-form 3D damage
  shapes, either crack-like surfaces (penny crack, conic-capped cylinder,
  curved band on a ring) or pore-like solid bodies (sphere, ellipsoid,
  superellipsoid), relaxed against the PF-CZM governing balance on a local FFT
  grid so the seeded field is statically admissible with the chosen
  constitutive model.

The module is consumed by both `apps/tifem` and `apps/tifft`; it has no
dependencies on either app and lives in `tiprpo` (the workspace pre/post
library) to keep the dependency graph clean (`INV-DG-1`).

---

## 1. Overview

```
tiprpo.pre.damage_seeding/
├── __init__.py           # public surface — re-exports everything below
├── patterns.py           # DamagePattern / DamagePatterns3D / damage_profile
├── pf_czm.py             # PFCZMSeederFFT (FFT equilibrium solver)
├── pattern_seeder.py     # PF_PatternSeeder (glue layer with run_penny/etc.)
└── gaussian.py           # DamageSeeder (Taichi GPU Gaussian-blob seeder)
                          # + UniformNodeGrid + Poisson-disk samplers
```

| Family    | Backend          | Output                              | Input field type   |
|-----------|------------------|-------------------------------------|--------------------|
| Gaussian  | Taichi GPU/CPU   | mutates a `ti.field` in-place       | unstructured nodes |
| PF-CZM    | NumPy FFT (CPU)  | `d`, $H$, $\nabla d$, $\Delta d$ at query points | $(N,3)$ array |

---

## 2. Equations

### 2.1 PF-CZM governing balance

`PFCZMSeederFFT` enforces the standard phase-field cohesive-zone model
equilibrium equation in its strong form

$$
\nabla \!\cdot\! \mathbf{q}(d) + Q(d, H) = 0
$$

with

$$
\mathbf{q}(d) = \frac{2\,\ell_0}{c_\alpha}\, G_f\, \nabla d
\qquad
Q(d,H) = -\omega'(d)\,H - \frac{G_f}{c_\alpha\,\ell_0}\,\alpha'(d)
$$

so the **residual functional** evaluated on a seeded field $d_h(\mathbf{x})$ is

$$
\mathcal{R}(\mathbf{x}) \;=\;
\frac{2\,\ell_0}{c_\alpha}\, G_f\, \Delta d_h
\;-\; \omega'(d_h)\,H
\;-\; \frac{G_f}{c_\alpha\,\ell_0}\,\alpha'(d_h)
$$

Symbols:

| symbol       | meaning                                                                                    |
|--------------|--------------------------------------------------------------------------------------------|
| $\ell_0$     | phase-field regularisation length (m)                                                       |
| $G_f$        | fracture energy density (J/m²)                                                              |
| $f_t$        | tensile strength (Pa) — sets the nucleation threshold $Y_0 = f_t^2/(2 E_0)$                 |
| $E_0$        | virgin Young's modulus (Pa)                                                                 |
| $c_\alpha$   | normalisation constant (default $\pi$ for the CZM choice)                                   |
| $\omega(d)$  | energetic degradation function — `omega_prime` is its derivative                            |
| $\alpha(d)$  | geometric crack-density function — `alpha_prime` is its derivative                          |
| $H$          | history-variable (driving force) inverted from the equation to satisfy $\mathcal{R} = 0$    |

Default constitutive choices (CZM with linear softening):

$$
\omega'(d) = -\,\frac{a_1 (1-d)}{D(d)^2},\qquad
D(d) = (1-d)^2 + a_1\, d\!\left(1 - \tfrac{d}{2}\right),\qquad
a_1 = \frac{4}{\pi}\,\frac{\ell_{ch}}{\ell_0},\qquad
\ell_{ch} = \frac{E_0\, G_f}{f_t^2}
$$

$$
\alpha(d) = 2d - d^2 \;\Rightarrow\; \alpha'(d) = 2 - 2d
$$

Both can be overridden via the `omega_prime` / `alpha_prime` kwargs to
`PFCZMSeederFFT.__init__`.

### 2.2 History inversion

Given a seeded damage profile $d_h$ on the local FFT grid, the seeder
**inverts the equilibrium** for $H$ pointwise:

$$
H_{\text{raw}}(\mathbf{x}) \;=\;
\frac{(G_f/c_\alpha)\bigl[\alpha'(d_h)/\ell_0 \;-\; 2\,\ell_0\,\Delta d_h\bigr]}
     {\max\bigl(-\omega'(d_h),\, 10^{-30}\bigr)}
\qquad\text{(if \texttt{use\_laplacian\_history=True})}
$$

If `use_laplacian_history=False`, the Laplacian term is dropped (local
Wu-style inversion):

$$
H_{\text{raw}}(\mathbf{x}) \;=\;
\frac{G_f}{c_\alpha\,\ell_0}\;\frac{\alpha'(d_h)}{-\omega'(d_h)}
$$

The raw history is then clamped to enforce physics:

$$
H = \max(H_{\text{raw}},\, 0)\quad\text{and optionally}\quad H = \max(H,\, Y_0)
$$

with $Y_0 = f_t^2/(2 E_0)$ the **nucleation threshold** (Wu's lower
bound). Optionally a user-supplied `H_cap` truncates from above.

### 2.3 FFT differentiation

Gradients and Laplacian on the local grid are computed in the spectral
domain (periodic; the edge-band check below guards against leakage):

$$
\widehat{\nabla d}_\xi \;=\; i\,\mathbf{k}_\xi\, \hat d(\mathbf{k}),
\qquad
\widehat{\Delta d}    \;=\; -\,|\mathbf{k}|^2\, \hat d(\mathbf{k})
$$

with $\mathbf{k}$ from `np.fft.fftfreq(N, d=h) * 2π`.

### 2.4 Analytic damage profiles

`damage_profile(dist, ell0, kind)` maps a signed distance field to
damage:

$$
\text{profile}(r;\ell_0) =
\begin{cases}
\exp\!\bigl(-(r/\ell_0)^2\bigr) & \text{``gaussian''}\\
\exp\!\bigl(-|r/\ell_0|\bigr)   & \text{``exp''}\\
1 - \tanh(|r|/\ell_0) & \text{``tanh''}
\end{cases}
$$

with an underflow clamp at $-700$ in the exponent (well below double
precision range). Every kind peaks at 1 on the crack surface; the seeder
multiplies the pattern by `d0`, so the seeded peak is `d0`.

### 2.5 Pattern distance fields

**Penny-shaped crack** (disc of radius $R$ in the plane through `center`
with normal $\hat{\mathbf{n}}$):

Given local cylindrical coordinates $(\rho, z)$ aligned with the normal,

$$
\mathrm{dist}(\mathbf{x}) \;=\;
\sqrt{z^2 + \mathrm{dr}(\rho)^2},
\qquad
\mathrm{dr}(\rho) = \tfrac{1}{2}\bigl[(\rho - R) + \sqrt{(\rho-R)^2 + \epsilon^2}\bigr]
$$

with the smoothed positive-part used to keep $\rho \le R$ contributing
zero distance (full disc damaged) while $\rho > R$ tapers smoothly.
$\epsilon = 0.2\,\ell_0$ by default.

**Cylindrical crack with conic faces** (axis $\hat{\mathbf{a}}$ through
`center`, total length $L$, conic taper $\ell_c$):

$$
R_{\text{eff}}(a) =
\begin{cases}
R                          & a \le L/2 - \ell_c \\
R\,(L/2 - a)/\ell_c        & L/2 - \ell_c < a < L/2 \\
0                          & a \ge L/2
\end{cases}
\qquad
\mathrm{dist}(\mathbf{x}) = \sqrt{(\rho - R_{\text{eff}}(a))^2 + \max(a - L/2,\,0)^2}
$$

with $a = |s|$ the axial distance and $\rho$ the perpendicular distance
to the axis.

**Curved band on a ring** (ring radius $R$ in the plane through `center`
with normal $\hat{\mathbf{n}}$, anisotropic thicknesses $t_x, t_y, t_z$):

In local ring coordinates $(\rho, \theta, z)$,

$$
\Delta r = \rho - R,\qquad
s_\tau = R\,\text{wrap}_{[-\pi,\pi]}(\theta - \theta_0)
$$

and with the anisotropic metric (default),

$$
q = \Bigl(\frac{\Delta r}{t_x/2}\Bigr)^2
  + \Bigl(\frac{s_\tau}{t_y/2}\Bigr)^2
  + \Bigl(\frac{z}{t_z/2}\Bigr)^2,
\qquad
\mathrm{dist}_{\text{eff}} = \sqrt{q}\,\ell_0
$$

so setting $t_y$ small produces a tangentially-localised arc, $t_y \to
\infty$ recovers a full ring.

### 2.6 Pore distance fields (sphere / ellipsoid / superellipsoid)

The three patterns above seed a **surface** (a crack). The three below seed a
**solid body** (a pore): damage saturates throughout the body and decays
outside it over $\ell_0$. All three are **axis-aligned and orientation-free**
— a pore has no orientation, so no rotation argument is offered. They are the
NumerixWeave-side half of the woven-SVE damage contract (WP2 item 4): a pore
is a $\kappa$-floored damaged solid, so the voxel **phase map is untouched**
and the seeder only ever needs the pore's geometry.

Each pattern computes a distance $\phi$ to the pore *surface*, clamps it to
its (smoothed) positive part so the interior saturates, and feeds
`damage_profile`:

$$
\mathrm{dist} = \mathrm{smooth\_max0}(\phi,\ \varepsilon_s),
\qquad
\mathrm{smooth\_max0}(x,\varepsilon) = \tfrac12\bigl(x + \sqrt{x^2+\varepsilon^2}\bigr),
\qquad d = \mathrm{profile}(\mathrm{dist};\ell_0)
$$

with $\varepsilon_s = 0.2\,\ell_0$ by default — the same softener
`penny_shaped_crack` applies to its in-plane overshoot. `surface_eps=0.0`
recovers the hard $\max(\phi, 0)$.

**Sphere** — the distance is the **exact** signed distance

$$
\phi(\mathbf{x}) = \lVert \mathbf{x} - \mathbf{c}\rVert - r
$$

**Ellipsoid / superellipsoid ("power-ellipse")** — with
$\mathbf{u} = \mathbf{x}-\mathbf{c}$, semi-axes $a_i$ and exponent $n$,

$$
r(\mathbf{x}) = \Bigl(\textstyle\sum_i (|u_i|/a_i)^n\Bigr)^{1/n},
\qquad
F(\mathbf{x}) = r(\mathbf{x}) - 1
$$

so the pore is the $F = 0$ level set; $n = 2$ is an ellipsoid, larger $n$
fills the corners towards a box. `ellipsoid_pore` *is* `superellipsoid_pore`
at $n = 2$. The exponent is restricted to $2 \le n \le 20$: below 2 the shape
is cusped and its implicit gradient is singular on the axes, above 20 it is
numerically pointless.

#### The pseudo-distance caveat

The Euclidean distance to an ellipsoid — let alone a superellipsoid — has **no
closed form** (it is the root of a quartic or worse). These patterns therefore
use the standard **first-order pseudo-distance**

$$
\phi(\mathbf{x}) \;=\; \frac{F(\mathbf{x})}{\lVert \nabla F(\mathbf{x})\rVert}
$$

which is

- **exact** for a sphere (equal semi-axes, $n=2$) — the $n=2$ equal-axes
  pseudo-distance reduces algebraically to $\lVert\mathbf{u}\rVert - a$;
- **exact on the surface** for every shape ($F = 0$ there), so the pore
  boundary — the only geometrically load-bearing locus — carries zero error;
- **exact at on-axis points** for any semi-axes and any $n > 1$, because
  $\nabla\lVert\nabla F\rVert$ vanishes there;
- a **first-order estimate elsewhere**, under-estimating the true distance
  where the surface curves away from the query point.

This is the same fidelity convention the crack patterns already adopt
(`penny_shaped_crack`: "SDF is only piecewise-smooth at rho=R, but fine for
seeding"; `cylindrical_crack_with_conic_faces`: "a practical seeding SDF, not
a CAD-accurate closest-distance to a varying-radius surface"). Because the
seeder **inverts** the governing equation for $H$, any smooth profile becomes
an exact $t=0$ equilibrium regardless — so the approximation is a fidelity
nuance in the *decay shape*, never an inconsistency in the seeded state.

The analytic `grad` is the **exact Jacobian of** that pseudo-distance
(then chained through $\mathrm{smooth\_max0}$ and the damage profile),
including the $\nabla\lVert\nabla F\rVert$ curvature term:

$$
\nabla\phi
= \frac{\nabla F}{\lVert\nabla F\rVert}
- F\,\frac{\mathrm{Hess}(F)\,\nabla F}{\lVert\nabla F\rVert^3}.
$$

It therefore matches finite differences of `eval`, not merely the unit
normal $\nabla F / \lVert\nabla F\rVert$. The *value* $\phi$ remains the
first-order (Taubin) estimate of Euclidean distance; only its gradient
is now consistent with that scalar. `fd_grad=True` still swaps in the
finite-difference fallback the crack patterns use.

**Practical consequence for AT2 seeding.** The inverted $H$ far tail
depends on **material, local-grid clearance, profile, and exponent
together** — not on $n$ alone. `profile='exp'` (AT2's optimal 1-D
profile) keeps the tail strictly positive only when the seeder window
has ~$14\,\ell_0$ of clearance beyond the pore surface *and* the Wu
floor $Y_0 = f_t^2 / (2 E_0)$ sits below the far-tail history. The
tiprpo equilibrium tests (`ft = 3\times 10^5$, $E_0 = 3\times 10^{10}$,
$128^3$, `spacing = \ell_0/3`) stay under `frac_need_clamp ~ 10^{-3}`
for spheres / ellipsoids / superellipsoids up to $n \approx 3$; a
low-$Y_0$ constitutive pair (or a 64³ window) can trip the `ok` flag
even for a plain sphere. Raising $n$ (boxier pores) is one more input
to `frac_need_clamp`, not the governing one. Boxy pores remain usable
— read the quality metrics (§6) rather than the raw flag, enlarge the
local grid, raise $Y_0$, or lower the exponent.

**Periodicity.** The SVE generator applies a 1-voxel exclusion shell on all
six faces where neither silicon nor pores may be placed, so a pore can never
touch an SVE face. No wrapped mirror centres and no wrapping support inside
the patterns are needed; the SDFs are plain absolute-Euclidean, exactly like
the crack patterns.

### 2.7 Gaussian blob decay (Taichi)

A single blob is a window-modulated anisotropic Gaussian. With $\delta =
\mathbf{p}_1 - \mathbf{p}_0$,

$$
g(\boldsymbol\delta) =
\exp\!\Bigl(-\sum_{i=1}^{3}(\delta_i/\sigma_i)^2\Bigr)
\quad\text{(anisotropic Gaussian)}
$$

A reverse sigmoid window blends a flat-top "cutoff" region into the
Gaussian tail:

$$
w(\boldsymbol\delta) =
\frac{1}{1 + \exp\!\bigl(s\,(\,\hat r_c - 1)\bigr)},
\qquad
\hat r_c = \sqrt{\sum_{i=1}^{3}(\delta_i/c_i)^2}
$$

with steepness $s$. The contribution of one blob to node $\mathbf{p}_1$
is

$$
f(\boldsymbol\delta) \;=\; w(\boldsymbol\delta) + \bigl(1 - w(\boldsymbol\delta)\bigr)\,g(\boldsymbol\delta)
$$

so inside the cutoff radii damage is $\approx 1$ (flat top), beyond
that it decays as a Gaussian with scales $\sigma_i$. Many blobs are
summed via atomic adds.

A bounding-grid acceleration structure (`UniformNodeGrid`) lets each
blob touch only the cells whose extent intersects
$\pm(c_i + \sigma_i\sqrt{-\ln \tau})$ where $\tau$ is
`gaussian_threshold` (default $10^{-4}$).

### 2.8 Poisson-disk sampling

Bridson's algorithm in 3D (`poisson_disk_3d`) produces centres
$\{\mathbf{p}_k\}$ with mutual minimum distance $r$, then
`draw_gaussians_with_poisson` augments each centre with per-blob cutoff
radii and decay rates uniformly drawn from user-specified ranges,
returning a `(K, 10)` parameter table consumed by `DamageSeeder`.

---

## 3. Entry Points and Branching

### 3.1 At a glance

| Entry point                                  | Returns                | Branches on                                                                 |
|----------------------------------------------|------------------------|-----------------------------------------------------------------------------|
| `seed_damage_with_gaussians(position, damage, params_np, …)` | `(seeder, grid)` (mutates `damage` in place) | `params_np.shape[0]` (number of blobs)                              |
| `DamageSeeder(position, damage, grid, max_K).accumulate_all()` | mutates `damage`     | per-blob cutoff vs Gaussian extent (cell-AABB visit list)                   |
| `DamagePatterns3D.penny_shaped_crack(…)`     | `DamagePattern`         | `profile` ∈ {`gaussian`, `exp`, `tanh`}                                     |
| `DamagePatterns3D.cylindrical_crack_with_conic_faces(…)` | `DamagePattern` | `cone_length == 0` (cylinder) vs > 0 (conic taper)                          |
| `DamagePatterns3D.curved_band_ring(…)`       | `DamagePattern`         | `use_anisotropic_metric` (arc band vs full ring)                            |
| `DamagePatterns3D.sphere_shaped_pore(…)`     | `DamagePattern`         | `profile`; `surface_eps` (0 → hard `max(sdf, 0)`); `fd_grad`                |
| `DamagePatterns3D.ellipsoid_pore(…)`         | `DamagePattern`         | as above (it is `superellipsoid_pore` at `exponent=2`)                      |
| `DamagePatterns3D.superellipsoid_pore(…)`    | `DamagePattern`         | `exponent` ∈ [2, 20] (2 = ellipsoid, larger = boxier)                       |
| `PFCZMSeederFFT.run(…)`                      | `PFCZMSeedingResult`    | `method` ∈ {`callable`, `taylor`}, `use_laplacian_history`, `enforce_Y0`, `relax_d` |
| `PF_PatternSeeder.run_pattern(…)`            | `PatternRunResult`      | takes any `DamagePattern`                                                  |
| `PF_PatternSeeder.run_penny / run_cylinder_conic / run_curved_band` | `PatternRunResult` | calls the appropriate pattern factory then `run_pattern`               |
| `PF_PatternSeeder.run_sphere / run_ellipsoid / run_superellipsoid` | `PatternRunResult` | same, for the three pore families                                       |

### 3.2 PF-CZM seeder control flow

```
PFCZMSeederFFT.run(d0, xyz, Npoints, …)
├─ _make_grid           # local FFT grid centred on xyz, size grid_size, spacing h
├─ gen_dspread          # generate d on grid
│   ├─ method='callable' → d_func(grid_points)
│   └─ method='taylor'   → d0 + grad_func(xyz)·(grid_points - xyz)
├─ _check_edges         # max(d) in (edge_band_factor · ell0)-thick boundary band ≤ edge_tol?
├─ _fft_grad_and_lap    # spectral ∇d and Δd
├─ _compute_history     # H_raw from equation, then clamp to [0, Y0 or 0]
├─ if relax_d:          # optional micro-relaxation against PF-CZM balance
│     for outer in range(relax_outer):
│         recompute H from d
│         _relax_d_with_fft_seed_limited(…)   # forbids growth, keeps core
│         if res_inf ≤ relax_tol: break
├─ _residual_grid       # raw and clamped residuals
├─ _evaluate_seed_quality  # p99 + frac_need_clamp metrics
├─ _trilinear_interpolate  # d, H, ∇d, Δd, residual at Npoints
└─ assemble PFCZMSeedingResult
```

Switches the user controls:

- `method='callable'` (default) requires `d_func(points) -> (N,)`, a
  unit-peak shape; the seeded field is `d0 * d_func`, so its peak is `d0`
  (before 2026-11-08 `d0` was ignored on this path and every pattern seeded
  a peak of ~1). Use this when you have an analytic damage pattern (e.g.
  anything from `DamagePatterns3D`).
- `method='taylor'` uses a first-order Taylor expansion around `xyz`
  from a gradient callable `grad_func(xyz) -> (3,)`. Convenient when only
  the slope at the seed point is known. The gradient must have three finite
  components and produce a dimensionless damage variation across the local
  grid greater than `eps_float64 * max(1, abs(d0))`. Zero or numerically
  unresolved variation raises `ValueError`; this test is invariant under a
  change of length units. Pore centres are stationary, so use `callable`
  there. No alternative expansion point or geometry is chosen automatically.
  The `run_sphere`, `run_ellipsoid`, and `run_superellipsoid` helpers always
  use `callable`, including when passing `surface_eps=None, fd_grad=False`
  as the applications do.
- `use_laplacian_history=False` drops the $\Delta d$ term from the
  history inversion, reproducing the Wu-style local closed form. Faster
  but less consistent for sharp seeds.
- `enforce_Y0=True` (default) clamps $H \ge Y_0$, which prevents an FE
  consumer from "healing" the seed in a subsequent step. Set
  `enforce_Y0_during_seed=True` to apply the same clamp during the
  micro-relaxation loop.
- `relax_d=True` runs the (slow) outer/inner relaxation that adjusts
  $d$ to drive the PF-CZM residual to `relax_tol`. Default `False`
  because the cheap interpolation + history inversion is usually
  sufficient.
- `edge_band_factor`, `edge_tol` define the boundary band the seeder
  checks for leakage; the `ok=False` "Edge check failed" message is
  raised if the analytic profile decays too slowly relative to the grid
  extent.

### 3.3 PF_PatternSeeder dispatch

The glue layer is intentionally thin. Each convenience method just
builds the appropriate pattern via `DamagePatterns3D` and forwards to
`run_pattern`, which calls `PFCZMSeederFFT.run` with `method='callable'`
and `d_func=pattern.eval`.

### 3.4 Gaussian-blob control flow

```
seed_damage_with_gaussians(position, damage, params_np, grid_cell_size, …)
├─ UniformNodeGrid(position, cell_size, pad)
│   ├─ position.to_numpy()                # host: cell bucketing
│   ├─ counting sort by linear cell index
│   └─ upload cell_start / node_ids to ti.field
├─ DamageSeeder(position, damage, grid, max_K=params_np.shape[0])
├─ seeder.load_gaussians(params_np)        # from_numpy of params (one-time)
└─ seeder.accumulate_all()                 # GPU kernel — no host sync
```

`accumulate_all` is the **only** hot-path kernel; it has been audited
against issue #48 (no host-device sync). The bucket grid lets each blob
visit only the cells whose AABB overlaps its effective extent
$c_i + s_\sigma\,\sigma_i$ where $s_\sigma = \sqrt{-\ln \tau}$ is set
once from `gaussian_threshold`.

---

## 4. Public Surface

Importing the package (or any NumPy-only submodule such as `relaxation`) does
not import Taichi: the Gaussian-blob names (`DamageSeeder`, `UniformNodeGrid`,
`seed_damage_with_gaussians`, `draw_gaussians_with_poisson`, `poisson_disk_3d`)
are resolved lazily on first access (PEP 562), so app config/schema layers that
reach `tiprpo.pre` stay Taichi-free at import time.

```python
from tiprpo.pre.damage_seeding import (
    # Analytic shapes
    DamagePattern, DamagePatterns3D, damage_profile,
    # PF-CZM FFT equilibrium seeder
    PFCZMSeederFFT, PFCZMSeedingResult,
    # Pattern → FFT glue
    PF_PatternSeeder, PatternRunResult,
    # Gaussian-blob (Taichi)
    DamageSeeder, UniformNodeGrid, seed_damage_with_gaussians,
    # Stochastic centre samplers
    poisson_disk_3d, draw_gaussians_with_poisson,
)
```

| Name                          | Where                  | Purpose                                                  |
|-------------------------------|------------------------|----------------------------------------------------------|
| `DamagePattern`               | `patterns`             | container `(name, eval, grad)` for an analytic profile   |
| `DamagePatterns3D`            | `patterns`             | factory for the built-in shapes: three crack-like surfaces + three pore-like bodies |
| `damage_profile`              | `patterns`             | `dist -> d` mapping (`gaussian` / `exp` / `tanh`)        |
| `PFCZMSeederFFT`              | `pf_czm`               | the FFT equilibrium solver                               |
| `PFCZMSeedingResult`          | `pf_czm`               | dataclass with `d_points`, `H_points`, residuals, flags  |
| `PF_PatternSeeder`            | `pattern_seeder`       | glue with `run_penny` / `run_cylinder_conic` / `run_curved_band` and `run_sphere` / `run_ellipsoid` / `run_superellipsoid` |
| `PatternRunResult`            | `pattern_seeder`       | `(pattern_name, result: PFCZMSeedingResult)`             |
| `DamageSeeder`                | `gaussian`             | Taichi Gaussian-blob seeder                              |
| `UniformNodeGrid`             | `gaussian`             | bucket grid acceleration structure                       |
| `seed_damage_with_gaussians`  | `gaussian`             | one-shot: grid + load + accumulate                       |
| `poisson_disk_3d`             | `gaussian`             | Bridson sampler                                          |
| `draw_gaussians_with_poisson` | `gaussian`             | Poisson centres + uniform-randomly-drawn parameters      |

---

## 5. Examples

All three runnable examples live in
[`examples/damage_seeding/`](https://github.com/NumerixWeave/NumerixWeave/tree/main/examples/damage_seeding). Each
writes a `damage.vti` that can be opened in ParaView; the slice plots
shown below are produced by `examples/damage_seeding/_visualize.py`.

### 5.1 Example 1 — Gaussian blobs (stochastic defects)

[`examples/damage_seeding/01_gaussian_blobs/run.py`](https://github.com/NumerixWeave/NumerixWeave/blob/main/examples/damage_seeding/01_gaussian_blobs/run.py).
Seeds a regular 64³ node lattice with 40 anisotropic Gaussian defects
whose centres come from a Poisson-disk sample.

```python
import taichi as ti, numpy as np
from tiprpo.pre.damage_seeding import (
    draw_gaussians_with_poisson, seed_damage_with_gaussians,
)

ti.init(arch=ti.cpu)
nx = ny = nz = 64;  h = 1.0
position = ti.Vector.field(3, dtype=ti.f32, shape=nx*ny*nz)
damage   = ti.field(dtype=ti.f32, shape=nx*ny*nz)
# ... fill `position` with regular grid coords ...

params = draw_gaussians_with_poisson(
    K=40,
    min_corner=np.array([4*h, 4*h, 4*h], dtype=np.float32),
    max_corner=np.array([(nx-4)*h, (ny-4)*h, (nz-4)*h], dtype=np.float32),
    min_distance=6.0*h,
    ranges={
        "cx": (2*h, 4*h), "cy": (2*h, 4*h), "cz": (2*h, 4*h),   # flat-top cutoff radii
        "dx": (1.5*h, 3.5*h), "dy": (1.5*h, 3.5*h), "dz": (1.5*h, 3.5*h),  # Gaussian sigmas
        "steepness": (12.0, 18.0),
    },
    seed=2025,
)

seed_damage_with_gaussians(
    position=position, damage=damage,
    params_np=params, grid_cell_size=4.0*h,
    default_steepness=15.0, gaussian_threshold=1e-4, pad=2.0*h,
)
```

**Output stats** (`max d`, fraction of cells above thresholds):

| max(d) | frac d>0.1 | frac d>0.5 | grid     |
|--------|------------|------------|----------|
| 1.000  | 0.049      | 0.022      | 63³ cells |

Max-intensity projections (`xy`, `xz`, `yz`) of the seeded damage:

![Gaussian blobs](https://raw.githubusercontent.com/NumerixWeave/NumerixWeave/main/examples/damage_seeding/01_gaussian_blobs/assets/slices.png)

### 5.2 Example 2 — PF-CZM penny crack

[`examples/damage_seeding/02_pf_czm_penny_crack/run.py`](https://github.com/NumerixWeave/NumerixWeave/blob/main/examples/damage_seeding/02_pf_czm_penny_crack/run.py).
Plants a disc of radius $6\ell_0$ in the $z=z_c$ plane, relaxed against
the PF-CZM balance on a 96³ local FFT grid.

```python
import numpy as np
from tiprpo.pre.damage_seeding import PF_PatternSeeder, PFCZMSeederFFT

ell0 = 0.5e-3;  Gf = 100.0;  ft = 3.0e6;  E0 = 30.0e9
seeder = PFCZMSeederFFT(ell0=ell0, Gf=Gf, ft=ft, E0=E0)
pat    = PF_PatternSeeder(seeder)

grid_size = (96, 96, 96);  spacing = ell0 / 3.0
centre = np.array(grid_size, dtype=float) * spacing * 0.5

# query points = the seeder's own local grid -> dense voxel field back
xs = (np.arange(grid_size[0]) + 0.5) * spacing
ys = (np.arange(grid_size[1]) + 0.5) * spacing
zs = (np.arange(grid_size[2]) + 0.5) * spacing
X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
Npoints = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

out = pat.run_penny(
    d0=0.98, xyz=centre, Npoints=Npoints,
    center=centre, normal=[0.0, 0.0, 1.0],
    radius=6.0*ell0, ell0=ell0, profile="gaussian",
    grid_size=grid_size, spacing=spacing,
    residual_tol=1e-4, use_laplacian_history=True,
)
print(out.result.ok, out.result.message)
d = out.result.d_points.reshape(grid_size)   # damage field
H = out.result.H_points.reshape(grid_size)   # history floor
```

**Output stats**:

| max(d) | frac d>0.5 | residual_inf (p99 cl) | grid       |
|--------|------------|-----------------------|------------|
| 0.973  | 0.0058     | rim-dominated         | 96³ cells  |

Three orthogonal mid-slices through the seeded damage field:

![PF-CZM penny crack](https://raw.githubusercontent.com/NumerixWeave/NumerixWeave/main/examples/damage_seeding/02_pf_czm_penny_crack/assets/slices.png)

The `xy` plane (`z = mid`) shows the disc; the `xz` and `yz` planes show
the $\ell_0$-thick smeared region.

**Config-driven explicit<->implicit swap.** `02_pf_czm_penny_crack` is
config-driven: `run.py` loads `config.yaml` into
`DamageSeedingConfig` and builds the seeder via `SeederFactory.create`.
`config.yaml`'s `seeding.equilibrium.method: explicit_fft`
(default) uses the intrinsic FFT relaxation shown above;
`config_implicit.yaml` (`method: implicit`) equilibrates the same seed cap
through an injected `tisolvers.damage.FISTASolver` instead — see
[`examples/damage_seeding/README.md`](https://github.com/NumerixWeave/NumerixWeave/blob/main/examples/damage_seeding/README.md#config-driven-explicit-implicit-equilibrium-swap-examples-02-03)
for the full swap walkthrough, the injection wiring, and how to read the
resulting (honestly `converged=False`, but admissible) equilibrium
diagnostics at these real material scales.

### 5.3 Example 3 — PF-CZM curved band (full ring)

[`examples/damage_seeding/03_pf_czm_curved_band/run.py`](https://github.com/NumerixWeave/NumerixWeave/blob/main/examples/damage_seeding/03_pf_czm_curved_band/run.py).
Plants a circumferential surface defect at ring radius $10\ell_0$ with
$t_y \!=\! 10^3\,\ell_0$ to recover the **full ring** mode.

```python
out = pat.run_curved_band(
    d0=0.99, xyz=centre, Npoints=Npoints,
    center=centre, normal=[0.0, 0.0, 1.0],
    radius=10.0*ell0,
    tx=1.5*ell0,     # in-plane radial thickness
    ty=1.0e3*ell0,   # tangential thickness -> full ring (set small for arc)
    tz=ell0,         # out-of-plane thickness
    ell0=ell0, profile="gaussian",
    grid_size=(96, 96, 64), spacing=ell0/3.0,
    residual_tol=1e-4, use_laplacian_history=True,
)
```

**Output stats**:

| max(d) | frac d>0.5 | grid           | ring mode  |
|--------|------------|----------------|------------|
| 0.895  | 0.0023     | 96 × 96 × 64   | full ring  |

![PF-CZM curved band](https://raw.githubusercontent.com/NumerixWeave/NumerixWeave/main/examples/damage_seeding/03_pf_czm_curved_band/assets/slices.png)

The `xy` slice shows the closed ring at $\rho = R$; the `xz` and `yz`
slices intersect the ring at two points each — the cross-sections show
the $\ell_0$-thick out-of-plane decay.

**Config-driven explicit<->implicit swap.** Like example 2,
`03_pf_czm_curved_band` is config-driven with a matching `config.yaml` /
`config_implicit.yaml` pair — see example 2's callout above and
[`examples/damage_seeding/README.md`](https://github.com/NumerixWeave/NumerixWeave/blob/main/examples/damage_seeding/README.md#config-driven-explicit-implicit-equilibrium-swap-examples-02-03).

---

## 6. Interpreting the PF-CZM `ok` flag

`PFCZMSeederFFT.run` returns `ok = False` when *any* of these is true:

1. **Edge leakage** — `max(d)` inside an
   `edge_band_factor · ell0`-thick boundary band exceeds `edge_tol`. Fix
   by enlarging the local grid or shrinking the seed.
2. **Residual quality fails** — measured as
   `p99(|residual|) ≤ 10 · residual_tol`
   on the seeded support `d ≥ d_active`.
3. **Excess clamping** — `frac_need_clamp > 1e-3`, i.e. more than 0.1%
   of seeded voxels had $H_{\text{raw}} < 0$ (or $< Y_0$) and needed
   the physical floor.

The emitted damage field is *still usable* even when `ok=False`; the
flag is a quality signal. For production use, **accept on `p99` and
`frac_need_clamp`**, not on the raw `inf`-norm (which is typically
dominated by a single rim voxel at the active-set boundary). Always
hand the FE consumer the `H_seed_floor_points` array to prevent the
seed from healing in step 0.

---

## 7. Where to go next

- **Consumer wiring (`tifem`)** — `tifem.Sim_managers.initial_damage`
  accepts `physics.damage.initial_damage` entries of type
  `{gaussian, pattern, voxel}`. Pattern names are `penny`,
  `cylinder_conic`, `curved_band`, `sphere`, `ellipsoid`, and
  `superellipsoid`.
- **Consumer wiring (`tifft`)** — `tifft.Sim_managers.initial_damage`
  accepts `physics.damage.initial_damage` entries of type
  `{voxel, pattern}`. Pattern names are `penny`, `cylinder_conic`,
  `curved_band`, `sphere`, `ellipsoid`, and `superellipsoid`. Voxel-mask
  ingest remains available; an NPZ written by the Gaussian-blob example
  is already in the right shape.
- **PFAT models** — `pattern_seeder.PF_PatternSeeder` includes
  TYPE_CHECKING-guarded stubs for `PFAT1SeederFFT` / `PFAT2SeederFFT`
  variants; those alternate degradation functions can be dropped into
  `PFCZMSeederFFT` by overriding `omega_prime` / `alpha_prime`.

---

*Source: `libs/tiprpo/src/tiprpo/pre/damage_seeding/` (this directory).*

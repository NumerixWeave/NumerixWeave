# Demo 26 — Zhang et al. (2023), §4.3: expanding SS304L shell, coupled spall + ASB

H. Zhang, H. Peng, X.-Y. Pei, J.-Y. Wu et al., *Phase-field modeling of coupled spall and
adiabatic shear banding and simulation of complex cracks in ductile metals*, J. Mech. Phys.
Solids **172** (2023) 105186, §4.1 and §4.3 (after the Lovinger et al. 2011 experiment).

A thick SS304L ring (R_i = 1.75 mm, R_o = 2.5 mm) is driven by a two-stage square-wave
pressure on its inner surface (Fig. 8). The first 5 GPa pulse spalls the wall near
mid-thickness at ~0.3 µs; the sustained second stage expands the shell, adiabatic shear bands
(ASBs) nucleate at the inner surface at ~3.7 µs and the shell fragments. The model is the
paper's §3 in full: Mie-Grüneisen pressure, Johnson-Cook J2 plasticity in effective stress,
two phase fields (spall `d_t`, ASB `d_s`) coupled through `d = 1 − (1 − d_t)(1 − d_s)`.

```
        y (sym_x: u_x = 0 on x = 0)
        |
        |  ___ outer r = 2.5 mm (free; 5 velocity probes)
        | /
        |/ ___ inner r = 1.75 mm: p(t) (Fig. 8)
        +---------- x (sym_y: u_y = 0 on y = 0)
   quarter ring, u_z = 0 on z_min / z_max
```

## Run

```bash
uv run python run.py                                   # config.yaml: quick 2-D, h = 25 um, ~4 min CPU
uv run python postprocess.py results/demo26_zhang2023_shell_quick
TI_BACKEND=cuda uv run python run.py config_2d.yaml    # 2-D at the paper's h = 5 um
TI_BACKEND=cuda uv run python run.py config_3d.yaml    # 3-D shell, 1 mm high, 4 us
TI_BACKEND=cuda uv run python run.py config_3d_subcycled.yaml  # same, damage subcycling (opt-in)
```

`run.py` builds the mesh with `gen_mesh.py` on first run (`meshes/`, gitignored), records the
radial velocity of five seeded outer-surface nodes and the damage maxima every
`--probe-every` steps into `<output>/outer_surface_velocity.csv`, and ends with
`postprocess.summarize` (`summary.json`; `crack_map.png` from `postprocess.py`).

| config | mesh | HEX8 | nodes | horizon |
|---|---|---|---|---|
| `config.yaml` (quick) | 2-D, h = 25 µm | 30 × 158 × 1 = 4,740 | 9,858 | 4.5 µs |
| `config_2d.yaml` | 2-D, h = 5 µm (paper) | 150 × 786 × 1 = 117,900 | 237,674 | 4.5 µs |
| `config_3d.yaml` | 3-D, h = 10 µm, 1 mm high | 75 × 393 × 100 = 2,947,500 | 3,024,344 | 4 µs |

`config_3d.yaml` integrates the HEX8 with 2 × 2 × 2 points and each point's own `det F`, which
locks under isochoric plastic flow. Two variants of it change only the element:
`config_3d_fbar.yaml` (`mesh.volumetric: fbar`) and `config_3d_hourglass.yaml` (one-point HEX8,
`mesh.hourglass_control: deviatoric_fluctuation`). The F-bar run stalled at 1.84 µs: at the
inner-surface roots of the shear bands single Gauss points inverted (point `det F` down to
-1.85) while the element dilatation stayed at 1, because the shear damage removes the
deviatoric stiffness that is the only resistance of those modes under F-bar. tifem stops
such a run with an error naming the element. `config_3d_fbar.yaml` is kept as the record of
that run; F-bar on this model needs `damage.erosion.min_jacobian`, and
`config_3d_hourglass.yaml` is the tested element (docs/apps/tifem/workflows/fbar-hex8.md,
"Limits").

`config_3d_no_eos.yaml` is `config_3d.yaml` without the Mie-Grüneisen EOS: the pressure is the
elastic `K_el ln J` (`K_el = ρ0 C0²`), and the spall drive is the tensile elastic volumetric energy.

### On several GPUs (experimental)

`config_3d_ranks.yaml` is `config_3d.yaml` cut along x into one piece of equal element count per
GPU. Build the mesh first and start one process per GPU, both from this folder:

```bash
uv run python gen_mesh.py --h 10e-6 --height 1e-3 --out meshes/shell_3d_h10um.inp
TI_BACKEND=cuda NW_TIDIST_TRANSPORT=nccl TI_FAST_MATH=0 \
  uv run torchrun --standalone --nproc-per-node=4 -m tifem.parallel config_3d_ranks.yaml
```

This needs `nw-tidist[torch]`. Without a GPU, `uv run python -m tidist.loopback -n 2
tifem.parallel config_3d_ranks.yaml` runs the same command on two CPU ranks; point `mesh.file` at a coarse
mesh first (`gen_mesh.py --h 125e-6 --height 1e-3`), since this one needs about 39 GB of host
memory. Slurm and native NCCL are in `docs/apps/tifem/workflows/entrypoints.md`. `TI_FAST_MATH=0`
is the setting of `run.py`; leave it out when the two need not be compared.

Each rank writes the frames of its own piece to
`results/demo26_zhang2023_shell_3d_ranks/rank<k>/`, and `shards_index.json` maps the pieces to
the whole mesh; nothing joins them into one VTU. The probe CSV and `summary.json` of `run.py` are
not written, and `postprocess.py` does not read the pieces. Element erosion runs on several GPUs
in both modes; this config uses `mode: delete`.

## Paper → config mapping

| Paper (symbol, eq.) | Value | Source | Config key |
|---|---|---|---|
| ρ0, G0 | 7.9 g/cm³, 71.5 GPa | Table 1 | `Physical.rho`; `Elastic.E = 187.43e9`, `nu = 0.3107` |
| A, B, n, C, ε̇0 (eq. 28) | 0.1 GPa, 1.072 GPa, 0.34, 0.05, 1 s⁻¹ | Table 1 | `Plastic.*` |
| no thermal term in eq. 28 | — | §3.3 | `Plastic.T_melt = 1e12` |
| C0, S1, γ0, α (eqs. 29–30) | 4570 m/s, 1.48, 1.75, 0 | Table 1 | `EOS.*` |
| η_t, η_s | 0.005 µs, 0.01 µs | Table 1 | `pf_viscosity = 5e-9`, `pf_viscosity_asb = 1e-8` |
| b_t, G_tf, f_t (spall) | 10 µm, 1 kJ/m², 2 GPa | Table 1 | `PF_model.params.spall.{b, Gf, ft}` |
| α_t = 2d − d², c_α = π; ω_t (m = 2.5, a2 = 0.1748), a_t = 4 l_ch/(π b_t) (eqs. 16–17) | l_ch = 41.2 µm, a_t = 5.25 | §3.1 | `spall.model: zhang_spall_pfczm`, `volumetric_tangent: eos` |
| ψ⁺_vol = −∫H(−p) p dV/V, H_t (eqs. 19, 23) | full EOS p | §3.2 | `spall.drive: {elastic: true, eos_energy: full}` |
| b_s, G_sf (ASB) | 10 µm, 15.2 kJ/m² (2-D), 7.6 kJ/m² (3-D) | Table 1, §4.3 | `asb.{ell, Gc}` |
| α_s = d², c_α = 2; ω_s = (1−d)²/((1−d)² + a1 d (1 − 0.5 d)) | a1 = 0.8 | eqs. 16–17, Table 1 | `asb: {model: canonical, xi: 0, m: 2, a1: 0.8, a2: -0.5, c_alpha: 2}` |
| ψ_dev = s:s/(4G) + W_p, H_s (eqs. 21, 23) | whole plastic work | §3.2 | `asb.drive: {elastic, plastic, plastic_work: full}` |
| d = 1 − (1 − d_t)(1 − d_s); (1 − d_other) factors (eqs. 1, 15) | — | §3.1 | `pf_type: coupled`, `pf_coupling: coupled` |
| σ = ω_s s − [ω_t H(−p) + H(p)] p I (eqs. 24, 31–32) | — | §3.3 | explicit VPF route + EOS (`CPP_EOS_eff`) |
| explicit central difference + forward-Euler d (eq. 37) | — | §3.4 | `solver_approach: explicit` |
| yield heterogeneity | ±20 % uniform | §4.1 | `yield_scatter_halfwidth: 0.2`, `yield_scatter_seed` |
| R_i, R_o | 1.75, 2.5 mm | §4.1, Fig. 3 | `gen_mesh.py` |
| p(t): 5 GPa for t0 = 0.145 µs, p2 until t1 = 2 µs, then 0 | p2: see below | Fig. 8 | `boundary_conditions.load` (tabular follower pressure on `inner`) |
| h = 5 µm (2-D and 3-D) | — | §4.1 | `gen_mesh.py --h` |

### Inferred, not stated

| Item | Choice | Why |
|---|---|---|
| second-stage pressure p2 | **1.3 GPa** | not in the text. Calibrated on the quick mesh so the inner radius reaches Table 2's R_f = 3.24 mm at the 3.72 µs ASB initiation: p2 = 0.85 GPa → 2.75 mm, 1.3 GPa → 3.21 mm, 1.45 GPa → 3.36 mm. A thin-shell momentum estimate gives 0.84 GPa if the spalled outer layer flies off and 1.43 GPa if it stays attached |
| quarter model with symmetry rollers | θ ∈ [0, 90°] | the paper's ~20 M-element 3-D count at h = 5 µm matches a quarter (a full ring is ~80 M) |
| "fixed" end faces | u_z = 0 on z_min, z_max | plane strain in 2-D; the 3-D faces read as axially constrained |
| ν | 0.3107 | with G0 makes K_el = ρ0C0² = 165 GPa; the EOS owns the pressure, K_el enters only the CFL fallback |
| yield scatter | per-element multiplier of the whole yield function R(ε_p, ε̇) | §4.1 says "yield strength" varies ±20 %; scaling A alone would leave the hardening uniform |
| Taylor–Quinney χ, c_p | 0.9, 500 J/(kg K) | not given; χ heats E (eq. 29), c_p only the temperature output |
| EOS internal energy E | χ × the plastic work the degraded deviator does, per reference volume (χ J ω_s σ_y,eff dε_p) | not given in the paper; first law (`EOS.energy: plastic_work`). The ASB drive keeps the undegraded work W_p as its own history (`w_p_dev`). `EOS.energy: full` would add −∫p dV |
| κ (residual stiffness) | 0 | eq. 22; κ = 1e-5 and 1e-3 do not move the fragment divergence (see Limits) |

## Expected results (paper)

| Feature | Paper | Quick run (h = 25 µm, p2 = 1.3 GPa, CPU) |
|---|---|---|
| spall onset / outer-surface pullback | 0.24–0.33 µs (Fig. 11, 13) | first d_t at 0.25 µs, pullback minimum at 0.30 µs |
| spall plane | near mid-thickness | all 90 angular bins, mean depth 0.55 of the wall |
| ASB initiation at the inner surface | 3.72 µs (Table 2) | d_s > 0.9 at 2.86 µs |
| inner radius at ASB initiation | R_f = 3.24 mm (Table 2) | 3.21 mm at 3.72 µs (the p2 calibration) |
| probe-trace bifurcation (ASB) | ~3.3 µs (Fig. 13) | 3.68 µs (p2 = 0.85 GPa run) |
| ASBs per quarter, spacing | 18, 0.2 mm (Table 2; eq. 38 gives 0.235 mm) | 8–9 (mesh-limited: h = 25 µm > b_s / 2; counted as `d_s > 0.5` runs by the earlier script, not recounted with the prominence rule) |

How the script counts bands: `postprocess.py` takes the node ring nearest 10 % of the wall from
the inner surface on the lowest z plane (and on the middle plane when the mesh has three or more
z levels) and counts the peaks of `d_s` along θ whose prominence is at least
`ASB_PROMINENCE = 0.2` (`asb_bands_per_quarter`, `asb_bands_per_quarter_mid_z`). A peak on a
symmetry plane (θ = 0 or 90°) is half a band of the full ring and counts 0.5. A `d_s > 0.5` run
count is not used: in the 3-D runs the whole ring sits above 0.5, so it returns 1 or 2. The
summary also carries the ring's median `d_s` (`asb_background_ds_median`) and the fraction above
0.5 (`asb_fraction_ds_gt_0p5`), so bands on a damaged background can be told from isolated ones.
Measured on the final frames (4 µs, h = 10 µm, 3-D): a first run gives 12 bands per quarter on the
lowest plane and 10.5 on the middle plane (median `d_s` 0.66 and 0.67; 99 % of the ring above
0.5); a second run gives 12 and 11.5 (median 0.66 and 0.67; 98 % and 99 % above 0.5). The count
depends on the threshold: on the lowest plane of the first run it is 17, 16, 14, 12, 9 and 8 for
prominence 0.05, 0.1, 0.15, 0.2, 0.3 and 0.4 (second run: 15, 15, 13, 12, 11, 9). Paper: 18 per
quarter at h = 5 µm.

The quick mesh is 5× coarser than b_s/2, so band count and spacing are the paper's only at
h = 5 µm (`config_2d.yaml`); the timings of spall and the expansion are already resolved.

## Limits

* **Fragment divergence without erosion.** Past ~4.7 µs on the quick mesh fully damaged
  fragments invert and the displacement goes NaN (κ = 0: NaN at 4.67 µs; κ = 1e-5 on both
  fields: 4.73 µs; κ = 1e-3: 5.2 µs); the elements that blow up are the spall band's (d_t = 1
  leaves no shear stiffness). The shipped horizons stop at 4.5 µs, which covers Fig. 11's
  4.41 µs slice.
* **6 µs needs compression-only erosion.** `damage.erosion` with `mode: compression_only`
  (`docs/apps/tifem/workflows/element-erosion.md`), `field: combined`, `phi_threshold: 0.95`,
  `min_jacobian: 0.1` runs to 6 µs. The eroded spall band (onset 0.34 µs) keeps carrying
  pressure, so the expansion is the no-erosion one (R_i = 3.20 mm at 3.7 µs, paper 3.24 mm;
  R_i/R_o = 4.22/4.76 mm at 6 µs); 342 elements eroded, 52 of them deleted by the stability
  guard from 4.0 µs, none frozen; 14 fragments (12 of ≥ 100 elements) and 8 ASBs per quarter
  at 6 µs (mesh-limited, paper 18); the erosion ledger closes to 6e-15. Under `mode: delete`
  the same block lets the main body overrun the spall layer (R_i = 3.96 mm at 3.7 µs), and
  eroding only the shear field (either mode) starts too late (4.75 µs) and still diverges at
  ~4.8 µs. The probe-trace bifurcation criterion (5 % spread held 0.3 µs) is not met in any
  quick run (spread ≤ 7 %).
* **Time step.** The paper quotes dt ≈ 1e-9 s; the forward-Euler damage limit
  `dt ≤ cfl η_t h²/(12 b²)` with η_t = 5e-9 s, b = 10 µm, h = 5 µm is ~1e-10 s, which tifem's
  `dt: auto` enforces (h = 5 µm: ~2.5e-11 s at cfl 0.5).
* **3-D element collapse.** Without erosion the h = 10 µm run (`config_3d.yaml`) reached
  3.24 of 4 µs, then stopped with `ExplicitDtCollapse`: one element on the spall plane was
  crushed from 0.127 to 0.001 of its CFL length in ~5 ns, and the explicit dt follows that
  length. `config_3d.yaml` therefore enables the collapse trigger alone (`damage.erosion` with
  `phi_threshold: null`, `min_cfl_ratio: 0.1`, `mode: delete`): no element is eroded for its
  damage, as in the paper's model, and only an element whose length falls below 0.1 of its
  reference is deleted. At 3.2 µs no element was below 0.1 and 197 were below 0.2.
* **3-D memory.** On the CPU backend the host RSS grows by ~13 KB/element (M2): h = 10 µm
  (2.95 M HEX8) needs ~39 GB of host memory, and the paper's h = 5 µm 3-D mesh (23.6 M) would
  need ~310 GB. On CUDA (A100, f64) the 2.95 M-element mesh peaked at 7.8 to 8.1 GB of GPU
  memory in five runs, about 2.5 KiB per element after a 0.6 GB context. Scaled linearly (an
  estimate, not a run), the 5 µm mesh would need about 58 GB, so it does not fit a 40 GB card.
* **HEX8 volumetric locking.** Fully integrated HEX8 under isochoric flow carries a per-GP
  pressure checkerboard; the EOS pressure and its energy path integral use the GP `J` through
  the single seam `MechanicalVPFIntegrator._volumetric_J` (where a mean-dilatation variant goes).

## Cost

| run | HEX8 | dt (governing limit) | steps | CPU | CUDA |
|---|---|---|---|---|---|
| quick, 4.5 µs | 4,740 | 6.3e-10 s at step 0 (spall diffusion), then the damage reaction limit: 5.9e-10 s from step 373, 1.2e-11 s at step 1.3e5 (P-wave bound 1.5e-9 s at start, 2.9e-10 s at the end) | 137,684 | 1059 s (measured, 24-core arm64) | not estimated |
| 2-D h = 5 µm, 4.5 µs | 117,900 | not measured on this version | not measured on this version | not measured on this version | not measured on this version |
| 3-D h = 10 µm, 4 µs | 2,947,500 | 9.9e-12 s at 3.2 µs falling to 5.5e-12 s (damage reaction limits; P-wave bound 6.2e-11 s at the end) | 220,357 (measured) | not measured on this version | 9 h 06 min (measured, one A100) |

The 3-D row is a completed A100 run (0.125 s/step to about 3.3 µs, slower after the first
erosion). Rows marked not measured have no run on the
current version.

### Damage subcycling (opt-in)

`config_3d_subcycled.yaml` is `config_3d.yaml` plus `solver.time.damage_subcycling`: the step
follows the P-wave limit and both damage fields advance in sub-sweeps inside it
(`docs/apps/tifem/workflows/forward-euler-damage-subcycling.md`). The pinned configs are
unchanged. The same block can be added to any config:

```yaml
solver:
  time:
    damage_subcycling: {enabled: true, max_substeps: 32, max_damage_increment: 0.05}
```

Quick config (4,740 HEX8, to 4.5 µs), CPU (24-core arm64), measured on this commit:

| | steps | damage sweeps | wall | spall onset (d_t > 0.5) | shear d_s > 0.5 | crack energy spall / shear |
|---|---|---|---|---|---|---|
| unsubcycled | 137,684 | 137,684 | 1064 s | 0.2665 µs | 2.266 µs | 4.087e-4 / 8.426e-3 J |
| subcycled | 5,495 | 118,148 | 310 s | 0.2712 µs | 2.256 µs | 3.989e-4 / 8.850e-3 J |

Outer-surface radial velocity of the five probes: 16 m/s RMS difference over 4.5 µs (peak
~470 m/s), 83 m/s at most at one probe around the spall pullback. The mean damage of each field
agrees to 2.6 %; the band positions differ (h = 25 µm > b = 10 µm, so the bands are one element
wide and mesh-set). Part of the difference comes from the mechanical step itself (mean 3.3e-11 s
against 8.2e-10 s), which was not separated on this config. The 3.4x wall-time gain on this small
mesh is above the per-element estimate (about 1.7x at a limit ratio of 8, at most ~1.9x on this
CPU, where one sweep of both fields costs about 1.15 mechanical steps) because per-step overhead
dominates at 4,740 elements. Not measured: the 2-D h = 5 µm and the 3-D runs, and any GPU timing.

## Regression test

`apps/tifem/tests/regression/test_demo26_zhang2023_expanding_shell.py` runs `config.yaml` to
0.4 µs on the quick mesh and checks: the configs carry the paper model; the follower-pressure
resultant on the inner face equals p·H·(r_90, r_0) at 0.1 µs (5 GPa) and 0.3 µs (p2); spall
damage appears near mid-thickness in every angular sector and none before 0.24 µs, with
d_s < 0.2; the outer-surface pullback occurs before 0.36 µs; damage is bounded; and the yield
scatter has standard deviation 0.2/√3.

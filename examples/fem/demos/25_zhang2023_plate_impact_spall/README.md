# Demo 25 — Zhang et al. (2023), Fig. 6: plate-impact spall verification

H. Zhang, H. Peng, X.-Y. Pei, J.-Y. Wu et al., *Phase-field modeling of coupled spall and
adiabatic shear banding and simulation of complex cracks in ductile metals*, J. Mech. Phys.
Solids **172** (2023) 105186, §4.2.

The paper verifies its coupled model on a plate-impact spall test of OFHC copper whose
"configurations and material parameters refer to Zhang et al. (2021b)" (J. Appl. Phys. 129,
125903), and plots the free-surface velocity of the coupled model, the noncoupled spall model
and the experiment (Fig. 6). This demo runs that test with the model of §3 restricted to the
spall driver (eq. 11 with `d_s = 0` is eq. 14, the noncoupled model): Mie-Grüneisen pressure,
J2 plasticity in effective stress, Zhang PF-CZM spall phase field driven by the tensile
volumetric energy of the full EOS pressure.

**Not reproduced: the coupled-model curve of Fig. 6.** The demo runs the noncoupled
(spall-only) model only. The coupled run needs the copper ASB parameters (b_s, G_sf, a1, η_s),
which the paper does not state; adding it, with ASB, is tracked in issue #984.

```
   z = -0.42 mm        z = 0 (tied)              z = 0.82 mm
   |---- flyer -------|-------- target ---------|  free face: v_fs(t)
   V = 246 m/s  →     at rest                       lateral rollers: uniaxial strain
```

## Run

```bash
uv run python run.py                       # 620 HEX8 (h = 2 um), ~1.0e5 steps: ~15 min CPU
uv run python postprocess.py               # summary.json + free_surface_velocity.png
uv run python run.py config_ss304l.yaml    # Table 1 SS304L in the same configuration
TI_BACKEND=cuda uv run python run.py       # GPU
```

`run.py` builds the column mesh with `gen_mesh.py` on first run (`meshes/`, gitignored) and
records the free-surface velocity every 10 steps into
`results/demo25_zhang2023_A3/free_surface_velocity.csv`, next to the VTU frames.

## Paper → config mapping

| Paper (symbol, eq.) | Value | Source | Config key |
|---|---|---|---|
| ρ0 | 8924 kg/m³ | Zhang 2021b Table II | `materials[0].Physical.rho` |
| C0, S1, γ0, α (eqs. 29–30) | 3910 m/s, 1.51, 2, 0 | Table II | `EOS.C0`, `EOS.S1`, `EOS.gamma0`, `EOS.a` |
| G0 | 46.6 GPa | Table II | `Elastic.E = 125.5e9`, `Elastic.nu = 0.347` |
| yield q (eq. 28) | 0.23 GPa | Table II | `Plastic.A`, `B = C = 0` |
| no thermal softening (eq. 28) | — | §3.3 | `Plastic.T_melt = 1e12` (`1 − T*^m = 1` to 1e-10) |
| η_t | 3.33e-3 µs | Table III | `physics.damage.pf_viscosity = 3.33e-9` |
| b_t, G_tf, f_t | 8.2 µm, 4.5 kJ/m², 1.3 GPa | Table III | `PF_model.params.{b, Gf, ft}` |
| α_t = 2d − d², c_α = π; ω_t, a_t = 4 l_ch/(π b) (eqs. 16–17) | a_t = 56.4 | §3.1 | `model: zhang_spall_pfczm` |
| l_ch = −(dV/V)/dp · G_tf/f_t² | K0 = ρ0C0² = 136.4 GPa | eq. 17 | `volumetric_tangent: eos` |
| ψ⁺_vol = −∫H(−p) p dV/V (eq. 19), H_t (eq. 23) | full EOS p | §3.2 | `drive: {elastic: true, eos_energy: full}` |
| σ = s − [ω_t H(−p) + H(p)] p I (eqs. 31–32) | — | §3.3 | explicit route + EOS (`CPP_EOS_eff`) |
| explicit central difference + forward-Euler d (eq. 37) | — | §3.4 | `solver_approach: explicit` |
| experiment A3: V, flyer, target | 246 m/s, 0.42 mm, 0.82 mm | Table I | `initial_velocity`, `gen_mesh.py` |
| mesh h ≤ b/2 | h = 2 µm (b/h = 4.1) | §4.1 | `gen_mesh.py --h 2e-6` |

The Zhang 2021b tables are transcribed in
[`../20_spall_plate_impact_explicit/reproduction/README.md`](../20_spall_plate_impact_explicit/reproduction/README.md);
that paper is not available here, so the values are as transcribed there (that README cites
the paper as Zhang W., Peng J., Qian L., IJMS 205; the 2023 paper's reference list gives it as
Zhang H., Peng H., Pei X.Y. et al., J. Appl. Phys. 129, 125903).

### Inferred, not stated

| Item | Choice | Why |
|---|---|---|
| which Table I experiment Fig. 6 shows | A3 | the one whose measured spall strength (1.3 GPa) equals the model's f_t; Fig. 6 itself is not identified in the text |
| hardening of OFHC | none (A = 0.23 GPa, B = C = 0) | Table II gives the yield stress only |
| ν (with G0) | 0.347 | the EOS owns the pressure; ν = 0.347 makes the elastic K = 136.7 GPa ≈ ρ0C0² (enters only the CFL estimate) |
| Taylor–Quinney χ, c_p | 0.9, 385 J/(kg K) | not given; χ heats the EOS internal energy E (eq. 29), c_p only the temperature output |
| flyer–target contact | tied interface | the interface stays in compression until the target has spalled |
| coupled-model curve of Fig. 6 | not run | the copper ASB parameters (b_s, G_sf, a1, η_s) are not in the paper; the spall-only curve is the noncoupled curve, which the paper says the coupled one matches up to a "slight deviation after the pullback" |
| EOS internal energy E | χ × the plastic work the degraded deviator does, per reference volume (`EOS.energy: plastic_work`, the default) | not given in the paper; first law. This spall-only model leaves the deviator undegraded (no deviatoric spall closure), so the work is χ J σ_y,eff dε_p; the compression work −∫p dV is not added (≈ γ0 × ½ p ΔV/V ≈ 0.05 GPa at 4.5 GPa). `EOS.energy: full` adds it: arrival 0.205 → 0.202 µs, plateau 252 → 254.5 m/s, σ_sp,acoustic 1.32 → 1.40 GPa, peak d_t 0.89 → 0.91 (CPU, this config) |

## Expected results

Fig. 6's curve values are not in the text, so the reference is the paper's stated
characteristics and the 1-D symmetric-impact estimates built from them:

| Quantity | Reference | Shipped run (h = 2 µm, 1 µs, default config) |
|---|---|---|
| shock pressure ρ0 U_s u_p (u_p = V/2, U_s = C0 + S1 u_p = 4096 m/s) | 4.50 GPa | median −σ_zz behind the front within 3 % of 4.50 GPa (regression test) |
| free-surface arrival L/U_s | 0.200 µs | 0.205 µs |
| free-surface plateau (symmetric impact) | V = 246 m/s | 252 m/s |
| spall plane, distance t_f from the free face | z = 0.40 mm | z = 0.400 mm |
| pullback Δv = 2 σ_sp/(ρ0 C0) for the measured σ_sp = 1.3 GPa | 74.5 m/s | 75.8 m/s (σ_sp,acoustic = 1.32 GPa; spall onset 0.352 µs) |
| after the pullback | scab ringing, period ≈ 2 t_f/c ≈ 0.2 µs | minima at 0.41 and 0.61 µs |

With `EOS.energy: full` (see the EOS-energy row above) the same run gives arrival 0.2024 µs, Δv = 80.2 m/s and σ_sp,acoustic = 1.399 GPa (spall onset 0.359 µs).

`postprocess.py` prints this table for a run and plots v_fs(t) with the reference lines.
`config_ss304l.yaml` swaps in Table 1 (SS304L) in the same configuration (no experiment to
compare with; it checks that the Table 1 spall set spalls: p ≈ 4.6 GPa > f_t = 2 GPa).

## Cost

| run | elements | dt (damage CFL governs) | steps | CPU (M2, measured) | CUDA (estimate) |
|---|---|---|---|---|---|
| h = 4 µm, 0.7 µs | 310 | 3.96e-11 s | 17.7k | 214 s | ~2 min |
| h = 2 µm, 1 µs (shipped) | 620 | 9.9e-12 s | 1.0e5 | ~15 min | ~6–10 min |

Per-step cost is launch overhead, not elements, so the GPU is not faster than the CPU here.

## Regression test

`apps/tifem/tests/regression/test_demo25_zhang2023_plate_impact.py` runs the shipped config
on the h = 4 µm column to 0.45 µs and checks the Hugoniot stress (3 %), the arrival time (5 %)
and plateau (3 %), the spall plane (within 3 h of z = 0.40 mm, flyer intact), the acoustic
spall strength of the pullback (1.0–1.7 GPa) and bounded, irreversible damage.

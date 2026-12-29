# demo_RMT — Johnson–Cook bar necking at ε̇ = 7500 /s

A thin tungsten-heavy-alloy bar, seeded with a 2 % width reduction at
midspan, is pulled apart at ±45 m/s. A neck grows at the seed and, between
about 65 and 80 µs, collapses into a narrow localized band that carries
almost all of the plastic flow while the rest of the bar unloads. The same
problem is computed four ways:

| config | mechanics | heat |
|---|---|---|
| `config_adiabatic.yaml` (default) | explicit central difference | local adiabatic heating at each Gauss point, no conduction |
| `config_thermal.yaml` | explicit, staggered with heat | Fourier conduction, backward Euler |
| `config_thermal_mcv.yaml` | explicit, staggered with heat | Maxwell–Cattaneo–Vernotte (hyperbolic) conduction, τ = 20 ns; `implicit_mcv` is an experimental option, so this config carries `allow_experimental: true` |
| `config_implicit.yaml` | implicit Newmark average acceleration, Newton–Krylov, dt = 100 ns | local adiabatic heating, as `config_adiabatic.yaml` |

`config_thermal_short.yaml` (12 µs, output every 0.1 µs) and
`config_thermal_60us.yaml` (60 µs) are `config_thermal.yaml` stopped
earlier; their fields are the first 12 and 60 µs of it.

All variants share the geometry, mesh, seed, material, loading and start
temperature, so any difference between them comes from the heat model or
the time integration alone.

## Geometry, mesh and seed

| | Value |
|---|---|
| Length L (x) | 12 mm |
| Width  W (y) | 4 mm, narrowed to 3.92 mm at x = 6 mm by the seed |
| Thickness t (z) | 0.05 mm |
| Element | HEX8, full integration (2×2×2 Gauss, `mesh.integration: full`) |
| Element edge | 0.05 mm |
| Grid | 240 × 80 × 1 = 19 200 elements, 39 042 nodes |
| Point sets | `end_x_neg`, `end_x_pos`, `thickness_low`, `thickness_high` |

The seed scales every node's y coordinate by
`1 − a·exp(−((x − L/2)/w)²)` with a = 0.02 and w = 0.5 mm. It is part of the
mesh, which is not committed: `run.py` builds it on first use, or build it with

```bash
uv run python _gen_mesh.py                 # seeded mesh (default --seed-amp 0.02)
uv run python _gen_mesh.py --seed-amp 0    # uniform bar
```

Why a seed: run.py starts the bar in exact uniform stretching (below), so
a uniform bar has nothing that selects where a neck should form. Without the
seed it stays uniform to round-off long after the nominal stress has passed
its maximum (checked: explicit adiabatic to 80 µs; explicit adiabatic,
Fourier conduction and implicit to 50 µs). Amplitudes tried with the explicit
adiabatic variant (w = 0.5 mm, 80 µs):

| seed a | neck / band |
|---|---|
| 0 | none: PEEQ max/mean ≤ 1.007, and ≤ 1.001 from 20 µs on |
| 0.005 | diffuse neck only (checked at 5000 /s to 100 µs) |
| 0.01 | neck from ~55 µs; band starts at ~80 µs (half the plastic increment in 10 % of the elements) |
| **0.02** | neck from ~45 µs; band from ~70 µs; load collapse by 80 µs |
| 0.05 | band by ~55–60 µs; by 75 µs the band elements have strained so much that dt falls to 0.7 ns |

## Material — tungsten-heavy-alloy reference

| | |
|---|---|
| E | 320 GPa |
| ν | 0.29 |
| ρ | 14 250 kg/m³ |
| Johnson–Cook A, B, n | 670 MPa, 1129 MPa, 0.427 |
| JC C, m | 0.0167, 0.85 |
| ε̇₀, T_ref, T_melt | 550 s⁻¹, 298 K, 1700 K |
| Taylor–Quinney β | 0.9 |
| c_p, k | 285 J/(kg·K), 173 W/(m·K) |

## Loading, boundary conditions and start state

- End faces: `end_x_neg` v_x = −45 m/s, `end_x_pos` v_x = +45 m/s, i.e. a
  nominal strain rate ε̇ = 90 m/s / 12 mm = 7500 /s.
- Both thickness faces: v_z = 0 (one element through the thickness, so plane
  strain).
- Start velocity, written node-wise by `run.py` because the schema's
  `initial_velocity` is constant per region:
  `v_x(x) = ε̇·(x − L/2)`, v_y = v_z = 0. `run.py` reads ε̇ from the two
  end-face entries, so the ramp always matches them. (A ramp that does
  not match, e.g. 5000 /s against ±45 m/s ends, launches waves from the
  ends and moved the band about 5 µs earlier in a test run.)
- Start temperature 298 K (= T_ref) in every variant:
  `physics.thermal.initial_temperature: 298.0`, with `enabled: false` in the
  adiabatic and implicit configs (it seeds the Gauss-point temperature the
  JC softening reads without turning on the heat equation).
- The conduction variants prescribe no temperature anywhere: zero-flux
  surfaces.

## Solver and cost

| config | steps over 80 µs | CPU wall (12 threads, two runs at a time) |
|---|---|---|
| `config_adiabatic.yaml` | 24 475 (dt = CFL limit at factor 0.4: 3.6 ns, falling to 1.5 ns in the band) | 8 min |
| `config_thermal.yaml` | 24 472, each with a CG heat solve | 25 min |
| `config_thermal_mcv.yaml` | 24 463, each with a Newmark MCV heat solve | 38 min |
| `config_implicit.yaml` | 800 (dt = 100 ns), 4–6 Newton iterations each | 16 min |
| `config_thermal_short.yaml` | 3 322 (12 µs) | 5 min |
| `config_thermal_60us.yaml` | not run separately: its 60 µs are those of `config_thermal.yaml` | ≈ 18 min |

The walls exclude VTU and element-dump writing (measured with output off).
The thermal configs give a numeric `dt: 3.687e-9`; on an explicit route that
only caps the step, which takes the smaller CFL limit of the deformed mesh.
f64 throughout.

## What the runs show

Measured every 5 µs from the Gauss-point fields: first the explicit
adiabatic run, then the four variants side by side once the neck forms.
"Band fraction" is the fraction of elements that holds half of the
plastic-strain increment of the preceding 5 µs: 0.5 is uniform flow, a small
number is localized flow. Before 50 µs the variants differ by less than
1.5 % in stress, PEEQ and temperature; the implicit run's mean strain rate
is up to 5 % higher in the first 20 µs, while its 100 ns step averages over
the elastic wave transits (L/c = 2.5 µs).

Explicit adiabatic (`config_adiabatic.yaml`):

| t [µs] | nominal stress [MPa] | mean σxx [MPa] | PEEQ mean / max | band fraction | width at midspan / elsewhere [mm] | T max [K] | ε̇ₚ max [1/s] |
|---|---|---|---|---|---|---|---|
| 5 | 956 | 991 | 0.039 / 0.056 | 0.49 | 3.86 / 3.86 | 310 | 11189 |
| 10 | 1101 | 1181 | 0.079 / 0.109 | 0.49 | 3.73 / 3.73 | 322 | 10207 |
| 15 | 1151 | 1277 | 0.119 / 0.158 | 0.49 | 3.60 / 3.61 | 335 | 9800 |
| 20 | 1176 | 1348 | 0.157 / 0.206 | 0.49 | 3.48 / 3.50 | 348 | 9420 |
| 25 | 1186 | 1405 | 0.194 / 0.253 | 0.48 | 3.37 / 3.39 | 361 | 9136 |
| 30 | 1172 | 1431 | 0.230 / 0.298 | 0.48 | 3.26 / 3.29 | 373 | 9001 |
| 35 | 1159 | 1458 | 0.264 / 0.343 | 0.47 | 3.15 / 3.20 | 386 | 8986 |
| 40 | 1142 | 1479 | 0.298 / 0.388 | 0.46 | 3.05 / 3.12 | 400 | 9143 |
| 45 | 1125 | 1499 | 0.331 / 0.435 | 0.43 | 2.94 / 3.05 | 413 | 9551 |
| 50 | 1105 | 1513 | 0.362 / 0.484 | 0.40 | 2.83 / 2.98 | 428 | 10360 |
| 55 | 1085 | 1525 | 0.393 / 0.540 | 0.35 | 2.71 / 2.93 | 445 | 11844 |
| 60 | 1062 | 1532 | 0.423 / 0.605 | 0.28 | 2.56 / 2.88 | 465 | 14718 |
| 65 | 1036 | 1529 | 0.451 / 0.689 | 0.19 | 2.38 / 2.86 | 491 | 21307 |
| 70 | 989 | 1489 | 0.477 / 0.813 | 0.11 | 2.13 / 2.85 | 530 | 35337 |
| 75 | 842 | 1286 | 0.500 / 1.003 | 0.05 | 1.76 / 2.85 | 590 | 73198 |
| 80 | 663 | 1023 | 0.519 / 1.359 | 0.03 | 1.33 / 2.85 | 702 | 73967 |

The four variants once the neck forms (adiabatic / Fourier / MCV / implicit):

| t [µs] | PEEQ max | band fraction | T max [K] | mean σxx [MPa] | width at midspan [mm] |
|---|---|---|---|---|---|
| 50 | 0.484 / 0.484 / 0.484 / 0.484 | 0.400 / 0.400 / 0.401 / 0.401 | 428 / 426 / 427 / 428 | 1513 / 1513 / 1513 / 1513 | 2.829 / 2.829 / 2.829 / 2.829 |
| 60 | 0.605 / 0.604 / 0.604 / 0.604 | 0.280 / 0.280 / 0.280 / 0.281 | 465 / 463 / 463 / 465 | 1532 / 1532 / 1532 / 1532 | 2.563 / 2.563 / 2.564 / 2.564 |
| 65 | 0.689 / 0.689 / 0.688 / 0.688 | 0.194 / 0.194 / 0.194 / 0.195 | 491 / 489 / 489 / 491 | 1529 / 1529 / 1529 / 1530 | 2.383 / 2.383 / 2.384 / 2.385 |
| 70 | 0.813 / 0.812 / 0.811 / 0.811 | 0.111 / 0.111 / 0.112 / 0.113 | 530 / 527 / 527 / 530 | 1489 / 1489 / 1490 / 1492 | 2.133 / 2.134 / 2.135 / 2.137 |
| 75 | 1.003 / 1.002 / 1.002 / 1.001 | 0.055 / 0.055 / 0.055 / 0.055 | 590 / 587 / 587 / 590 | 1286 / 1286 / 1287 / 1288 | 1.758 / 1.759 / 1.761 / 1.765 |
| 80 | 1.359 / 1.358 / 1.357 / 1.352 | 0.030 / 0.030 / 0.030 / 0.030 | 702 / 701 / 701 / 701 | 1023 / 1023 / 1023 / 1024 | 1.326 / 1.327 / 1.328 / 1.332 |

1. **0–25 µs: uniform plastic stretching.** The bar yields within the
   first µs; PEEQ grows at ~0.0075 per µs everywhere, with the seed
   concentrating it by ~30 % at midspan (PEEQ max/mean ≈ 1.3). The
   nominal stress (mean σxx × current width / initial width) peaks at
   ≈ 1186 MPa at ~25 µs (the Considère
   point: hardening and rate hardening no longer outrun the area loss and
   the adiabatic softening).
2. **25–60 µs: diffuse neck.** The strain increment concentrates in a zone
   about 2 mm wide around the seed; the band fraction falls from 0.48 to
   0.28 and the midspan width falls behind the rest (2.56 mm against
   2.88 mm at 60 µs).
3. **60–80 µs: localization.** The neck collapses into a band
   perpendicular to the load, about 0.5 mm wide at 80 µs. The rest of the
   bar unloads elastically (its width stops changing at 2.85 mm), the
   band fraction falls to 0.03, the strain rate in the band reaches
   7×10⁴ /s, the band heats to ~700 K (T_melt = 1700 K) and the mean σxx
   drops from 1530 to ~1020 MPa.

No inclined (±45°-type) shear band forms within 80 µs: the symmetric seed
selects the symmetric neck mode, and the band that forms is a localized
neck across the width.

**Adiabatic vs Fourier conduction.** Indistinguishable within these 80 µs:
the band peak temperature differs by < 3 K and PEEQ max by < 0.2 %. Heat
leaves a band of width b on the time scale ρ c_p b²/k ≈ 380 µs for
b = 0.4 mm, far longer than the ~15 µs in which the band forms. (Conduction
across a single element, 5.9 µs, only smooths the Gauss-point scatter.)

**MCV.** Indistinguishable from Fourier conduction here (T max within
1 K, PEEQ max within 0.1 %): with τ = 20 ns the heat front moves at
c_T ≈ 46 m/s, but conduction of either kind moves too little heat in 80 µs
to matter at the band. The MCV route is experimental numerics; the demo
shows that it runs through localization, not that it is validated.

**Implicit vs explicit.** With dt = 100 ns (about 28 explicit steps) the
implicit Newmark run follows the explicit one through the whole neck and
band: PEEQ max 1.352 against 1.359 and mean σxx 1024 against 1023 MPa at
80 µs, the band forming at the same time and place. Newton takes 4–6
iterations per step (748 of 800 steps take 5; 6 while the band collapses at
68–70 µs), with no failed step and no cut-back.

## Output

Each run writes, under `output.directory`:

1. **VTU time series** every 0.5 µs (`series.pvd` + per-step files:
   displacement, velocity, stress, strain, peeq, temperature).
2. **Element dumps** of `F`, `PK2`, `C_PK2` (material frame, tensorial
   Voigt). The adiabatic config dumps every 554 steps (about every 2 µs
   before the band, denser inside it), the implicit config every 20 steps
   (2 µs); the thermal configs dump at listed step indices laid out for
   dt = 3.687 ns by `_gen_dump_steps.py`, which therefore fall slightly
   earlier than the listed times once the step is CFL-limited. Every dump
   records its time. `tangent_kind: continuum` (explicit) dumps
   `get_Cep_cpp`, `algorithmic` (implicit) the Newton tangent.

`verify_dump.py` checks one dump folder (S symmetric, C minor symmetries,
det F > 0) and scans the acoustic-tensor margin μ\*;
`_scan_localization.py` runs it over a whole run and `_build_html_report.py`
turns the PEEQ fields into an HTML report.

## Running

```bash
uv run python run.py                              # adiabatic (default)
uv run python run.py config_thermal.yaml          # Fourier conduction
uv run python run.py config_thermal_mcv.yaml      # MCV conduction (experimental)
uv run python run.py config_implicit.yaml         # implicit dynamics
TI_BACKEND=cuda uv run python run.py config_thermal.yaml
```

## What to look at

- **Nominal stress vs elongation**: the maximum at ~25 µs and the drop from
  ~65 µs as the band forms.
- **Midspan width** against the width elsewhere: the neck, then the elastic
  unloading outside it.
- **PEEQ, strain rate and temperature fields** at 60, 70, 75 and 80 µs:
  the band narrowing from ~2 mm to ~0.5 mm.
- **Adiabatic vs conduction temperature** in the band: equal within a few K
  on this time scale.
- **Explicit vs implicit**: the same band from 3 % of the step count.
- **`C_PK2` at an element in the band** (element dumps): the continuum
  tangent through the onset of localization, with `verify_dump.py`'s
  acoustic-tensor margin.

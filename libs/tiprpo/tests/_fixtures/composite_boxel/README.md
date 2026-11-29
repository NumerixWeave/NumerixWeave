# Composite-boxel geometry fixtures

Deterministic fine-label images, pairwise ComBoNormal-compatible HDF5 files,
and expected classification tables for the four-phase composite-boxel bundle
assembler (`tiprpo.pre.microstructure.composite_boxel_bundle`).

## Layout

```text
composite_boxel/
  README.md                 # this file
  SHA256SUMS                # sha256 of every labels.npz and *.h5
  generate.py               # deterministic regenerator (no torch)
  planar_x/
  planar_oblique/
  four_phase_slabs/
  multiphase_junction/
  axis_order_sentinel/
```

Each fixture directory contains:

| File | Role |
|------|------|
| `labels.npz` | Fine phase labels, dataset `phases` (uint8, values in `{0,1,2,3}`) |
| `meta.yaml` | `axis_order`, shapes, `block_shape`, `phase_ids`, pairs present |
| `manifest.yaml` | Pair list: `plus_phase`, `minus_phase`, `path` |
| `combo_*_to_*.h5` | Pairwise ComBoNormal datasets under `/combi/` |
| `expected.json` | Kind counts, runtime IDs, pair fractions, inspection tables |

## Conventions

- **Labels** are stored with `axis_order: xyz` (shape `(nx, ny, nz)`).
- **Pair HDF5** spatial arrays are **`z,y,x`** (what `combo_normal_torch.py`
  writes). The normal's last axis is already **`x,y,z`** and is not reversed.
- **Sign:** `plus_phase: i`, `minus_phase: j` ⇒ binary image maps phase i → 1,
  phase j → 0; `vol_frac` is \(c^+\); `normal` points from i to j.
- **`combimat`:** `0` pure-minus/empty, `1` pure-plus, `2` composite (same
  thresholds as `combo_normal_torch.py`).
- **Runtime IDs**: pure `0–3`, pairs `4–9` in order
  `(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)`, multiphase `10`.
- Fractions in `expected.json` come from **integer fine counts**, then one divide.

## Fixtures

### `planar_x`

- Fine `(12,4,4)`, block `(4,2,2)`, coarse `(3,2,2)` (xyz).
- Phase 0 for \(x<6\), phase 1 for \(x\ge 6\).
- Coarse `cx=0` pure 0, `cx=1` pair 0\|1 with \(c^+=1/2\), `cx=2` pure 1.
- Exact normal plus→minus: **`(1, 0, 0)`**.
- Only the pair `0–1` file (pairs that never occur are omitted).

### `planar_oblique`

- Fine `(8,8,4)`, block `(2,2,2)`, coarse `(4,4,2)`.
- Phase 0 when \(x+y < 8\), else phase 1.
- Exact unit normal plus→minus: **`(1/√2, 1/√2, 0)`**.
- Only pair `0–1`.

### `four_phase_slabs`

- Fine `(8,6,4)`, block `(2,2,2)`, coarse `(4,3,2)`.
- Six dedicated coarse boxels, one per unordered pair, equal split along +x;
  remaining boxels pure 0–3.
- All six pair HDF5 files present; normals `(1,0,0)`.
- Kind counts: 18 pure, 6 pair, 0 multiphase.

### `multiphase_junction`

- Fine `(6,6,4)`, block `(2,2,2)`, coarse `(3,3,2)`.
- Deliberate triple at coarse `(1,1,0)` and quadruple at `(2,1,0)` → runtime id **10**.
- Genuine pure and binary boxels also present.
- **Contamination:** `combo_0_to_1.h5` has `vol_frac=0.5` and `combimat==2` at
  those junction cells, so the assembler tests can show that pair outputs are
  ignored when \(|A(v)|\ne 2\).

### `axis_order_sentinel`

Tiny non-cubic coarse grid **`zyx = (2, 3, 4)`** / **`xyz = (4, 3, 2)`**.

Digit code (not a physical fraction):

```text
vol_frac_zyx[z, y, x] = 100*z + 10*y + x
```

Expected xyz layout is exactly `np.transpose(vol_frac_zyx, (2, 1, 0))`.

Human check:

| zyx slice | values (x →) |
|-----------|----------------|
| `z=0,y=0` | `0, 1, 2, 3` |
| `z=0,y=1` | `10, 11, 12, 13` |
| `z=1,y=0` | `100, 101, 102, 103` |

| xyz after transpose | values (z →) |
|---------------------|----------------|
| `x=0,y=0` | `0, 100` |
| `x=1,y=0` | `1, 101` |
| `x=0,y=1` | `10, 110` |
| `x=3,y=2` | `23, 123` |

Full arrays are in `axis_order_sentinel/expected.json`.

## Regenerate

Requires `numpy`, `h5py`, and `PyYAML` (not tiprpo runtime deps — use
workspace apps or ephemeral uv deps):

```bash
uv run --with h5py --with pyyaml \
  python libs/tiprpo/tests/_fixtures/composite_boxel/generate.py
```

Running twice into a temp directory must reproduce byte-identical binaries
matching `SHA256SUMS`. Do **not** modify
`libs/tiprpo/src/tiprpo/pre/microstructure/combo_normal_torch.py`.

## Tests that use them

`unit/test_composite_boxel_bundle.py` (assembler against `expected.json`) and
`integration/test_pairwise_combo_bundle_hdf5.py` (bundle HDF5 and CLI).

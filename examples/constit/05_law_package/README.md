# A law package to copy

This folder is a complete Python package with one material law, `DoubleVoce`: J2 plasticity
with the yield radius `R(p) = sigma0 + Q1 (1 - exp(-b1 p)) + Q2 (1 - exp(-b2 p))`. NumerixWeave
supplies the return map, the tangent and up to four backstresses; the package supplies `R` and
`dR/dp`. After installation the law can be named in a tifem card like a shipped one. The
interface is experimental.

| File | Content |
|---|---|
| `src/law_template/double_voce.py` | the device code: `radius(p, row)` returns `R` and `dR` |
| `src/law_template/nw_target.json` | the manifest: parameters with units and ranges, file names, hashes |
| `src/law_template/spec/double_voce.yaml` | the law in words, for the reader; a generator keeps its input here |
| `src/law_template/reference/double_voce.json` | values of `R` and `dR` from the formula |
| `update_package.py` | writes the reference file and the hashes |
| `run.py` | pulls one material point with the installed law |
| `LICENSE` | the licence text of this template (MIT) |

## 1. Write the law

Copy the folder out of the repository. These are all the places to change. `check` names the
place when two of them disagree.

| What | Where |
|---|---|
| Distribution name, such as `my-laws` | `name` in `pyproject.toml` |
| Package name, such as `my_laws` | the folder `src/law_template`; `module-name` and the value of the entry point in `pyproject.toml` |
| Law name, such as `MyLaw` | the key of the entry point in `pyproject.toml`; `name` in `nw_target.json`; `name` in the spec file, for the reader |
| Device class and file | the class in `double_voce.py`, and `device` in `nw_target.json` as `file.py:Class` |
| Spec and reference file names, if you rename the files | `spec` and `reference` in `nw_target.json` |
| Formula | `radius` in the device file, `radius` in `update_package.py`, the spec file |
| Parameters | their order in the device file, `parameters` and `p_max` in `nw_target.json`, `CASES` in `update_package.py` |
| Licence, which is yours to choose | `licence` in `nw_target.json`, the first line of the device file, `license` in `pyproject.toml`, the text in `LICENSE` |

- The law name must be unique among the installed laws and must not be one of NumerixWeave's
  own names. Upper and lower case count as equal there.
- Parameters are read from `row` in the order of the manifest. Write every real constant as
  `ti.f64(...)`. `dR` is the exact derivative of `R`; `R > 0`, `dR >= 0` and an `R` without
  jumps are needed up to `p_max`.
- Over the `CASES`, every parameter takes at least two different values besides 0 and 1.
- `version` of the item must change whenever its results change.

Then run `python update_package.py`; it writes the reference file and the hashes. MechDSL can
generate such a package from a formula; it is not needed for this one.

## 2. Check it

```bash
python -m ticonstit.user_law.check .
```

The command reads the files, compiles the law on the CPU and compares it with the reference
file and with differences at many sampled points. It takes about a minute and ends with exit
code 0 or 1.

## 3. Install it

```bash
pip install .
python -m ticonstit.user_law.check law-template
python -m ticonstit.user_law.check --list
```

An installed law is ordinary Python code and runs with your rights. Install laws only from
sources you trust.

## 4. Use it

`python run.py` runs one material point; it reads the law name and the parameters from the
files above. In a tifem configuration:

```yaml
allow_experimental: true
materials:
  - id: 0
    regions: [0]
    type: Law
    Physical: {rho: 7850.0}
    Elastic: {E: 200.0e9, nu: 0.3}
    Law:
      name: DoubleVoce
      params:
        sigma0: 250.0e6
        Q1: 120.0e6
        b1: 40.0
        backstress: []          # or up to four entries {C: ..., gamma: ...}
```

`Q2` and `b2` have defaults in the manifest and may be left out. The run records the package,
its version and the hashes of its files in `run_metadata.json`. See
[Laws with their own state](https://github.com/NumerixWeave/NumerixWeave/blob/main/docs/libs/ticonstit/user_laws.md#laws-from-installed-packages)
in the NumerixWeave documentation.

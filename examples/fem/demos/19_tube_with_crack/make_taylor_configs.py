#!/usr/bin/env python3
"""
Config generator for the Taylor-tube spall demo suite, written in the
EXACT schema of the user's solver (cf. demo 17 config.yaml).

Key schema facts honored:
  - mesh: Abaqus .inp, hex8, scale_factor mm->m, named regions
          (impact_face, free_face, ...). BC regions are MESH SETS.
  - defects are NOT meshed: they are `initial_damage` patterns under
    physics.damage. Orientation/location therefore vary by CONFIG ONLY,
    so the entire suite uses ONE mesh.
  - materials: list; Elastic/Plastic/Thermal/PF_model with the
    zhang_spall_pfczm preset (Gf, ft, b).
  - phase-field: spall-only, history approach, CG linear solve.
  - BCs: initial_velocity (whole body) + dirichlet cosine_ramp on
    impact_face; YAML anchor for the impact speed.
  - impact axis = z (matches demo 17).

This script writes one YAML per case + baselines. It does NOT build meshes.
The mesh (single, shared) must provide hex8 elements and these node sets:
    impact_face  (z = 0 face)
    free_face    (z = L face)        [optional, for probing]
    all          (whole body, for initial_velocity)
plus the usual region id 0 for the single material.

Geometry recast as a hollow cylinder, impacting along z:
    OD = 6 mm, L = 8 mm fixed; bore varies by case (sub-study B).
    Axial spall plane (1D, tau=1us ramp, c_l=5850): z ~ 5.08 mm.

Run:  python3 make_taylor_configs.py [out_dir]
"""

import os
import sys

try:
    import yaml
except ImportError:
    sys.exit("pyyaml required: pip install pyyaml")

# ---------------------------------------------------------------------
# Fixed physical constants / geometry (mm in comments, SI in values)
# ---------------------------------------------------------------------
OD_M = 6.0e-3
L_M = 8.0e-3
Z_SPALL = 5.08e-3  # 1D axial spall-plane estimate
Z_OFFSET = 3.6e-3  # location-pair no-fail offset (toward impact)
IMPACT_V = -250.0  # m/s along -z (matches demo 17 style)
RAMP_END = 5.0e-6  # cosine-ramp duration on impact face

A_CRACK_M = 300.0e-6  # demo penny DIAMETER; radius = A/2 = 150 um
PF_B = 5.0e-4  # material phase-field length b (zhang_spall_pfczm)
PF_FT = 0.85e9  # material spall strength ft
# The seed is the material's own PF-CZM crack: same family, length and
# {Gf, ft, E}, so the history floor the seeder inverts is an equilibrium of the
# material law (as in demos 12/14/17, ell0 = b). A seed length below b (the
# earlier 50 um) is not: the first PF solve at b = 500 um redistributes it, and
# the ~100 um mesh does not resolve 50 um (ell0/h = 0.5). The PF cannot carry a
# crack sharper than b, so the 300 um penny is the seed's d0 core and the damage
# band around it is ~b wide.
SEED_ELL0 = PF_B
# PF_B is above the onset-convexity limit of the zhang_spall_pfczm law for this l_ch, so the
# configs carry the override with the facts as a comment.
PFCZM_OVERRIDE_COMMENT = (
    "# b = 0.0005 is above the onset-convexity limit b <= 0.0002623 for l_ch = 0.000654 "
    "(a1 = 1.665 < 3.175): damage onset is discontinuous."
)
SEED_SPACING = SEED_ELL0 / 3.0  # ~167 um (demo 17 ell0/3 rule)


def r_mid(bore_m):
    """Mid-wall radius for a given bore."""
    return 0.5 * (OD_M / 2.0 + bore_m / 2.0)


# ---------------------------------------------------------------------
# Building blocks shared by every case (verbatim-style from demo 17)
# ---------------------------------------------------------------------
def base_config(name, bore_m, results_dir):
    """Everything except the per-case initial_damage block."""
    tag = round(bore_m * 1e3 * 10)
    return {
        "name": name,
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {
            "file": f"meshes/taylor_tube_bore{tag}.inp",
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1.0e-3,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "spall",
                # PF-CZM cohesive degradation is non-convex, so the nodal PF
                # problem MUST be solved with the bound-constrained damage
                # solver (FISTA enforces d in [0,1]). The unconstrained
                # `history` + CG path produces an indefinite operator whose
                # solve is invalid (irreversibility silently masks it).
                "solver_approach": "damage_solver",
                "pf_viscosity": 0.0,
                # initial_damage filled in per case
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "JohnsonCook",
                "Elastic": {"E": 210.0e9, "nu": 0.30, "rho": 7850.0},
                "Plastic": {
                    "A": 792.0e6,
                    "B": 510.0e6,
                    "n": 0.26,
                    "C": 0.014,
                    "m": 1.03,
                    "edot0": 100.0,
                    "T_ref": 293.0,
                    "T_melt": 1793.0,
                },
                "Thermal": {
                    "thermal_expansion": 12.0e-6,
                    "specific_heat": 450.0,
                    "QT_factor": 0.6,
                    "conductivity": 50.0,
                },
                "PF_model": {
                    "pf_type": "spall",
                    "params": {
                        "model": "zhang_spall_pfczm",
                        "Gf": 2.7e3,
                        "ft": PF_FT,
                        "b": PF_B,
                        "volumetric_tangent": "elastic_bulk",
                        "kappa": 1.0e-8,
                        "eta_d": 1.0e-6,
                    },
                },
            }
        ],
        "boundary_conditions": {
            "initial_velocity": [
                {"region": "all", "components": ["z"], "value": IMPACT_V},
            ],
            "dirichlet": [
                {
                    "field": "velocity",
                    "region": "impact_face",
                    "components": ["z"],
                    "value": {
                        "type": "cosine_ramp",
                        "start": IMPACT_V,
                        "end": 0.0,
                        "t_start": 0.0,
                        "t_end": RAMP_END,
                    },
                },
            ],
        },
        "solver": {
            "time": {
                "total": 200.0e-6,
                "dt": "auto",
                "cfl_factor": 0.6,
                "integrator": {"type": "central_difference"},
            },
            "mechanical": {"type": "explicit_central_diff"},
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": 1,
                "stagger_tol": 1.0e-4,
                "phi_solver": {
                    "type": "fista",
                    "rtol": 1.0e-5,
                    "maxiter": 500,
                    "preconditioner": "diagonal",
                },
            },
        },
        "output": {
            "directory": results_dir,
            "mode": "time_interval",
            "time_interval": 1.0e-6,
            "frequency": 50,
            "format": "vtu",
            "fields": [
                "displacement",
                "velocity",
                "stress",
                "strain",
                "phase_field",
                "peeq",
                "temperature",
            ],
        },
        "debug": {"step_diagnostics_csv": f"{results_dir}/step_diagnostics.csv"},
        "optimization": {"ti_type": "f64"},
    }


def penny(center_m, normal, radius_m=A_CRACK_M / 2.0):
    """One initial_damage penny pattern, in the demo-17 shape."""
    return {
        "type": "pattern",
        "pattern": "penny",
        "family": "pfczm",
        "center": list(center_m),
        "normal": list(normal),
        "radius": radius_m,
        "d0": 0.999,
        "profile": "gaussian",
        "ell0": SEED_ELL0,
        "Gf": 2.7e3,
        "ft": PF_FT,
        "E0": 210.0e9,
        # Seed sampling grid: must cover the crack + a few ell0 of smoothing.
        # 64^3 at this spacing spans ~10.5 mm, the whole 6 x 8 mm tube.
        "grid_size": [64, 64, 64],
        "spacing": SEED_SPACING,
        "residual_tol": 1.0e-5,
        "use_laplacian_history": True,
    }


# ---------------------------------------------------------------------
# Case table.  axis = z.  normal [0,0,1] => crack opens under axial spall.
# Defect centred at mid-wall on the +x side: (r_mid, 0, z).
# ---------------------------------------------------------------------
def case_specs():
    rm = r_mid(2.5e-3)  # moderate-wall mid-wall radius
    return [
        # ----- Sub-study A: controlled defect, moderate wall (bore 2.5) -----
        {
            "name": "sim_taylorA1_orient_axial",
            "bore": 2.5e-3,
            "results": "results/taylorA1_orient_axial",
            "damage": [penny([rm, 0.0, Z_SPALL], [0.0, 0.0, 1.0])],
            "predict": "FAIL",
            "why": "normal || z (impact axis): full mode-I opening under axial spall tension.",
        },
        {
            "name": "sim_taylorA2_orient_transverse",
            "bore": 2.5e-3,
            "results": "results/taylorA2_orient_transverse",
            "damage": [penny([rm, 0.0, Z_SPALL], [1.0, 0.0, 0.0])],
            "predict": "NO_FAIL",
            "why": "normal perp to z: crack plane contains the axis, little opening drive -> arrests.",
        },
        {
            "name": "sim_taylorA3_loc_onplane",
            "bore": 2.5e-3,
            "results": "results/taylorA3_loc_onplane",
            "damage": [penny([rm, 0.0, Z_SPALL], [0.0, 0.0, 1.0])],
            "predict": "FAIL",
            "why": "on the spall plane (z=5.08mm): peak release tension.",
        },
        {
            "name": "sim_taylorA4_loc_offset",
            "bore": 2.5e-3,
            "results": "results/taylorA4_loc_offset",
            "damage": [penny([rm, 0.0, Z_OFFSET], [0.0, 0.0, 1.0])],
            "predict": "NO_FAIL",
            "why": "offset 1.5mm toward impact: sub-critical tension at the critical time -> stays closed.",
        },
        # ----- Sub-study B: thin wall, mechanism competition -----
        # tau & V fixed; only bore changes. Mid-wall defect, normal || z.
        {
            "name": "sim_taylorB1_thin_bore30",
            "bore": 3.0e-3,
            "results": "results/taylorB1_thin_bore30",
            "damage": [penny([r_mid(3.0e-3), 0.0, Z_SPALL], [0.0, 0.0, 1.0])],
            "predict": "AXIAL_LEANING",
            "why": "wall 1.50mm (w/OD 0.25, ~4.6 radial passes): axial spall expected to lead; bore damage secondary.",
        },
        {
            "name": "sim_taylorB2_thin_bore42",
            "bore": 4.2e-3,
            "results": "results/taylorB2_thin_bore42",
            "damage": [penny([r_mid(4.2e-3), 0.0, Z_SPALL], [0.0, 0.0, 1.0])],
            "predict": "RADIAL_DOMINANT",
            "why": "wall 0.90mm (w/OD 0.15, ~7.7 radial passes): bore-radial spall expected to lead; 0.3mm crack spans ~1/3 of wall, clean mid-wall.",
        },
    ]


def baseline_specs():
    return [
        {
            "name": "sim_taylor_base_bore25",
            "bore": 2.5e-3,
            "results": "results/taylor_base_bore25",
            "expect": "axial spall near z=5.08mm; no premature bore spall.",
        },
        {
            "name": "sim_taylor_base_bore30",
            "bore": 3.0e-3,
            "results": "results/taylor_base_bore30",
            "expect": "axial expected to still dominate; quantify any bore damage.",
        },
        {
            "name": "sim_taylor_base_bore42",
            "bore": 4.2e-3,
            "results": "results/taylor_base_bore42",
            "expect": "bore-radial spall expected to lead (mechanism control).",
        },
    ]


# ---------------------------------------------------------------------
# Emit. We write the initial_damage list and attach a short provenance
# comment block (predict/why) as a top-of-file header, since the solver
# schema itself has no field for it.
# ---------------------------------------------------------------------
def header(spec, kind):
    lines = [
        "# " + "=" * 75,
        f"# {spec['name']}  [{kind}]",
        "# " + "=" * 75,
        f"# bore = {spec['bore'] * 1e3:.1f} mm  (wall = {(OD_M - spec['bore']) / 2 * 1e3:.2f} mm, "
        f"w/OD = {(OD_M - spec['bore']) / 2 / OD_M:.2f})",
    ]
    if "predict" in spec:
        lines.append(f"# PREDICTION: {spec['predict']}  (to be confirmed by the run, not an input)")
        lines.append(f"#   {spec['why']}")
    if "expect" in spec:
        lines.append(f"# EXPECT: {spec['expect']}")
    lines += [
        "# Defect seeding is config-only (initial_damage); the suite shares ONE",
        "# mesh per wall thickness. Material & defect SIZE (300um) are identical",
        "# across every case -- only orientation/location (sub-study A) or wall",
        "# thickness (sub-study B) change.",
        "# " + "=" * 75,
        "",
    ]
    return "\n".join(lines)


def _dump(cfg):
    """YAML text of one config, with the override comment above its key."""
    key = "allow_pfczm_nonconvex_onset: true\n"
    text = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
    return text.replace(key, PFCZM_OVERRIDE_COMMENT + "\n" + key, 1)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)

    written = []
    for spec in case_specs():
        cfg = base_config(spec["name"], spec["bore"], spec["results"])
        cfg["physics"]["damage"]["initial_damage"] = spec["damage"]
        path = os.path.join(out_dir, spec["name"] + ".yaml")
        with open(path, "w") as f:
            f.write(header(spec, "CASE"))
            f.write(_dump(cfg))
        written.append(path)

    for spec in baseline_specs():
        cfg = base_config(spec["name"], spec["bore"], spec["results"])
        cfg["physics"]["damage"]["initial_damage"] = []  # pristine
        path = os.path.join(out_dir, spec["name"] + ".yaml")
        with open(path, "w") as f:
            f.write(header(spec, "BASELINE"))
            f.write(_dump(cfg))
        written.append(path)

    print(f"Wrote {len(written)} configs to {out_dir}/")
    for p in written:
        print("  " + os.path.basename(p))
    print(
        "\nMeshes required (build separately, hex8 .inp with node sets impact_face/free_face/all):"
    )
    for b in sorted({s["bore"] for s in case_specs()} | {s["bore"] for s in baseline_specs()}):
        print(f"  meshes/taylor_tube_bore{round(b * 1e3 * 10)}.inp  (bore {b * 1e3:.1f} mm)")


if __name__ == "__main__":
    main()

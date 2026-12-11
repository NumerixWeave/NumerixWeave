"""Reference two-phase elastic phase-field FFT deck as a YAML-shaped dict."""

from __future__ import annotations

from copy import deepcopy

_REFERENCE_DECK = {
    "version": "1.0",
    "name": "sim01_elastic_pff_random_spheres",
    # a1 = 1, a2 = 0 on the cards below is below the AT1 onset floor m + a2 = 2
    "allow_pfczm_nonconvex_onset": True,
    "grid": {
        "dims": [32, 32, 16],
        "spacing": 0.0625,
        "dim": 3,
        "periodic": True,
    },
    "physics": {
        "mechanics": {
            "enabled": True,
            "formulation": "small_strain",
            "analysis_type": "quasi_static",
        },
        "damage": {
            "enabled": True,
            "model": "phase_field",
            "coupling": "staggered",
            "pf_viscosity": 0.0,
        },
    },
    "materials": [
        {
            "id": 0,
            "phase": "matrix",
            "type": "Elastic",
            "Elastic": {"K": 17.3e3, "G": 8.0e3},
            "PF_model": {
                "pf_type": "spall",
                "params": {"Gc": 4.7, "ell": 0.125, "xi": 1.0, "a1": 1.0, "a2": 0.0},
            },
        },
        {
            "id": 1,
            "phase": "inclusion",
            "type": "Elastic",
            "Elastic": {"K": 5.77e3, "G": 1.0e3},
            "PF_model": {
                "pf_type": "spall",
                "params": {"Gc": 1.7, "ell": 0.1875, "xi": 1.0, "a1": 1.0, "a2": 0.0},
            },
        },
    ],
    "microstructure": {
        "type": "random_spheres",
        "params": {
            "nphases": 2,
            "volume_fraction": 0.1,
            "r_min": 1,
            "r_max": 3,
            "seed": 42,
        },
    },
    "loading": {
        "control": "strain",
        "components": [
            {
                "field": "eps_xx",
                "value": {
                    "type": "ramp",
                    "start": 0.0,
                    "end": 0.01,
                    "t_start": 0.0,
                    "t_end": 1.0,
                },
            },
            {"field": "eps_yy", "value": 0.0},
            {"field": "eps_zz", "value": 0.0},
            {"field": "eps_xy", "value": 0.0},
            {"field": "eps_yz", "value": 0.0},
            {"field": "eps_zx", "value": 0.0},
        ],
    },
    "solver": {
        "time": {"total": 1.0, "n_steps": 10, "dt": 0.1},
        "fft": {
            "backend": "pytorch",
            "mechanical_scheme": "standard",
            "phase_field_scheme": "standard",
        },
        "mechanical": {
            "type": "implicit_stag",
            "linear_solver": "cg",
            "preconditioner": "none",
            "rtol": 1.0e-6,
            "atol": 1.0e-7,
            "maxiter": 250,
        },
        "damage": {
            "type": "staggered_iteration",
            "max_stagger": 10,
            "stagger_tol": 1.0e-6,
            "phi_solver": {
                "type": "fista",
                "rtol": 1.0e-7,
                "maxiter": 500,
                "preconditioner": "none",
            },
        },
    },
    "output": {
        "directory": "results/sim01_elastic_pff_random_spheres",
        "frequency": 1,
        "format": "vti",
        "fields": ["stress", "strain", "damage", "phase_indicator"],
    },
    "optimization": {
        "ti_type": "f64",
    },
    "debug": {
        "print_solver_diagnostics": False,
    },
}


def reference_deck() -> dict:
    """Return a fresh deep copy of the reference deck."""
    return deepcopy(_REFERENCE_DECK)

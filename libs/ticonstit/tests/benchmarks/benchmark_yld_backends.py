"""Reproducible Yld2004/Yld2011 derivative-backend microbenchmark.

Each CLI invocation initializes a fresh Taichi runtime and compiles exactly one
criterion operation.  This keeps cold JIT time separate from steady-state
throughput and prevents an earlier specialization from contaminating a later
measurement.  The small validation helpers make the checked-in evidence
machine-verifiable without rerunning hardware-sensitive timings in normal CI.
"""

import argparse
import gc
import json
import math
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import taichi as ti
from _helpers.criterion_rows import criterion_row

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.criteria import (
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
)

OPERATIONS = ("criterion", "gradient", "hessian")
INTEGRATED_OPERATIONS = ("update", "update_with_tangent")
VALIDATED_BACKENDS = {
    "yld2004": ("source_numeric", "analytic_grad_numeric_hess"),
    "yld2011": (
        "source_numeric",
        "analytic_grad_numeric_hess",
        "source_analytic",
    ),
}
INTEGRATED_BACKENDS = {
    "yld2004": ("source_numeric", "analytic_grad_numeric_hess"),
    # source_analytic and analytic_grad_numeric_hess are implementation aliases.
    "yld2011": ("source_numeric", "source_analytic"),
}
_CURRENT_COMPATIBLE_DEFAULTS = {
    # Default for Yld2004: analytic gradient + numeric Hessian. Evidence selection starts from this incumbent and
    # only switches when a challenger dominates every cold/warm metric.
    "yld2004": "analytic_grad_numeric_hess",
    "yld2011": "source_analytic",
}
_ROOT = Path(__file__).resolve().parents[4]

# Populated only from successful, isolated runs of this file.  The exact
# commands and aggregated measurements are documented in the benchmark report.
RECORDED_EVIDENCE: dict[str, Any] = json.loads(
    r"""
{
    "schema_version": 2,
    "host": {
        "platform": "macOS-26.5.2-arm64-arm-64bit",
        "machine": "arm64",
        "python": "3.12.12",
        "taichi": "1.7.4",
        "taichi_llvm": "15.0.7",
        "measured_at": "2026-07-19"
    },
    "method": {
        "criterion_batch_size": 32,
        "criterion_warm_repeats": 5,
        "integrated_batch_size": 4,
        "integrated_warm_repeats": 3,
        "integrated_advanced_optimization": false,
        "integrated_process_cap_seconds": 540,
        "integrated_max_iter": 8,
        "integrated_line_search_steps": 2,
        "integrated_state": {
            "sigma_n": [8.0, -3.0, 1.0, 2.0, -1.0, 4.0],
            "delta_eps": [0.42, -0.16, -0.08, 0.13, -0.09, 0.11],
            "peeq_n": 0.03,
            "dt": 1.0,
            "temperature": 300.0,
            "yield_scale": 1.0,
            "linear_hardening_sigma0": 90.0,
            "linear_hardening_modulus": 18.0
        },
        "warm_statistic": "median",
        "cold_process_isolation": true,
        "offline_cache": false,
        "selection_rule": "validated non-dominated incumbent"
    },
    "cpu_runs": [
        {
            "model": "yld2004",
            "backend": "source_numeric",
            "dtype": "f64",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 2.684148,
                "gradient": 20.99751,
                "hessian": 193.932311
            },
            "warm_nanoseconds_per_point": {
                "criterion": 3234.374162,
                "gradient": 4820.312824,
                "hessian": 23499.998861
            },
            "warm_throughput_points_per_second": {
                "criterion": 309178.824041,
                "gradient": 207455.415534,
                "hessian": 42553.193552
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        },
        {
            "model": "yld2004",
            "backend": "source_numeric",
            "dtype": "f32",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 2.685058,
                "gradient": 21.68848,
                "hessian": 194.688444
            },
            "warm_nanoseconds_per_point": {
                "criterion": 3875.000402,
                "gradient": 5360.65636,
                "hessian": 16876.312657
            },
            "warm_throughput_points_per_second": {
                "criterion": 258064.489335,
                "gradient": 186544.320863,
                "hessian": 59254.650014
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        },
        {
            "model": "yld2004",
            "backend": "analytic_grad_numeric_hess",
            "dtype": "f64",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 2.745184,
                "gradient": 47.501182,
                "hessian": 476.018001
            },
            "warm_nanoseconds_per_point": {
                "criterion": 3549.499525,
                "gradient": 3687.500794,
                "hessian": 7449.219993
            },
            "warm_throughput_points_per_second": {
                "criterion": 281729.858841,
                "gradient": 271186.382315,
                "hessian": 134242.242941
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        },
        {
            "model": "yld2004",
            "backend": "analytic_grad_numeric_hess",
            "dtype": "f32",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 2.595987,
                "gradient": 46.556089,
                "hessian": 473.662248
            },
            "warm_nanoseconds_per_point": {
                "criterion": 3066.406862,
                "gradient": 3949.218808,
                "hessian": 6347.656381
            },
            "warm_throughput_points_per_second": {
                "criterion": 326114.58462,
                "gradient": 253214.635254,
                "hessian": 157538.458288
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        },
        {
            "model": "yld2011",
            "backend": "source_numeric",
            "dtype": "f64",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 5.174994,
                "gradient": 22.546027,
                "hessian": 97.92955
            },
            "warm_nanoseconds_per_point": {
                "criterion": 3447.936251,
                "gradient": 6041.687811,
                "hessian": 28701.842893
            },
            "warm_throughput_points_per_second": {
                "criterion": 290028.564089,
                "gradient": 165516.662102,
                "hessian": 34840.968356
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        },
        {
            "model": "yld2011",
            "backend": "source_numeric",
            "dtype": "f32",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 5.041681,
                "gradient": 22.393514,
                "hessian": 97.752016
            },
            "warm_nanoseconds_per_point": {
                "criterion": 3601.562639,
                "gradient": 5229.156159,
                "hessian": 20251.31289
            },
            "warm_throughput_points_per_second": {
                "criterion": 277657.256077,
                "gradient": 191235.444045,
                "hessian": 49379.514575
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        },
        {
            "model": "yld2011",
            "backend": "analytic_grad_numeric_hess",
            "dtype": "f64",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 5.135689,
                "gradient": 66.302085,
                "hessian": 304.008889
            },
            "warm_nanoseconds_per_point": {
                "criterion": 3201.814252,
                "gradient": 4183.593774,
                "hessian": 8786.468243
            },
            "warm_throughput_points_per_second": {
                "criterion": 312322.92735,
                "gradient": 239028.943561,
                "hessian": 113811.371346
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        },
        {
            "model": "yld2011",
            "backend": "analytic_grad_numeric_hess",
            "dtype": "f32",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 5.137528,
                "gradient": 65.064773,
                "hessian": 299.126596
            },
            "warm_nanoseconds_per_point": {
                "criterion": 2994.782335,
                "gradient": 3430.999641,
                "hessian": 7325.532351
            },
            "warm_throughput_points_per_second": {
                "criterion": 333914.083942,
                "gradient": 291460.246191,
                "hessian": 136508.85042
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        },
        {
            "model": "yld2011",
            "backend": "source_analytic",
            "dtype": "f64",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 5.124149,
                "gradient": 66.125396,
                "hessian": 302.93754
            },
            "warm_nanoseconds_per_point": {
                "criterion": 3720.062523,
                "gradient": 3940.12568,
                "hessian": 7515.625839
            },
            "warm_throughput_points_per_second": {
                "criterion": 268812.686303,
                "gradient": 253799.0108,
                "hessian": 133056.118202
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        },
        {
            "model": "yld2011",
            "backend": "source_analytic",
            "dtype": "f32",
            "arch": "cpu",
            "cold_compile_seconds": {
                "criterion": 5.090344,
                "gradient": 64.629283,
                "hessian": 303.646186
            },
            "warm_nanoseconds_per_point": {
                "criterion": 3058.592483,
                "gradient": 3923.156328,
                "hessian": 7863.282008
            },
            "warm_throughput_points_per_second": {
                "criterion": 326947.772698,
                "gradient": 254896.801566,
                "hessian": 127173.36082
            },
            "criterion_evaluation": "measured",
            "gradient_evaluation": "measured",
            "hessian_evaluation": "measured",
            "compile_failure": null,
            "numerical_validation": "passed"
        }
    ],
    "integrated_runs": [
        {
            "model": "yld2004",
            "backend": "analytic_grad_numeric_hess",
            "dtype": "f64",
            "arch": "cpu",
            "batch_size": 4,
            "warm_repeats": 3,
            "cold_compile_seconds": {
                "update": 63.6584442500025,
                "update_with_tangent": 67.38755070901243
            },
            "warm_nanoseconds_per_point": {
                "update": 119572.75273744017,
                "update_with_tangent": 114395.74882388115
            },
            "warm_throughput_points_per_second": {
                "update": 8363.109296277695,
                "update_with_tangent": 8741.583584015501
            },
            "warm_update_with_tangent_nanoseconds_per_point": 114395.74882388115,
            "warm_update_with_tangent_points_per_second": 8741.583584015501,
            "iterations_min": 4,
            "iterations_max": 4,
            "substeps_min": 1,
            "substeps_max": 1,
            "converged_points": 4,
            "plastic_points": 4,
            "max_abs_yield_residual": 2.842170943040401e-14,
            "min_stress_norm": 87.19586552458155,
            "min_tangent_frobenius_norm": 532.9499054700361,
            "finite_validation": "passed",
            "compile_failure": null
        },
        {
            "model": "yld2004",
            "backend": "analytic_grad_numeric_hess",
            "dtype": "f32",
            "arch": "cpu",
            "batch_size": 4,
            "warm_repeats": 3,
            "cold_compile_seconds": {
                "update": 62.55638900003396,
                "update_with_tangent": 67.380385416036
            },
            "warm_nanoseconds_per_point": {
                "update": 72229.24614325166,
                "update_with_tangent": 65656.24789800495
            },
            "warm_throughput_points_per_second": {
                "update": 13844.8073792257,
                "update_with_tangent": 15230.842943591151
            },
            "warm_update_with_tangent_nanoseconds_per_point": 65656.24789800495,
            "warm_update_with_tangent_points_per_second": 15230.842943591151,
            "iterations_min": 3,
            "iterations_max": 3,
            "substeps_min": 1,
            "substeps_max": 1,
            "converged_points": 4,
            "plastic_points": 4,
            "max_abs_yield_residual": 0.00000762939453125,
            "min_stress_norm": 87.19585418701172,
            "min_tangent_frobenius_norm": 532.9511108398438,
            "finite_validation": "passed",
            "compile_failure": null
        },
        {
            "model": "yld2004",
            "backend": "source_numeric",
            "dtype": "f64",
            "arch": "cpu",
            "batch_size": 4,
            "warm_repeats": 3,
            "cold_compile_seconds": {
                "update": 42.13632308400702,
                "update_with_tangent": 44.93994366697734
            },
            "warm_nanoseconds_per_point": {
                "update": 496822.9914084077,
                "update_with_tangent": 495676.99898034334
            },
            "warm_throughput_points_per_second": {
                "update": 2012.7892977842512,
                "update_with_tangent": 2017.4428146900077
            },
            "warm_update_with_tangent_nanoseconds_per_point": 495676.99898034334,
            "warm_update_with_tangent_points_per_second": 2017.4428146900077,
            "iterations_min": 4,
            "iterations_max": 4,
            "substeps_min": 1,
            "substeps_max": 1,
            "converged_points": 4,
            "plastic_points": 4,
            "max_abs_yield_residual": 4.263256414560601e-14,
            "min_stress_norm": 87.19586527660987,
            "min_tangent_frobenius_norm": 532.9498856601775,
            "finite_validation": "passed",
            "compile_failure": null
        },
        {
            "model": "yld2004",
            "backend": "source_numeric",
            "dtype": "f32",
            "arch": "cpu",
            "batch_size": 4,
            "warm_repeats": 3,
            "cold_compile_seconds": {
                "update": 41.37659870798234,
                "update_with_tangent": 44.28327845799504
            },
            "warm_nanoseconds_per_point": {
                "update": 285531.26321639866,
                "update_with_tangent": 270698.00125900656
            },
            "warm_throughput_points_per_second": {
                "update": 3502.243462713641,
                "update_with_tangent": 3694.1536152798926
            },
            "warm_update_with_tangent_nanoseconds_per_point": 270698.00125900656,
            "warm_update_with_tangent_points_per_second": 3694.1536152798926,
            "iterations_min": 3,
            "iterations_max": 3,
            "substeps_min": 1,
            "substeps_max": 1,
            "converged_points": 4,
            "plastic_points": 4,
            "max_abs_yield_residual": 0.00000762939453125,
            "min_stress_norm": 87.1955795288086,
            "min_tangent_frobenius_norm": 532.84765625,
            "finite_validation": "passed",
            "compile_failure": null
        },
        {
            "model": "yld2011",
            "backend": "source_analytic",
            "dtype": "f64",
            "arch": "cpu",
            "batch_size": 4,
            "warm_repeats": 3,
            "cold_compile_seconds": {
                "update": 51.423594833002426,
                "update_with_tangent": 56.341468708007596
            },
            "warm_nanoseconds_per_point": {
                "update": 117385.25063265115,
                "update_with_tangent": 128687.49035988003
            },
            "warm_throughput_points_per_second": {
                "update": 8518.957829969877,
                "update_with_tangent": 7770.7630881871855
            },
            "warm_update_with_tangent_nanoseconds_per_point": 128687.49035988003,
            "warm_update_with_tangent_points_per_second": 7770.7630881871855,
            "iterations_min": 3,
            "iterations_max": 3,
            "substeps_min": 1,
            "substeps_max": 1,
            "converged_points": 4,
            "plastic_points": 4,
            "max_abs_yield_residual": 1.3840633528161561e-8,
            "min_stress_norm": 89.11662195761983,
            "min_tangent_frobenius_norm": 541.6423276614838,
            "finite_validation": "passed",
            "compile_failure": null
        },
        {
            "model": "yld2011",
            "backend": "source_analytic",
            "dtype": "f32",
            "arch": "cpu",
            "batch_size": 4,
            "warm_repeats": 3,
            "cold_compile_seconds": {
                "update": 51.39994899998419,
                "update_with_tangent": 55.76991554099368
            },
            "warm_nanoseconds_per_point": {
                "update": 85562.51123081893,
                "update_with_tangent": 78333.25071260333
            },
            "warm_throughput_points_per_second": {
                "update": 11687.361504647002,
                "update_with_tangent": 12765.970911495777
            },
            "warm_update_with_tangent_nanoseconds_per_point": 78333.25071260333,
            "warm_update_with_tangent_points_per_second": 12765.970911495777,
            "iterations_min": 3,
            "iterations_max": 3,
            "substeps_min": 1,
            "substeps_max": 1,
            "converged_points": 4,
            "plastic_points": 4,
            "max_abs_yield_residual": 0.00000762939453125,
            "min_stress_norm": 89.11661529541016,
            "min_tangent_frobenius_norm": 541.635498046875,
            "finite_validation": "passed",
            "compile_failure": null
        },
        {
            "model": "yld2011",
            "backend": "source_numeric",
            "dtype": "f64",
            "arch": "cpu",
            "batch_size": 4,
            "warm_repeats": 3,
            "cold_compile_seconds": {
                "update": 29.548676542006433,
                "update_with_tangent": 34.19103450002149
            },
            "warm_nanoseconds_per_point": {
                "update": 510562.5023134053,
                "update_with_tangent": 515729.2471267283
            },
            "warm_throughput_points_per_second": {
                "update": 1958.624057718514,
                "update_with_tangent": 1939.0019192653497
            },
            "warm_update_with_tangent_nanoseconds_per_point": 515729.2471267283,
            "warm_update_with_tangent_points_per_second": 1939.0019192653497,
            "iterations_min": 3,
            "iterations_max": 3,
            "substeps_min": 1,
            "substeps_max": 1,
            "converged_points": 4,
            "plastic_points": 4,
            "max_abs_yield_residual": 1.3719457570005034e-8,
            "min_stress_norm": 89.11662182216149,
            "min_tangent_frobenius_norm": 541.6422951301687,
            "finite_validation": "passed",
            "compile_failure": null
        },
        {
            "model": "yld2011",
            "backend": "source_numeric",
            "dtype": "f32",
            "arch": "cpu",
            "batch_size": 4,
            "warm_repeats": 3,
            "cold_compile_seconds": {
                "update": 30.105950416997075,
                "update_with_tangent": 33.316967457998544
            },
            "warm_nanoseconds_per_point": {
                "update": 340447.9939490557,
                "update_with_tangent": 343968.7570789829
            },
            "warm_throughput_points_per_second": {
                "update": 2937.306190001046,
                "update_with_tangent": 2907.2407869019853
            },
            "warm_update_with_tangent_nanoseconds_per_point": 343968.7570789829,
            "warm_update_with_tangent_points_per_second": 2907.2407869019853,
            "iterations_min": 3,
            "iterations_max": 3,
            "substeps_min": 1,
            "substeps_max": 1,
            "converged_points": 4,
            "plastic_points": 4,
            "max_abs_yield_residual": 0,
            "min_stress_norm": 89.11689758300781,
            "min_tangent_frobenius_norm": 548.2535400390625,
            "finite_validation": "passed",
            "compile_failure": null
        }
    ],
    "integrated_aliases": {
        "yld2011": {
            "analytic_grad_numeric_hess": "source_analytic"
        }
    },
    "pilot_failures": [
        {
            "model": "yld2004",
            "backend": "source_numeric",
            "dtype": "f64",
            "operation": "update",
            "advanced_optimization": true,
            "status": "bounded_timeout",
            "process_cap_seconds": 540,
            "resolution": "rerun the final matrix with advanced_optimization=false"
        },
        {
            "model": "yld2004",
            "backend": "source_numeric",
            "dtype": "f32",
            "operation": "update_with_tangent",
            "status": "validation_failure",
            "finite": true,
            "converged_points": 0,
            "plastic_points": 0,
            "batch_size": 4,
            "resolution": "use the shared regression state for every final integrated run"
        },
        {
            "model": "yld2011",
            "backend": "source_numeric",
            "dtype": "f64",
            "operation": "update",
            "status": "cache_lock_warning_retry",
            "resolution": "rerun alone; numerical validation passed and the isolated result is recorded"
        }
    ],
    "accelerator_smoke": [
        {
            "backend": "cuda",
            "status": "unavailable",
            "smoke_seconds": null,
            "probe": "ti._lib.core.with_cuda()",
            "result": false,
            "reason": "Taichi 1.7.4 reports CUDA unavailable on this macOS arm64 host"
        },
        {
            "backend": "metal",
            "status": "compile_failure",
            "smoke_seconds": null,
            "probe": "real f32 selected-default criterion kernel",
            "result": true,
            "attempts": [
                {
                    "model": "yld2004",
                    "backend": "source_numeric",
                    "operation": "criterion",
                    "dtype": "f32",
                    "batch_size": 8,
                    "observed_command_wall_seconds": 3.1,
                    "error": "RHI Error: cannot extract entry point function from shader library; runtime.cpp:host_to_device@59 device map assertion"
                },
                {
                    "model": "yld2011",
                    "backend": "source_analytic",
                    "operation": "criterion",
                    "dtype": "f32",
                    "batch_size": 8,
                    "observed_command_wall_seconds": 5.1,
                    "error": "RHI Error: cannot extract entry point function from shader library; runtime.cpp:host_to_device@59 device map assertion"
                }
            ],
            "reason": "Metal was advertised available, but both selected-default value kernels failed before a successful launch; gradient and Hessian were not attempted because value is their prerequisite"
        },
        {
            "backend": "vulkan",
            "status": "unavailable",
            "smoke_seconds": null,
            "probe": "ti._lib.core.with_vulkan()",
            "result": false,
            "reason": "MoltenVK reported VK_ERROR_INCOMPATIBLE_DRIVER and Taichi reported Vulkan unavailable"
        }
    ],
    "selected_defaults": {
        "yld2004": "analytic_grad_numeric_hess",
        "yld2011": "source_analytic"
    }
}
"""
)


def _expected_cpu_keys() -> set[tuple[str, str, str]]:
    return {
        (model, backend, dtype)
        for model, backends in VALIDATED_BACKENDS.items()
        for backend in backends
        for dtype in ("f64", "f32")
    }


def _positive_operation_mapping(run: dict[str, Any], field: str) -> None:
    values = run.get(field)
    if not isinstance(values, dict) or set(values) != set(OPERATIONS):
        raise ValueError(f"{field} must contain criterion, gradient, and hessian")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
        for value in values.values()
    ):
        raise ValueError(f"{field} must contain positive finite measurements")


def validate_evidence(evidence: dict[str, Any]) -> None:
    """Reject incomplete, internally inconsistent, or invalid benchmark data."""

    if evidence.get("schema_version") != 2:
        raise ValueError("integrated benchmark evidence requires schema version 2")
    aliases = evidence.get("integrated_aliases")
    if aliases != {"yld2011": {"analytic_grad_numeric_hess": "source_analytic"}}:
        raise ValueError("Yld2011 integrated analytic alias must be explicit")

    runs = evidence.get("cpu_runs")
    if not isinstance(runs, list):
        raise ValueError("CPU benchmark matrix must be a list")
    observed = {(run.get("model"), run.get("backend"), run.get("dtype")) for run in runs}
    if observed != _expected_cpu_keys() or len(runs) != len(observed):
        raise ValueError("CPU benchmark matrix must cover every backend in f64 and f32")

    for run in runs:
        if run.get("arch") != "cpu":
            raise ValueError("CPU benchmark matrix contains a non-CPU record")
        if run.get("compile_failure") is not None:
            raise ValueError("CPU compile failure cannot be represented as timings")
        if run.get("numerical_validation") != "passed":
            raise ValueError("numerical validation must pass before timing selection")
        for field in (
            "cold_compile_seconds",
            "warm_nanoseconds_per_point",
            "warm_throughput_points_per_second",
        ):
            _positive_operation_mapping(run, field)
        for operation in OPERATIONS:
            nanoseconds = run["warm_nanoseconds_per_point"][operation]
            throughput = run["warm_throughput_points_per_second"][operation]
            if not math.isclose(throughput, 1.0e9 / nanoseconds, rel_tol=5.0e-4):
                raise ValueError("warm throughput and per-point cost disagree")

    integrated = evidence.get("integrated_runs")
    if not isinstance(integrated, list):
        raise ValueError("integrated benchmark matrix must be a list")
    expected_integrated = {
        (model, backend, dtype)
        for model, backends in INTEGRATED_BACKENDS.items()
        for backend in backends
        for dtype in ("f64", "f32")
    }
    observed_integrated = {
        (run.get("model"), run.get("backend"), run.get("dtype")) for run in integrated
    }
    if observed_integrated != expected_integrated or len(integrated) != len(observed_integrated):
        raise ValueError(
            "integrated benchmark matrix must cover both implementation paths in CPU f64 and f32"
        )
    for run in integrated:
        if run.get("arch") != "cpu" or run.get("compile_failure") is not None:
            raise ValueError("integrated compile failure cannot be hidden as timings")
        for field in (
            "cold_compile_seconds",
            "warm_nanoseconds_per_point",
            "warm_throughput_points_per_second",
        ):
            values = run.get(field)
            if not isinstance(values, dict) or set(values) != set(INTEGRATED_OPERATIONS):
                raise ValueError(f"{field} must cover update and update_with_tangent")
            if any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0.0
                for value in values.values()
            ):
                raise ValueError(f"{field} must contain positive finite timings")
        for operation in INTEGRATED_OPERATIONS:
            nanoseconds = run["warm_nanoseconds_per_point"][operation]
            throughput = run["warm_throughput_points_per_second"][operation]
            if not math.isclose(throughput, 1.0e9 / nanoseconds, rel_tol=5.0e-4):
                raise ValueError("integrated throughput and per-point cost disagree")
        if not math.isclose(
            run.get("warm_update_with_tangent_nanoseconds_per_point", -1.0),
            run["warm_nanoseconds_per_point"]["update_with_tangent"],
            rel_tol=1.0e-12,
        ) or not math.isclose(
            run.get("warm_update_with_tangent_points_per_second", -1.0),
            run["warm_throughput_points_per_second"]["update_with_tangent"],
            rel_tol=1.0e-12,
        ):
            raise ValueError("integrated tangent convenience fields disagree")
        if run.get("converged_points") != run.get("batch_size"):
            raise ValueError("every integrated material point must converge")
        if run.get("plastic_points") != run.get("batch_size"):
            raise ValueError("integrated benchmark must exercise plastic updates")
        if run.get("finite_validation") != "passed":
            raise ValueError("integrated finite validation must pass")
        if run.get("iterations_min", 0) < 1 or run.get("iterations_max", 0) < 1:
            raise ValueError("integrated Newton iterations must be measured")
        if run.get("substeps_min", 0) < 1 or run.get("substeps_max", 0) < 1:
            raise ValueError("integrated substeps must be measured")
        tangent_norm = run.get("min_tangent_frobenius_norm")
        if (
            not isinstance(tangent_norm, (int, float))
            or not math.isfinite(tangent_norm)
            or tangent_norm <= 0.0
        ):
            raise ValueError("integrated tangent norm must be positive and finite")
        residual = run.get("max_abs_yield_residual")
        tolerance = 5.0e-3 if run["dtype"] == "f32" else 1.0e-7
        if (
            not isinstance(residual, (int, float))
            or not math.isfinite(residual)
            or residual < 0.0
            or residual > tolerance
        ):
            raise ValueError("integrated yield residual exceeds validation tolerance")

    accelerator = evidence.get("accelerator_smoke")
    if not isinstance(accelerator, list):
        raise ValueError("accelerator smoke evidence must be a list")
    statuses = {entry.get("backend") for entry in accelerator}
    if statuses != {"cuda", "metal", "vulkan"}:
        raise ValueError("accelerator smoke must report CUDA, Metal, and Vulkan")
    for entry in accelerator:
        status = entry.get("status")
        seconds = entry.get("smoke_seconds")
        if status == "unavailable" and seconds is not None:
            raise ValueError("unavailable accelerator cannot carry a fabricated timing")
        if status == "success" and (
            not isinstance(seconds, (int, float))
            or isinstance(seconds, bool)
            or not math.isfinite(seconds)
            or seconds <= 0.0
        ):
            raise ValueError("successful accelerator smoke requires a positive timing")
        if status not in {"unavailable", "success", "compile_failure"}:
            raise ValueError("unknown accelerator smoke status")

    defaults = evidence.get("selected_defaults")
    if not isinstance(defaults, dict) or set(defaults) != set(VALIDATED_BACKENDS):
        raise ValueError("selected defaults must cover both Yld models")
    for model, backend in defaults.items():
        if backend not in VALIDATED_BACKENDS[model]:
            raise ValueError("selected default is not a validated backend")
    if defaults != select_defaults(evidence, validate=False):
        raise ValueError("selected defaults are not supported by recorded evidence")


def _backend_vector(evidence: dict[str, Any], model: str, backend: str) -> list[float]:
    by_dtype = {
        run["dtype"]: run
        for run in evidence["cpu_runs"]
        if run["model"] == model and run["backend"] == backend
    }
    vector = []
    for dtype in ("f64", "f32"):
        run = by_dtype[dtype]
        vector.extend(run["cold_compile_seconds"][op] for op in OPERATIONS)
        vector.extend(run["warm_nanoseconds_per_point"][op] for op in OPERATIONS)
    integrated_backend = backend
    if model == "yld2011" and backend == "analytic_grad_numeric_hess":
        integrated_backend = "source_analytic"
    integrated = {
        run["dtype"]: run
        for run in evidence["integrated_runs"]
        if run["model"] == model and run["backend"] == integrated_backend
    }
    for dtype in ("f64", "f32"):
        run = integrated[dtype]
        vector.extend(run["cold_compile_seconds"][op] for op in INTEGRATED_OPERATIONS)
        vector.extend(run["warm_nanoseconds_per_point"][op] for op in INTEGRATED_OPERATIONS)
    return vector


def select_defaults(evidence: dict[str, Any], *, validate: bool = True) -> dict[str, str]:
    """Select only a backend that robustly dominates the validated incumbent.

    A challenger must be at least 10% cheaper for *every* cold and warm metric
    in both precisions.  This conservative Pareto rule makes a default change
    robust to microbenchmark noise and preserves a compatible validated default
    whenever compile cost and update cost trade places.
    """

    if validate:
        # Avoid the selected-default consistency recursion during validation.
        copy = dict(evidence)
        copy["selected_defaults"] = select_defaults(evidence, validate=False)
        validate_evidence(copy)

    selected = dict(_CURRENT_COMPATIBLE_DEFAULTS)
    for model, incumbent in selected.items():
        incumbent_vector = _backend_vector(evidence, model, incumbent)
        for challenger in VALIDATED_BACKENDS[model]:
            if challenger == incumbent:
                continue
            challenger_vector = _backend_vector(evidence, model, challenger)
            if all(
                challenger_cost <= 0.9 * incumbent_cost
                for challenger_cost, incumbent_cost in zip(
                    challenger_vector, incumbent_vector, strict=True
                )
            ):
                incumbent = challenger
                incumbent_vector = challenger_vector
        selected[model] = incumbent
    return selected


def _load_case(model: str, dtype: str, backend: str):
    golden = _ROOT / f"tests/oracles/data/{model}_goldens.npz"
    with np.load(golden, allow_pickle=False) as data:
        exponent = float(data["parameters"][0])
        coefficients = tuple(float(value) for value in data["source_coefficients"].flat)
        states = data["states"].copy()
    ti_type = ti.f64 if dtype == "f64" else ti.f32
    numpy_type = np.float64 if dtype == "f64" else np.float32
    if model == "yld2004":
        params = Yld2004Params(exponent, coefficients)
        criterion = Yld2004Criterion(params, ti_type, derivative_backend=backend)
    else:
        params = Yld2011Params(exponent, coefficients)
        criterion = Yld2011Criterion(params, ti_type, derivative_backend=backend)
    return criterion, ti_type, numpy_type, states.astype(numpy_type)


def _isotropic_raw_matrix(bulk=160.0, shear=80.0):
    lame = bulk - 2.0 * shear / 3.0
    matrix = np.zeros((6, 6), dtype=np.float64)
    matrix[:3, :3] = lame
    matrix[range(3), range(3)] += 2.0 * shear
    matrix[3:, 3:] = np.eye(3) * 2.0 * shear
    return matrix


class _BenchmarkElastic:
    def raw_voigt_matrix(self):
        return _isotropic_raw_matrix()


class _BenchmarkLinearHardening:
    sigma0 = 90.0
    modulus = 18.0

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        resistance = yield_scale * (self.sigma0 + self.modulus * peeq)
        return resistance, 1.0, 1.0, yield_scale * self.modulus, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        resistance = yield_scale * (self.sigma0 + self.modulus * peeq)
        return resistance, yield_scale * self.modulus

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _BenchmarkStressModel:
    def __init__(self):
        self.elastic = _BenchmarkElastic()
        self.plastic = _BenchmarkLinearHardening()


def run_integrated_case(
    *,
    model: str,
    backend: str,
    dtype: str,
    operation: str,
    batch_size: int,
    warm_repeats: int,
) -> dict[str, Any]:
    """Time one production anisotropic-plasticity update specialization."""

    criterion, ti_type, numpy_type, _ = _load_case(model, dtype, backend)
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti_type,
        offline_cache=False,  # cold_compile_seconds must time a real compile
        advanced_optimization=False,
    )
    block = AssociativeAnisotropicPlasticityBlock(
        stress_model=_BenchmarkStressModel(),
        criterion=criterion,
        context=None,
        ti_type=ti_type,
        max_iter=8,
        rel_tol=1.0e-9 if dtype == "f64" else 2.0e-5,
        abs_tol=1.0e-8 if dtype == "f64" else 2.0e-4,
        line_search_steps=2,
    )

    sigma_n = np.repeat(
        np.asarray([8.0, -3.0, 1.0, 2.0, -1.0, 4.0], dtype=numpy_type)[None, :],
        batch_size,
        axis=0,
    )
    base_increment = np.asarray([0.42, -0.16, -0.08, 0.13, -0.09, 0.11], dtype=numpy_type)
    delta_eps = np.repeat(base_increment[None, :], batch_size, axis=0)
    stress_out = np.zeros((batch_size, 6), dtype=numpy_type)
    tangent_out = np.zeros((batch_size, 6, 6), dtype=numpy_type)
    metrics = np.zeros((batch_size, 6), dtype=numpy_type)

    if operation == "update":

        @ti.kernel
        def integrate(
            stress_in: ti.types.ndarray(dtype=ti_type, ndim=2),
            increment_in: ti.types.ndarray(dtype=ti_type, ndim=2),
            stress_result: ti.types.ndarray(dtype=ti_type, ndim=2),
            metric_result: ti.types.ndarray(dtype=ti_type, ndim=2),
        ):
            for point in range(stress_in.shape[0]):
                stress = ti.Vector([stress_in[point, i] for i in ti.static(range(6))])
                increment = ti.Vector([increment_in[point, i] for i in ti.static(range(6))])
                (
                    updated,
                    peeq,
                    _,
                    q,
                    _,
                    dlam,
                    _,
                    iterations,
                    substeps,
                    converged,
                ) = block.update(stress, increment, 0.03, 1.0, 300.0, 1.0, 0.0)
                for row in ti.static(range(6)):
                    stress_result[point, row] = updated[row]
                metric_result[point, 0] = peeq
                metric_result[point, 1] = q
                metric_result[point, 2] = ti.cast(iterations, ti_type)
                metric_result[point, 3] = ti.cast(substeps, ti_type)
                metric_result[point, 4] = 1.0 if converged else 0.0
                metric_result[point, 5] = dlam

        def launch():
            integrate(sigma_n, delta_eps, stress_out, metrics)

    else:

        @ti.kernel
        def integrate(
            stress_in: ti.types.ndarray(dtype=ti_type, ndim=2),
            increment_in: ti.types.ndarray(dtype=ti_type, ndim=2),
            stress_result: ti.types.ndarray(dtype=ti_type, ndim=2),
            tangent_result: ti.types.ndarray(dtype=ti_type, ndim=3),
            metric_result: ti.types.ndarray(dtype=ti_type, ndim=2),
        ):
            for point in range(stress_in.shape[0]):
                stress = ti.Vector([stress_in[point, i] for i in ti.static(range(6))])
                increment = ti.Vector([increment_in[point, i] for i in ti.static(range(6))])
                (
                    updated,
                    peeq,
                    _,
                    q,
                    _,
                    dlam,
                    _,
                    iterations,
                    substeps,
                    converged,
                    tangent,
                ) = block.update_with_tangent(stress, increment, 0.03, 1.0, 300.0, 1.0, 0.0)
                for row in ti.static(range(6)):
                    stress_result[point, row] = updated[row]
                    for column in ti.static(range(6)):
                        tangent_result[point, row, column] = tangent[row, column]
                metric_result[point, 0] = peeq
                metric_result[point, 1] = q
                metric_result[point, 2] = ti.cast(iterations, ti_type)
                metric_result[point, 3] = ti.cast(substeps, ti_type)
                metric_result[point, 4] = 1.0 if converged else 0.0
                metric_result[point, 5] = dlam

        def launch():
            integrate(sigma_n, delta_eps, stress_out, tangent_out, metrics)

    started = time.perf_counter()
    launch()
    ti.sync()
    cold_seconds = time.perf_counter() - started
    samples = []
    for _ in range(warm_repeats):
        started = time.perf_counter()
        launch()
        ti.sync()
        samples.append(time.perf_counter() - started)
    warm_seconds = statistics.median(samples)
    warm_nanoseconds = warm_seconds * 1.0e9 / batch_size

    converged_points = int(np.count_nonzero(metrics[:, 4] == 1.0))
    plastic_points = int(np.count_nonzero(metrics[:, 5] > 0.0))
    resistance = _BenchmarkLinearHardening.sigma0 + (
        _BenchmarkLinearHardening.modulus * metrics[:, 0]
    )
    yield_residual = np.abs(metrics[:, 1] - resistance)
    finite_arrays = [stress_out, metrics]
    tangent_norms = None
    if operation == "update_with_tangent":
        finite_arrays.append(tangent_out)
        tangent_norms = np.linalg.norm(tangent_out, axis=(1, 2))
    finite = all(np.isfinite(array).all() for array in finite_arrays)
    if not finite or converged_points != batch_size or plastic_points != batch_size:
        raise RuntimeError(
            "integrated benchmark validation failed: "
            f"finite={finite}, converged={converged_points}/{batch_size}, "
            f"plastic={plastic_points}/{batch_size}"
        )

    return {
        "model": model,
        "backend": backend,
        "dtype": dtype,
        "arch": "cpu",
        "operation": operation,
        "batch_size": batch_size,
        "warm_repeats": warm_repeats,
        "cold_compile_seconds": cold_seconds,
        "warm_sample_seconds": samples,
        "warm_nanoseconds_per_point": warm_nanoseconds,
        "warm_throughput_points_per_second": 1.0e9 / warm_nanoseconds,
        "iterations_min": int(np.min(metrics[:, 2])),
        "iterations_max": int(np.max(metrics[:, 2])),
        "substeps_min": int(np.min(metrics[:, 3])),
        "substeps_max": int(np.max(metrics[:, 3])),
        "converged_points": converged_points,
        "plastic_points": plastic_points,
        "max_abs_yield_residual": float(np.max(yield_residual)),
        "min_stress_norm": float(np.min(np.linalg.norm(stress_out, axis=1))),
        "min_tangent_frobenius_norm": (
            None if tangent_norms is None else float(np.min(tangent_norms))
        ),
        "finite_validation": "passed",
    }


def run_case(
    *,
    model: str,
    backend: str,
    dtype: str,
    operation: str,
    arch: str,
    batch_size: int,
    warm_repeats: int,
) -> dict[str, Any]:
    """Compile and time one isolated criterion operation."""

    criterion, ti_type, numpy_type, states = _load_case(model, dtype, backend)
    arch_value = {"cpu": ti.cpu, "metal": ti.metal}[arch]
    gc.collect()
    ti.reset()
    # Cache off: cold_compile_seconds must time a real compile.
    ti.init(arch=arch_value, default_fp=ti_type, offline_cache=False)

    repeats = math.ceil(batch_size / len(states))
    stresses = np.tile(states, (repeats, 1))[:batch_size]
    scalars = np.zeros((batch_size, 2), dtype=numpy_type)
    gradients = np.zeros((batch_size, 6), dtype=numpy_type)
    hessians = np.zeros((batch_size, 6, 6), dtype=numpy_type)

    if operation == "criterion":

        @ti.kernel
        def evaluate(
            stress_in: ti.types.ndarray(dtype=ti_type, ndim=2),
            scalar_out: ti.types.ndarray(dtype=ti_type, ndim=2),
        ):
            for state in range(stress_in.shape[0]):
                sigma = ti.Vector([stress_in[state, i] for i in ti.static(range(6))])
                scalar_out[state, 0] = criterion.value(sigma, 0.37, criterion_row(criterion))

        def launch():
            evaluate(stresses, scalars)

    elif operation == "gradient":

        @ti.kernel
        def evaluate(
            stress_in: ti.types.ndarray(dtype=ti_type, ndim=2),
            scalar_out: ti.types.ndarray(dtype=ti_type, ndim=2),
            gradient_out: ti.types.ndarray(dtype=ti_type, ndim=2),
        ):
            for state in range(stress_in.shape[0]):
                sigma = ti.Vector([stress_in[state, i] for i in ti.static(range(6))])
                q, normal, q_p = criterion.value_grad(sigma, 0.37, criterion_row(criterion))
                scalar_out[state, 0] = q
                scalar_out[state, 1] = q_p
                for row in ti.static(range(6)):
                    gradient_out[state, row] = normal[row]

        def launch():
            evaluate(stresses, scalars, gradients)

    else:

        @ti.kernel
        def evaluate(
            stress_in: ti.types.ndarray(dtype=ti_type, ndim=2),
            scalar_out: ti.types.ndarray(dtype=ti_type, ndim=2),
            gradient_out: ti.types.ndarray(dtype=ti_type, ndim=2),
            hessian_out: ti.types.ndarray(dtype=ti_type, ndim=3),
        ):
            for state in range(stress_in.shape[0]):
                sigma = ti.Vector([stress_in[state, i] for i in ti.static(range(6))])
                q, normal, hessian, q_p, _ = criterion.value_grad_hess(
                    sigma, 0.37, criterion_row(criterion)
                )
                scalar_out[state, 0] = q
                scalar_out[state, 1] = q_p
                for row, column in ti.static(ti.ndrange(6, 6)):
                    gradient_out[state, row] = normal[row]
                    hessian_out[state, row, column] = hessian[row, column]

        def launch():
            evaluate(stresses, scalars, gradients, hessians)

    started = time.perf_counter()
    launch()
    ti.sync()
    cold_seconds = time.perf_counter() - started

    samples = []
    for _ in range(warm_repeats):
        started = time.perf_counter()
        launch()
        ti.sync()
        samples.append(time.perf_counter() - started)
    median_seconds = statistics.median(samples)
    nanoseconds_per_point = median_seconds * 1.0e9 / batch_size

    arrays = [scalars]
    if operation in {"gradient", "hessian"}:
        arrays.append(gradients)
    if operation == "hessian":
        arrays.append(hessians)
    if not all(np.isfinite(array).all() for array in arrays):
        raise RuntimeError("benchmark output contains non-finite values")

    return {
        "model": model,
        "backend": backend,
        "dtype": dtype,
        "arch": arch,
        "operation": operation,
        "batch_size": batch_size,
        "warm_repeats": warm_repeats,
        "cold_compile_seconds": cold_seconds,
        "warm_sample_seconds": samples,
        "warm_nanoseconds_per_point": nanoseconds_per_point,
        "warm_throughput_points_per_second": 1.0e9 / nanoseconds_per_point,
        "finite_output": True,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "taichi": ".".join(str(part) for part in ti.__version__),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(VALIDATED_BACKENDS), required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--dtype", choices=("f64", "f32"), required=True)
    parser.add_argument("--operation", choices=(*OPERATIONS, *INTEGRATED_OPERATIONS), required=True)
    parser.add_argument("--arch", choices=("cpu", "metal"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warm-repeats", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.backend not in VALIDATED_BACKENDS[args.model]:
        raise SystemExit(f"backend {args.backend!r} is not validated for {args.model}")
    if args.batch_size <= 0 or args.warm_repeats <= 0:
        raise SystemExit("batch size and warm repeats must be positive")
    if args.operation in INTEGRATED_OPERATIONS:
        if args.arch != "cpu":
            raise SystemExit("integrated benchmarks currently require --arch cpu")
        if args.backend not in INTEGRATED_BACKENDS[args.model]:
            raise SystemExit(
                f"integrated backend {args.backend!r} is not in the representative matrix"
            )
        record = run_integrated_case(
            model=args.model,
            backend=args.backend,
            dtype=args.dtype,
            operation=args.operation,
            batch_size=args.batch_size,
            warm_repeats=args.warm_repeats,
        )
    else:
        record = run_case(
            model=args.model,
            backend=args.backend,
            dtype=args.dtype,
            operation=args.operation,
            arch=args.arch,
            batch_size=args.batch_size,
            warm_repeats=args.warm_repeats,
        )
    print("YLD_BACKEND_RESULT=" + json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()

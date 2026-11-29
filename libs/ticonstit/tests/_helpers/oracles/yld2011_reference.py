"""Independent NumPy transcription of the supplied Yld2011 source pair."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
# SHA-256 of the supplied reference sources, keyed by file name; recorded in the
# golden file so a golden can be tied to the source it was transcribed from.
SOURCE_HASHES = {
    "3D_Y2011N_UMAT.txt": "262273b1946e83924d9545b8e612ceb2ab70de9982872f88dc6cc9d7ce2cab3f",
    "3D_Y2011A_UMAT.txt": "26a91bc4ee7ef4516b1cd6fad55cc231cf40e289865e7b8024fc99d8dbe79432",
}
EXPONENT = 12.0
# f64 finite-difference step rule (mirrors the device _stress_step in
# ticonstit/criteria/yld2011.py): a relative step scaled by the
# stress magnitude via stress_scale, with a small absolute floor, so the stencil
# stays well-conditioned at any stress unit.
F64_RELATIVE_STEP = 1.0e-5
F64_ABSOLUTE_STEP_MPA = 1.0e-7
SIGMA_REF = 1.0
VOIGT_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")
G = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
G_INVERSE = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
SOURCE_COEFFICIENTS = np.array(
    [
        [0.126671, 1.29525, 0.284073, 1.42858, 0.604524, 1.36079, 0.836495, 1.0, 1.0],
        [1.44953, 0.997707, 1.34779, 1.00332, 1.78676, -0.0867878, 1.0, 1.0, 1.0],
        [
            -0.613189,
            0.392404,
            -1.31674,
            -2.31009,
            0.729167,
            0.758333,
            2.78319,
            1.0,
            1.0,
        ],
    ],
    dtype=np.float64,
)
NORMALIZATION_K = (
    (4.0 / 3.0) ** EXPONENT + 5.0 * (2.0 / 3.0) ** EXPONENT + 6.0 * (1.0 / 3.0) ** EXPONENT
)


def _deviator(stress: np.ndarray) -> np.ndarray:
    result = np.asarray(stress, dtype=np.float64).copy()
    result[:3] -= np.mean(result[:3])
    return result


def _transform(stress: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    sd = _deviator(stress)
    c12, c13, c21, c23, c31, c32, c44, c55, c66 = coefficients
    return np.array(
        [
            -c12 * sd[1] - c13 * sd[2],
            -c21 * sd[0] - c23 * sd[2],
            -c31 * sd[0] - c32 * sd[1],
            c44 * sd[3],
            c55 * sd[4],
            c66 * sd[5],
        ]
    )


def _matrix_from_voigt(stress: np.ndarray) -> np.ndarray:
    xx, yy, zz, xy, xz, yz = stress
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _linear_map(coefficients: np.ndarray) -> np.ndarray:
    return np.column_stack([_transform(np.eye(6)[i], coefficients) for i in range(6)])


C_PRIME, C_DOUBLE, C_TRIPLE = (_linear_map(row) for row in SOURCE_COEFFICIENTS)


def _is_zero_deviator(stress: np.ndarray) -> bool:
    return bool(np.linalg.norm(_deviator(stress)) <= 1.0e-14 * max(1.0, np.linalg.norm(stress)))


def _eigenvalues(stress: np.ndarray, maps: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
    return tuple(np.linalg.eigvalsh(_matrix_from_voigt(mapping @ stress)) for mapping in maps)


def equivalent_stress(
    stress: np.ndarray,
    *,
    c_prime: np.ndarray = C_PRIME,
    c_double: np.ndarray = C_DOUBLE,
    c_triple: np.ndarray = C_TRIPLE,
    exponent: float = EXPONENT,
) -> float:
    """Return source-normalized Yld2011 q in MPa."""
    stress = np.asarray(stress, dtype=np.float64)
    if _is_zero_deviator(stress):
        return 0.0
    first, second, third = _eigenvalues(stress, (c_prime, c_double, c_triple))
    total = np.sum(np.abs(first[:, None] + second[None, :]) ** exponent) + np.sum(
        np.abs(third) ** exponent
    )
    return float((total / NORMALIZATION_K) ** (1.0 / exponent))


def stress_steps(stress: np.ndarray) -> np.ndarray:
    """Return per-coordinate relative FD steps matching the device rule."""
    stress = np.asarray(stress, dtype=np.float64)
    q = equivalent_stress(stress)
    scale = max(float(np.max(np.abs(stress))), abs(q), SIGMA_REF)
    return F64_RELATIVE_STEP * np.maximum(scale, np.abs(stress)) + F64_ABSOLUTE_STEP_MPA


def coordinate_numerical_gradient(
    stress: np.ndarray, steps: np.ndarray | None = None
) -> np.ndarray:
    """Return raw-coordinate partial derivatives from the numerical source."""
    stress = np.asarray(stress, dtype=np.float64)
    steps = stress_steps(stress) if steps is None else np.asarray(steps, np.float64)
    gradient = np.empty(6)
    for i in range(6):
        d = np.zeros(6)
        d[i] = steps[i]
        gradient[i] = (equivalent_stress(stress + d) - equivalent_stress(stress - d)) / (
            2.0 * steps[i]
        )
    return gradient


def coordinate_numerical_hessian(stress: np.ndarray, steps: np.ndarray | None = None) -> np.ndarray:
    stress = np.asarray(stress, dtype=np.float64)
    steps = stress_steps(stress) if steps is None else np.asarray(steps, np.float64)
    result = np.empty((6, 6))
    center = equivalent_stress(stress)
    for i in range(6):
        di = np.zeros(6)
        di[i] = steps[i]
        result[i, i] = (
            equivalent_stress(stress + di) - 2.0 * center + equivalent_stress(stress - di)
        ) / steps[i] ** 2
        for j in range(i):
            dj = np.zeros(6)
            dj[j] = steps[j]
            value = (
                equivalent_stress(stress + di + dj)
                - equivalent_stress(stress + di - dj)
                - equivalent_stress(stress - di + dj)
                + equivalent_stress(stress - di - dj)
            ) / (4.0 * steps[i] * steps[j])
            result[i, j] = result[j, i] = value
    return result


def _spectral_data(
    stress: np.ndarray, mapping: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values, vectors = np.linalg.eigh(_matrix_from_voigt(mapping @ stress))
    gaps = np.abs(values[:, None] - values[None, :]) + np.eye(3)
    if np.min(gaps) <= 1.0e-9 * max(1.0, np.max(np.abs(values))):
        raise ValueError("analytical spectral derivatives require simple transformed eigenvalues")
    derivative_tensors = [_matrix_from_voigt(mapping[:, k]) for k in range(6)]
    jacobian = np.empty((3, 6))
    hessian = np.zeros((3, 6, 6))
    for eigen_index in range(3):
        vector = vectors[:, eigen_index]
        jacobian[eigen_index] = [vector @ tensor @ vector for tensor in derivative_tensors]
        for other_index in range(3):
            if other_index == eigen_index:
                continue
            other = vectors[:, other_index]
            couplings = np.array([other @ tensor @ vector for tensor in derivative_tensors])
            hessian[eigen_index] += (
                2.0 * np.outer(couplings, couplings) / (values[eigen_index] - values[other_index])
            )
    return values, jacobian, hessian


def coordinate_analytical_gradient(stress: np.ndarray) -> np.ndarray:
    """Spectral chain-rule gradient matching the analytical UMAT away from degeneracy."""
    stress = np.asarray(stress, dtype=np.float64)
    if _is_zero_deviator(stress):
        return np.zeros(6)
    first, j_first, _ = _spectral_data(stress, C_PRIME)
    second, j_second, _ = _spectral_data(stress, C_DOUBLE)
    third, j_third, _ = _spectral_data(stress, C_TRIPLE)
    pair = first[:, None] + second[None, :]
    total = np.sum(np.abs(pair) ** EXPONENT) + np.sum(np.abs(third) ** EXPONENT)
    d_total = EXPONENT * (
        np.einsum("ij,ik->k", np.abs(pair) ** (EXPONENT - 2.0) * pair, j_first)
        + np.einsum("ij,jk->k", np.abs(pair) ** (EXPONENT - 2.0) * pair, j_second)
        + np.einsum("i,ik->k", np.abs(third) ** (EXPONENT - 2.0) * third, j_third)
    )
    q = (total / NORMALIZATION_K) ** (1.0 / EXPONENT)
    return q * d_total / (EXPONENT * total)


def coordinate_analytical_hessian(stress: np.ndarray) -> np.ndarray:
    """Exact spectral chain-rule Hessian for simple transformed eigenvalues."""
    stress = np.asarray(stress, dtype=np.float64)
    first, j_first, h_first = _spectral_data(stress, C_PRIME)
    second, j_second, h_second = _spectral_data(stress, C_DOUBLE)
    third, j_third, h_third = _spectral_data(stress, C_TRIPLE)
    total = 0.0
    d_total = np.zeros(6)
    d2_total = np.zeros((6, 6))

    def accumulate(value: float, jacobian: np.ndarray, hessian: np.ndarray) -> None:
        nonlocal total, d_total, d2_total
        magnitude = abs(value) ** (EXPONENT - 2.0)
        total += abs(value) ** EXPONENT
        d_total += EXPONENT * magnitude * value * jacobian
        d2_total += EXPONENT * (
            (EXPONENT - 1.0) * magnitude * np.outer(jacobian, jacobian)
            + magnitude * value * hessian
        )

    for i in range(3):
        for j in range(3):
            accumulate(first[i] + second[j], j_first[i] + j_second[j], h_first[i] + h_second[j])
        accumulate(third[i], j_third[i], h_third[i])
    q = (total / NORMALIZATION_K) ** (1.0 / EXPONENT)
    power = 1.0 / EXPONENT
    return q * (
        power * d2_total / total + power * (power - 1.0) * np.outer(d_total, d_total) / total**2
    )


def numerical_gradient(stress: np.ndarray) -> np.ndarray:
    """Return numerical tensor gradient ``G_inverse @ dq/dsigma_raw``."""
    return G_INVERSE @ coordinate_numerical_gradient(stress)


def numerical_hessian(stress: np.ndarray) -> np.ndarray:
    """Return numerical tensor-gradient derivative with frozen row scaling."""
    return G_INVERSE @ coordinate_numerical_hessian(stress)


def analytical_gradient(stress: np.ndarray) -> np.ndarray:
    """Return analytical tensor gradient in raw tensorial Voigt storage."""
    return G_INVERSE @ coordinate_analytical_gradient(stress)


def analytical_hessian(stress: np.ndarray) -> np.ndarray:
    """Return analytical tensor-gradient derivative with frozen row scaling."""
    return G_INVERSE @ coordinate_analytical_hessian(stress)


STATE_NAMES = np.array(
    [
        "uniaxial_x",
        "uniaxial_y",
        "uniaxial_z",
        "biaxial",
        "pure_xy",
        "pure_xz",
        "pure_yz",
        "mixed",
        "hydrostatic",
        "hydro_shifted",
        "random",
        "near_repeated",
    ]
)
STATE_VALUES = np.array(
    [
        [200, 0, 0, 0, 0, 0],
        [0, 200, 0, 0, 0, 0],
        [0, 0, 200, 0, 0, 0],
        [180, 120, 0, 0, 0, 0],
        [0, 0, 0, 90, 0, 0],
        [0, 0, 0, 0, 90, 0],
        [0, 0, 0, 0, 0, 90],
        [210, -35, 72, 19, -31, 47],
        [125, 125, 125, 0, 0, 0],
        [293, 48, 155, 19, -31, 47],
        [61, -147, 93, -22, 37, 11],
        [100, 100.0002, -200.0002, 0.003, -0.002, 0.004],
    ],
    dtype=np.float64,
)
NONDEGENERATE = np.array([0, 1, 2, 3, 4, 5, 6, 7, 10])


def golden_payload() -> dict[str, np.ndarray]:
    return {
        "source_paths": np.array(tuple(SOURCE_HASHES)),
        "source_hashes": np.array(tuple(SOURCE_HASHES.values())),
        "generation_script_hash": np.array(hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        "generation_date": np.array("2026-07-19"),
        "stress_units": np.array("MPa"),
        "voigt_order": np.array(VOIGT_ORDER),
        "tensorial_shear": np.array(True),
        "voigt_metric": G,
        "voigt_metric_inverse": G_INVERSE,
        "coordinate_derivative_representation": np.array("partial q / partial sigma_raw"),
        "tensor_gradient_representation": np.array("G_inverse @ coordinate_gradient"),
        "tensor_hessian_representation": np.array("G_inverse @ coordinate_hessian (row scaling)"),
        "parameter_names": np.array(
            ["exponent", "normalization_k", "fd_relative_step", "fd_absolute_step_mpa"]
        ),
        "parameters": np.array(
            [EXPONENT, NORMALIZATION_K, F64_RELATIVE_STEP, F64_ABSOLUTE_STEP_MPA]
        ),
        "source_coefficients": SOURCE_COEFFICIENTS,
        "state_names": STATE_NAMES,
        "states": STATE_VALUES,
        "equivalent_stress": np.array([equivalent_stress(s) for s in STATE_VALUES]),
        "coordinate_numerical_gradient": np.array(
            [coordinate_numerical_gradient(s) for s in STATE_VALUES]
        ),
        "coordinate_numerical_hessian": np.array(
            [coordinate_numerical_hessian(s) for s in STATE_VALUES]
        ),
        "tensor_numerical_gradient": np.array([numerical_gradient(s) for s in STATE_VALUES]),
        "tensor_numerical_hessian": np.array([numerical_hessian(s) for s in STATE_VALUES]),
        "coordinate_analytical_gradient": np.array(
            [coordinate_analytical_gradient(STATE_VALUES[i]) for i in NONDEGENERATE]
        ),
        "coordinate_analytical_hessian": np.array(
            [coordinate_analytical_hessian(STATE_VALUES[i]) for i in NONDEGENERATE]
        ),
        "tensor_analytical_gradient": np.array(
            [analytical_gradient(STATE_VALUES[i]) for i in NONDEGENERATE]
        ),
        "tensor_analytical_hessian": np.array(
            [analytical_hessian(STATE_VALUES[i]) for i in NONDEGENERATE]
        ),
        "nondegenerate_indices": NONDEGENERATE,
    }


def generate(path: Path | None = None) -> Path:
    path = path or ROOT / "tests/oracles/data/yld2011_goldens.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **golden_payload())
    return path


if __name__ == "__main__":
    generate()

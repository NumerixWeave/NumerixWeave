"""NumPy-only Nixon VUMAT oracle using a synthetic, test-owned material card."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
# SHA-256 of the supplied reference sources, keyed by file name; recorded in the
# golden file so a golden can be tied to the source it was transcribed from.
SOURCE_HASHES = {
    "NIXON_ORTHOTROPY_SR.for": "1293071572977fca8e7d5d0d8112905a84a5211f2e7158c9daa8ff1409c54b2c"
}
VOIGT_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")
SOURCE_VOIGT_ORDER = ("11", "22", "33", "12", "23", "13")
SOURCE_SWAP = np.array([0, 1, 2, 3, 5, 4])
SOURCE_STEP_MPA = 0.01
EPS_P_MIN = 1.0e-15
EPS_RATE_MIN = 1.0e-7
G = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
G_INVERSE = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])

# Deliberately synthetic/test-owned card. It is not calibrated material data.
MATERIAL = {
    "label": "synthetic_test_owned_nixon_card",
    "young_modulus_mpa": 70_000.0,
    "poisson_ratio": 0.31,
    "peeq_knots": np.array([0.0, 0.02, 0.05, 0.10, 0.20, 0.40]),
    # rows: a2, a3, a4, c; columns: source DP1 ... DP6
    "coefficient_values": np.array(
        [
            [0.92, 0.97, 1.03, 1.08, 1.12, 1.15],
            [1.18, 1.14, 1.09, 1.04, 1.00, 0.96],
            [0.84, 0.89, 0.95, 1.01, 1.06, 1.10],
            [0.12, 0.10, 0.075, 0.045, 0.020, 0.0],
        ],
        dtype=np.float64,
    ),
    "a1_a5_a6": np.array([1.0, 1.17, 0.91]),
    "hardening": np.array([790.0, 0.012, 0.19, 0.025, 0.001]),
}


class _Dual:
    """Small forward-mode scalar for the source's explicit chain rules."""

    def __init__(self, value: float, derivative: np.ndarray | None = None):
        self.value = float(value)
        self.derivative = (
            np.zeros(7) if derivative is None else np.asarray(derivative, dtype=np.float64)
        )

    @classmethod
    def variable(cls, value: float, index: int) -> _Dual:
        derivative = np.zeros(7)
        derivative[index] = 1.0
        return cls(value, derivative)

    @staticmethod
    def _coerce(other: float | _Dual) -> _Dual:
        return other if isinstance(other, _Dual) else _Dual(other)

    def __add__(self, other: float | _Dual) -> _Dual:
        other = self._coerce(other)
        return _Dual(self.value + other.value, self.derivative + other.derivative)

    __radd__ = __add__

    def __neg__(self) -> _Dual:
        return _Dual(-self.value, -self.derivative)

    def __sub__(self, other: float | _Dual) -> _Dual:
        return self + -self._coerce(other)

    def __rsub__(self, other: float | _Dual) -> _Dual:
        return self._coerce(other) - self

    def __mul__(self, other: float | _Dual) -> _Dual:
        other = self._coerce(other)
        return _Dual(
            self.value * other.value,
            self.derivative * other.value + other.derivative * self.value,
        )

    __rmul__ = __mul__

    def __truediv__(self, other: float | _Dual) -> _Dual:
        other = self._coerce(other)
        return _Dual(
            self.value / other.value,
            (self.derivative * other.value - other.derivative * self.value) / other.value**2,
        )

    def __rtruediv__(self, other: float | _Dual) -> _Dual:
        return self._coerce(other) / self

    def __pow__(self, exponent: float) -> _Dual:
        return _Dual(
            self.value**exponent,
            exponent * self.value ** (exponent - 1.0) * self.derivative,
        )


def _cbrt(value: _Dual) -> _Dual:
    root = float(np.cbrt(value.value))
    return _Dual(root, value.derivative / (3.0 * root**2))


def to_source_voigt(stress: np.ndarray) -> np.ndarray:
    """Map NumerixWeave [xx,yy,zz,xy,xz,yz] to VUMAT [11,22,33,12,23,13]."""
    return np.asarray(stress, dtype=np.float64)[SOURCE_SWAP]


def from_source_voigt(stress: np.ndarray) -> np.ndarray:
    """Map VUMAT storage back to canonical NumerixWeave storage."""
    return np.asarray(stress, dtype=np.float64)[SOURCE_SWAP]


def _piecewise(peeq: float, values: np.ndarray) -> tuple[float, float]:
    knots = MATERIAL["peeq_knots"]
    if peeq < knots[0]:
        raise ValueError("the source interpolation is undefined below DP1")
    for i in range(len(knots) - 1):
        if knots[i] <= peeq <= knots[i + 1]:
            slope = (values[i + 1] - values[i]) / (knots[i + 1] - knots[i])
            return float(values[i] + slope * (peeq - knots[i])), float(slope)
    return float(values[-1]), 0.0


def coefficients(peeq: float) -> np.ndarray:
    return np.array([_piecewise(peeq, row)[0] for row in MATERIAL["coefficient_values"]])


def coefficient_slopes(peeq: float) -> np.ndarray:
    return np.array([_piecewise(peeq, row)[1] for row in MATERIAL["coefficient_values"]])


def _equivalent_with_derivatives(stress: np.ndarray, peeq: float) -> tuple[float, np.ndarray]:
    stress_values = np.asarray(stress, dtype=np.float64)
    s11, s22, s33, s12, s13, s23 = [
        _Dual.variable(value, i) for i, value in enumerate(stress_values)
    ]
    a2, a3, a4, c = [
        _Dual(value, np.array([0.0] * 6 + [slope]))
        for value, slope in zip(coefficients(peeq), coefficient_slopes(peeq), strict=True)
    ]
    a1, a5, a6 = MATERIAL["a1_a5_a6"]
    quadratic = (
        18.0 * a4**2 * s12**2
        + 18.0 * a5**2 * s13**2
        + 18.0 * a6**2 * s23**2
        + (a3 * (s11 - s22) + a2 * (s11 - s33)) ** 2
        + (a2 * s11 + a1 * s22 - (a1 + a2) * s33) ** 2
        + (a3 * (s11 - s22) + a1 * (-s22 + s33)) ** 2
    )
    cubic = (
        9.0
        * (
            6.0 * a4 * a5 * a6 * s12 * s13 * s23
            + a1 * (a4 * s12 - a5 * s13) * (a4 * s12 + a5 * s13) * (s22 - s33)
        )
        - a3
        * (s11 - s22)
        * (-9.0 * a5**2 * s13**2 + 9.0 * a6**2 * s23**2 + a1**2 * (s22 - s33) ** 2)
        + a2
        * (
            9.0 * a4**2 * s12**2
            + a3**2 * (s11 - s22) ** 2
            - 9.0 * a6**2 * s23**2
            - a1**2 * (s22 - s33) ** 2
        )
        * (s11 - s33)
        + a1 * a3**2 * (s11 - s22) ** 2 * (s22 - s33)
        + a2**2 * (s11 - s33) ** 2 * (a3 * (s11 - s22) + a1 * (-s22 + s33))
    )
    numerator = quadratic**1.5 / (54.0 * np.sqrt(2.0)) - cubic * c / 27.0
    denominator = (a2**2 + a2 * a3 + a3**2) ** 1.5 - a2 * a3 * (a2 + a3) * c
    if quadratic.value == 0.0:
        return 0.0, np.zeros(7)
    result = 3.0 * _cbrt(numerator) / _cbrt(denominator)
    return result.value, result.derivative


def equivalent_stress(stress: np.ndarray, peeq: float) -> float:
    """Transcribe the source EQSTRESS scalar in canonical physical slots."""
    return _equivalent_with_derivatives(stress, peeq)[0]


def coordinate_numerical_gradient(
    stress: np.ndarray, peeq: float, h: float = SOURCE_STEP_MPA
) -> np.ndarray:
    """Return the source's raw-coordinate centered stress derivative."""
    stress = np.asarray(stress, dtype=np.float64)
    return np.array(
        [
            (equivalent_stress(stress + h * e, peeq) - equivalent_stress(stress - h * e, peeq))
            / (2.0 * h)
            for e in np.eye(6)
        ]
    )


def coordinate_gradient(stress: np.ndarray, peeq: float) -> np.ndarray:
    """Return the analytical source-coordinate gradient in canonical slot order."""
    return _equivalent_with_derivatives(stress, peeq)[1][:6]


def source_coordinate_gradient(source_stress: np.ndarray, peeq: float) -> np.ndarray:
    """Return source-coordinate gradient in VUMAT order for the source update."""
    return coordinate_gradient(from_source_voigt(source_stress), peeq)[SOURCE_SWAP]


def numerical_gradient(stress: np.ndarray, peeq: float, h: float = SOURCE_STEP_MPA) -> np.ndarray:
    """Return numerical tensor gradient ``G_inverse @ dq/dsigma_raw``."""
    return G_INVERSE @ coordinate_numerical_gradient(stress, peeq, h)


def gradient(stress: np.ndarray, peeq: float) -> np.ndarray:
    """Return analytical tensor gradient in canonical raw tensorial storage."""
    return G_INVERSE @ coordinate_gradient(stress, peeq)


def numerical_derivative_peeq(stress: np.ndarray, peeq: float, h: float = 1.0e-6) -> float:
    knots = MATERIAL["peeq_knots"]
    distance = np.min(np.abs(knots - peeq))
    if distance < 2.0 * h:
        h = max(1.0e-10, distance * 0.25)
    if peeq <= knots[0] + h:
        return (equivalent_stress(stress, peeq + h) - equivalent_stress(stress, peeq)) / h
    return (equivalent_stress(stress, peeq + h) - equivalent_stress(stress, peeq - h)) / (2.0 * h)


def derivative_peeq(stress: np.ndarray, peeq: float) -> float:
    """Analytical EQSTRESStoDP chain rule through a2, a3, a4, and c."""
    return float(_equivalent_with_derivatives(stress, peeq)[1][6])


def hardening(peeq: float, peeq_rate: float) -> float:
    sigma0, epsi0, exponent, rate_exponent, reference_rate = MATERIAL["hardening"]
    p = max(peeq, EPS_P_MIN)
    rate = max(peeq_rate, EPS_RATE_MIN)
    return float(sigma0 * (epsi0 + p) ** exponent * (rate / reference_rate) ** rate_exponent)


def hardening_derivatives(peeq: float, peeq_rate: float) -> np.ndarray:
    sigma0, epsi0, exponent, rate_exponent, reference_rate = MATERIAL["hardening"]
    p = max(peeq, EPS_P_MIN)
    rate = max(peeq_rate, EPS_RATE_MIN)
    d_peeq = (
        exponent
        * sigma0
        * (epsi0 + p) ** (exponent - 1.0)
        * (rate / reference_rate) ** rate_exponent
    )
    d_rate = (
        sigma0
        * (epsi0 + p) ** exponent
        * (rate_exponent / reference_rate)
        * (rate / reference_rate) ** (rate_exponent - 1.0)
    )
    return np.array([d_peeq, d_rate])


def source_style_update(
    trial_stress: np.ndarray,
    peeq_old: float,
    dt: float,
    *,
    peeq_rate_old: float = 0.0,
    max_iterations: int = 30,
) -> dict[str, np.ndarray | float | int]:
    """Reproduce the VUMAT scalar Newton update and stress correction."""
    stress = np.asarray(trial_stress, dtype=np.float64).copy()
    increment = 0.0
    young = MATERIAL["young_modulus_mpa"]
    poisson = MATERIAL["poisson_ratio"]
    shear = young / (2.0 * (1.0 + poisson))
    lame = poisson * young / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    reference = hardening(0.0, 0.0)
    initial_q = equivalent_stress(stress, peeq_old)
    # The source trial gate reads STATEOLD(*,5), then the plastic Newton path
    # resets VDP=0 before its first residual evaluation.
    if initial_q - hardening(peeq_old, peeq_rate_old) <= 0.0:
        return {
            "stress": stress,
            "peeq": peeq_old,
            "increment": 0.0,
            "rate": 0.0,
            "equivalent_stress": initial_q,
            "iterations": 0,
        }
    iterations = 0
    converged = False
    for _iterations in range(max_iterations + 1):
        peeq = peeq_old + increment
        rate = increment / dt
        q = equivalent_stress(stress, peeq)
        residual = q - hardening(peeq, rate)
        if abs(residual / reference) <= 1.0e-5:
            converged = True
            break
        # The VUMAT algebra is written in raw source coordinates; do not feed
        # the public tensor-gradient representation into its denominator.
        normal = coordinate_gradient(stress, peeq)
        hard_p, hard_rate = hardening_derivatives(peeq, rate)
        denominator = (
            shear * (2.0 * np.dot(normal[:3], normal[:3]) + np.dot(normal[3:], normal[3:]))
            + lame * np.sum(normal[:3]) ** 2
            - derivative_peeq(stress, peeq)
            + hard_p
            + hard_rate / dt
        )
        delta = residual / denominator
        trace_normal = np.sum(normal[:3])
        stress[:3] -= delta * (2.0 * shear * normal[:3] + lame * trace_normal)
        stress[3:] -= delta * shear * normal[3:]
        increment += delta
    if not converged:
        raise RuntimeError("source-style Newton update did not converge")
    return {
        "stress": stress,
        "peeq": peeq_old + increment,
        "increment": increment,
        "rate": increment / dt,
        "equivalent_stress": equivalent_stress(stress, peeq_old + increment),
        "iterations": iterations,
    }


def multistep_trajectory(
    initial_trial_stress: np.ndarray,
    load_multipliers: float | list[float],
    dt: float,
) -> dict[str, np.ndarray]:
    """Run deterministic source-style updates for scalar load multipliers."""
    multipliers = np.asarray(
        [load_multipliers] if np.ndim(load_multipliers) == 0 else load_multipliers,
        dtype=np.float64,
    )
    base = np.asarray(initial_trial_stress, dtype=np.float64)
    current_peeq = 0.0
    current_rate = 0.0
    stresses, peeqs, rates, qs = [], [], [], []
    for multiplier in multipliers:
        result = source_style_update(
            base * (1.0 + float(multiplier)),
            current_peeq,
            dt,
            peeq_rate_old=current_rate,
        )
        current_peeq = float(result["peeq"])
        current_rate = float(result["rate"])
        stresses.append(result["stress"])
        peeqs.append(current_peeq)
        rates.append(current_rate)
        qs.append(result["equivalent_stress"])
    return {
        "stress": np.array(stresses),
        "peeq": np.array(peeqs),
        "rate": np.array(rates),
        "equivalent_stress": np.array(qs),
    }


STATE_NAMES = np.array(
    ["uniaxial", "biaxial", "pure_xy", "pure_xz", "pure_yz", "mixed", "hydrostatic"]
)
STATE_VALUES = np.array(
    [
        [900, 0, 0, 0, 0, 0],
        [750, 420, 0, 0, 0, 0],
        [0, 0, 0, 300, 0, 0],
        [0, 0, 0, 0, 300, 0],
        [0, 0, 0, 0, 0, 300],
        [820, -130, 245, 75, -110, 160],
        [200, 200, 200, 0, 0, 0],
    ],
    dtype=np.float64,
)
PEEQ_VALUES = np.array([0.0, 0.01, 0.035, 0.075, 0.15, 0.30, 0.50])


def golden_payload() -> dict[str, np.ndarray]:
    updates = [
        source_style_update(STATE_VALUES[i], PEEQ_VALUES[i], 1.0e-3)
        for i in range(len(STATE_VALUES))
    ]
    trajectory = multistep_trajectory(STATE_VALUES[5], [0.0, 0.08, 0.16, 0.24], 1.0e-3)
    return {
        "source_paths": np.array(tuple(SOURCE_HASHES)),
        "source_hashes": np.array(tuple(SOURCE_HASHES.values())),
        "generation_script_hash": np.array(hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        "generation_date": np.array("2026-07-16"),
        "stress_units": np.array("MPa"),
        "voigt_order": np.array(VOIGT_ORDER),
        "source_voigt_order": np.array(SOURCE_VOIGT_ORDER),
        "tensorial_shear": np.array(True),
        "voigt_metric": G,
        "voigt_metric_inverse": G_INVERSE,
        "coordinate_derivative_representation": np.array("partial q / partial sigma_raw"),
        "tensor_gradient_representation": np.array("G_inverse @ coordinate_gradient"),
        "material_label": np.array(MATERIAL["label"]),
        "peeq_knots": MATERIAL["peeq_knots"],
        "coefficient_values": MATERIAL["coefficient_values"],
        "a1_a5_a6": MATERIAL["a1_a5_a6"],
        "hardening_parameters": MATERIAL["hardening"],
        "state_names": STATE_NAMES,
        "states": STATE_VALUES,
        "peeq": PEEQ_VALUES,
        "interpolated_coefficients": np.array([coefficients(p) for p in PEEQ_VALUES]),
        "coefficient_slopes": np.array([coefficient_slopes(p) for p in PEEQ_VALUES]),
        "equivalent_stress": np.array(
            [equivalent_stress(s, p) for s, p in zip(STATE_VALUES, PEEQ_VALUES, strict=True)]
        ),
        "coordinate_gradient": np.array(
            [coordinate_gradient(s, p) for s, p in zip(STATE_VALUES, PEEQ_VALUES, strict=True)]
        ),
        "coordinate_numerical_gradient": np.array(
            [
                coordinate_numerical_gradient(s, p)
                for s, p in zip(STATE_VALUES, PEEQ_VALUES, strict=True)
            ]
        ),
        "tensor_gradient": np.array(
            [gradient(s, p) for s, p in zip(STATE_VALUES, PEEQ_VALUES, strict=True)]
        ),
        "tensor_numerical_gradient": np.array(
            [numerical_gradient(s, p) for s, p in zip(STATE_VALUES, PEEQ_VALUES, strict=True)]
        ),
        "derivative_peeq": np.array(
            [derivative_peeq(s, p) for s, p in zip(STATE_VALUES, PEEQ_VALUES, strict=True)]
        ),
        "numerical_derivative_peeq": np.array(
            [
                numerical_derivative_peeq(s, p)
                for s, p in zip(STATE_VALUES, PEEQ_VALUES, strict=True)
            ]
        ),
        "hardening": np.array([hardening(p, 0.01) for p in PEEQ_VALUES]),
        "hardening_derivatives": np.array([hardening_derivatives(p, 0.01) for p in PEEQ_VALUES]),
        "one_step_stress": np.array([u["stress"] for u in updates]),
        "one_step_peeq": np.array([u["peeq"] for u in updates]),
        "trajectory_stress": trajectory["stress"],
        "trajectory_peeq": trajectory["peeq"],
        "trajectory_rate": trajectory["rate"],
        "trajectory_equivalent_stress": trajectory["equivalent_stress"],
    }


def generate(path: Path | None = None) -> Path:
    path = path or ROOT / "tests/oracles/data/nixon_goldens.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **golden_payload())
    return path


if __name__ == "__main__":
    generate()

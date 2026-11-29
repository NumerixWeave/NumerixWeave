"""Device eigensolver contracts; reporting is an explicit host boundary."""

from dataclasses import dataclass
from enum import IntEnum


class EigenStatus(IntEnum):
    RUNNING = 0
    CONVERGED = 1
    MAXITER = 2
    RANK_BREAKDOWN = 3
    NONFINITE = 4
    PROJECTED_FAILURE = 5
    STAGNATED = 6
    NONSYMMETRIC = 7


@dataclass(frozen=True)
class EigenLayout:
    """Euclidean scalar coordinates, including flattened tensor components."""

    shape: tuple | int
    components: int = 1

    def __post_init__(self):
        shape = (self.shape,) if isinstance(self.shape, int) else tuple(self.shape)
        if not shape or any(not isinstance(n, int) or n < 1 for n in shape):
            raise ValueError("shape must contain positive integers")
        if self.components != 1:
            raise ValueError("initial API requires explicit scalar orthonormal coordinates")
        object.__setattr__(self, "shape", shape)

    @property
    def size(self):
        result = 1
        for n in self.shape:
            result *= n
        return result


@dataclass(frozen=True)
class DeviceEigenResult:
    """Field handles only: accessing these attributes never exports values."""

    vectors: object
    values: object
    residuals: object
    normalized_residuals: object
    converged: object
    status: object
    converged_count: object
    iterations: object
    orthogonality: object
    # max |X^T B X - I|; same handle as ``orthogonality`` when B = I.
    b_orthogonality: object = None

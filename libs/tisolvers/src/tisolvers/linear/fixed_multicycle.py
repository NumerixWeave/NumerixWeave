"""Fixed odd Richardson composition :class:`FixedMulticycle` of a qualified symmetric multigrid cycle.

For SPD ``T`` and ``A`` and odd ``m``, ``T_m = sum_{j<m} (I - T A)^j T`` is SPD:
``A^1/2 T_m A^1/2 = I - (I - A^1/2 T A^1/2)^m > 0``, and for a contractive V-cycle
the condition number cannot increase. A fixed polynomial action, device-resident.
"""

import numpy as np
import taichi as ti

from ..utils.spd_contract import SPDContract, qualify_spd_action
from .multigrid_vcycle import MultigridVCyclePreconditioner, _CoarseDirectSolve


class CholeskyCoarseSolve(_CoarseDirectSolve):
    """SPD-checked exact coarse inverse, refusing non-SPD coarse systems."""

    def __init__(self, A_csr, dtype=ti.f64):
        self.dtype = dtype
        self.ndof = int(A_csr.shape[0])
        matrix = np.asarray(A_csr.toarray(), dtype=np.float64)
        skew = np.max(np.abs(matrix - matrix.T))
        if skew > 1e-12 * np.max(np.abs(matrix)):
            raise ValueError("coarse operator is not symmetric")
        matrix = 0.5 * (matrix + matrix.T)
        factor = np.linalg.cholesky(matrix)
        # Apply triangular factors by substitution, not np.linalg.solve,
        # whose general LU path would silently factor them again.
        inverse = np.eye(self.ndof)
        for i in range(self.ndof):
            inverse[i] = (inverse[i] - factor[i, :i] @ inverse[:i]) / factor[i, i]
        for i in range(self.ndof - 1, -1, -1):
            inverse[i] = (inverse[i] - factor[i + 1 :, i] @ inverse[i + 1 :]) / factor[i, i]
        self.factor_count = 1
        inverse = 0.5 * (inverse + inverse.T)
        self._Ainv = ti.field(dtype, shape=matrix.shape)
        self._Ainv.from_numpy(np.ascontiguousarray(inverse))


@ti.data_oriented
class FixedMulticycle:
    """Zero-start fixed odd multicycle on the original ``A`` (scalar-layout symmetric V-cycle).

    Block columns run serially on device through the same action.
    """

    block_callback = True
    supports_block = True

    def __init__(self, cycle, *, cycles=3):
        if not isinstance(cycle, MultigridVCyclePreconditioner):
            raise ValueError("FixedMulticycle requires a qualified symmetric V-cycle")
        qualify_spd_action(cycle)
        if getattr(cycle, "_is_vector", False):
            raise ValueError("FixedMulticycle requires the cycle's scalar apply layout")
        if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles < 1 or cycles % 2 != 1:
            raise ValueError("cycles must be a positive odd integer")
        self.cycle = cycle
        self.cycles = cycles
        self.n = int(cycle.levels[0].ndof)
        self.dtype = cycle.dtype
        self.b = ti.field(self.dtype, shape=self.n)
        self.x = ti.field(self.dtype, shape=self.n)
        self.r = ti.field(self.dtype, shape=self.n)
        self.image = ti.field(self.dtype, shape=self.n)
        self.correction = ti.field(self.dtype, shape=self.n)
        self.device_workspace_bytes = 5 * self.n * (8 if self.dtype == ti.f64 else 4)

    @property
    def spd_contract(self):
        qualify_spd_action(self.cycle)
        return SPDContract(f"fixed_multicycle[{self.cycles};{self.cycle.spd_contract.name}]")

    @ti.kernel
    def _start(self, inp: ti.template()):
        for i in range(self.n):
            self.b[i] = inp[i]
            self.x[i] = 0
            self.r[i] = inp[i]

    @ti.kernel
    def _add(self):
        for i in range(self.n):
            self.x[i] += self.correction[i]

    @ti.kernel
    def _residual(self):
        for i in range(self.n):
            self.r[i] = self.b[i] - self.image[i]

    @ti.kernel
    def _copy(self, out: ti.template()):
        for i in range(self.n):
            out[i] = self.x[i]

    def _iterate(self):
        for step in range(self.cycles):
            self.cycle.apply(self.correction, self.r)
            self._add()
            if step + 1 < self.cycles:
                self.cycle.levels[0].matvec(self.image, self.x)
                self._residual()

    def apply(self, out, inp):
        self._start(inp)
        self._iterate()
        self._copy(out)

    @ti.kernel
    def _start_column(self, inp: ti.template(), column: ti.i32):
        for i in range(self.n):
            self.b[i] = inp[i, column]
            self.r[i] = inp[i, column]
            self.x[i] = 0

    @ti.kernel
    def _store_column(self, out: ti.template(), column: ti.i32):
        for i in range(self.n):
            out[i, column] = self.x[i]

    def apply_block(self, out, inp, columns):
        for column in range(columns):
            self._start_column(inp, column)
            self._iterate()
            self._store_column(out, column)

    def describe(self):
        return {
            "action": "fixed_odd_multicycle",
            "cycles": self.cycles,
            "linear": True,
            "residual_dependent_stopping": False,
            "workspace_bytes": self.device_workspace_bytes,
        }


def retained_device_manifest(action):
    """Byte manifest of reachable scalar Taichi fields (by identity, no value reads).

    Excludes setup temporaries, JIT and allocator overhead.
    """
    from taichi.lang.field import ScalarField

    seen, entries = set(), []

    def visit(value, path):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, ScalarField):
            width = 8 if value.dtype in (ti.f64, ti.i64, ti.u64) else 4
            count = int(np.prod(value.shape, dtype=np.int64)) if value.shape else 1
            entries.append({"name": path, "shape": list(value.shape), "bytes": width * count})
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                visit(item, f"{path}[{i}]")
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}.{key}")
        elif type(value).__module__.startswith("tisolvers.") and hasattr(value, "__dict__"):
            for key, item in vars(value).items():
                visit(item, f"{path}.{key}")

    visit(action, "action")
    return {
        "fields": entries,
        "field_count": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "scope": "all retained reachable scalar fields; excludes setup temporaries/JIT/allocator overhead",
    }

"""Multi-RHS execution (:class:`BlockFixedMulticycle`) of a qualified scalar AMG fixed multicycle.

CSR rows are traversed once per call and accumulated into a fixed RHS tile; the
hierarchy must stay frozen for the action's lifetime.
"""

import taichi as ti

from ..utils.spd_contract import SPDContract, qualify_spd_action
from .chebyshev_jacobi import ChebyshevJacobi
from .fixed_multicycle import FixedMulticycle
from .multigrid_vcycle import MultigridVCyclePreconditioner


@ti.data_oriented
class BlockFixedMulticycle:
    """Same-math fixed odd multicycle on persistent ``(DOF, RHS)`` f64 fields.

    Hierarchy, transfers, scaling and coarse inverse are shared read-only; scratch
    is private and the action is non-reentrant. Rebuild after any operator change.
    ``scalar_control`` reuses an existing :class:`FixedMulticycle` of the same cycle.
    """

    block_callback = True
    supports_block = True
    native_block = True
    genuine_block = True
    fixed = True

    def __init__(self, cycle, *, cycles=3, max_columns=8, scalar_control=None):
        if not isinstance(cycle, MultigridVCyclePreconditioner):
            raise ValueError("requires a qualified scalar V-cycle")
        qualify_spd_action(cycle)
        if cycle._is_vector or cycle._fine_matvec != cycle.levels[0].matvec:
            raise ValueError("only scalar CSR cycles are supported")
        for value, name in ((cycles, "cycles"), (max_columns, "max_columns")):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if cycles % 2 != 1:
            raise ValueError("cycles must be odd")
        if max_columns > 16:
            raise ValueError("max_columns exceeds the bounded RHS tile of 16")
        if cycle.dtype != ti.f64:
            raise ValueError("initial block qualification requires f64")
        inverse = getattr(cycle.coarse_solver, "_Ainv", None)
        if (
            inverse is None
            or inverse.dtype != ti.f64
            or inverse.shape != (cycle.levels[-1].ndof,) * 2
        ):
            raise ValueError("requires the existing f64 cached dense coarse inverse")
        self.cycle, self.cycles, self.max_columns = cycle, cycles, max_columns
        self.n, self.dtype = cycle.levels[0].ndof, cycle.dtype
        if scalar_control is not None and (
            type(scalar_control) is not FixedMulticycle
            or scalar_control.cycle is not cycle
            or scalar_control.cycles != cycles
        ):
            raise ValueError("scalar_control must be the same cycle and fixed cycle count")
        self.scalar_control = (
            FixedMulticycle(cycle, cycles=cycles) if scalar_control is None else scalar_control
        )
        self.coefficients = []
        for li, sm in enumerate(cycle.smoothers[:-1]):
            if not isinstance(sm, ChebyshevJacobi) or sm._is_block or sm.selection is not None:
                raise ValueError("requires unmasked scalar Chebyshev smoothers")
            if sm._A_apply != cycle.levels[li].matvec:
                raise ValueError("smoother operator must be the existing hierarchy CSR operator")
            theta, delta = (sm.beta + sm.alpha) / 2, (sm.beta - sm.alpha) / 2
            sigma, rho = theta / delta, delta / theta
            coeff = []
            for _ in range(1, sm.degree):
                next_rho = 1 / (2 * sigma - rho)
                coeff.append((next_rho * rho, 2 * next_rho / delta))
                rho = next_rho
            self.coefficients.append((1 / theta, tuple(coeff)))
        self._signature = self._configuration()
        self.work = []
        for level in cycle.levels:
            self.work.append([ti.field(ti.f64, shape=(level.ndof, max_columns)) for _ in range(10)])
        self.total = ti.field(ti.f64, shape=(self.n, max_columns))
        self.rhs = ti.field(ti.f64, shape=(self.n, max_columns))
        self.outer_residual = ti.field(ti.f64, shape=(self.n, max_columns))
        self.workspace_bytes = (
            8 * max_columns * (10 * sum(l.ndof for l in cycle.levels) + 3 * self.n)
            + self.scalar_control.device_workspace_bytes
        )
        self._private_fields = (
            *tuple(f for work in self.work for f in work),
            self.total,
            self.rhs,
            self.outer_residual,
            self.cycle.coarse_solver._Ainv,
        )
        self.counters = {
            "block_applications": 0,
            "logical_columns": 0,
            "csr_traversals": 0,
            "csr_column_products": 0,
            "coarse_traversals": 0,
        }

    def _configuration(self):
        return (
            self.cycles,
            self.scalar_control.cycles,
            id(self.scalar_control.cycle),
            self.max_columns,
            self.cycle.num_pre,
            self.cycle.num_post,
            tuple((s.degree, s.alpha, s.beta) for s in self.cycle.smoothers[:-1]),
        )

    @property
    def spd_contract(self):
        qualify_spd_action(self.cycle)
        if self._configuration() != self._signature:
            raise ValueError("cycle coefficients changed; rebuild the block action")
        return SPDContract(f"block_fixed_multicycle[{self.cycles};{self.cycle.spd_contract.name}]")

    @ti.kernel
    def _csr(
        self,
        out: ti.template(),
        inp: ti.template(),
        op: ti.template(),
        rows: ti.i32,
        columns: ti.i32,
    ):
        for i in range(rows):
            acc = ti.Vector.zero(ti.f64, self.max_columns)
            for k in range(op._indptr[i], op._indptr[i + 1]):
                value, j = op._data[k], op._indices[k]
                for c in ti.static(range(self.max_columns)):
                    if c < columns:
                        acc[c] += value * inp[j, c]
            for c in ti.static(range(self.max_columns)):
                if c < columns:
                    out[i, c] = acc[c]

    def _product(self, out, inp, op, rows, columns):
        ensure_device = getattr(op, "ensure_device", None)
        if ensure_device is not None:
            ensure_device()  # an AMGLevel uploads its CSR lazily, in Python scope only
        self._csr(out, inp, op, rows, columns)
        self.counters["csr_traversals"] += 1
        self.counters["csr_column_products"] += columns

    @ti.kernel
    def _dense(
        self,
        out: ti.template(),
        inp: ti.template(),
        inverse: ti.template(),
        n: ti.i32,
        columns: ti.i32,
    ):
        for i in range(n):
            acc = ti.Vector.zero(ti.f64, self.max_columns)
            for j in range(n):
                value = inverse[i, j]
                for c in ti.static(range(self.max_columns)):
                    if c < columns:
                        acc[c] += value * inp[j, c]
            for c in ti.static(range(self.max_columns)):
                if c < columns:
                    out[i, c] = acc[c]

    @ti.kernel
    def _combine(
        self,
        out: ti.template(),
        a: ti.template(),
        b: ti.template(),
        alpha: ti.f64,
        beta: ti.f64,
        n: ti.i32,
        columns: ti.i32,
    ):
        for i, c in ti.ndrange(n, columns):
            out[i, c] = alpha * a[i, c] + beta * b[i, c]

    @ti.kernel
    def _zero(self, out: ti.template(), n: ti.i32, columns: ti.i32):
        for i, c in ti.ndrange(n, columns):
            out[i, c] = 0

    @ti.kernel
    def _scale(
        self,
        out: ti.template(),
        inp: ti.template(),
        diagonal: ti.template(),
        n: ti.i32,
        columns: ti.i32,
    ):
        for i, c in ti.ndrange(n, columns):
            out[i, c] = diagonal[i] * inp[i, c]

    @ti.kernel
    def _step(
        self,
        r: ti.template(),
        bp: ti.template(),
        p: ti.template(),
        y: ti.template(),
        c1: ti.f64,
        c2: ti.f64,
        n: ti.i32,
        columns: ti.i32,
    ):
        for i, c in ti.ndrange(n, columns):
            r[i, c] -= bp[i, c]
            p[i, c] = c1 * p[i, c] + c2 * r[i, c]
            y[i, c] += p[i, c]

    def _smoother(self, li, out, inp, columns):
        level, sm = self.cycle.levels[li], self.cycle.smoothers[li]
        y, p, res, tmp, tmp2, bp = self.work[li][4:]
        inv_theta, coeff = self.coefficients[li]
        self._scale(res, inp, sm.dhalf_inv, level.ndof, columns)
        self._combine(p, res, res, inv_theta, 0, level.ndof, columns)
        self._combine(y, p, p, 1, 0, level.ndof, columns)
        for c1, c2 in coeff:
            self._scale(tmp, p, sm.dhalf_inv, level.ndof, columns)
            self._product(tmp2, tmp, level, level.ndof, columns)
            self._scale(bp, tmp2, sm.dhalf_inv, level.ndof, columns)
            self._step(res, bp, p, y, c1, c2, level.ndof, columns)
        self._scale(out, y, sm.dhalf_inv, level.ndof, columns)

    def _smooth(self, li, count, columns):
        level = self.cycle.levels[li]
        x, b, r, t = self.work[li][:4]
        for _ in range(count):
            self._product(t, x, level, level.ndof, columns)
            self._combine(r, b, t, 1, -1, level.ndof, columns)
            self._smoother(li, t, r, columns)
            self._combine(x, x, t, 1, 1, level.ndof, columns)

    def _vcycle(self, li, columns):
        level = self.cycle.levels[li]
        x, b, r, t = self.work[li][:4]
        self._zero(x, level.ndof, columns)
        if li == len(self.cycle.levels) - 1:
            self._dense(x, b, self.cycle.coarse_solver._Ainv, level.ndof, columns)
            self.counters["coarse_traversals"] += 1
            return
        self._smooth(li, self.cycle.num_pre, columns)
        self._product(t, x, level, level.ndof, columns)
        self._combine(r, b, t, 1, -1, level.ndof, columns)
        nc = self.cycle.levels[li + 1].ndof
        self._product(self.work[li + 1][1], r, self.cycle._restrict[li], nc, columns)
        self._vcycle(li + 1, columns)
        self._product(t, self.work[li + 1][0], self.cycle._prolong[li], level.ndof, columns)
        self._combine(x, x, t, 1, 1, level.ndof, columns)
        self._smooth(li, self.cycle.num_post, columns)

    def apply_block(self, out, inp, columns):
        from taichi.lang.field import ScalarField

        qualify_spd_action(self, block=True)
        if (
            isinstance(columns, bool)
            or not isinstance(columns, int)
            or not 0 <= columns <= self.max_columns
        ):
            raise ValueError("active columns outside allocated width")
        for field in (out, inp):
            if any(field is private for private in self._private_fields):
                raise ValueError("caller buffers must not alias action workspace or coarse inverse")
            if (
                not isinstance(field, ScalarField)
                or field.dtype != ti.f64
                or len(field.shape) != 2
                or field.shape[0] != self.n
                or field.shape[1] < columns
            ):
                raise ValueError("requires f64 scalar fields with shape (n, capacity >= columns)")
        if columns == 0:
            return
        self._combine(self.rhs, inp, inp, 1, 0, self.n, columns)
        self._combine(self.outer_residual, inp, inp, 1, 0, self.n, columns)
        self._zero(self.total, self.n, columns)
        for step in range(self.cycles):
            self._combine(
                self.work[0][1], self.outer_residual, self.outer_residual, 1, 0, self.n, columns
            )
            self._vcycle(0, columns)
            self._combine(self.total, self.total, self.work[0][0], 1, 1, self.n, columns)
            if step + 1 < self.cycles:
                self._product(self.work[0][3], self.total, self.cycle.levels[0], self.n, columns)
                self._combine(
                    self.outer_residual, self.rhs, self.work[0][3], 1, -1, self.n, columns
                )
        self._combine(out, self.total, self.total, 1, 0, self.n, columns)
        self.counters["block_applications"] += 1
        self.counters["logical_columns"] += columns

    def apply(self, out, inp):
        """Retained scalar control; block use goes through apply_block."""
        qualify_spd_action(self, block=True)
        self.scalar_control.apply(out, inp)

    def describe(self):
        return {
            "action": "native_block_fixed_odd_multicycle",
            "cycles": self.cycles,
            "max_columns": self.max_columns,
            "native_block": True,
            "genuine_block": True,
            "fixed": True,
            "dtype": "f64",
            "workspace_bytes": self.workspace_bytes,
            "counters": dict(self.counters),
            "allocation_scope": "private scratch only; shared hierarchy excluded",
        }

"""BC-blind free-function stencils on a neighbor map, against analytic references.

2-D: the 3-point gradient and its numpy wrapper. 3-D: component gradients, row
divergences, scalar/vector 19-point Laplacians and one-sided Dirichlet slab
gradients converge at second order, keep constants in the periodic/Neumann
nullspace, and reject a wrong-stencil discriminator. Neighbor maps are built
here as plain 3-wide struct fields (center index 1).
"""

import numpy as np
import pytest
import taichi as ti
from snode_reclaim import reclaim_snode_trees

from tipf.stencils import gradient_numpy
from tipf.stencils.divergence import divergence_3pt_3d_row
from tipf.stencils.gradient import (
    gradient_3pt_2d,
    gradient_3pt_3d,
    gradient_3pt_3d_component,
    one_sided_gradient_max_face_3d,
    one_sided_gradient_max_face_3d_component,
    one_sided_gradient_min_face_3d,
    one_sided_gradient_min_face_3d_component,
)
from tipf.stencils.laplacian import (
    iso_laplacian_19pt_3d,
    iso_laplacian_19pt_3d_scalar,
)


@pytest.fixture(scope="module", autouse=True)
def _reclaim_snode_trees():
    """Return this module's SNode trees (see lesson L078)."""
    with reclaim_snode_trees():
        yield


# Neighbor-index tables: 3-wide, center index 1, periodic wrap or Neumann clamp.


def _neighbor_indices(n: int, kind: str) -> np.ndarray:
    """Return an ``(n, 3)`` int32 table: row i is ``[i-1, i, i+1]`` folded
    by ``kind`` (``'periodic'`` wrap or ``'neumann'`` clamp)."""
    idx = np.arange(n)
    minus = idx - 1
    plus = idx + 1
    if kind == "periodic":
        minus = minus % n
        plus = plus % n
    elif kind == "neumann":
        minus = np.clip(minus, 0, n - 1)
        plus = np.clip(plus, 0, n - 1)
    else:  # pragma: no cover - guard
        raise ValueError(f"unknown fold kind {kind!r}")
    return np.stack([minus, idx, plus], axis=1).astype(np.int32)


def _order(errs: list[float]) -> list[float]:
    """Observed convergence orders between successive (halved-h) errors."""
    return [float(np.log2(errs[k] / errs[k + 1])) for k in range(len(errs) - 1)]


# Taichi drivers: each owns its fields + neighbor map and drives one free @ti.func.

_NMAP_T = {
    "x": ti.types.vector(3, ti.i32),
    "y": ti.types.vector(3, ti.i32),
    "z": ti.types.vector(3, ti.i32),
}


@ti.data_oriented
class _VectorGradientDriver:
    """Drives ``gradient_3pt_3d_component`` for every component of a 3-comp
    vector field, returning a ``(nx,ny,nz,3,3)`` array [component, deriv]."""

    def __init__(self, shape, ncomp):
        self.shape = shape
        self.field = ti.Vector.field(ncomp, dtype=ti.f64, shape=shape)
        self.out = ti.Matrix.field(ncomp, 3, dtype=ti.f64, shape=shape)
        self.nmap = ti.Struct.field(_NMAP_T, shape=shape)
        self.ncomp = ncomp

        @ti.kernel
        def _compute(dx: ti.f64):
            for I in ti.grouped(self.field):
                for c in ti.static(range(ncomp)):
                    g = gradient_3pt_3d_component(self.field, I, self.nmap, dx, c)
                    for d in ti.static(range(3)):
                        self.out[I][c, d] = g[d]

        self._compute = _compute

    def set_nmap(self, kind):
        nx, ny, nz = self.shape
        xi = _neighbor_indices(nx, kind)
        yi = _neighbor_indices(ny, kind)
        zi = _neighbor_indices(nz, kind)
        self.nmap.x.from_numpy(np.broadcast_to(xi[:, None, None, :], (*self.shape, 3)).copy())
        self.nmap.y.from_numpy(np.broadcast_to(yi[None, :, None, :], (*self.shape, 3)).copy())
        self.nmap.z.from_numpy(np.broadcast_to(zi[None, None, :, :], (*self.shape, 3)).copy())

    def run(self, field_np, dx):
        self.field.from_numpy(field_np)
        self._compute(float(dx))
        return self.out.to_numpy()


@ti.data_oriented
class _RowDivergenceDriver:
    """Drives ``divergence_3pt_3d_row`` for each row of a (nrow,3) matrix
    field, returning a ``(nx,ny,nz,nrow)`` array."""

    def __init__(self, shape, nrow):
        self.shape = shape
        self.field = ti.Matrix.field(nrow, 3, dtype=ti.f64, shape=shape)
        self.out = ti.Vector.field(nrow, dtype=ti.f64, shape=shape)
        self.nmap = ti.Struct.field(_NMAP_T, shape=shape)
        self.nrow = nrow

        @ti.kernel
        def _compute(dx: ti.f64):
            for I in ti.grouped(self.field):
                for r in ti.static(range(nrow)):
                    self.out[I][r] = divergence_3pt_3d_row(self.field, I, self.nmap, dx, r)

        self._compute = _compute

    set_nmap = _VectorGradientDriver.set_nmap

    def run(self, field_np, dx):
        self.field.from_numpy(field_np)
        self._compute(float(dx))
        return self.out.to_numpy()


@ti.data_oriented
class _LaplacianDriver:
    """Drives the scalar 19-point Laplacian on a scalar field and the vector
    19-point Laplacian on each component of a matching vector field, so a
    single manufactured field pins both variants against one reference."""

    def __init__(self, shape, ncomp):
        self.shape = shape
        self.scalar = ti.field(dtype=ti.f64, shape=shape)
        self.vector = ti.Vector.field(ncomp, dtype=ti.f64, shape=shape)
        self.out_scalar = ti.field(dtype=ti.f64, shape=shape)
        self.out_vector = ti.Vector.field(ncomp, dtype=ti.f64, shape=shape)
        self.nmap = ti.Struct.field(_NMAP_T, shape=shape)
        self.ncomp = ncomp

        @ti.kernel
        def _compute(dx: ti.f64):
            for I in ti.grouped(self.scalar):
                self.out_scalar[I] = iso_laplacian_19pt_3d_scalar(self.scalar, I, self.nmap, dx)
                for c in ti.static(range(ncomp)):
                    self.out_vector[I][c] = iso_laplacian_19pt_3d(self.vector, I, self.nmap, dx, c)

        self._compute = _compute

    set_nmap = _VectorGradientDriver.set_nmap

    def run(self, scalar_np, vector_np, dx):
        self.scalar.from_numpy(scalar_np)
        self.vector.from_numpy(vector_np)
        self._compute(float(dx))
        return self.out_scalar.to_numpy(), self.out_vector.to_numpy()


@ti.data_oriented
class _DirichletSlabDriver:
    """Drives the one-sided Dirichlet slab normal gradient along x on the
    min face (i=0) and max face (i=nx-1), scalar and component forms, plus
    the centered tangential (y,z) derivatives via ``gradient_3pt_3d_component``.

    Returns arrays over the (ny,nz) faces so convergence and sign can be
    asserted independently of the interior.
    """

    def __init__(self, shape):
        self.shape = shape
        nx, ny, nz = shape
        self.scalar = ti.field(dtype=ti.f64, shape=shape)
        self.vec = ti.Vector.field(1, dtype=ti.f64, shape=shape)
        self.nmap = ti.Struct.field(_NMAP_T, shape=shape)
        # Full assembled gradient at the two x-faces: [df/dx, df/dy, df/dz].
        self.grad_min = ti.Vector.field(3, dtype=ti.f64, shape=(ny, nz))
        self.grad_max = ti.Vector.field(3, dtype=ti.f64, shape=(ny, nz))
        # Component-form normal derivative at the two x-faces (scalar sibling
        # must agree bit-for-bit).
        self.norm_min_c = ti.field(dtype=ti.f64, shape=(ny, nz))
        self.norm_max_c = ti.field(dtype=ti.f64, shape=(ny, nz))

        ex = ti.Vector([1, 0, 0])

        @ti.kernel
        def _compute(dx: ti.f64):
            for j, k in ti.ndrange(ny, nz):
                I0 = ti.Vector([0, j, k])
                IN = ti.Vector([nx - 1, j, k])
                # Normal component: one-sided; tangential: centered map.
                g0 = gradient_3pt_3d(self.scalar, I0, self.nmap, dx)
                gN = gradient_3pt_3d(self.scalar, IN, self.nmap, dx)
                self.grad_min[j, k] = ti.Vector(
                    [one_sided_gradient_min_face_3d(self.scalar, I0, ex, dx), g0[1], g0[2]]
                )
                self.grad_max[j, k] = ti.Vector(
                    [one_sided_gradient_max_face_3d(self.scalar, IN, ex, dx), gN[1], gN[2]]
                )
                self.norm_min_c[j, k] = one_sided_gradient_min_face_3d_component(
                    self.vec, I0, ex, dx, 0
                )
                self.norm_max_c[j, k] = one_sided_gradient_max_face_3d_component(
                    self.vec, IN, ex, dx, 0
                )

        self._compute = _compute

    set_nmap = _VectorGradientDriver.set_nmap

    def run(self, scalar_np, dx):
        self.scalar.from_numpy(scalar_np)
        self.vec.from_numpy(scalar_np[..., None])
        self._compute(float(dx))
        return {
            "grad_min": self.grad_min.to_numpy(),
            "grad_max": self.grad_max.to_numpy(),
            "norm_min_c": self.norm_min_c.to_numpy(),
            "norm_max_c": self.norm_max_c.to_numpy(),
        }


# Manufactured fields, triple-periodic on [0, 2*pi)^3.


def _periodic_axes(n: int) -> np.ndarray:
    return np.arange(n) * (2.0 * np.pi / n)


def _vector_field_and_grad(shape):
    """Three components with distinct 3-D frequencies (so a component or
    derivative mix is visible). Returns (field(nx,ny,nz,3), grad(...,3,3))."""
    X, Y, Z = np.meshgrid(*(_periodic_axes(n) for n in shape), indexing="ij")
    comps = [
        (np.sin(X) * np.cos(Y) * np.sin(Z), (1, 1, 1)),
        (np.sin(2 * X) * np.cos(Y) * np.cos(Z), (2, 1, 1)),
        (np.cos(X) * np.sin(Y) * np.sin(2 * Z), (1, 1, 2)),
    ]
    field = np.stack([c for c, _ in comps], axis=-1)
    grad = np.zeros((*shape, 3, 3))
    # component 0 = sin(x)cos(y)sin(z)
    grad[..., 0, 0] = np.cos(X) * np.cos(Y) * np.sin(Z)
    grad[..., 0, 1] = -np.sin(X) * np.sin(Y) * np.sin(Z)
    grad[..., 0, 2] = np.sin(X) * np.cos(Y) * np.cos(Z)
    # component 1 = sin(2x)cos(y)cos(z)
    grad[..., 1, 0] = 2 * np.cos(2 * X) * np.cos(Y) * np.cos(Z)
    grad[..., 1, 1] = -np.sin(2 * X) * np.sin(Y) * np.cos(Z)
    grad[..., 1, 2] = -np.sin(2 * X) * np.cos(Y) * np.sin(Z)
    # component 2 = cos(x)sin(y)sin(2z)
    grad[..., 2, 0] = -np.sin(X) * np.sin(Y) * np.sin(2 * Z)
    grad[..., 2, 1] = np.cos(X) * np.cos(Y) * np.sin(2 * Z)
    grad[..., 2, 2] = 2 * np.cos(X) * np.sin(Y) * np.cos(2 * Z)
    return field, grad


def _matrix_field_and_div(shape):
    """Two flux rows with distinct content; returns (field(...,2,3), div(...,2))."""
    X, Y, Z = np.meshgrid(*(_periodic_axes(n) for n in shape), indexing="ij")
    field = np.zeros((*shape, 2, 3))
    div = np.zeros((*shape, 2))
    # row 0
    field[..., 0, 0] = np.sin(X) * np.cos(Y) * np.cos(Z)
    field[..., 0, 1] = np.sin(X) * np.sin(2 * Y) * np.cos(Z)
    field[..., 0, 2] = np.sin(X) * np.cos(Y) * np.sin(3 * Z)
    div[..., 0] = (
        np.cos(X) * np.cos(Y) * np.cos(Z)
        + 2 * np.sin(X) * np.cos(2 * Y) * np.cos(Z)
        + 3 * np.sin(X) * np.cos(Y) * np.cos(3 * Z)
    )
    # row 1 (different)
    field[..., 1, 0] = np.cos(2 * X) * np.sin(Y) * np.sin(Z)
    field[..., 1, 1] = np.cos(X) * np.cos(3 * Y) * np.sin(Z)
    field[..., 1, 2] = np.cos(X) * np.sin(Y) * np.cos(Z)
    div[..., 1] = (
        -2 * np.sin(2 * X) * np.sin(Y) * np.sin(Z)
        - 3 * np.cos(X) * np.sin(3 * Y) * np.sin(Z)
        - np.cos(X) * np.sin(Y) * np.sin(Z)
    )
    return field, div


def _scalar_field_and_lap(shape):
    """u = sin(x)sin(2y)cos(z); Laplacian = -(1+4+1)u = -6u."""
    X, Y, Z = np.meshgrid(*(_periodic_axes(n) for n in shape), indexing="ij")
    u = np.sin(X) * np.sin(2 * Y) * np.cos(Z)
    return u, -6.0 * u


class TestComponentAware3DOperators:
    _RES = (16, 32, 64)

    @pytest.mark.unit
    def test_3d_component_gradient(self, skip_if_no_taichi) -> None:
        """Every component/derivative converges at 2nd order; constants give zero; not one-sided."""
        errs: list[float] = []
        for n in self._RES:
            shape = (n, n, n)
            drv = _VectorGradientDriver(shape, 3)
            drv.set_nmap("periodic")
            field, grad_ref = _vector_field_and_grad(shape)
            out = drv.run(field, 2.0 * np.pi / n)
            errs.append(float(np.max(np.abs(out - grad_ref))))
        orders = _order(errs)
        assert min(orders) >= 1.9, f"gradient orders {orders} (errs {errs})"

        # Nullspace: constant vector field -> exact zero under both folds.
        shape = (12, 10, 8)
        const = np.ones((*shape, 3)) * np.array([0.3, -1.7, 4.2])
        for kind in ("periodic", "neumann"):
            drv = _VectorGradientDriver(shape, 3)
            drv.set_nmap(kind)
            out = drv.run(const, 0.5)
            np.testing.assert_allclose(out, 0.0, atol=1e-13)

        # Discriminator: the centered stencil must NOT equal a first-order
        # forward difference of the same manufactured field on the finest grid
        # (proves the operator is the centered 3-point form, not one-sided).
        n = self._RES[-1]
        shape = (n, n, n)
        drv = _VectorGradientDriver(shape, 3)
        drv.set_nmap("periodic")
        field, grad_ref = _vector_field_and_grad(shape)
        out = drv.run(field, 2.0 * np.pi / n)
        fwd0 = (np.roll(field[..., 0], -1, axis=0) - field[..., 0]) / (2.0 * np.pi / n)
        assert not np.allclose(out[..., 0, 0], fwd0, atol=1e-3)

    @pytest.mark.unit
    def test_3d_row_divergence(self, skip_if_no_taichi) -> None:
        """Each row converges to its own divergence at 2nd order without mixing rows."""
        errs: list[float] = []
        for n in self._RES:
            shape = (n, n, n)
            drv = _RowDivergenceDriver(shape, 2)
            drv.set_nmap("periodic")
            field, div_ref = _matrix_field_and_div(shape)
            out = drv.run(field, 2.0 * np.pi / n)
            errs.append(float(np.max(np.abs(out - div_ref))))
        orders = _order(errs)
        assert min(orders) >= 1.9, f"divergence orders {orders} (errs {errs})"

        # Row-mixing discriminator: row 0 tracks div[..., 0] far better than div[..., 1].
        n = self._RES[-1]
        shape = (n, n, n)
        drv = _RowDivergenceDriver(shape, 2)
        drv.set_nmap("periodic")
        field, div_ref = _matrix_field_and_div(shape)
        out = drv.run(field, 2.0 * np.pi / n)
        e00 = np.max(np.abs(out[..., 0] - div_ref[..., 0]))
        e01 = np.max(np.abs(out[..., 0] - div_ref[..., 1]))
        assert e01 > 0.5
        assert e00 < 0.1 * e01

        # Nullspace: constant rows -> exact zero divergence under both folds.
        shape = (12, 10, 8)
        const = np.zeros((*shape, 2, 3))
        const[..., 0, :] = np.array([1.1, -2.2, 3.3])
        const[..., 1, :] = np.array([-0.4, 0.9, 5.0])
        for kind in ("periodic", "neumann"):
            drv = _RowDivergenceDriver(shape, 2)
            drv.set_nmap(kind)
            out = drv.run(const, 0.7)
            np.testing.assert_allclose(out, 0.0, atol=1e-13)

    @pytest.mark.unit
    def test_19_point_scalar_vector_laplacian(self, skip_if_no_taichi) -> None:
        """Scalar and vector 19-point Laplacians converge, agree, and differ from 7-point."""
        errs_s: list[float] = []
        errs_v: list[float] = []
        for n in self._RES:
            shape = (n, n, n)
            drv = _LaplacianDriver(shape, 3)
            drv.set_nmap("periodic")
            u, lap_ref = _scalar_field_and_lap(shape)
            # Vector field: component c = c-scaled copy of u, Laplacian = -6*field.
            vfield = np.stack([u, 2.0 * u, -3.0 * u], axis=-1)
            out_s, out_v = drv.run(u, vfield, 2.0 * np.pi / n)
            errs_s.append(float(np.max(np.abs(out_s - lap_ref))))
            errs_v.append(float(np.max(np.abs(out_v - (-6.0) * vfield))))
            # Scalar and vector variants share the stencil: component 0 == scalar.
            np.testing.assert_allclose(out_v[..., 0], out_s, rtol=1e-12, atol=1e-12)
        assert min(_order(errs_s)) >= 1.9, f"scalar lap orders {_order(errs_s)} ({errs_s})"
        assert min(_order(errs_v)) >= 1.9, f"vector lap orders {_order(errs_v)} ({errs_v})"

        # Topology discriminator: the plain 7-point Laplacian must NOT match on
        # a field with diagonal curvature (proves the 19-point face-diagonal
        # links are actually used).
        n = self._RES[-1]
        shape = (n, n, n)
        drv = _LaplacianDriver(shape, 3)
        drv.set_nmap("periodic")
        u, _ = _scalar_field_and_lap(shape)
        out_s, _ = drv.run(u, np.stack([u, 2 * u, -3 * u], axis=-1), 2.0 * np.pi / n)
        h = 2.0 * np.pi / n
        lap7 = (sum(np.roll(u, s, ax) for ax in (0, 1, 2) for s in (1, -1)) - 6.0 * u) / (h**2)
        assert not np.allclose(out_s, lap7, rtol=1e-6, atol=1e-6)

        # Nullspace: constant -> exact zero (both folds, scalar and vector).
        shape = (12, 10, 8)
        for kind in ("periodic", "neumann"):
            drv = _LaplacianDriver(shape, 3)
            drv.set_nmap(kind)
            c = np.full(shape, 2.5)
            cv = np.stack([np.full(shape, 1.0), np.full(shape, -3.0), np.full(shape, 7.0)], -1)
            out_s, out_v = drv.run(c, cv, 0.6)
            np.testing.assert_allclose(out_s, 0.0, atol=1e-12)
            np.testing.assert_allclose(out_v, 0.0, atol=1e-12)

    @pytest.mark.unit
    def test_dirichlet_one_sided_normal_gradient(self, skip_if_no_taichi) -> None:
        """Min/max-face one-sided gradients are 2nd order, correctly signed, in-bounds at nx=3."""
        # Manufactured field on an ISOTROPIC grid (single spacing h on every
        # axis, as the stencils' one ``dx`` argument requires): x is a
        # non-periodic node grid on [0, 2*pi] (nx points, spacing h), while y
        # and z are periodic cell grids on [0, 2*pi) with ny = nz = nx-1 cells
        # of the SAME spacing h. kx=0.85 makes f(x)=sin(kx*x) nonzero at BOTH
        # faces (sin(0)=0 would hide the tangential-scaling check at x=0), so
        # the max-face slab carries genuine nonzero tangential derivatives.
        L = 2.0 * np.pi
        kx = 0.85

        def _make(nx):
            ny = nz = nx - 1
            h = L / (nx - 1)
            x = np.arange(nx) * h  # 0..L node grid (non-periodic)
            y = np.arange(ny) * h  # [0, L) periodic cell grid, spacing h
            z = np.arange(nz) * h
            X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
            u = np.sin(kx * X) * np.cos(Y) * np.sin(Z)
            # analytic gradient (period 2*pi in y and z)
            gx = kx * np.cos(kx * X) * np.cos(Y) * np.sin(Z)
            gy = -np.sin(kx * X) * np.sin(Y) * np.sin(Z)
            gz = np.sin(kx * X) * np.cos(Y) * np.cos(Z)
            return u, h, np.stack([gx, gy, gz], axis=-1)

        # Convergence of the full assembled face gradient (normal one-sided +
        # tangential centered) at both faces.
        errs_min: list[float] = []
        errs_max: list[float] = []
        for nx in (17, 33, 65):
            shape = (nx, nx - 1, nx - 1)
            u, h, grad = _make(nx)
            drv = _DirichletSlabDriver(shape)
            # x has no valid fold here (non-periodic); tangential y,z periodic.
            drv.set_nmap("periodic")
            res = drv.run(u, h)
            errs_min.append(float(np.max(np.abs(res["grad_min"] - grad[0]))))
            errs_max.append(float(np.max(np.abs(res["grad_max"] - grad[nx - 1]))))
            # Scalar and component normal forms evaluate the same formula in
            # separate kernels. The backend may contract them into FMAs
            # differently (seen on Linux arm64), so they agree to rounding
            # rather than bit for bit. Rounding in a difference quotient scales
            # with max|u| / h, not with the gradient it produces.
            eps = np.finfo(np.float64).eps
            atol = 8 * eps * float(np.max(np.abs(u))) / h
            for face in ("min", "max"):
                np.testing.assert_allclose(
                    res[f"norm_{face}_c"], res[f"grad_{face}"][..., 0], rtol=8 * eps, atol=atol
                )
        assert min(_order(errs_min)) >= 1.9, f"min-face orders {_order(errs_min)} ({errs_min})"
        assert min(_order(errs_max)) >= 1.9, f"max-face orders {_order(errs_max)} ({errs_max})"

        # Sign discriminator: the max face returns +df/dx, not -df/dx (df/dx != 0 there).
        nx = 65
        u, h, grad = _make(nx)
        drv = _DirichletSlabDriver((nx, nx - 1, nx - 1))
        drv.set_nmap("periodic")
        res = drv.run(u, h)
        gx_true = grad[nx - 1][..., 0]
        assert np.max(np.abs(res["grad_max"][..., 0] - gx_true)) < 1e-2
        assert np.max(np.abs(gx_true)) > 0.1  # sign check is non-vacuous
        assert np.max(np.abs(res["grad_max"][..., 0] + gx_true)) > 0.1

        # In-bounds / exactness: on a LINEAR field f = a*x + b, the one-sided
        # second-order formulas are exact (= a) at both faces, even on the
        # minimum validated grid nx=3 where the only in-bounds taps are
        # {0,1,2} (min) and {2,1,0} (max). A wrong ±2e reach would read out of
        # bounds or break exactness.
        nx = 3
        h = L / (nx - 1)
        a, b = 2.4, -0.9
        x = np.arange(nx) * h
        shape = (nx, nx - 1, nx - 1)
        lin = np.broadcast_to((a * x + b)[:, None, None], shape).copy()
        drv = _DirichletSlabDriver(shape)
        drv.set_nmap("periodic")
        res = drv.run(lin, h)
        np.testing.assert_allclose(res["grad_min"][..., 0], a, rtol=0, atol=1e-11)
        np.testing.assert_allclose(res["grad_max"][..., 0], a, rtol=0, atol=1e-11)
        np.testing.assert_allclose(res["norm_min_c"], a, rtol=0, atol=1e-11)
        np.testing.assert_allclose(res["norm_max_c"], a, rtol=0, atol=1e-11)


class TestGradient2D:
    def test_gaussian_gradient_periodic_matches_analytic(self, skip_if_no_taichi):
        """The 3-point gradient of a periodic Gaussian matches the analytic derivative to O(dx^2)."""
        N = 128
        L = 1.0
        dx = L / N
        sigma = L / 10.0  # tail ~4e-6 at the periodic wrap
        x0 = y0 = 0.5 * L

        coords = np.linspace(0.0, L, N, endpoint=False)
        X, Y = np.meshgrid(coords, coords, indexing="ij")
        f = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2.0 * sigma**2))

        grad_num = gradient_numpy(f, scheme=3, dx=dx, periodic=True)
        dfdx_exact = -((X - x0) / sigma**2) * f
        dfdy_exact = -((Y - y0) / sigma**2) * f

        sl = slice(4, N - 4)
        err_x = np.max(np.abs(grad_num[..., 0][sl, sl] - dfdx_exact[sl, sl]))
        err_y = np.max(np.abs(grad_num[..., 1][sl, sl] - dfdy_exact[sl, sl]))
        # Truncation bound |f'''| * dx^2 / 6 ~ 0.012 at this resolution.
        max_deriv = max(np.max(np.abs(dfdx_exact)), np.max(np.abs(dfdy_exact)))
        assert err_x < 0.05
        assert err_y < 0.05
        assert max(err_x, err_y) / max_deriv < 5.0e-3

    def test_numpy_wrapper_matches_ti_func(self, skip_if_no_taichi):
        """``gradient_numpy`` equals a kernel driving ``gradient_3pt_2d`` on a periodic map."""
        N = 16
        dx = 0.1
        f_np = np.random.default_rng(42).standard_normal((N, N))

        grad_wrapper = gradient_numpy(f_np, scheme=3, dx=dx, periodic=True)

        field = ti.Vector.field(1, dtype=ti.f64, shape=(N, N))
        out = ti.Vector.field(2, dtype=ti.f64, shape=(N, N))
        nbrs = ti.Struct.field(
            {"x": ti.types.vector(3, ti.int32), "y": ti.types.vector(3, ti.int32)},
            shape=(N, N),
        )
        idx = _neighbor_indices(N, "periodic")
        nbrs.x.from_numpy(np.broadcast_to(idx[:, None, :], (N, N, 3)).copy())
        nbrs.y.from_numpy(np.broadcast_to(idx[None, :, :], (N, N, 3)).copy())

        @ti.kernel
        def compute(dx_: ti.f64):
            for i, j in out:
                out[i, j] = gradient_3pt_2d(field, ti.Vector([i, j]), nbrs, dx_, 0)

        field.from_numpy(f_np[..., np.newaxis].astype(np.float64))
        compute(dx)
        np.testing.assert_allclose(grad_wrapper, out.to_numpy(), rtol=1e-12, atol=1e-14)

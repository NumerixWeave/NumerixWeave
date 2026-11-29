"""Conservative 3-D flux operators: the 19-point link operator and the antitrapping face divergence.

``iso_divergence_on_gradient_19pt_3d`` discretizes ``div(A grad B)`` with axial
(1/3) and face-diagonal (1/6) links and arithmetic midpoint coefficients;
``antitrapping_face_divergence_3d_row`` averages a node current onto axis faces
and zeroes exterior Neumann faces, so the total KKS species flux
``div(D grad c) + div(J_at)`` conserves mass on a closed box. References are
independent NumPy constructions; neighbor maps are 3-wide struct fields (center
index 1) built with the arithmetic of ``tipf.bcs.neighbor_builder``.
"""

import numpy as np
import pytest
import taichi as ti
from snode_reclaim import reclaim_snode_trees

from tipf.stencils.divergence import antitrapping_face_divergence_3d_row
from tipf.stencils.iso_divergence import iso_divergence_on_gradient_19pt_3d
from tipf.stencils.laplacian import iso_laplacian_19pt_3d_scalar


@pytest.fixture(scope="module", autouse=True)
def _reclaim_snode_trees():
    """Return this module's SNode trees (see lesson L078)."""
    with reclaim_snode_trees():
        yield


# Neighbor-index tables, per-face kind: periodic wraps, Neumann clamps the
# exterior neighbor onto the boundary node (index == center, the flag the face
# override keys on), Dirichlet reflects inward (min: ``-v``, max: ``2*(n-1) - v``).
def _neighbor_indices_kinded(n: int, min_kind: str, max_kind: str) -> np.ndarray:
    idx = np.arange(n)
    minus = idx - 1
    plus = idx + 1

    low = minus < 0
    if min_kind == "periodic":
        minus = np.where(low, n + minus, minus)
    elif min_kind == "neumann":
        minus = np.where(low, 0, minus)
    elif min_kind == "dirichlet":
        minus = np.where(low, -minus, minus)
    else:  # pragma: no cover - guard
        raise ValueError(f"unknown min fold kind {min_kind!r}")

    high = plus > n - 1
    if max_kind == "periodic":
        plus = np.where(high, plus - n, plus)
    elif max_kind == "neumann":
        plus = np.where(high, n - 1, plus)
    elif max_kind == "dirichlet":
        plus = np.where(high, 2 * (n - 1) - plus, plus)
    else:  # pragma: no cover - guard
        raise ValueError(f"unknown max fold kind {max_kind!r}")

    return np.stack([minus, idx, plus], axis=1).astype(np.int32)


def _uniform_indices(n: int, kind: str) -> np.ndarray:
    return _neighbor_indices_kinded(n, kind, kind)


def _order(errs: list[float]) -> list[float]:
    return [float(np.log2(errs[k] / errs[k + 1])) for k in range(len(errs) - 1)]


def _rel_balance(field: np.ndarray) -> float:
    """``|sum|`` over the sum of magnitudes: a relative conservation residual."""
    return abs(float(np.sum(field))) / (float(np.sum(np.abs(field))) + 1e-30)


# Independent 18-link table on a triple-periodic grid: 6 axial (1/3), 12 face-diagonal (1/6).
_AXIAL = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
_DIAG = [
    (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
    (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
    (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
]  # fmt: skip


def _roll_to(field: np.ndarray, off) -> np.ndarray:
    """``result[I] = field[I + off]`` with periodic wrap."""
    return np.roll(field, shift=[-o for o in off], axis=(0, 1, 2))


def _link_operator_numpy(A: np.ndarray, B: np.ndarray, dx: float, *, midpoint="symmetric"):
    """``div(A grad B)`` link sum; ``midpoint="neighbor"`` uses ``A_{I+d}`` (non-conservative)."""
    res = np.zeros_like(B)

    def _mid(A_nbr):
        if midpoint == "symmetric":
            return 0.5 * (A + A_nbr)
        if midpoint == "neighbor":
            return A_nbr
        raise ValueError(midpoint)  # pragma: no cover

    for weight, offsets in ((1.0 / 3.0, _AXIAL), (1.0 / 6.0, _DIAG)):
        for off in offsets:
            res += weight * _mid(_roll_to(A, off)) * (_roll_to(B, off) - B)
    return res / dx**2


def _karma_laplacian_2d_numpy(u: np.ndarray, dx: float) -> np.ndarray:
    """2-D Karma-compact Laplacian on a doubly periodic field."""

    def r(a, sx, sy):
        return np.roll(np.roll(a, -sx, axis=0), -sy, axis=1)

    L10 = (r(u, 1, 0) + r(u, -1, 0) + r(u, 0, 1) + r(u, 0, -1) - 4.0 * u) / dx**2
    L11 = (r(u, 1, 1) + r(u, -1, 1) + r(u, 1, -1) + r(u, -1, -1) - 4.0 * u) / (2.0 * dx**2)
    return (2.0 / 3.0) * L10 + (1.0 / 3.0) * L11


def _face_div_numpy(J: np.ndarray, dx: float, xi, yi, zi) -> np.ndarray:
    """Axis-face divergence of a node current ``J[..., axis]`` with the exterior-Neumann override.

    A face whose outer neighbor index equals the center index carries zero flux;
    every other face carries the average of its two node values.
    """
    out = np.zeros(J.shape[:3])
    for ax, tab in enumerate((xi, yi, zi)):
        Jax = J[..., ax]
        m_idx, c_idx, p_idx = tab[:, 0], tab[:, 1], tab[:, 2]
        f_p = 0.5 * (Jax + np.take(Jax, p_idx, axis=ax))
        f_m = 0.5 * (np.take(Jax, m_idx, axis=ax) + Jax)
        shape = [1, 1, 1]
        shape[ax] = J.shape[ax]
        f_p = np.where((p_idx == c_idx).reshape(shape), 0.0, f_p)
        f_m = np.where((m_idx == c_idx).reshape(shape), 0.0, f_m)
        out += (f_p - f_m) / dx
    return out


def _centered_div_kinded_numpy(J: np.ndarray, dx: float, xi, yi, zi) -> np.ndarray:
    """Centered divergence over the same tables with no face override (grad(c)=0-only Neumann)."""
    out = np.zeros(J.shape[:3])
    for ax, tab in enumerate((xi, yi, zi)):
        Jax = J[..., ax]
        out += (np.take(Jax, tab[:, 2], axis=ax) - np.take(Jax, tab[:, 0], axis=ax)) / (2.0 * dx)
    return out


def _centered_div_periodic_numpy(J: np.ndarray, dx: float) -> np.ndarray:
    out = np.zeros(J.shape[:3])
    for ax in range(3):
        Jax = J[..., ax]
        out += (np.roll(Jax, -1, axis=ax) - np.roll(Jax, 1, axis=ax)) / (2.0 * dx)
    return out


def _periodic_axes(n: int) -> np.ndarray:
    return np.arange(n) * (2.0 * np.pi / n)


def _manufactured_variable_coeff(shape):
    """A = 2 + cos x cos y cos z, B = sin x sin y sin z; returns (A, B, div(A grad B))."""
    X, Y, Z = np.meshgrid(*(_periodic_axes(n) for n in shape), indexing="ij")
    A = 2.0 + np.cos(X) * np.cos(Y) * np.cos(Z)
    B = np.sin(X) * np.sin(Y) * np.sin(Z)
    grad_dot = -3.0 * (np.sin(X) * np.cos(X)) * (np.sin(Y) * np.cos(Y)) * (np.sin(Z) * np.cos(Z))
    return A, B, grad_dot + A * (-3.0 * B)


# Taichi drivers, single phase / single species (alpha = i = k = 0).
_NMAP_T = {
    "x": ti.types.vector(3, ti.i32),
    "y": ti.types.vector(3, ti.i32),
    "z": ti.types.vector(3, ti.i32),
}


class _MapMixin:
    def set_nmap(self, xi, yi, zi):
        self.nmap.x.from_numpy(np.broadcast_to(xi[:, None, None, :], (*self.shape, 3)).copy())
        self.nmap.y.from_numpy(np.broadcast_to(yi[None, :, None, :], (*self.shape, 3)).copy())
        self.nmap.z.from_numpy(np.broadcast_to(zi[None, None, :, :], (*self.shape, 3)).copy())

    def set_uniform_nmap(self, kind):
        nx, ny, nz = self.shape
        self.set_nmap(
            _uniform_indices(nx, kind), _uniform_indices(ny, kind), _uniform_indices(nz, kind)
        )


@ti.data_oriented
class _ScalarLaplacianDriver(_MapMixin):
    """Drives ``iso_laplacian_19pt_3d_scalar`` (constant-A reduction reference)."""

    def __init__(self, shape):
        self.shape = shape
        self.field = ti.field(dtype=ti.f64, shape=shape)
        self.out = ti.field(dtype=ti.f64, shape=shape)
        self.nmap = ti.Struct.field(_NMAP_T, shape=shape)

        @ti.kernel
        def _compute(dx: ti.f64):
            for I in ti.grouped(self.out):
                self.out[I] = iso_laplacian_19pt_3d_scalar(self.field, I, self.nmap, dx)

        self._compute = _compute

    def run(self, field_np, dx):
        self.field.from_numpy(field_np.astype(np.float64, copy=False))
        self._compute(float(dx))
        return self.out.to_numpy()


@ti.data_oriented
class _AntitrapDriver(_MapMixin):
    """Drives ``antitrapping_face_divergence_3d_row`` over a (1x3) current."""

    def __init__(self, shape):
        self.shape = shape
        self.J = ti.Matrix.field(1, 3, dtype=ti.f64, shape=shape)
        self.out = ti.field(dtype=ti.f64, shape=shape)
        self.nmap = ti.Struct.field(_NMAP_T, shape=shape)

        @ti.kernel
        def _compute(dx: ti.f64):
            for I in ti.grouped(self.out):
                self.out[I] = antitrapping_face_divergence_3d_row(self.J, I, self.nmap, dx, 0)

        self._compute = _compute

    def run(self, J_np, dx):
        self.J.from_numpy(J_np.reshape(*self.shape, 1, 3).astype(np.float64, copy=False))
        self._compute(float(dx))
        return self.out.to_numpy()


@ti.data_oriented
class _TotalFluxDriver(_MapMixin):
    """Total species flux ``div(D grad c) + div(J_at)`` as ``KKSModel.compute_c`` assembles it in 3-D."""

    def __init__(self, shape):
        self.shape = shape
        self.D = ti.Matrix.field(1, 1, dtype=ti.f64, shape=(*shape, 1))
        self.c_i = ti.Matrix.field(1, 1, dtype=ti.f64, shape=shape)
        self.J = ti.Matrix.field(1, 3, dtype=ti.f64, shape=shape)
        self.out = ti.field(dtype=ti.f64, shape=shape)
        self.nmap = ti.Struct.field(_NMAP_T, shape=shape)

        @ti.kernel
        def _compute(dx: ti.f64):
            for I in ti.grouped(self.out):
                diff = iso_divergence_on_gradient_19pt_3d(
                    self.D, self.c_i, I, self.nmap, dx, 0, 0, 0
                )
                anti = antitrapping_face_divergence_3d_row(self.J, I, self.nmap, dx, 0)
                self.out[I] = diff + anti

        self._compute = _compute

    def run(self, D_np, c_np, J_np=None, dx=1.0):
        if J_np is None:
            J_np = np.zeros((*self.shape, 3))
        self.D.from_numpy(D_np.reshape(*self.shape, 1, 1, 1).astype(np.float64, copy=False))
        self.c_i.from_numpy(c_np.reshape(*self.shape, 1, 1).astype(np.float64, copy=False))
        self.J.from_numpy(J_np.reshape(*self.shape, 1, 3).astype(np.float64, copy=False))
        self._compute(float(dx))
        return self.out.to_numpy()


class TestLinkOperator:
    """``iso_divergence_on_gradient_19pt_3d`` (driven with ``J_at = 0``)."""

    _RES = (16, 32, 64)

    def test_axial_and_diagonal_coefficient_weights(self, skip_if_no_taichi) -> None:
        """Matches the 18-link table on random A, B; halved-diagonal and asymmetric-midpoint tables do not."""
        rng = np.random.default_rng(6202)
        shape = (9, 8, 7)
        A = 1.0 + rng.random(shape)
        B = rng.standard_normal(shape)
        dx = 0.37

        drv = _TotalFluxDriver(shape)
        drv.set_uniform_nmap("periodic")
        out = drv.run(A, B, dx=dx)

        np.testing.assert_allclose(out, _link_operator_numpy(A, B, dx), rtol=1e-12, atol=1e-12)

        res_bad = np.zeros_like(B)
        for off in _AXIAL:
            res_bad += (1.0 / 3.0) * 0.5 * (A + _roll_to(A, off)) * (_roll_to(B, off) - B)
        for off in _DIAG:
            res_bad += (1.0 / 12.0) * 0.5 * (A + _roll_to(A, off)) * (_roll_to(B, off) - B)
        res_bad /= dx**2
        assert not np.allclose(out, res_bad, rtol=1e-6, atol=1e-6)

        ref_asym = _link_operator_numpy(A, B, dx, midpoint="neighbor")
        assert not np.allclose(out, ref_asym, rtol=1e-6, atol=1e-6)

    def test_constant_coefficient_reduction(self, skip_if_no_taichi) -> None:
        """Constant A gives A times the 19-point Laplacian, and the 2-D Karma weights when z-invariant."""
        rng = np.random.default_rng(6203)
        shape = (10, 9, 8)
        dx = 0.61
        c = 1.7
        B = rng.standard_normal(shape)

        link = _TotalFluxDriver(shape)
        link.set_uniform_nmap("periodic")
        out = link.run(np.full(shape, c), B, dx=dx)

        lap = _ScalarLaplacianDriver(shape)
        lap.set_uniform_nmap("periodic")
        np.testing.assert_allclose(out, c * lap.run(B, dx), rtol=1e-12, atol=1e-12)

        lap7 = (sum(np.roll(B, s, ax) for ax in (0, 1, 2) for s in (1, -1)) - 6.0 * B) / dx**2
        assert not np.allclose(out, c * lap7, rtol=1e-6, atol=1e-6)

        X, Y = np.meshgrid(_periodic_axes(shape[0]), _periodic_axes(shape[1]), indexing="ij")
        plane = np.sin(X) * np.sin(2 * Y)
        Bz = np.broadcast_to(plane[:, :, None], shape).copy()
        out_z = link.run(np.full(shape, c), Bz, dx=dx)
        karma2d = c * _karma_laplacian_2d_numpy(plane, dx)
        for kz in range(shape[2]):
            np.testing.assert_allclose(out_z[:, :, kz], karma2d, rtol=1e-11, atol=1e-11)
        assert np.max(np.abs(karma2d)) > 0.1

    def test_variable_coefficient_manufactured_convergence(self, skip_if_no_taichi) -> None:
        """Variable A converges at 2nd order; ``A * Laplacian(B)`` (no ``grad A . grad B``) is rejected."""
        errs: list[float] = []
        for n in self._RES:
            shape = (n, n, n)
            A, B, ref = _manufactured_variable_coeff(shape)
            drv = _TotalFluxDriver(shape)
            drv.set_uniform_nmap("periodic")
            out = drv.run(A, B, dx=2.0 * np.pi / n)
            errs.append(float(np.max(np.abs(out - ref))))
        orders = _order(errs)
        assert min(orders) >= 1.9, f"variable-A orders {orders} (errs {errs})"

        n = self._RES[-1]
        shape = (n, n, n)
        A, B, ref = _manufactured_variable_coeff(shape)
        lap = _ScalarLaplacianDriver(shape)
        lap.set_uniform_nmap("periodic")
        const_coeff = A * lap.run(B, 2.0 * np.pi / n)
        assert np.max(np.abs(const_coeff - ref)) > 0.1

    def test_conserves_on_periodic_and_neumann_boxes(self, skip_if_no_taichi) -> None:
        """Interior links cancel pairwise: the global sum vanishes; an asymmetric midpoint does not."""
        rng = np.random.default_rng(6204)
        shape = (11, 9, 7)
        dx = 0.5
        A = 1.0 + rng.random(shape)
        B = rng.standard_normal(shape)

        drv = _TotalFluxDriver(shape)
        for kind in ("periodic", "neumann"):
            drv.set_uniform_nmap(kind)
            out = drv.run(A, B, dx=dx)
            assert _rel_balance(out) < 1e-12, kind
            assert float(np.max(np.abs(out))) > 0.1

        asym = _link_operator_numpy(A, B, dx, midpoint="neighbor")
        assert _rel_balance(asym) > 1e-3


class TestAntitrappingAndTotalFlux:
    def test_antitrapping_face_reconstruction(self, skip_if_no_taichi) -> None:
        """Periodic: equals the centered divergence. Neumann: exterior flux is zeroed, mass is conserved."""
        rng = np.random.default_rng(6302)
        shape = (8, 7, 6)
        dx = 0.29
        J = rng.standard_normal((*shape, 3))

        drv = _AntitrapDriver(shape)

        drv.set_uniform_nmap("periodic")
        out_p = drv.run(J, dx)
        np.testing.assert_allclose(
            out_p, _centered_div_periodic_numpy(J, dx), rtol=1e-10, atol=1e-12
        )
        xi, yi, zi = (_uniform_indices(n, "periodic") for n in shape)
        np.testing.assert_allclose(
            out_p, _face_div_numpy(J, dx, xi, yi, zi), rtol=1e-14, atol=1e-14
        )

        drv.set_uniform_nmap("neumann")
        out_n = drv.run(J, dx)
        xn, yn, zn = (_uniform_indices(n, "neumann") for n in shape)
        np.testing.assert_allclose(
            out_n, _face_div_numpy(J, dx, xn, yn, zn), rtol=1e-14, atol=1e-14
        )
        assert _rel_balance(out_n) < 1e-12
        assert float(np.max(np.abs(out_n))) > 0.1

        # The centered no-override form does not conserve on the same box.
        centered = _centered_div_kinded_numpy(J, dx, xn, yn, zn)
        assert _rel_balance(centered) > 1e-3
        assert not np.allclose(out_n, centered, rtol=1e-6, atol=1e-6)

        # At a max-x boundary node only the interior -x face survives along x.
        i_max = shape[0] - 1
        j, k = 3, 2
        expected = -0.5 * (J[i_max - 1, j, k, 0] + J[i_max, j, k, 0]) / dx
        expected += (J[i_max, j + 1, k, 1] - J[i_max, j - 1, k, 1]) / (2.0 * dx)
        expected += (J[i_max, j, k + 1, 2] - J[i_max, j, k - 1, 2]) / (2.0 * dx)
        assert out_n[i_max, j, k] == pytest.approx(expected, rel=1e-12, abs=1e-12)

    def test_total_flux_is_diffusion_plus_antitrapping(self, skip_if_no_taichi) -> None:
        """Periodic total flux equals the independent sum (both ``+div``) and telescopes to zero."""
        rng = np.random.default_rng(6303)
        shape = (7, 7, 6)
        dx = 0.5
        D = 1.0 + rng.random(shape)
        c = rng.standard_normal(shape)
        J = rng.standard_normal((*shape, 3))

        drv = _TotalFluxDriver(shape)
        drv.set_uniform_nmap("periodic")
        out_p = drv.run(D, c, J, dx)
        ref = _link_operator_numpy(D, c, dx) + _centered_div_periodic_numpy(J, dx)
        np.testing.assert_allclose(out_p, ref, rtol=1e-12, atol=1e-12)
        assert _rel_balance(out_p) < 1e-12

    def test_mixed_periodic_neumann_dirichlet_faces(self, skip_if_no_taichi) -> None:
        """x = (Dirichlet min, Neumann max): Neumann flux is zeroed, the Dirichlet face stays live."""
        rng = np.random.default_rng(6304)
        shape = (8, 6, 6)
        dx = 0.31
        c = rng.standard_normal(shape)
        J = rng.standard_normal((*shape, 3))

        xi = _neighbor_indices_kinded(shape[0], "dirichlet", "neumann")
        yi = _uniform_indices(shape[1], "periodic")
        zi = _uniform_indices(shape[2], "periodic")

        drv = _TotalFluxDriver(shape)
        drv.set_nmap(xi, yi, zi)
        out_anti = drv.run(np.zeros(shape), c, J, dx)  # D = 0 isolates antitrapping
        ref = _face_div_numpy(J, dx, xi, yi, zi)
        np.testing.assert_allclose(out_anti, ref, rtol=1e-14, atol=1e-14)

        centered = _centered_div_kinded_numpy(J, dx, xi, yi, zi)
        i_max = shape[0] - 1
        assert not np.allclose(out_anti[i_max, :, :], centered[i_max, :, :], rtol=1e-6, atol=1e-6)

        # The Dirichlet min-x face uses the reflected neighbor instead of being zeroed.
        j, k = 2, 3
        xi_neu = _neighbor_indices_kinded(shape[0], "neumann", "neumann")
        x0_neumann = _face_div_numpy(J, dx, xi_neu, yi, zi)[0, j, k]
        assert out_anti[0, j, k] == pytest.approx(ref[0, j, k], rel=1e-12, abs=1e-12)
        assert ref[0, j, k] != pytest.approx(x0_neumann, rel=1e-9, abs=1e-12)

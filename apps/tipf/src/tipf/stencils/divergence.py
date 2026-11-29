"""BC-blind centered divergence stencils, ``@ti.func(input_var, I, neighbor_map, dx, ...)``.

The neighbor map encodes the BC. Row forms ``*_row`` / 2-D forms take a species/phase row
``i`` of a matrix field ``[I][i, axis]``; the row index must be compile-time (a literal or
``ti.static`` loop), since dynamic matrix indexing is a Taichi 1.7.4 foot-gun.
"""

import numpy as np
import taichi as ti


@ti.func
def divergence_3pt_2d(input_var: ti.template(), I, neighbor_map: ti.template(), dx, i):
    """Centered divergence of row ``i`` of a 2-D matrix field, ``(∂x F[i,0] + ∂y F[i,1])``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    return (input_var[x[2], y[1]][i, 0] - input_var[x[0], y[1]][i, 0]) / (2.0 * dx) + (
        input_var[x[1], y[2]][i, 1] - input_var[x[1], y[0]][i, 1]
    ) / (2.0 * dx)


@ti.func
def iso_divergence_3pt_2d(input_var: ti.template(), I, neighbor_map: ti.template(), dx, i):
    """Isotropic 3-point divergence (Alfaraj, Wang, Luo 2014) with diagonal weight ``a = 1/4``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    a = 0.25
    return (
        (input_var[x[2], y[1]][i, 0] - input_var[x[0], y[1]][i, 0])
        + a
        * (
            (input_var[x[2], y[2]][i, 0] - input_var[x[0], y[2]][i, 0])
            + (input_var[x[2], y[0]][i, 0] - input_var[x[0], y[0]][i, 0])
        )
    ) / (2.0 * dx * (1 + 2 * a)) + (
        (input_var[x[1], y[2]][i, 1] - input_var[x[1], y[0]][i, 1])
        + a
        * (
            (input_var[x[2], y[2]][i, 1] - input_var[x[2], y[0]][i, 1])
            + (input_var[x[0], y[2]][i, 1] - input_var[x[0], y[0]][i, 1])
        )
    ) / (2.0 * dx * (1 + 2 * a))


@ti.func
def divergence_3pt_3d(input_var: ti.template(), I, neighbor_map: ti.template(), dx):
    """Centered divergence of a 3-D vector field ``input_var[I][0/1/2]``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return (
        (input_var[x[2], y[1], z[1]][0] - input_var[x[0], y[1], z[1]][0]) / (2.0 * dx)
        + (input_var[x[1], y[2], z[1]][1] - input_var[x[1], y[0], z[1]][1]) / (2.0 * dx)
        + (input_var[x[1], y[1], z[2]][2] - input_var[x[1], y[1], z[0]][2]) / (2.0 * dx)
    )


@ti.func
def divergence_3pt_3d_row(input_var: ti.template(), I, neighbor_map: ti.template(), dx, i):
    """Centered divergence of row ``i`` of a 3-D matrix field ``input_var[I][i, 0/1/2]``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return (
        (input_var[x[2], y[1], z[1]][i, 0] - input_var[x[0], y[1], z[1]][i, 0]) / (2.0 * dx)
        + (input_var[x[1], y[2], z[1]][i, 1] - input_var[x[1], y[0], z[1]][i, 1]) / (2.0 * dx)
        + (input_var[x[1], y[1], z[2]][i, 2] - input_var[x[1], y[1], z[0]][i, 2]) / (2.0 * dx)
    )


@ti.func
def antitrapping_face_divergence_3d_row(J: ti.template(), I, neighbor_map: ti.template(), dx, i):
    r"""Conservative face divergence of row ``i`` of a node-centered current ``J[x, y, z][i, axis]``.

    .. math::

        F_{I+e/2} = \tfrac12 (J_I + J_{I+e})\cdot n, \qquad
        \operatorname{div} J|_I = \sum_{\text{axis}} (F_{I+e/2} - F_{I-e/2}) / h

    Equals the centered divergence on interior faces, and each link adds and subtracts the
    same flux, so the species balance is conservative. A face whose neighbor index equals
    the center (a clamped Neumann face) gets exactly zero flux, so the total diffusion plus
    antitrapping normal flux vanishes there.
    """
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z

    jc_x = J[x[1], y[1], z[1]][i, 0]
    jc_y = J[x[1], y[1], z[1]][i, 1]
    jc_z = J[x[1], y[1], z[1]][i, 2]

    # Seeds use ``jc - jc``, not a literal 0.0: a bare literal is default_fp-typed and would
    # demote the accumulation to f32 under default_fp=f32. A face whose outer index equals the
    # center index is a clamped Neumann face with zero flux.
    f_xp = ti.select(x[2] != x[1], 0.5 * (jc_x + J[x[2], y[1], z[1]][i, 0]), jc_x - jc_x)
    f_xm = ti.select(x[0] != x[1], 0.5 * (J[x[0], y[1], z[1]][i, 0] + jc_x), jc_x - jc_x)

    f_yp = ti.select(y[2] != y[1], 0.5 * (jc_y + J[x[1], y[2], z[1]][i, 1]), jc_y - jc_y)
    f_ym = ti.select(y[0] != y[1], 0.5 * (J[x[1], y[0], z[1]][i, 1] + jc_y), jc_y - jc_y)

    f_zp = ti.select(z[2] != z[1], 0.5 * (jc_z + J[x[1], y[1], z[2]][i, 2]), jc_z - jc_z)
    f_zm = ti.select(z[0] != z[1], 0.5 * (J[x[1], y[1], z[0]][i, 2] + jc_z), jc_z - jc_z)

    return ((f_xp - f_xm) + (f_yp - f_ym) + (f_zp - f_zm)) / dx


@ti.func
def antitrapping_face_divergence_2d_row(J: ti.template(), I, neighbor_map: ti.template(), dx, i):
    """2-D :func:`antitrapping_face_divergence_3d_row` on ``J[x, y][i, axis]``.

    Same face fluxes and Neumann override; on periodic grids it equals
    :func:`divergence_3pt_2d` exactly.
    """
    x = neighbor_map[I].x
    y = neighbor_map[I].y

    jc_x = J[x[1], y[1]][i, 0]
    jc_y = J[x[1], y[1]][i, 1]

    # Typed-zero seeds and the Neumann override as in the 3-D form.
    f_xp = ti.select(x[2] != x[1], 0.5 * (jc_x + J[x[2], y[1]][i, 0]), jc_x - jc_x)
    f_xm = ti.select(x[0] != x[1], 0.5 * (J[x[0], y[1]][i, 0] + jc_x), jc_x - jc_x)

    f_yp = ti.select(y[2] != y[1], 0.5 * (jc_y + J[x[1], y[2]][i, 1]), jc_y - jc_y)
    f_ym = ti.select(y[0] != y[1], 0.5 * (J[x[1], y[0]][i, 1] + jc_y), jc_y - jc_y)

    return ((f_xp - f_xm) + (f_yp - f_ym)) / dx


@ti.func
def divergence_5pt_3d(input_var: ti.template(), I, neighbor_map: ti.template(), dx):
    """Centered divergence on a width-5 neighbor map (centre index 2)."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return (
        (input_var[x[3], y[2], z[2]][0] - input_var[x[1], y[2], z[2]][0]) / (2.0 * dx)
        + (input_var[x[2], y[3], z[2]][1] - input_var[x[2], y[1], z[2]][1]) / (2.0 * dx)
        + (input_var[x[2], y[2], z[3]][2] - input_var[x[2], y[2], z[1]][2]) / (2.0 * dx)
    )


divergence = divergence_3pt_2d
divergence_3pt = divergence_3pt_2d
divergence_5pt = divergence_5pt_3d
iso_divergence_3pt = iso_divergence_3pt_2d


@ti.data_oriented
class _DivergenceNumpyDriver2D:
    def __init__(self, shape, dx):
        self.shape = shape
        self.dx = dx
        self.field = ti.Matrix.field(1, 2, dtype=ti.f64, shape=shape)
        self.out = ti.field(dtype=ti.f64, shape=shape)
        self.neighbor_map = ti.Struct.field(
            {"x": ti.types.vector(3, ti.int32), "y": ti.types.vector(3, ti.int32)},
            shape=shape,
        )

        @ti.kernel
        def _fill_neighbors_periodic():
            for i, j in self.neighbor_map:
                for s in ti.static(range(3)):
                    xi = i - 1 + s
                    yj = j - 1 + s
                    xi = xi % shape[0]
                    yj = yj % shape[1]
                    self.neighbor_map[i, j].x[s] = xi
                    self.neighbor_map[i, j].y[s] = yj

        @ti.kernel
        def _compute(dx_: ti.f64):
            for i, j in self.out:
                self.out[i, j] = divergence_3pt_2d(
                    self.field, ti.Vector([i, j]), self.neighbor_map, dx_, 0
                )

        self._fill = _fill_neighbors_periodic
        self._compute = _compute
        self._fill()

    def run(self, vec_np: np.ndarray, dx: float) -> np.ndarray:
        staged = vec_np.astype(np.float64, copy=False)[..., np.newaxis, :]
        self.field.from_numpy(staged)
        self._compute(float(dx))
        return self.out.to_numpy()


_NUMPY_DRIVERS: dict[tuple, _DivergenceNumpyDriver2D] = {}


def divergence_numpy(vec_np: np.ndarray, scheme=3, dx: float = 1.0, periodic: bool = True):
    """Numpy wrapper of :func:`divergence_3pt_2d` for a periodic ``(Nx, Ny, 2)`` field; returns ``(Nx, Ny)``.

    Only ``scheme=3`` and ``periodic=True`` are supported.
    """
    if scheme != 3:
        raise NotImplementedError(f"divergence_numpy only supports scheme=3 (got {scheme!r}).")
    if not periodic:
        raise NotImplementedError("divergence_numpy only supports periodic=True.")
    if vec_np.ndim != 3 or vec_np.shape[-1] != 2:
        raise ValueError(f"divergence_numpy expects shape (Nx, Ny, 2), got {vec_np.shape}")

    shape = (vec_np.shape[0], vec_np.shape[1])
    key = (shape, "periodic", "f64")
    drv = _NUMPY_DRIVERS.get(key)
    if drv is None:
        drv = _DivergenceNumpyDriver2D(shape, dx)
        _NUMPY_DRIVERS[key] = drv
    return drv.run(vec_np, dx)

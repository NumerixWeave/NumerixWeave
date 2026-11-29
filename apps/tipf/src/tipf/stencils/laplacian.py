"""BC-blind Laplacian stencils, ``@ti.func(input_var, I, neighbor_map, dx, ...)``.

Forms with a trailing ``i`` act on component ``i`` of a vector field; the others on a
scalar field. Neighbor index 1 is the centre of a width-3 map (2 for width 5).
"""

import numpy as np
import taichi as ti


@ti.func
def laplacian_compact_face_centered(
    input_var: ti.template(), I, neighbor_map: ti.template(), dx, i
):
    """Centered 5-point Laplacian of component ``i`` of a 2-D vector field."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    return (
        input_var[x[2], y[1]][i]
        + input_var[x[0], y[1]][i]
        + input_var[x[1], y[2]][i]
        + input_var[x[1], y[0]][i]
        - 4 * input_var[x[1], y[1]][i]
    ) / (dx**2)


@ti.func
def iso_laplacian_compact_karma(input_var: ti.template(), I, neighbor_map: ti.template(), dx, i):
    """Karma-compact isotropic 2-D Laplacian: ``(2/3)·L_axial + (1/3)·L_diagonal`` of component ``i``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    L_10 = (
        input_var[x[2], y[1]][i]
        + input_var[x[0], y[1]][i]
        + input_var[x[1], y[2]][i]
        + input_var[x[1], y[0]][i]
        - 4 * input_var[x[1], y[1]][i]
    ) / (dx**2)
    L_11 = (
        input_var[x[2], y[2]][i]
        + input_var[x[0], y[2]][i]
        + input_var[x[2], y[0]][i]
        + input_var[x[0], y[0]][i]
        - 4 * input_var[x[1], y[1]][i]
    ) / (2 * dx**2)
    return (2 / 3) * L_10 + (1 / 3) * L_11


@ti.func
def laplacian_3pt_2d(input_var: ti.template(), I, neighbor_map: ti.template(), dx):
    """Centered 5-point Laplacian of a 2-D scalar field (the IMEX stiff operator in 2-D)."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    return (
        input_var[x[0], y[1]]
        + input_var[x[2], y[1]]
        + input_var[x[1], y[0]]
        + input_var[x[1], y[2]]
        - 4 * input_var[x[1], y[1]]
    ) / (dx**2)


@ti.func
def laplacian_3pt_3d(input_var: ti.template(), I, neighbor_map: ti.template(), dx):
    """Centered 7-point Laplacian on a 3-D scalar field."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return (
        input_var[x[0], y[1], z[1]]
        + input_var[x[2], y[1], z[1]]
        + input_var[x[1], y[0], z[1]]
        + input_var[x[1], y[2], z[1]]
        + input_var[x[1], y[1], z[0]]
        + input_var[x[1], y[1], z[2]]
        - 6 * input_var[x[1], y[1], z[1]]
    ) / (dx**2)


@ti.func
def iso_laplacian_19pt_3d(input_var: ti.template(), I, neighbor_map: ti.template(), dx, i):
    """Isotropic 19-point Laplacian of component ``i`` of a 3-D vector field.

    ``[2·Σ axial + Σ face-diagonal - 24·centre] / (6 dx²)``; on a z-invariant field it equals
    :func:`iso_laplacian_compact_karma`.
    """
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return (
        2.0
        * (
            input_var[x[2], y[1], z[1]][i]
            + input_var[x[0], y[1], z[1]][i]
            + input_var[x[1], y[2], z[1]][i]
            + input_var[x[1], y[0], z[1]][i]
            + input_var[x[1], y[1], z[2]][i]
            + input_var[x[1], y[1], z[0]][i]
        )
        + (
            input_var[x[2], y[2], z[1]][i]
            + input_var[x[0], y[0], z[1]][i]
            + input_var[x[2], y[0], z[1]][i]
            + input_var[x[0], y[2], z[1]][i]
            + input_var[x[2], y[1], z[2]][i]
            + input_var[x[0], y[1], z[0]][i]
            + input_var[x[2], y[1], z[0]][i]
            + input_var[x[0], y[1], z[2]][i]
            + input_var[x[1], y[2], z[2]][i]
            + input_var[x[1], y[0], z[0]][i]
            + input_var[x[1], y[2], z[0]][i]
            + input_var[x[1], y[0], z[2]][i]
        )
        - 24.0 * input_var[x[1], y[1], z[1]][i]
    ) / (6.0 * dx**2)


@ti.func
def iso_laplacian_19pt_3d_scalar(input_var: ti.template(), I, neighbor_map: ti.template(), dx):
    """Scalar-field form of :func:`iso_laplacian_19pt_3d`."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return (
        2.0
        * (
            input_var[x[2], y[1], z[1]]
            + input_var[x[0], y[1], z[1]]
            + input_var[x[1], y[2], z[1]]
            + input_var[x[1], y[0], z[1]]
            + input_var[x[1], y[1], z[2]]
            + input_var[x[1], y[1], z[0]]
        )
        + (
            input_var[x[2], y[2], z[1]]
            + input_var[x[0], y[0], z[1]]
            + input_var[x[2], y[0], z[1]]
            + input_var[x[0], y[2], z[1]]
            + input_var[x[2], y[1], z[2]]
            + input_var[x[0], y[1], z[0]]
            + input_var[x[2], y[1], z[0]]
            + input_var[x[0], y[1], z[2]]
            + input_var[x[1], y[2], z[2]]
            + input_var[x[1], y[0], z[0]]
            + input_var[x[1], y[2], z[0]]
            + input_var[x[1], y[0], z[2]]
        )
        - 24.0 * input_var[x[1], y[1], z[1]]
    ) / (6.0 * dx**2)


@ti.func
def laplacian_5pt_3d(input_var: ti.template(), I, neighbor_map: ti.template(), dx):
    """Laplacian from the ±2 neighbors of a width-5 map (spacing ``2·dx``)."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return (
        input_var[x[4], y[2], z[2]]
        + input_var[x[0], y[2], z[2]]
        + input_var[x[2], y[4], z[2]]
        + input_var[x[2], y[0], z[2]]
        + input_var[x[2], y[2], z[4]]
        + input_var[x[2], y[2], z[0]]
        - 6 * input_var[x[2], y[2], z[2]]
    ) / (4 * dx**2)


laplacian = laplacian_compact_face_centered
laplacian_3pt = laplacian_compact_face_centered
laplacian_5pt = laplacian_5pt_3d
laplacian_compact = iso_laplacian_compact_karma


@ti.data_oriented
class _LaplacianNumpyDriver2D:
    def __init__(self, shape, dx):
        self.shape = shape
        self.dx = dx
        self.field = ti.Vector.field(1, dtype=ti.f64, shape=shape)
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
                self.out[i, j] = iso_laplacian_compact_karma(
                    self.field, ti.Vector([i, j]), self.neighbor_map, dx_, 0
                )

        self._fill = _fill_neighbors_periodic
        self._compute = _compute
        self._fill()

    def run(self, field_np: np.ndarray, dx: float) -> np.ndarray:
        staged = field_np[..., np.newaxis].astype(np.float64, copy=False)
        self.field.from_numpy(staged)
        self._compute(float(dx))
        return self.out.to_numpy()


_NUMPY_DRIVERS: dict[tuple, _LaplacianNumpyDriver2D] = {}


def laplacian_numpy(field_np: np.ndarray, scheme="compact", dx: float = 1.0, periodic: bool = True):
    """Numpy wrapper of :func:`iso_laplacian_compact_karma` for a periodic 2-D scalar field; returns ``(Nx, Ny)``.

    Only ``scheme="compact"`` and ``periodic=True`` are supported.
    """
    if scheme != "compact":
        raise NotImplementedError(
            f"laplacian_numpy only supports scheme='compact' (got {scheme!r})."
        )
    if not periodic:
        raise NotImplementedError("laplacian_numpy only supports periodic=True.")
    if field_np.ndim != 2:
        raise ValueError(f"laplacian_numpy expects 2-D field, got ndim={field_np.ndim}")

    shape = tuple(field_np.shape)
    key = (shape, "periodic", "f64")
    drv = _NUMPY_DRIVERS.get(key)
    if drv is None:
        drv = _LaplacianNumpyDriver2D(shape, dx)
        _NUMPY_DRIVERS[key] = drv
    return drv.run(field_np, dx)

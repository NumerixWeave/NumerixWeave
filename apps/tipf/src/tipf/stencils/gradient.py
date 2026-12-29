"""BC-blind centered gradient stencils, ``@ti.func(input_var, I, neighbor_map, dx, ...)``.

The neighbor map (``[I].x/.y/.z`` index vectors, centre at index 1 for width 3) encodes
the BC. 2-D forms and ``*_component`` take a vector-field component ``i``, which must be
compile-time (literal or ``ti.static`` loop): dynamic matrix indexing is a Taichi 1.7.4
foot-gun. The one-sided forms give Dirichlet-slab normal derivatives.
"""

import numpy as np
import taichi as ti


@ti.func
def gradient_3pt_2d(input_var: ti.template(), I, neighbor_map: ti.template(), dx, i):
    """Centered gradient ``(∂x f_i, ∂y f_i)`` of component ``i`` of a 2-D vector field."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    return ti.Vector(
        [
            (input_var[x[2], y[1]][i] - input_var[x[0], y[1]][i]) / (2.0 * dx),
            (input_var[x[1], y[2]][i] - input_var[x[1], y[0]][i]) / (2.0 * dx),
        ]
    )


@ti.func
def gradient_3pt_2d_one_sided_on_dirichlet(
    input_var: ti.template(),
    I,
    neighbor_map: ti.template(),
    dx,
    i: ti.template(),
    x_dirichlet: ti.template(),
    y_dirichlet: ti.template(),
):
    """:func:`gradient_3pt_2d` with a first-order inward normal difference on Dirichlet planes.

    The two flags say whether one of the two faces of the axis is Dirichlet. On such an axis the
    two links of a cell are equal only on a Dirichlet plane, where the map reflects both to the
    adjacent inner cell. (Two cells on a periodic axis have equal links too, hence the flags.)
    Reads the axial neighbours only.
    """
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    grad = gradient_3pt_2d(input_var, I, neighbor_map, dx, i)
    # x[0] - x[1] is +1 on the min face and -1 on the max face.
    if ti.static(x_dirichlet):
        grad[0] = ti.select(
            x[0] == x[2],
            (input_var[x[0], y[1]][i] - input_var[x[1], y[1]][i]) * (x[0] - x[1]) / dx,
            grad[0],
        )
    if ti.static(y_dirichlet):
        grad[1] = ti.select(
            y[0] == y[2],
            (input_var[x[1], y[0]][i] - input_var[x[1], y[1]][i]) * (y[0] - y[1]) / dx,
            grad[1],
        )
    return grad


@ti.func
def iso_gradient_3pt_2d(input_var: ti.template(), I, neighbor_map: ti.template(), dx, i):
    """Isotropic 3-point gradient (Alfaraj, Wang, Luo 2014) with diagonal weight ``a = 1/4``."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    a = 0.25
    return ti.Vector(
        [
            (
                (input_var[x[2], y[1]][i] - input_var[x[0], y[1]][i])
                + a
                * (
                    (input_var[x[2], y[2]][i] - input_var[x[0], y[2]][i])
                    + (input_var[x[2], y[0]][i] - input_var[x[0], y[0]][i])
                )
            )
            / (2.0 * dx * (1 + 2 * a)),
            (
                (input_var[x[1], y[2]][i] - input_var[x[1], y[0]][i])
                + a
                * (
                    (input_var[x[2], y[2]][i] - input_var[x[2], y[0]][i])
                    + (input_var[x[0], y[2]][i] - input_var[x[0], y[0]][i])
                )
            )
            / (2.0 * dx * (1 + 2 * a)),
        ]
    )


@ti.func
def gradient_3pt_3d(input_var: ti.template(), I, neighbor_map: ti.template(), dx):
    """Centered gradient ``(∂x, ∂y, ∂z)`` of a 3-D scalar field."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return ti.Vector(
        [
            (input_var[x[2], y[1], z[1]] - input_var[x[0], y[1], z[1]]) / (2.0 * dx),
            (input_var[x[1], y[2], z[1]] - input_var[x[1], y[0], z[1]]) / (2.0 * dx),
            (input_var[x[1], y[1], z[2]] - input_var[x[1], y[1], z[0]]) / (2.0 * dx),
        ]
    )


@ti.func
def gradient_3pt_3d_component(input_var: ti.template(), I, neighbor_map: ti.template(), dx, i):
    """Centered gradient of component ``i`` of a 3-D vector field."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return ti.Vector(
        [
            (input_var[x[2], y[1], z[1]][i] - input_var[x[0], y[1], z[1]][i]) / (2.0 * dx),
            (input_var[x[1], y[2], z[1]][i] - input_var[x[1], y[0], z[1]][i]) / (2.0 * dx),
            (input_var[x[1], y[1], z[2]][i] - input_var[x[1], y[1], z[0]][i]) / (2.0 * dx),
        ]
    )


@ti.func
def gradient_5pt_3d(input_var: ti.template(), I, neighbor_map: ti.template(), dx):
    """Centered gradient on a width-5 neighbor map (centre index 2) of a 3-D scalar field."""
    x = neighbor_map[I].x
    y = neighbor_map[I].y
    z = neighbor_map[I].z
    return ti.Vector(
        [
            (input_var[x[3], y[2], z[2]] - input_var[x[1], y[2], z[2]]) / (2.0 * dx),
            (input_var[x[2], y[3], z[2]] - input_var[x[2], y[1], z[2]]) / (2.0 * dx),
            (input_var[x[2], y[2], z[3]] - input_var[x[2], y[2], z[1]]) / (2.0 * dx),
        ]
    )


# At a Dirichlet node the centered normal derivative is biased (the map reflects inward);
# the one-sided forms below replace only the normal component.


@ti.func
def one_sided_gradient_min_face_3d(input_var: ti.template(), I, e, dx):
    """``df/dn`` along ``+e`` at a min-face Dirichlet slab: ``(-3u(I) + 4u(I+e) - u(I+2e)) / (2dx)``.

    ``e`` is the +axis unit offset. No clamping: the caller guarantees >= 3 cells along the
    normal and ``I`` on the face.
    """
    return (-3.0 * input_var[I] + 4.0 * input_var[I + e] - input_var[I + 2 * e]) / (2.0 * dx)


@ti.func
def one_sided_gradient_max_face_3d(input_var: ti.template(), I, e, dx):
    """``df/dn`` along ``+e`` at a max-face slab: ``(3u(I) - 4u(I-e) + u(I-2e)) / (2dx)``.

    Same sign as the min-face form (``f = x`` gives +1 on both faces); only the offsets are
    reversed. No clamping.
    """
    return (3.0 * input_var[I] - 4.0 * input_var[I - e] + input_var[I - 2 * e]) / (2.0 * dx)


@ti.func
def one_sided_gradient_min_face_3d_component(input_var: ti.template(), I, e, dx, i):
    """Component-``i`` form of :func:`one_sided_gradient_min_face_3d`."""
    return (-3.0 * input_var[I][i] + 4.0 * input_var[I + e][i] - input_var[I + 2 * e][i]) / (
        2.0 * dx
    )


@ti.func
def one_sided_gradient_max_face_3d_component(input_var: ti.template(), I, e, dx, i):
    """Component-``i`` form of :func:`one_sided_gradient_max_face_3d`."""
    return (3.0 * input_var[I][i] - 4.0 * input_var[I - e][i] + input_var[I - 2 * e][i]) / (
        2.0 * dx
    )


# ``gradient`` is the 2-D component form; 3-D forms use the *_3d names.
gradient = gradient_3pt_2d
gradient_3pt = gradient_3pt_2d
gradient_5pt = gradient_5pt_3d
iso_gradient_3pt = iso_gradient_3pt_2d


@ti.data_oriented
class _GradientNumpyDriver2D:
    """Per-shape cached fields and kernels for :func:`gradient_numpy`."""

    def __init__(self, shape, dx):
        self.shape = shape
        self.dx = dx
        self.field = ti.Vector.field(1, dtype=ti.f64, shape=shape)
        self.out = ti.Vector.field(2, dtype=ti.f64, shape=shape)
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
            for i, j in self.field:
                g = gradient_3pt_2d(self.field, ti.Vector([i, j]), self.neighbor_map, dx_, 0)
                self.out[i, j] = g

        self._fill = _fill_neighbors_periodic
        self._compute = _compute
        self._fill()

    def run(self, field_np: np.ndarray, dx: float) -> np.ndarray:
        staged = field_np[..., np.newaxis].astype(np.float64, copy=False)
        self.field.from_numpy(staged)
        self._compute(float(dx))
        return self.out.to_numpy()


_NUMPY_DRIVERS: dict[tuple, _GradientNumpyDriver2D] = {}


def gradient_numpy(field_np: np.ndarray, scheme=3, dx: float = 1.0, periodic: bool = True):
    """Numpy wrapper of :func:`gradient_3pt_2d` for a periodic 2-D scalar field; returns ``(Nx, Ny, 2)``.

    Only ``scheme=3`` and ``periodic=True`` are supported.
    """
    if scheme != 3:
        raise NotImplementedError(
            f"gradient_numpy only supports scheme=3 (got scheme={scheme!r}); "
            "schemes 5 and 'compact' are not supported by this wrapper."
        )
    if not periodic:
        raise NotImplementedError(
            "gradient_numpy only supports periodic=True "
            "(BC-blind contract folds BC into the neighbor_map)."
        )
    if field_np.ndim != 2:
        raise ValueError(f"gradient_numpy expects a 2-D field, got ndim={field_np.ndim}")

    shape = tuple(field_np.shape)
    key = (shape, "periodic", "f64")
    drv = _NUMPY_DRIVERS.get(key)
    if drv is None:
        drv = _GradientNumpyDriver2D(shape, dx)
        _NUMPY_DRIVERS[key] = drv
    return drv.run(field_np, dx)

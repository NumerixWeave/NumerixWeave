"""Model operators and field helpers shared by the Krylov solver unit tests."""

import math

import taichi as ti

from tisolvers.linear import LayoutSpec


def new_fields(solver, names):
    fs = [solver.build_field(n) for n in names]
    solver.place_fields(*fs)
    solver.finalize()
    return fs


def fill_with_sine(field, freq=1.0):
    """Fill field with a periodic sine(-ish) test function."""
    shape = field.shape
    ndim = len(shape)
    if ndim == 1:
        (nx,) = shape

        @ti.kernel
        def _fill(f: ti.template()):
            for i in range(nx):
                x = (i + 0.5) / nx
                f[i] = ti.sin(2 * math.pi * freq * x)

        _fill(field)
    elif ndim == 2:
        nx, ny = shape

        @ti.kernel
        def _fill(f: ti.template()):
            for i, j in ti.ndrange(nx, ny):
                x = (i + 0.5) / nx
                y = (j + 0.5) / ny
                f[i, j] = ti.sin(2 * math.pi * freq * x) * ti.cos(2 * math.pi * freq * y)

        _fill(field)
    elif ndim == 3:
        nx, ny, nz = shape

        @ti.kernel
        def _fill(f: ti.template()):
            for i, j, k in ti.ndrange(nx, ny, nz):
                x = (i + 0.5) / nx
                y = (j + 0.5) / ny
                z = (k + 0.5) / nz
                f[i, j, k] = (
                    ti.sin(2 * math.pi * freq * x)
                    * ti.cos(2 * math.pi * freq * y)
                    * ti.sin(2 * math.pi * freq * z)
                )

        _fill(field)
    else:
        raise ValueError("Unsupported dim in test")


def periodic_laplacian_operator(layout: LayoutSpec):
    """Return A_apply for y = -Δ x with periodic BC (SPD). Apply component-wise for vector/matrix."""
    # def periodic_laplacian_operator(layout):
    assert layout.ndim == 2, "tests assume 2-D"
    nx, ny = layout.dims
    kind = layout.kind
    vec_dim = layout.vec_dim
    mat_dim = layout.mat_dim

    @ti.func
    def lap2_scalar(x, i, j):
        im = (i - 1 + nx) % nx
        ip = (i + 1) % nx
        jm = (j - 1 + ny) % ny
        jp = (j + 1) % ny
        return x[im, j] + x[ip, j] + x[i, jm] + x[i, jp] - 4.0 * x[i, j]

    @ti.func
    def lap2_veccomp(x, i, j, c: ti.i32):
        im = (i - 1 + nx) % nx
        ip = (i + 1) % nx
        jm = (j - 1 + ny) % ny
        jp = (j + 1) % ny
        return x[im, j][c] + x[ip, j][c] + x[i, jm][c] + x[i, jp][c] - 4.0 * x[i, j][c]

    @ti.func
    def lap2_matcomp(x, i, j, p: ti.i32, q: ti.i32):
        im = (i - 1 + nx) % nx
        ip = (i + 1) % nx
        jm = (j - 1 + ny) % ny
        jp = (j + 1) % ny
        return (
            x[im, j][p, q] + x[ip, j][p, q] + x[i, jm][p, q] + x[i, jp][p, q] - 4.0 * x[i, j][p, q]
        )

    eps = 1e-9  # make it strictly SPD

    # assumes you already defined ti.func: lap(), lap_comp(), lap_matcomp()
    if kind == "scalar":

        @ti.kernel
        def A(y: ti.template(), x: ti.template()):
            for I in ti.grouped(x):
                i, j = I[0], I[1]
                y[I] = (
                    -lap2_scalar(x, i, j) + eps * x[I]
                )  # second term is added to ensure strict positive definiteness

        return A

    elif kind == "vector":

        @ti.kernel
        def A(y: ti.template(), x: ti.template()):
            for I in ti.grouped(x):
                i, j = I[0], I[1]
                for c in ti.static(range(vec_dim)):
                    y[I][c] = -lap2_veccomp(x, i, j, c)  # scalar per component

        return A

    elif kind == "matrix":

        @ti.kernel
        def A(y: ti.template(), x: ti.template()):
            for I in ti.grouped(x):
                i, j = I[0], I[1]
                im = (i - 1 + nx) % nx
                ip = (i + 1) % nx
                jm = (j - 1 + ny) % ny
                jp = (j + 1) % ny
                for a in ti.static(range(mat_dim)):
                    for b in ti.static(range(mat_dim)):
                        lap = (
                            x[im, j][a, b]
                            + x[ip, j][a, b]
                            + x[i, jm][a, b]
                            + x[i, jp][a, b]
                            - 4.0 * x[i, j][a, b]
                        )
                        y[I][a, b] = -lap + eps * x[I][a, b]  # scalar per entry

        return A

    else:
        raise ValueError(f"Unsupported layout kind: {kind}")


def symmetric_indef_operator(layout: LayoutSpec, shift: float = 8.0):
    """A = -Δ - shift*I (symmetric, typically indefinite on periodic grids)."""
    nx, ny = layout.dims
    kind = layout.kind
    vdim = layout.vec_dim
    mdim = layout.mat_dim

    @ti.func
    def lap(x: ti.template(), i: ti.i32, j: ti.i32, nx: ti.i32, ny: ti.i32):
        im = (i - 1 + nx) % nx
        ip = (i + 1) % nx
        jm = (j - 1 + ny) % ny
        jp = (j + 1) % ny
        return -4.0 * x[i, j] + x[im, j] + x[ip, j] + x[i, jm] + x[i, jp]

    @ti.func
    def lap_comp(x: ti.template(), i: ti.i32, j: ti.i32, p: ti.i32, nx: ti.i32, ny: ti.i32):
        im = (i - 1 + nx) % nx
        ip = (i + 1) % nx
        jm = (j - 1 + ny) % ny
        jp = (j + 1) % ny
        return -4.0 * x[i, j][p] + x[im, j][p] + x[ip, j][p] + x[i, jm][p] + x[i, jp][p]

    @ti.func
    def lap_matcomp(
        x: ti.template(),
        i: ti.i32,
        j: ti.i32,
        p: ti.i32,
        q: ti.i32,
        nx: ti.i32,
        ny: ti.i32,
    ):
        im = (i - 1 + nx) % nx
        ip = (i + 1) % nx
        jm = (j - 1 + ny) % ny
        jp = (j + 1) % ny
        return (
            -4.0 * x[i, j][p, q] + x[im, j][p, q] + x[ip, j][p, q] + x[i, jm][p, q] + x[i, jp][p, q]
        )

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            i, j = I[0], I[1]
            if ti.static(kind == "scalar"):
                # -Δ x  -  shift * x
                y[i, j] = -lap(x, i, j, nx, ny) - shift * x[i, j]
            elif ti.static(kind == "vector"):
                for p in ti.static(range(vdim)):
                    y[i, j][p] = -lap_comp(x, i, j, p, nx, ny) - shift * x[i, j][p]
            else:  # "matrix"
                for p in ti.static(range(mdim)):
                    for q in ti.static(range(mdim)):
                        y[i, j][p, q] = -lap_matcomp(x, i, j, p, q, nx, ny) - shift * x[i, j][p, q]

    return A


def advection_diffusion_operator(layout: LayoutSpec, kappa=1.0, adv=(1.0, 0.5)):
    """Nonsymmetric operator: A x = -κ Δ x + a·∇x with periodic upwind differencing."""
    dims = layout.dims
    ndim = layout.ndim
    ax, ay = adv if ndim >= 2 else (adv[0], 0.0)

    if ndim == 2:
        nx, ny = dims

        @ti.kernel
        def A(y: ti.template(), x: ti.template()):
            for i, j in ti.ndrange(nx, ny):
                im = (i - 1 + nx) % nx
                ip = (i + 1) % nx
                jm = (j - 1 + ny) % ny
                jp = (j + 1) % ny
                lap = 4.0 * x[i, j] - x[im, j] - x[ip, j] - x[i, jm] - x[i, jp]
                # upwind-ish first derivative
                dx = x[i, j] - x[im, j] if ax >= 0 else x[ip, j] - x[i, j]
                dy = x[i, j] - x[i, jm] if ay >= 0 else x[i, jp] - x[i, j]
                y[i, j] = kappa * lap + ax * dx + ay * dy

        return A
    elif ndim == 1:
        (nx,) = dims

        @ti.kernel
        def A(y: ti.template(), x: ti.template()):
            for i in range(nx):
                im = (i - 1 + nx) % nx
                ip = (i + 1) % nx
                lap = 2.0 * x[i] - x[im] - x[ip]
                dx = x[i] - x[im] if ax >= 0 else x[ip] - x[i]
                y[i] = kappa * lap + ax * dx

        return A
    else:
        # keep it simple for tests
        raise ValueError("Only 1D/2D advection-diffusion used in tests")


def compute_residual_norm(solver, A, b, x):
    """Compute ||b - Ax|| for solution verification."""
    r = solver.build_field("residual_check")
    solver.place_fields(r)
    solver.finalize()
    A(r, x)  # r = Ax
    solver.axpy(r, -1.0, b)  # r = r + (-1)*b = Ax - b

    # Negate to get b - Ax
    @ti.kernel
    def negate_inplace(r_: ti.template()):
        for I in ti.grouped(r_):
            r_[I] = -r_[I]

    negate_inplace(r)  # r = -(Ax - b) = b - Ax
    return solver.norm2(r)


def periodic_laplacian_3d(layout: LayoutSpec):
    """3D periodic Laplacian operator."""
    assert layout.ndim == 3
    nx, ny, nz = layout.dims
    kind = layout.kind
    vec_dim = layout.vec_dim

    if kind == "scalar":

        @ti.kernel
        def A(y: ti.template(), x: ti.template()):
            for i, j, k in ti.ndrange(nx, ny, nz):
                im = (i - 1 + nx) % nx
                ip = (i + 1) % nx
                jm = (j - 1 + ny) % ny
                jp = (j + 1) % ny
                km = (k - 1 + nz) % nz
                kp = (k + 1) % nz
                lap = (
                    x[im, j, k]
                    + x[ip, j, k]
                    + x[i, jm, k]
                    + x[i, jp, k]
                    + x[i, j, km]
                    + x[i, j, kp]
                    - 6.0 * x[i, j, k]
                )
                y[i, j, k] = -lap

        return A
    elif kind == "vector":

        @ti.kernel
        def A(y: ti.template(), x: ti.template()):
            for i, j, k in ti.ndrange(nx, ny, nz):
                im = (i - 1 + nx) % nx
                ip = (i + 1) % nx
                jm = (j - 1 + ny) % ny
                jp = (j + 1) % ny
                km = (k - 1 + nz) % nz
                kp = (k + 1) % nz
                for c in ti.static(range(vec_dim)):
                    lap = (
                        x[im, j, k][c]
                        + x[ip, j, k][c]
                        + x[i, jm, k][c]
                        + x[i, jp, k][c]
                        + x[i, j, km][c]
                        + x[i, j, kp][c]
                        - 6.0 * x[i, j, k][c]
                    )
                    y[i, j, k][c] = -lap

        return A
    else:
        raise ValueError(f"Unsupported layout kind for 3D: {kind}")


def symmetric_indef_3d(layout: LayoutSpec, shift: float = 12.0):
    """3D symmetric indefinite operator."""
    nx, ny, nz = layout.dims

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for i, j, k in ti.ndrange(nx, ny, nz):
            im = (i - 1 + nx) % nx
            ip = (i + 1) % nx
            jm = (j - 1 + ny) % ny
            jp = (j + 1) % ny
            km = (k - 1 + nz) % nz
            kp = (k + 1) % nz
            lap = (
                -6.0 * x[i, j, k]
                + x[im, j, k]
                + x[ip, j, k]
                + x[i, jm, k]
                + x[i, jp, k]
                + x[i, j, km]
                + x[i, j, kp]
            )
            y[i, j, k] = -lap - shift * x[i, j, k]

    return A


def advection_diffusion_3d(layout: LayoutSpec, kappa=1.0, adv=(1.0, 0.5, 0.3)):
    """3D nonsymmetric advection-diffusion operator."""
    nx, ny, nz = layout.dims
    ax, ay, az = adv

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for i, j, k in ti.ndrange(nx, ny, nz):
            im = (i - 1 + nx) % nx
            ip = (i + 1) % nx
            jm = (j - 1 + ny) % ny
            jp = (j + 1) % ny
            km = (k - 1 + nz) % nz
            kp = (k + 1) % nz

            lap = (
                6.0 * x[i, j, k]
                - x[im, j, k]
                - x[ip, j, k]
                - x[i, jm, k]
                - x[i, jp, k]
                - x[i, j, km]
                - x[i, j, kp]
            )

            # Upwind differences
            dx = x[i, j, k] - x[im, j, k] if ax >= 0 else x[ip, j, k] - x[i, j, k]
            dy = x[i, j, k] - x[i, jm, k] if ay >= 0 else x[i, jp, k] - x[i, j, k]
            dz = x[i, j, k] - x[i, j, km] if az >= 0 else x[i, j, kp] - x[i, j, k]

            y[i, j, k] = kappa * lap + ax * dx + ay * dy + az * dz

    return A


def ill_conditioned_operator(layout: LayoutSpec, condition_number: float = 100.0):
    """
    Create an ill-conditioned SPD operator: A = I + eps * (-Laplacian)
    where eps creates a specified condition number ratio between max/min eigenvalues.

    For the 2D Laplacian on [0,1]^2, eigenvalues are lambda_{m,n} = (m^2 + n^2) * pi^2.
    We construct A = alpha * I + beta * (-Laplacian) to get desired condition number.
    """
    assert layout.ndim == 2, "Ill-conditioned operator uses 2D"
    nx, ny = layout.dims

    # For high condition number, use small alpha (shifts eigenvalues) and scale
    # to get lambda_max / lambda_min ~ condition_number
    alpha = 1.0  # Minimum eigenvalue contribution
    beta = (condition_number - 1.0) / (8.0)  # Scaled by max Laplacian eigenvalue (~8)

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            im = (i - 1 + nx) % nx
            ip = (i + 1) % nx
            jm = (j - 1 + ny) % ny
            jp = (j + 1) % ny
            lap = x[im, j] + x[ip, j] + x[i, jm] + x[i, jp] - 4.0 * x[i, j]
            y[i, j] = alpha * x[i, j] - beta * lap

    return A

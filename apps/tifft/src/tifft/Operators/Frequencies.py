# %%
import os
import sys
from math import pi

import taichi as ti
from taichi.math import cos, sin

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


@ti.func
def _pinned_axis_mode(k, n: ti.template()):
    """Signed wavenumber of index ``k`` on an axis of length ``n``; zero at the Nyquist index."""
    mode = ti.cast(k, ti.f64)
    if k > n // 2:
        mode = ti.cast(k - n, ti.f64)
    if ti.static(n % 2 == 0):
        if k == n // 2:
            mode = 0.0
    return mode


@ti.func
def standard_gradient_wave(
    x,
    y,
    z,
    nx: ti.template(),
    ny: ti.template(),
    nz: ti.template(),
    sx,
    sy,
    sz,
    plane: ti.template(),
):
    """``q`` of the Fourier derivative ``i q`` at the global mode ``(x, y, z)``, always in f64.

    ``nx, ny, nz`` are the global extents and ``sx, sy, sz`` the steps ``2 pi / (N h)``. ``plane``
    zeroes ``q`` on every Nyquist plane; without it only the Nyquist component is zero.
    """
    q = ti.Vector(
        [
            _pinned_axis_mode(x, nx) * sx,
            _pinned_axis_mode(y, ny) * sy,
            _pinned_axis_mode(z, nz) * sz,
        ]
    )
    if ti.static(plane):
        if (
            (nx % 2 == 0 and x == nx // 2)
            or (ny % 2 == 0 and y == ny // 2)
            or (nz % 2 == 0 and z == nz // 2)
        ):
            q = ti.Vector.zero(ti.f64, 3)
    return q


# %%
@ti.data_oriented
class Frequencies:
    """Frequency symbols (Standard, Rotated, FD, Central) for FFT-Galerkin operators.

    ``q_i = 2 pi w_i / (N_i h_i)`` in natural FFT order (DC at index 0), physical 1/length units;
    ``dx`` is a scalar or ``(dx, dy, dz)`` and every scheme is exact for anisotropic voxels.
    Symbols are stored as split real/imaginary parts; the Green ratio ``xi_j xi_l / |xi|^2`` is
    scale-invariant, so mechanics and phase field may use different schemes.
    """

    def __init__(
        self,
        dims,
        nphases,
        dx,
        freq,
        freq2="Standard",
        ndim=3,
        default_fp=ti.f64,
        nyquist="component",
    ):
        self.default_fp = default_fp
        self.dims = dims
        self.ndim = ndim
        # Even-grid Nyquist convention:
        #   "component": zero only the Nyquist wavenumber component per axis (default, Hermitian);
        #   "plane": zero whole Nyquist planes (Moulinec-Suquet / GooseFFT);
        #   "native": no pinning for the Rotated/FD mechanical symbols, whose (e^{i pi}-1)/h = -2/h is
        #   real; pinning removes modes a one-voxel compliant layer needs and overstates its stiffness.
        #   Rejected for Standard/Central (i q is odd in q). The phase-field symbol is always pinned.
        if nyquist not in ("component", "plane", "native"):
            raise ValueError(
                f"Unknown nyquist convention '{nyquist}'. "
                "Valid options: 'component', 'plane', 'native'."
            )
        if nyquist == "native" and freq not in ("Rotated", "FD"):
            raise ValueError(
                "nyquist='native' requires a difference-based mechanical scheme "
                f"('Rotated' or 'FD'); got freq={freq!r}. The Standard symbol i*q "
                "is odd in q and has no Hermitian-consistent value at the "
                "self-paired Nyquist bin."
            )
        # xi2 (freq2) feeds the phase-field Laplacian: an unpinned Rotated/FD Nyquist bin would give
        # |D|^2 = 4/h^2 there instead of 0, so reject the combination here.
        if nyquist == "native" and freq2 in ("Rotated", "FD"):
            raise ValueError(
                "nyquist='native' cannot be combined with a difference-based "
                f"PHASE symbol; got freq2={freq2!r}. xi_Rotated / xi_FD read "
                "get_q_mechanical, so an unpinned Nyquist bin would reach the "
                "phase-field Laplacian through get_phase_frequency, which every "
                "convention must keep pinned. Use freq2='Standard' (the "
                "default) or 'Central'."
            )
        self.nyquist_plane = nyquist == "plane"
        self.nyquist_native = nyquist == "native"
        # Compile-time flag read by get_q_mechanical (True pins, as get_q does).
        self._pin_mechanical_nyquist = nyquist != "native"
        # scalar or (dx, dy, dz); self.dx stays the x-spacing; plain floats so @ti.func captures them as constants
        if isinstance(dx, (tuple, list)):
            if len(dx) != 3:
                raise ValueError(f"Frequencies: dx tuple/list must have length 3, got {dx!r}")
            dxx, dxy, dxz = float(dx[0]), float(dx[1]), float(dx[2])
        else:
            dxx = dxy = dxz = float(dx)
        self.dx = dxx
        self.dy = dxy
        self.dz = dxz
        self.anisotropic = not (dxx == dxy == dxz)
        self.nphases = nphases
        self.TwoPi = 2.0 * pi
        self.Pi = pi
        self.vec6 = ti.types.vector(6, self.default_fp)
        self.vec3 = ti.types.vector(3, self.default_fp)
        self.mat3 = ti.types.matrix(3, 3, self.default_fp)
        self.mat6 = ti.types.matrix(6, 6, self.default_fp)
        self.mat9 = ti.types.matrix(9, 9, self.default_fp)
        if freq == "Standard":
            self.get_freq = self.xi_F
        elif freq == "Rotated":
            self.get_freq = self.xi_Rotated
        elif freq == "FD":
            self.get_freq = self.xi_FD
        elif freq == "Central":
            self.get_freq = self.xi_Central
        else:
            raise ValueError(
                f"Unknown frequency scheme '{freq}'. "
                f"Valid options: 'Standard', 'Rotated', 'FD', 'Central'."
            )
        if freq2 == "Standard":
            self.xi2 = self.xi_F
        elif freq2 == "Rotated":
            self.xi2 = self.xi_Rotated
        elif freq2 == "FD":
            self.xi2 = self.xi_FD
        elif freq2 == "Central":
            self.xi2 = self.xi_Central
        else:
            raise ValueError(
                f"Unknown frequency scheme '{freq2}'. "
                f"Valid options: 'Standard', 'Rotated', 'FD', 'Central'."
            )
        # ``xi2`` is the storage name; phase-field paths read ``get_phase_frequency``.
        self.get_mechanical_frequency = self.get_freq
        self.get_phase_frequency = self.xi2
        self.mechanical_frequency = self.get_mechanical_frequency
        self.phase_frequency = self.get_phase_frequency
        self.phase_gradient_frequency = self.get_phase_frequency
        self.phase_divergence_frequency = self._phase_divergence_frequency

    @ti.func
    def _phase_divergence_frequency(self, x: ti.i32, y: ti.i32, z: ti.i32):
        """Positive Helmholtz adjoint symbol ``D* = D_r - i D_i`` (``-iq`` for ``D = iq``)."""
        D_real, D_imag = self.get_phase_frequency(x, y, z)
        return D_real, -D_imag

    @ti.func
    def _axis_wavenumber(self, k: ti.i32, N: ti.template(), pin_nyquist: ti.template()):
        """Natural-order integer wavenumber of index ``k`` on an axis of length ``N``.

        Upper half maps to ``k - N``. On even ``N`` the Nyquist index is pinned to 0 when
        ``pin_nyquist`` (``i q`` is odd in q), else mapped to ``+N//2`` (Rotated/FD native).
        """
        half = ti.static(N // 2)
        q = ti.cast(k, self.default_fp)
        if k > half:
            q = ti.cast(k - N, self.default_fp)
        if ti.static(N % 2 == 0 and pin_nyquist):
            if k == half:
                q = ti.cast(0.0, self.default_fp)
        return q

    @ti.func
    def get_q(self, x: ti.i32, y: ti.i32, z: ti.i32):
        """Physical angular wavenumber ``q_i = 2 pi w_i / (N_i h_i)``, natural FFT order.

        Natural ordering keeps Hermitian symmetry on odd grids (a centered map makes ``G:C`` indefinite);
        the per-axis ``1/(N_i h_i)`` gives the trig schemes their phase ``q_i h_i = 2 pi w_i / N_i``.
        """
        return self._q_vector(x, y, z, True)

    @ti.func
    def get_q_mechanical(self, x: ti.i32, y: ti.i32, z: ti.i32):
        """Same as ``get_q`` but leaves the even-axis Nyquist bin unpinned under ``nyquist='native'``."""
        return self._q_vector(x, y, z, self._pin_mechanical_nyquist)

    @ti.func
    def _q_vector(self, x: ti.i32, y: ti.i32, z: ti.i32, pin_nyquist: ti.template()):
        """Shared body of :meth:`get_q` / :meth:`get_q_mechanical`."""
        # ti.static: compile-time ints, valid as ti.template() args
        Nx, Ny, Nz = ti.static(int(self.dims[0]), int(self.dims[1]), int(self.dims[2]))
        q = self.vec3(
            self.TwoPi * self._axis_wavenumber(x, Nx, pin_nyquist) / (Nx * self.dx),
            self.TwoPi * self._axis_wavenumber(y, Ny, pin_nyquist) / (Ny * self.dy),
            self.TwoPi * self._axis_wavenumber(z, Nz, pin_nyquist) / (Nz * self.dz),
        )
        # "plane": q -> 0 on any Nyquist plane, so the existing zero-frequency mask removes it.
        if ti.static(self.nyquist_plane):
            on_plane = 0
            if ti.static(Nx % 2 == 0):
                if x == Nx // 2:
                    on_plane = 1
            if ti.static(Ny % 2 == 0):
                if y == Ny // 2:
                    on_plane = 1
            if ti.static(Nz % 2 == 0):
                if z == Nz // 2:
                    on_plane = 1
            q = q * (1.0 - ti.cast(on_plane, self.default_fp))
        return q

    @ti.func
    def complex_normalize(self, Ar: ti.template(), Ai: ti.template()):
        norm2 = Ar.norm_sqr() + Ai.norm_sqr()
        return norm2

    @ti.func
    def complex_dot(
        self, Ar: ti.template(), Ai: ti.template(), Br: ti.template(), Bi: ti.template()
    ):
        """Complex dot product sum A_k B_k."""
        real_part = Ar.dot(Br) - Ai.dot(Bi)
        imag_part = Ar.dot(Bi) + Ai.dot(Br)
        return real_part, imag_part

    @ti.func
    def complex_dot_conj(
        self, Ar: ti.template(), Ai: ti.template(), Br: ti.template(), Bi: ti.template()
    ):
        """Complex dot product sum A_k conj(B_k)."""
        real_part = Ar.dot(Br) + Ai.dot(Bi)
        imag_part = -Ar.dot(Bi) + Ai.dot(Br)
        return real_part, imag_part

    @ti.func
    def Complex_mult(
        self, Ar: ti.template(), Ai: ti.template(), Br: ti.template(), Bi: ti.template()
    ):
        """Complex product A B."""
        real_part = Ar * Br - Ai * Bi
        imag_part = Ar * Bi + Ai * Br
        return real_part, imag_part

    @ti.func
    def xi_F(self, x: ti.i32, y: ti.i32, z: ti.i32):
        """Standard symbol ``xi = i q``: returns ``(0, q)``."""
        xi_imag = self.get_q(x, y, z)
        xi_real = self.vec3(0.0)
        return xi_real, xi_imag

    @ti.func
    def xi_Rotated(self, x: ti.i32, y: ti.i32, z: ti.i32):
        """Rectangular-voxel Willot symbol, finite at Nyquist, ``theta_i = q_i h_i``.

        ``D_i = (2i/h_i) sin(theta_i/2) prod_{j!=i} cos(theta_j/2) exp(i(theta_x+theta_y+theta_z)/2)``.
        """
        q1, q2, q3 = self.get_q_mechanical(x, y, z)
        p1 = q1 * self.dx
        p2 = q2 * self.dy
        p3 = q3 * self.dz
        half_sum = (p1 + p2 + p3) / 2.0
        amplitude = ti.Vector(
            [
                2.0 * sin(p1 / 2.0) * cos(p2 / 2.0) * cos(p3 / 2.0) / self.dx,
                2.0 * cos(p1 / 2.0) * sin(p2 / 2.0) * cos(p3 / 2.0) / self.dy,
                2.0 * cos(p1 / 2.0) * cos(p2 / 2.0) * sin(p3 / 2.0) / self.dz,
            ],
            self.default_fp,
        )
        xi_real = -amplitude * sin(half_sum)
        xi_imag = amplitude * cos(half_sum)
        return xi_real, xi_imag

    @ti.func
    def xi_Central(self, x: ti.i32, y: ti.i32, z: ti.i32):
        """Central-difference symbol; per-axis stencil, exact for anisotropic voxels."""
        q = self.get_q(x, y, z)
        xi_imag = self.vec3(
            sin(q[0] * self.dx) / self.dx,
            sin(q[1] * self.dy) / self.dy,
            sin(q[2] * self.dz) / self.dz,
        )
        xi_real = self.vec3(0.0)
        return xi_real, xi_imag

    @ti.func
    def xi_FD(self, x: ti.i32, y: ti.i32, z: ti.i32):
        """Forward-difference symbol; reads ``get_q_mechanical`` (native Nyquist value ``-2/h_i``)."""
        q = self.get_q_mechanical(x, y, z)
        xi_imag = self.vec3(
            sin(q[0] * self.dx) / self.dx,
            sin(q[1] * self.dy) / self.dy,
            sin(q[2] * self.dz) / self.dz,
        )
        xi_real = self.vec3(
            (cos(q[0] * self.dx) - 1.0) / self.dx,
            (cos(q[1] * self.dy) - 1.0) / self.dy,
            (cos(q[2] * self.dz) - 1.0) / self.dz,
        )
        return xi_real, xi_imag

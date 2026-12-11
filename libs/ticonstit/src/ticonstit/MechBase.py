import numpy as np
import taichi as ti
import taichi.math as tm

from . import _nw_engine
from .utils.math_utils import Voigt, mult_voigt

# Principal values and directions (``calculate_principal_strains``,
# ``calculate_principal_stresses``) come from the engine's ``ti.nw.spectral.sym_eig3`` or from
# upstream ``ti.sym_eig``, chosen per working dtype when the kernel is compiled:
# - f32: the engine solver, when the engine has capabilities version
#   ``PRINCIPAL_EIG_MIN_CAPABILITIES_VERSION`` or more, because upstream can return non-finite
#   values near isotropy in f32;
# - f64: upstream, which is accurate there and faster; ``PRINCIPAL_EIG_ENGINE_IN_F64 = True``
#   selects the engine solver in f64 too (same capabilities condition).
# An older engine and upstream Taichi always use ``ti.sym_eig``. The values-only forms
# (``calculate_principal_strain_values``, ``calculate_principal_stress_values``) follow the
# same rule, with ``ti.nw.spectral.sym_eigvals3`` on the engine path and the eigenvalues of
# ``ti.sym_eig`` on the upstream path.
#
# ``PRINCIPAL_EIG_METHOD`` is the engine method, one of ``PRINCIPAL_EIG_METHODS``:
# - ``"closed_form_tight"``, the engine's default: closed form with its isotropy guard at
#   8 eps, eigenvalue errors within 32 eps times the largest entry on every input, no
#   data-dependent slow path;
# - ``"hybrid"``: Jacobi where the scaled deviator norm is at or below sqrt(eps), the closed
#   form elsewhere, chosen per matrix at run time; same bounds, slower near isotropy.
# Both sites return the eigenpairs themselves, not a square root, stretch or rotation, so the
# polar factorisation of the engine has no use here.
#
# The engine returns ascending eigenvalues and orthonormal columns of free sign. Upstream
# ``ti.sym_eig`` documents neither the order nor the sign; consumers use only symmetric
# functions of the principal values (sums, Macaulay parts) or sign-independent products of
# the directions.
#
# Failure: on non-finite input (status 2) or, with ``"hybrid"``, an unconverged Jacobi branch
# (status 1), the engine returns zeros; here both outputs are set to NaN instead, so a caller
# that screens its results for finiteness still sees the failure.
PRINCIPAL_EIG_METHODS = ("closed_form_tight", "hybrid")
PRINCIPAL_EIG_METHOD = "closed_form_tight"
PRINCIPAL_EIG_MIN_CAPABILITIES_VERSION = 18
PRINCIPAL_EIG_ENGINE_IN_F64 = False

_NAN = float("nan")


def principal_eig_engine_ready() -> bool:
    """Whether the running Taichi is NW_Engine with capabilities version
    ``PRINCIPAL_EIG_MIN_CAPABILITIES_VERSION`` or more."""
    nw = _nw_engine.engine()
    return nw is not None and nw.CAPABILITIES_VERSION >= PRINCIPAL_EIG_MIN_CAPABILITIES_VERSION


def principal_eig_uses_engine(dtype) -> bool:
    """Whether the principal-value methods compile the engine solver for working ``dtype``.

    True on a ready engine (:func:`principal_eig_engine_ready`) for f32, and for f64 when
    ``PRINCIPAL_EIG_ENGINE_IN_F64`` is set; ``ti.sym_eig`` otherwise. Call it while the kernel
    is compiled.
    """
    if not principal_eig_engine_ready():
        return False
    if dtype == ti.f32:
        return True
    return dtype == ti.f64 and bool(PRINCIPAL_EIG_ENGINE_IN_F64)


def _principal_eig_method() -> str:
    if PRINCIPAL_EIG_METHOD not in PRINCIPAL_EIG_METHODS:
        raise ValueError(
            f"PRINCIPAL_EIG_METHOD must be one of {PRINCIPAL_EIG_METHODS}, "
            f"got {PRINCIPAL_EIG_METHOD!r}"
        )
    return PRINCIPAL_EIG_METHOD


@ti.data_oriented
class MechBase:
    """Base for small-strain mechanical laws: isotropic elasticity plus Voigt helpers.

    Stress/strain are tensorial Voigt 6-vectors ``[xx, yy, zz, xy, xz, yz]``.
    """

    # True when the plastic flow has a volumetric part (porous / pressure-dependent yield), so
    # plastic work can do tensile volumetric work; read by the PF spall drive. The radial-return
    # J2 laws built on this base (any flow-stress law R(peeq, rate, T): Johnson-Cook, power law,
    # Voce, ...) flow along the deviatoric normal and stay False.
    pressure_dependent_plasticity = False

    def __init__(self, Use_Is=False, is_eng=2, ti_type=ti.f64):
        # FE assembly applies G = diag(1,1,1,2,2,2); engineering shear would double it.
        if is_eng != 2:
            raise ValueError(
                f"MechBase requires tensorial Voigt convention (is_eng=2); "
                f"got is_eng={is_eng}. The FE residual/tangent assembly applies "
                "the Voigt metric G=diag(1,1,1,2,2,2); engineering Voigt would "
                "double-apply the shear factor and break work-conjugacy."
            )
        self.float_ti = ti_type
        self.is_eng = is_eng
        self.Voigt = ti.types.vector(6, self.float_ti)
        self.Ltype = ti.types.matrix(6, 6, self.float_ti)
        self.mat3type = ti.types.matrix(3, 3, self.float_ti)
        if ti.static(Use_Is):
            self.II = ti.Matrix.field(3, 3, self.float_ti, shape=(3, 3))  # delta(i,j)*delta(k,l)
            self.I4 = ti.Matrix.field(
                3, 3, self.float_ti, shape=(3, 3)
            )  # fourth order identity tensor->delta(i,l)*delta(j,k)
            self.I4rt = ti.Matrix.field(3, 3, self.float_ti, shape=(3, 3))  # delta(i,k)*delta(j,l)
            self.I4s = ti.Matrix.field(3, 3, self.float_ti, shape=(3, 3))
            self.I4dev = ti.Matrix.field(
                3, 3, self.float_ti, shape=(3, 3)
            )  # deviatoric part I4s-II/3
            self.set_Is()

    def set_Is(self):
        I = np.eye(3, dtype=np.float32 if self.float_ti == ti.f32 else np.float64)
        I4 = np.einsum("il,jk", I, I)
        I4rt = np.einsum("ik,jl", I, I)
        I4s = (I4 + I4rt) / 2
        II = np.einsum("ij,kl->ijkl", I, I)

        self.I4.from_numpy(I4)
        self.I4rt.from_numpy(I4rt)
        self.I4s.from_numpy(I4s)
        self.II.from_numpy(II)
        self.I4dev.from_numpy(I4s - II / 3.0)

    def K_G_from_E_nu(self, E, nu):
        """Return ``(K, G)`` from ``(E, nu)``."""
        K = E / (3.0 * (1.0 - 2.0 * nu))
        G = E / (2.0 * (1.0 + nu))
        return K, G

    def mu_Lam_from_E_nu(self, E, nu):
        """Return Lamé ``(mu, lambda)`` from ``(E, nu)``."""
        Lam = nu * E / ((nu + 1.0) * (1 - 2 * nu))
        μ = E / (2.0 * (1.0 + nu))
        return μ, Lam

    def E_nu_from_K_G(K, G):
        """Return ``(E, nu)`` from ``(K, G)``."""
        E = 9.0 * K * G / (3.0 * K + G)
        nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G))
        return E, nu

    def Lmat_E_nu(self, E, nu):
        """Return ``(Lmat, K, mu, lambda)``; Voigt shear diagonal is ``is_eng * mu``."""
        shear, lame = self.mu_Lam_from_E_nu(E, nu)
        L1L2 = lame + 2 * shear
        shearV = self.is_eng * shear
        Lmat = ti.Matrix(
            [
                [L1L2, lame, lame, 0.0, 0.0, 0.0],
                [lame, L1L2, lame, 0.0, 0.0, 0.0],
                [lame, lame, L1L2, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, shearV, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, shearV, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, shearV],
            ],
            self.float_ti,
        )
        K = E / (3.0 * (1.0 - 2.0 * nu))
        return Lmat, K, shear, lame

    @ti.func
    def get_mises(self, stress):
        I = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        HYDRO = (1.0 / 3.0) * (stress[0] + stress[1] + stress[2])
        sij = stress - HYDRO * I
        return ti.sqrt(1.5 * (sij.dot(sij) + (sij[3] ** 2 + sij[4] ** 2 + sij[5] ** 2)))

    @ti.func
    def _elastic_predictor(self, Stiffness, stress, D, dt):
        Trial = stress + Stiffness @ D * dt
        I = Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        HYDRO = (1.0 / 3.0) * (Trial[0] + Trial[1] + Trial[2])
        Sij = Trial - HYDRO * I
        VM_stress, normal = self._vm_and_normal(Sij)

        return Trial, Sij, VM_stress, normal

    @ti.func
    def _vm_and_normal(self, sij):
        VM = ti.sqrt(1.5 * ti.max(mult_voigt(sij, sij), 1e-20))
        n = 1.5 * (sij) / VM
        return VM, n

    @ti.func
    def _normal_from_stress(self, stress):
        I = Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        HYDRO = (1.0 / 3.0) * (stress[0] + stress[1] + stress[2])
        Sij = stress - HYDRO * I
        VM = ti.sqrt(1.5 * ti.max(mult_voigt(Sij, Sij), 1e-20))
        n = 1.5 * (Sij) / VM
        return n

    @ti.func
    def _vm_from_stress(self, stress):
        I = Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        HYDRO = (1.0 / 3.0) * (stress[0] + stress[1] + stress[2])
        Sij = stress - HYDRO * I
        return ti.sqrt(1.5 * ti.max(mult_voigt(Sij, Sij), 1e-20))

    @ti.func
    def _voigt_metric(self):
        # σ:ε = σ_vᵀ G ε_v; a property of Voigt storage, not of the shear convention.
        return ti.Matrix(
            [
                [1.0, 0, 0, 0, 0, 0],
                [0, 1.0, 0, 0, 0, 0],
                [0, 0, 1.0, 0, 0, 0],
                [0, 0, 0, 2.0, 0, 0],
                [0, 0, 0, 0, 2.0, 0],
                [0, 0, 0, 0, 0, 2.0],
            ],
            self.float_ti,
        )

    @ti.func
    def _strain_tensor(self, s, is_eng):
        """Symmetric 3x3 of a Voigt strain, off-diagonal entries ``is_eng * s[3:6]``."""
        S = self.mat3type(0)
        S[0, 0] = s[0]
        S[1, 1] = s[1]
        S[2, 2] = s[2]
        S[0, 1] = is_eng * s[3]
        S[1, 0] = is_eng * s[3]
        S[0, 2] = is_eng * s[4]
        S[2, 0] = is_eng * s[4]
        S[1, 2] = is_eng * s[5]
        S[2, 1] = is_eng * s[5]
        return S

    @ti.func
    def _stress_tensor(self, s):
        """Symmetric 3x3 of a tensorial Voigt stress."""
        S = self.mat3type(0)
        S[0, 0] = s[0]
        S[1, 1] = s[1]
        S[2, 2] = s[2]
        S[0, 1] = s[3]
        S[1, 0] = s[3]
        S[0, 2] = s[4]
        S[2, 0] = s[4]
        S[1, 2] = s[5]
        S[2, 1] = s[5]
        return S

    @ti.func
    def calculate_principal_strains(self, s, is_eng=1):
        """Principal values and vectors of a Voigt strain; ``is_eng`` = 0.5 for engineering shear."""
        S = self._strain_tensor(s, is_eng)

        eigenvalues, eigenvectors = self._principal_eig(S)

        PS = tm.vec3(eigenvalues)
        AN = eigenvectors
        return PS, AN

    @ti.func
    def calculate_principal_strain_values(self, s, is_eng=1):
        """Principal values of a Voigt strain, as ``calculate_principal_strains`` without the vectors."""
        S = self._strain_tensor(s, is_eng)
        return tm.vec3(self._principal_eigvals(S))

    @ti.func
    def calculate_principal_stress_values(self, s):
        """Principal values of a Voigt stress, as ``calculate_principal_stresses`` without the vectors."""
        S = self._stress_tensor(s)
        return tm.vec3(self._principal_eigvals(S))

    @ti.func
    def _principal_eigvals(self, S):
        """Eigenvalues of the symmetric ``S``, in ``self.float_ti``, without the eigenvectors.

        ``ti.nw.spectral.sym_eigvals3`` with ``PRINCIPAL_EIG_METHOD`` where
        :func:`principal_eig_uses_engine` selects the engine for ``self.float_ti`` (ascending,
        NaN when its status is not 0); the eigenvalues of ``ti.sym_eig`` otherwise.
        """
        if ti.static(principal_eig_uses_engine(self.float_ti)):
            evals, status = ti.nw.spectral.sym_eigvals3(S, method=_principal_eig_method())
            eigenvalues = evals
            if status != 0:
                nan = ti.cast(_NAN, self.float_ti)
                for i in ti.static(range(3)):
                    eigenvalues[i] = nan
            return eigenvalues
        else:
            eigenvalues, _eigenvectors = ti.sym_eig(S, dt=self.float_ti)
            return eigenvalues

    @ti.func
    def _principal_eig(self, S):
        """``(eigenvalues, eigenvectors)`` of the symmetric ``S``, in ``self.float_ti``.

        Eigenvectors are the columns. ``ti.nw.spectral.sym_eig3`` with ``PRINCIPAL_EIG_METHOD``
        where :func:`principal_eig_uses_engine` selects the engine for ``self.float_ti``, NaN in
        both outputs when its status is not 0; ``ti.sym_eig`` otherwise (see the notes at the
        top of this module).
        """
        if ti.static(principal_eig_uses_engine(self.float_ti)):
            r = ti.nw.spectral.sym_eig3(S, method=_principal_eig_method())
            eigenvalues = r.evals
            eigenvectors = r.evecs
            if r.status != 0:
                nan = ti.cast(_NAN, self.float_ti)
                for i in ti.static(range(3)):
                    eigenvalues[i] = nan
                    for j in ti.static(range(3)):
                        eigenvectors[i, j] = nan
            return eigenvalues, eigenvectors
        else:
            eigenvalues, eigenvectors = ti.sym_eig(S, dt=self.float_ti)
            return eigenvalues, eigenvectors

    @ti.func
    def calculate_principal_stresses(self, s):
        S = self._stress_tensor(s)

        eigenvalues, eigenvectors = self._principal_eig(S)

        PS = tm.vec3(eigenvalues)
        AN = eigenvectors
        return PS, AN

    @ti.func
    def get_rotation_J(self, F, Fd, dt):
        """Return ``(D, W, R)`` with ``L = Ḟ F⁻¹`` and ``R = exp(W dt)`` (Jaumann rate)."""
        L = Fd @ F.inverse()
        W = (L - L.transpose()) / 2.0
        D = (L + L.transpose()) / 2.0
        R = self.mat3type(0)
        R[0, 0] = 1.0
        R[1, 1] = 1.0
        R[2, 2] = 1.0
        w = ti.Vector([W[2, 1], W[0, 2], W[1, 0]])
        theta_sq = (w * dt).norm_sqr()
        # Rodrigues: R = I + c1 W dt + c2 (W dt)²; R ≈ I below theta² = 1e-10.
        if theta_sq > 1e-10:
            theta = ti.sqrt(theta_sq)
            c1 = ti.sin(theta) / theta
            c2 = 2.0 * ti.sin(0.5 * theta) ** 2 / theta_sq

            W_dt = W * dt
            W_dt_sq = W_dt @ W_dt

            R += c1 * W_dt + c2 * W_dt_sq

        return D, W, R

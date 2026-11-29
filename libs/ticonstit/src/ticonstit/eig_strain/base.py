"""Eigenstrain contribution interface, tensor helpers and the principal-axis base class.

An eigenstrain ``eps*`` is a stress-free strain. It never enters a constitutive law: the caller
subtracts it from the kinematic quantity the law receives (``eig_strain.coupling``). A
contribution is driven by ONE named scalar driver (temperature now; moisture concentration or
phase fraction later) and is expressed in the material frame of the point.

Conventions shared by every contribution:

* ``eps*`` is a symmetric 3x3 tensor, dimensionless. In finite strain it is read as a
  logarithmic (Hencky) strain: the stress-free stretch is ``F* = exp(eps*)``, symmetric, with
  ``det F* = exp(tr eps*)``. To first order in ``eps*`` this is the additive small-strain form.
* Voigt vectors are raw tensorial ``(xx, yy, zz, xy, xz, yz)``, shear entries unscaled
  (``eps_xy``, not ``gamma_xy``): the convention of ``MechBase`` (``is_eng = 2``), the stress
  updates and ``bricks/eos_coupling``.
* ``Q`` is a proper rotation that maps material-frame components to the working frame (the frame
  of the kinematic quantity being corrected): ``A_work = Q A_mat Q^T``. For a small-strain or
  Total Lagrangian caller it is the orientation ``R`` of ``orientation.OrientationPalette``
  (material -> global). Rate-form callers compose it with the step rotation (see
  ``coupling``). Isotropic contributions ignore ``Q`` at compile time.

A contribution class must provide the device methods below as ``@ti.func`` instance methods,
each with a NumPy twin ``<name>_np`` taking the same arguments (``Q`` optional, identity by
default). :func:`validate_eigenstrain_type` checks this without instantiating the class.
"""

from dataclasses import dataclass
from inspect import getattr_static, isfunction, signature

import numpy as np
import taichi as ti

RAW_TENSORIAL_VOIGT_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")
_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


@dataclass(frozen=True)
class EigenstrainDeviceContract:
    """Declared device methods of a contribution and their parameter lists."""

    methods: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("strain", ("self", "x", "Q")),
        ("increment", ("self", "x0", "x1", "Q")),
        ("derivative", ("self", "x", "Q")),
        ("stretch", ("self", "x", "Q")),
        ("stretch_inv", ("self", "x", "Q")),
    )
    voigt_order: tuple[str, ...] = RAW_TENSORIAL_VOIGT_ORDER
    finite_strain_measure: str = "hencky_log_strain"
    orientation: str = "Q_maps_material_to_working_frame"


EIGENSTRAIN_DEVICE_CONTRACT = EigenstrainDeviceContract()


def validate_eigenstrain_type(contribution_type: type) -> None:
    """Check a contribution class's traits, device methods and host twins; raise on mismatch.

    Required class traits: ``driver`` (non-empty lowercase ``str``), ``device_contract`` equal
    to :data:`EIGENSTRAIN_DEVICE_CONTRACT`. Instances carry ``is_isotropic`` (``bool``) and
    ``reference`` (the driver value of the stress-free state).
    """
    if not isinstance(contribution_type, type):
        raise TypeError("contribution_type must be a class.")
    driver = getattr(contribution_type, "driver", None)
    if not isinstance(driver, str) or not driver or driver != driver.lower():
        raise TypeError("Eigenstrain contribution must declare a non-empty lowercase 'driver'.")
    if getattr(contribution_type, "device_contract", None) != EIGENSTRAIN_DEVICE_CONTRACT:
        raise ValueError("Eigenstrain contribution declares the wrong device contract.")
    for name, params in EIGENSTRAIN_DEVICE_CONTRACT.methods:
        device = getattr_static(contribution_type, name, None)
        if not isfunction(device) or getattr(device, "_is_taichi_function", None) is not True:
            raise TypeError(f"Eigenstrain device method {name!r} must be an instance @ti.func.")
        actual = tuple(signature(device).parameters)
        if actual != params:
            raise TypeError(
                f"Eigenstrain method {name!r} has parameters {actual}; expected {params}."
            )
        host = getattr_static(contribution_type, f"{name}_np", None)
        if not isfunction(host) or getattr(host, "_is_taichi_function", False):
            raise TypeError(f"Eigenstrain host twin {name + '_np'!r} must be a plain function.")


# ---------------------------------------------------------------------------
# Device tensor helpers (no module-level Taichi objects: matrices are built per call).
# ---------------------------------------------------------------------------


@ti.func
def sym_to_voigt(A):
    """Raw tensorial Voigt ``(xx, yy, zz, xy, xz, yz)`` of a symmetric 3x3 tensor."""
    return ti.Vector([A[0, 0], A[1, 1], A[2, 2], A[0, 1], A[0, 2], A[1, 2]])


@ti.func
def voigt_to_sym(v):
    """Symmetric 3x3 tensor from a raw tensorial Voigt vector."""
    return ti.Matrix([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


@ti.func
def principal_to_frame(Q, d):
    """``Q diag(d) Q^T``: a tensor with material-frame principal values ``d`` in the working frame.

    The upper triangle is computed and mirrored, so the result is exactly symmetric.
    """
    a00 = d[0] * Q[0, 0] * Q[0, 0] + d[1] * Q[0, 1] * Q[0, 1] + d[2] * Q[0, 2] * Q[0, 2]
    a11 = d[0] * Q[1, 0] * Q[1, 0] + d[1] * Q[1, 1] * Q[1, 1] + d[2] * Q[1, 2] * Q[1, 2]
    a22 = d[0] * Q[2, 0] * Q[2, 0] + d[1] * Q[2, 1] * Q[2, 1] + d[2] * Q[2, 2] * Q[2, 2]
    a01 = d[0] * Q[0, 0] * Q[1, 0] + d[1] * Q[0, 1] * Q[1, 1] + d[2] * Q[0, 2] * Q[1, 2]
    a02 = d[0] * Q[0, 0] * Q[2, 0] + d[1] * Q[0, 1] * Q[2, 1] + d[2] * Q[0, 2] * Q[2, 2]
    a12 = d[0] * Q[1, 0] * Q[2, 0] + d[1] * Q[1, 1] * Q[2, 1] + d[2] * Q[1, 2] * Q[2, 2]
    return ti.Matrix([[a00, a01, a02], [a01, a11, a12], [a02, a12, a22]])


@ti.func
def deviator(A):
    """Deviatoric part ``A - tr(A)/3 I`` of a 3x3 tensor."""
    m = (A[0, 0] + A[1, 1] + A[2, 2]) / 3.0
    out = A
    for i in ti.static(range(3)):
        out[i, i] = A[i, i] - m
    return out


@ti.func
def spherical(A):
    """Volumetric part ``tr(A)/3 I`` of a 3x3 tensor."""
    m = (A[0, 0] + A[1, 1] + A[2, 2]) / 3.0
    out = A * 0.0
    for i in ti.static(range(3)):
        out[i, i] = m
    return out


@ti.func
def sym_exp(A):
    """Matrix exponential of a symmetric 3x3 tensor by scaling and squaring.

    Scales until the max-row-sum norm is at most 1/4, sums the Taylor series to degree 14
    (truncation below 1e-21 relative) and squares back. Only used to combine non-coaxial
    contributions; a single contribution has a closed-form stretch.
    """
    nrm = 0.0
    for i in ti.static(range(3)):
        nrm = ti.max(nrm, ti.abs(A[i, 0]) + ti.abs(A[i, 1]) + ti.abs(A[i, 2]))
    s = 0
    scale = 1.0
    while nrm * scale > 0.25 and s < 64:
        scale *= 0.5
        s += 1
    As = A * scale
    eye = A * 0.0
    for i in ti.static(range(3)):
        eye[i, i] = 1.0
    term = eye
    acc = eye
    for k in ti.static(range(1, 15)):
        term = (term @ As) * (1.0 / k)
        acc += term
    for _ in range(s):
        acc = acc @ acc
    return acc


# ---------------------------------------------------------------------------
# Host twins of the helpers.
# ---------------------------------------------------------------------------


def as_rotation_np(Q) -> np.ndarray:
    """``Q`` as a 3x3 float array; ``None`` means the identity (material frame = working frame)."""
    if Q is None:
        return np.eye(3)
    Q = np.asarray(Q, dtype=float)
    if Q.shape != (3, 3):
        raise ValueError("Q must be a 3x3 rotation.")
    return Q


def sym_to_voigt_np(A) -> np.ndarray:
    """Raw tensorial Voigt of a symmetric 3x3 array."""
    A = np.asarray(A, dtype=float)
    return np.array([A[i, j] for i, j in _VOIGT_PAIRS])


def voigt_to_sym_np(v) -> np.ndarray:
    """Symmetric 3x3 array from a raw tensorial Voigt vector."""
    v = np.asarray(v, dtype=float)
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


def principal_to_frame_np(Q, d) -> np.ndarray:
    """Host twin of :func:`principal_to_frame`."""
    Q = as_rotation_np(Q)
    return Q @ np.diag(np.asarray(d, dtype=float)) @ Q.T


def deviator_np(A) -> np.ndarray:
    """Host twin of :func:`deviator`."""
    A = np.asarray(A, dtype=float)
    return A - np.trace(A) / 3.0 * np.eye(3)


def spherical_np(A) -> np.ndarray:
    """Host twin of :func:`spherical`."""
    return np.trace(np.asarray(A, dtype=float)) / 3.0 * np.eye(3)


def sym_exp_np(A) -> np.ndarray:
    """Exponential of a symmetric 3x3 array through its eigen-decomposition."""
    A = np.asarray(A, dtype=float)
    w, V = np.linalg.eigh(0.5 * (A + A.T))
    return V @ np.diag(np.exp(w)) @ V.T


# ---------------------------------------------------------------------------
# Principal-axis contributions.
# ---------------------------------------------------------------------------


@ti.data_oriented
class PrincipalEigenstrain:
    """Base for eigenstrains that are diagonal in the material frame.

    A subclass supplies the per-axis law as three ``@ti.func`` methods returning a 3-vector of
    material-frame principal log strains, plus NumPy twins:

    * ``_axis_strain(x)`` - total principal strain at driver value ``x`` (zero at ``reference``);
    * ``_axis_increment(x0, x1)`` - ``_axis_strain(x1) - _axis_strain(x0)``, written so that a
      sum of increments telescopes to the total;
    * ``_axis_derivative(x)`` - ``d _axis_strain / dx``.

    This base assembles the working-frame tensors. Because ``eps*`` is diagonal in the material
    frame, ``F* = Q diag(exp(e_i)) Q^T`` exactly, with no general matrix exponential.

    Subclasses set ``driver`` (class attribute) and call ``_init_principal`` with the
    ``isotropic`` flag (a Python bool: when True, ``Q`` is never read and all three axis values
    must be equal) and the stress-free ``reference`` driver value.
    """

    driver: str = ""
    device_contract = EIGENSTRAIN_DEVICE_CONTRACT

    def _init_principal(self, *, isotropic: bool, reference: float, ti_type) -> None:
        self.is_isotropic = bool(isotropic)
        self.reference = float(reference)
        self.float_ti = ti_type

    # Device tensor methods -------------------------------------------------

    @ti.func
    def _to_frame(self, d, Q):
        out = ti.Matrix.zero(self.float_ti, 3, 3)
        if ti.static(self.is_isotropic):
            out = d[0] * ti.Matrix.identity(self.float_ti, 3)
        else:
            out = principal_to_frame(Q, d)
        return out

    @ti.func
    def strain(self, x, Q):
        """Eigenstrain ``eps*(x)`` in the working frame (3x3, dimensionless)."""
        return self._to_frame(self._axis_strain(x), Q)

    @ti.func
    def increment(self, x0, x1, Q):
        """``eps*(x1) - eps*(x0)`` in the working frame; increments sum to the total."""
        return self._to_frame(self._axis_increment(x0, x1), Q)

    @ti.func
    def derivative(self, x, Q):
        """``d eps* / dx`` in the working frame (units 1/[driver])."""
        return self._to_frame(self._axis_derivative(x), Q)

    @ti.func
    def stretch(self, x, Q):
        """Stress-free stretch ``F* = exp(eps*(x))`` (symmetric, working frame)."""
        e = self._axis_strain(x)
        return self._to_frame(ti.Vector([ti.exp(e[0]), ti.exp(e[1]), ti.exp(e[2])]), Q)

    @ti.func
    def stretch_inv(self, x, Q):
        """``F*^-1 = exp(-eps*(x))``."""
        e = self._axis_strain(x)
        return self._to_frame(ti.Vector([ti.exp(-e[0]), ti.exp(-e[1]), ti.exp(-e[2])]), Q)

    # Host twins -------------------------------------------------------------

    def _to_frame_np(self, d, Q) -> np.ndarray:
        d = np.asarray(d, dtype=float)
        if self.is_isotropic:
            return d[0] * np.eye(3)
        return principal_to_frame_np(Q, d)

    def strain_np(self, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`strain`."""
        return self._to_frame_np(self._axis_strain_np(x), Q)

    def increment_np(self, x0, x1, Q=None) -> np.ndarray:
        """Host twin of :meth:`increment`."""
        return self._to_frame_np(self._axis_increment_np(x0, x1), Q)

    def derivative_np(self, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`derivative`."""
        return self._to_frame_np(self._axis_derivative_np(x), Q)

    def stretch_np(self, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`stretch`."""
        return self._to_frame_np(np.exp(self._axis_strain_np(x)), Q)

    def stretch_inv_np(self, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`stretch_inv`."""
        return self._to_frame_np(np.exp(-self._axis_strain_np(x)), Q)


__all__ = [
    "EIGENSTRAIN_DEVICE_CONTRACT",
    "RAW_TENSORIAL_VOIGT_ORDER",
    "EigenstrainDeviceContract",
    "PrincipalEigenstrain",
    "as_rotation_np",
    "deviator",
    "deviator_np",
    "principal_to_frame",
    "principal_to_frame_np",
    "spherical",
    "spherical_np",
    "sym_exp",
    "sym_exp_np",
    "sym_to_voigt",
    "sym_to_voigt_np",
    "validate_eigenstrain_type",
    "voigt_to_sym",
    "voigt_to_sym_np",
]

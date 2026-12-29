"""Small-strain anisotropic elasticity with the modal-Amor (stiffness-eigenmode) damage split.

``C_M = sum_a v_a v_a^T`` (weighted modes ``v_a``); traceful mode ``a`` is CLOSED iff
``tr(M_a) c_a <= 0`` (equality closed), traceless modes are always degraded (else the
isotropic limit loses ``mu |dev eps|^2``). ``sigma_M = g C_M eps_M + (1-g) sum_{a in N} v_a
(v_a . eps_M) [+ (g_dev-g) sum_traceless ...]``. Isotropic limit is Amor, not Miehe; one shared
``ModalAmorBasis`` must feed this evaluator and the drive adapter (else sigma != dpsi/deps).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import taichi as ti

from ..utils.elastic_tensor import MANDEL_HYDROSTATIC, AxialModalAmorBasis, ModalAmorBasis
from ..utils.math_utils import R4

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2 = 1.0 / _SQRT2
# (i, j) -> Voigt slot for the order (00, 11, 22, 01, 02, 12).
_VOIGT_OF: tuple[tuple[int, ...], ...] = ((0, 3, 4), (3, 1, 5), (4, 5, 2))
# 1/sqrt(w_alpha): undoes the Mandel shear scaling when lowering to a 4-tensor.
_MANDEL_INV_SCALE: tuple[float, ...] = (1.0, 1.0, 1.0, _INV_SQRT2, _INV_SQRT2, _INV_SQRT2)


@ti.data_oriented
class ModalAmorModes:
    """Device-side immutable image of a ``ModalAmorBasis``, shared by the evaluator and drive adapter.

    Validation happens on the host in ``modal_amor_basis_from_c4``; no ``raise`` is
    reachable from the ``@ti.func`` methods.
    """

    def __init__(self, basis: ModalAmorBasis, *, ti_type=ti.f64) -> None:
        if not isinstance(basis, ModalAmorBasis):
            raise TypeError(
                "ModalAmorModes requires a ModalAmorBasis built by "
                "modal_amor_basis_from_c4(...); got "
                f"{type(basis).__name__}."
            )
        self.basis = basis
        self.float_ti = ti_type

        weighted = np.asarray(basis.weighted_modes, dtype=np.float64)
        self.C_mandel = ti.Matrix(np.asarray(basis.C_mandel, dtype=np.float64).tolist(), ti_type)
        self.weighted = ti.Matrix(weighted.tolist(), ti_type)
        # Python-scope constants so the closed-set correction never rebuilds them in-kernel.
        self.mode_rows = tuple(ti.Vector(row.tolist(), ti_type) for row in weighted)
        self.mode_outers = tuple(
            ti.Matrix(np.outer(row, row).tolist(), ti_type) for row in weighted
        )
        # h . v_a = sqrt(lambda_a) tr(M_a): the sign that classifies mode a.
        self.h_dot_v = tuple(float(x) for x in weighted @ MANDEL_HYDROSTATIC)
        self.is_traceful = tuple(a in basis.traceful_indices for a in range(6))
        self.n_traceful = int(basis.n_traceful)
        # Fiber-axis row (AxialModalAmorBasis: row 0 = q / sqrt(E_a)); host metadata only.
        self.has_fiber_row = isinstance(basis, AxialModalAmorBasis)
        self.fiber_index = 0 if self.has_fiber_row else -1
        self.sqrt_E_axial = math.sqrt(float(basis.E_axial)) if self.has_fiber_row else 0.0

    @ti.func
    def mandel_from_tensor(self, eps):
        """Mandel 6-vector of ``sym(eps)``: shears scaled by ``sqrt(2)``."""
        e = ti.cast(ti.f64(0.5), self.float_ti) * (eps + eps.transpose())
        return self.mandel_from_voigt(
            ti.Vector(
                [e[0, 0], e[1, 1], e[2, 2], e[0, 1], e[0, 2], e[1, 2]],
                dt=self.float_ti,
            )
        )

    @ti.func
    def mandel_from_voigt(self, strain_voigt):
        """Mandel 6-vector of a tensorial Voigt strain ``(xx, yy, zz, xy, xz, yz)`` (shears not doubled)."""
        root2 = ti.cast(ti.f64(_SQRT2), self.float_ti)
        return ti.Vector(
            [
                strain_voigt[0],
                strain_voigt[1],
                strain_voigt[2],
                root2 * strain_voigt[3],
                root2 * strain_voigt[4],
                root2 * strain_voigt[5],
            ],
            dt=self.float_ti,
        )

    @ti.func
    def voigt_from_mandel(self, s):
        """Voigt stress ``(xx, yy, zz, xy, xz, yz)`` of a Mandel 6-vector; inverse of
        :meth:`mandel_from_voigt`."""
        inv_root2 = ti.cast(ti.f64(_INV_SQRT2), self.float_ti)
        return ti.Vector(
            [s[0], s[1], s[2], inv_root2 * s[3], inv_root2 * s[4], inv_root2 * s[5]],
            dt=self.float_ti,
        )

    @ti.func
    def tensor_from_mandel(self, s):
        """Symmetric 3x3 of a Mandel 6-vector (inverse of the shear scaling)."""
        v = self.voigt_from_mandel(s)
        return ti.Matrix(
            [[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]], dt=self.float_ti
        )

    @ti.func
    def modal_coefficients(self, eps_mandel):
        """``v_a . eps_M = sqrt(lambda_a) c_a`` for all six modes."""
        return self.weighted @ eps_mandel

    @ti.func
    def closed_flags(self, coefficients):
        """``1.0`` on each CLOSED traceful mode (``<= 0`` keeps equality closed), else ``0.0``."""
        flags = ti.Vector.zero(self.float_ti, 6)
        for a in ti.static(range(6)):
            if ti.static(self.is_traceful[a]):
                if ti.static(self.h_dot_v[a]) * coefficients[a] <= 0.0:
                    flags[a] = 1.0
        return flags

    @ti.func
    def energy_parts(self, eps_mandel):
        """Return ``(psi_plus, psi_minus)`` as direct modal sums of squares."""
        coefficients = self.modal_coefficients(eps_mandel)
        flags = self.closed_flags(coefficients)
        psi_plus = ti.cast(0.0, self.float_ti)
        psi_minus = ti.cast(0.0, self.float_ti)
        for a in ti.static(range(6)):
            term = 0.5 * coefficients[a] * coefficients[a]
            if flags[a] > 0.0:
                psi_minus += term
            else:
                psi_plus += term
        return psi_plus, psi_minus

    @ti.func
    def energy_parts_dev(self, eps_mandel):
        """Return ``(psi_traceful_open, psi_traceless, psi_minus)``.

        Splits ``energy_parts``' ``psi_plus`` because the halves carry different degradations
        once ``g_dev != g``; summed separately, so not bit-identical to ``energy_parts``.
        """
        coefficients = self.modal_coefficients(eps_mandel)
        flags = self.closed_flags(coefficients)
        psi_traceful_open = ti.cast(0.0, self.float_ti)
        psi_traceless = ti.cast(0.0, self.float_ti)
        psi_minus = ti.cast(0.0, self.float_ti)
        for a in ti.static(range(6)):
            term = 0.5 * coefficients[a] * coefficients[a]
            if ti.static(self.is_traceful[a]):
                if flags[a] > 0.0:
                    psi_minus += term
                else:
                    psi_traceful_open += term
            else:
                psi_traceless += term
        return psi_traceful_open, psi_traceless, psi_minus

    @ti.func
    def energy_parts_axial(self, eps_mandel):
        """Return ``(H_d, H_F, psi_minus)`` for an axial (fiber-row) basis.

        Row 0 is closed iff ``c_0 <= 0``; ``H_F = c_0^2/2`` when open, ``H_d`` sums open rows
        ``b >= 1``, ``psi_minus`` every closed row.
        """
        coefficients = self.modal_coefficients(eps_mandel)
        flags = self.closed_flags(coefficients)
        H_d = ti.cast(0.0, self.float_ti)
        H_F = ti.cast(0.0, self.float_ti)
        psi_minus = ti.cast(0.0, self.float_ti)
        term0 = 0.5 * coefficients[0] * coefficients[0]
        if flags[0] > 0.0:
            psi_minus += term0
        else:
            H_F += term0
        for b in ti.static(range(1, 6)):
            term = 0.5 * coefficients[b] * coefficients[b]
            if flags[b] > 0.0:
                psi_minus += term
            else:
                H_d += term
        return H_d, H_F, psi_minus

    @ti.func
    def fiber_stress_scalar(self, eps_mandel):
        """``s = sqrt(E_a) c_0 = q . eps_M``: the INTACT fiber normal stress."""
        return ti.static(self.sqrt_E_axial) * self.mode_rows[0].dot(eps_mandel)

    @ti.func
    def stress_mandel(self, eps_mandel, coefficients, flags, g):
        """``g C_M eps_M + (1 - g) sum_{a in N} v_a (v_a . eps_M)``."""
        out = g * (self.C_mandel @ eps_mandel)
        for a in ti.static(range(6)):
            if ti.static(self.is_traceful[a]):
                if flags[a] > 0.0:
                    out += ((1.0 - g) * coefficients[a]) * self.mode_rows[a]
        return out

    @ti.func
    def tangent_mandel(self, flags, g):
        """``g C_M + (1 - g) sum_{a in N} v_a (x) v_a``."""
        out = g * self.C_mandel
        for a in ti.static(range(6)):
            if ti.static(self.is_traceful[a]):
                if flags[a] > 0.0:
                    out += (1.0 - g) * self.mode_outers[a]
        return out

    @ti.func
    def stress_mandel_dev(self, eps_mandel, coefficients, flags, g, g_dev):
        """``stress_mandel`` plus the traceless re-weighting by the difference ``(g_dev - g)``."""
        out = self.stress_mandel(eps_mandel, coefficients, flags, g)
        for a in ti.static(range(6)):
            if ti.static(not self.is_traceful[a]):
                out += ((g_dev - g) * coefficients[a]) * self.mode_rows[a]
        return out

    @ti.func
    def tangent_mandel_dev(self, flags, g, g_dev):
        """:meth:`tangent_mandel` plus the traceless re-weighting to ``g_dev``."""
        out = self.tangent_mandel(flags, g)
        for a in ti.static(range(6)):
            if ti.static(not self.is_traceful[a]):
                out += (g_dev - g) * self.mode_outers[a]
        return out

    @ti.func
    def tangent_r4(self, C_mandel):
        """Lower a Mandel 6x6 tangent to flat ``R4`` (``i*27+j*9+k*3+l``), ``C4 = C_M[a,b]/sqrt(w_a w_b)``."""
        out = R4(0.0)
        for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
            a = ti.static(_VOIGT_OF[i][j])
            b = ti.static(_VOIGT_OF[k][l])
            out[i * 27 + j * 9 + k * 3 + l] = C_mandel[a, b] * ti.cast(
                ti.f64(ti.static(_MANDEL_INV_SCALE[a] * _MANDEL_INV_SCALE[b])), self.float_ti
            )
        return out


@ti.data_oriented
class ModalAmorDamage:
    """Modal-Amor response for small-strain (an)isotropic elasticity; API twin of ``ElasticSpectralDamage``.

    ``basis`` is the shared ``ModalAmorBasis`` (or a ``ModalAmorModes`` image of it);
    ``degradation`` is ``g(phi)`` incl. residual stiffness. Optional ``dev_degradation``
    (``UniPF_Frac.degradation_dev``) weights the traceless modes at the same ``phi``;
    ``None`` compiles the single-``g`` kernel.
    """

    def __init__(
        self,
        basis: ModalAmorBasis | ModalAmorModes,
        degradation: Callable,
        *,
        dev_degradation: Callable | None = None,
        ti_type=ti.f64,
    ) -> None:
        if not callable(degradation):
            raise TypeError("ModalAmorDamage: degradation must be callable.")
        if dev_degradation is not None and not callable(dev_degradation):
            raise TypeError("ModalAmorDamage: dev_degradation must be callable or None.")
        if isinstance(basis, ModalAmorModes):
            modes = basis
        else:
            modes = ModalAmorModes(basis, ti_type=ti_type)
        self.modes = modes
        self.basis = modes.basis
        self.degradation = degradation
        self.dev_degradation = dev_degradation
        # Python bool resolved by ti.static: no extra arithmetic without dev_degradation.
        self.has_dev_degradation = dev_degradation is not None
        self.float_ti = ti_type
        # Keeps the constant-coefficient linear route fail-closed (strain-dependent split);
        # ``mechanical_degradation`` must not be 'spectral', which means Miehe.
        self.uses_spectral_mechanical_split = True
        self.mechanical_degradation = "modal_amor"

    @ti.func
    def degradation_pair(self, phi):
        """Resolve one ``phi`` into ``(g, g_dev)``; ``g_dev = g`` without ``dev_degradation``."""
        g = self.degradation(phi)
        g_dev = g
        if ti.static(self.has_dev_degradation):
            g_dev = self.dev_degradation(phi)
        return g, g_dev

    @ti.func
    def eval_small_strain(self, eps, phi):
        """Return ``(sigma, C_alg, psi_plus, psi_minus)`` at fixed ``phi``; ``C_alg`` is a flat
        ``R4`` (``i*27 + j*9 + k*3 + l``) contracting on the last pair."""
        eps_mandel = self.modes.mandel_from_tensor(eps)
        coefficients = self.modes.modal_coefficients(eps_mandel)
        flags = self.modes.closed_flags(coefficients)

        psi_plus = ti.cast(0.0, self.float_ti)
        psi_minus = ti.cast(0.0, self.float_ti)
        for a in ti.static(range(6)):
            term = 0.5 * coefficients[a] * coefficients[a]
            if flags[a] > 0.0:
                psi_minus += term
            else:
                psi_plus += term

        g, g_dev = self.degradation_pair(phi)
        stress_m = self.modes.stress_mandel(eps_mandel, coefficients, flags, g)
        tangent_m = self.modes.tangent_mandel(flags, g)
        if ti.static(self.has_dev_degradation):
            stress_m = self.modes.stress_mandel_dev(eps_mandel, coefficients, flags, g, g_dev)
            tangent_m = self.modes.tangent_mandel_dev(flags, g, g_dev)
        sigma = self.modes.tensor_from_mandel(stress_m)
        C_alg = self.modes.tangent_r4(tangent_m)
        return sigma, C_alg, psi_plus, psi_minus

    @ti.func
    def apply_tangent(self, eps, phi, deps):
        """Apply the fixed-``phi`` tangent to ``sym(deps)`` matrix-free (closed set from ``eps``)."""
        eps_mandel = self.modes.mandel_from_tensor(eps)
        flags = self.modes.closed_flags(self.modes.modal_coefficients(eps_mandel))
        g, g_dev = self.degradation_pair(phi)

        deps_mandel = self.modes.mandel_from_tensor(deps)
        out = g * (self.modes.C_mandel @ deps_mandel)
        for a in ti.static(range(6)):
            if ti.static(self.modes.is_traceful[a]):
                if flags[a] > 0.0:
                    out += ((1.0 - g) * self.modes.mode_rows[a].dot(deps_mandel)) * (
                        self.modes.mode_rows[a]
                    )
            elif ti.static(self.has_dev_degradation):
                # Traceless modes: re-weight g -> g_dev, as in ``tangent_mandel_dev``.
                out += ((g_dev - g) * self.modes.mode_rows[a].dot(deps_mandel)) * (
                    self.modes.mode_rows[a]
                )
        return self.modes.tensor_from_mandel(out)


# NumPy twins of the @ti.func split for host oracles (e.g. CompositeLocalCZM); INV-IMP-4.

_MANDEL_SHEAR = np.sqrt(2.0)


def mandel_from_tensor_host(eps):
    """Mandel 6-vector of ``sym(eps)``: shears scaled by ``sqrt(2)``."""
    e = np.asarray(eps, dtype=np.float64)
    e = 0.5 * (e + e.T)
    return np.array(
        [
            e[0, 0],
            e[1, 1],
            e[2, 2],
            _MANDEL_SHEAR * e[0, 1],
            _MANDEL_SHEAR * e[0, 2],
            _MANDEL_SHEAR * e[1, 2],
        ]
    )


def tensor_from_mandel_host(v):
    """Symmetric 3x3 of a Mandel 6-vector (inverse of the shear scaling)."""
    v = np.asarray(v, dtype=np.float64)
    off = 1.0 / _MANDEL_SHEAR
    return np.array(
        [
            [v[0], off * v[3], off * v[4]],
            [off * v[3], v[1], off * v[5]],
            [off * v[4], off * v[5], v[2]],
        ]
    )


def modal_amor_closed_flags_host(basis, eps):
    """Closed traceful mode set ``N(eps)`` as a ``(6,)`` bool array (traceless never closed)."""
    coefficients = np.asarray(basis.weighted_modes, dtype=np.float64) @ mandel_from_tensor_host(eps)
    traces = np.asarray(basis.traces, dtype=np.float64)
    flags = np.zeros(6, dtype=bool)
    for a in basis.traceful_indices:
        flags[a] = traces[a] * coefficients[a] <= 0.0
    return flags


def modal_amor_split_host(basis, eps, g):
    """Host twin of ``ModalAmorDamage.eval_small_strain`` at a single ``g`` (no ``g_dev`` form).

    Returns ``(sigma (3, 3), C_alg_mandel (6, 6), psi_plus, psi_minus)``.
    """
    eps_mandel = mandel_from_tensor_host(eps)
    weighted = np.asarray(basis.weighted_modes, dtype=np.float64)
    C_mandel = np.asarray(basis.C_mandel, dtype=np.float64)
    coefficients = weighted @ eps_mandel
    flags = modal_amor_closed_flags_host(basis, eps)

    terms = 0.5 * coefficients * coefficients
    psi_minus = float(terms[flags].sum())
    psi_plus = float(terms[~flags].sum())

    g = float(g)
    stress_m = g * (C_mandel @ eps_mandel)
    tangent_m = g * C_mandel
    for a in np.flatnonzero(flags):
        v = weighted[a]
        stress_m = stress_m + ((1.0 - g) * coefficients[a]) * v
        tangent_m = tangent_m + (1.0 - g) * np.outer(v, v)
    return tensor_from_mandel_host(stress_m), tangent_m, psi_plus, psi_minus


def mandel_from_tensor_host_batch(eps):
    """Mandel ``(k, 6)`` of ``sym(eps)`` for a ``(k, 3, 3)`` stack."""
    e = np.asarray(eps, dtype=np.float64).reshape(-1, 3, 3)
    e = 0.5 * (e + np.swapaxes(e, 1, 2))
    return np.stack(
        [
            e[:, 0, 0],
            e[:, 1, 1],
            e[:, 2, 2],
            _MANDEL_SHEAR * e[:, 0, 1],
            _MANDEL_SHEAR * e[:, 0, 2],
            _MANDEL_SHEAR * e[:, 1, 2],
        ],
        axis=1,
    )


def tensor_from_mandel_host_batch(v):
    """Symmetric ``(k, 3, 3)`` stack of a ``(k, 6)`` Mandel block."""
    v = np.asarray(v, dtype=np.float64).reshape(-1, 6)
    off = 1.0 / _MANDEL_SHEAR
    out = np.empty((v.shape[0], 3, 3), dtype=np.float64)
    out[:, 0, 0] = v[:, 0]
    out[:, 1, 1] = v[:, 1]
    out[:, 2, 2] = v[:, 2]
    out[:, 0, 1] = out[:, 1, 0] = off * v[:, 3]
    out[:, 0, 2] = out[:, 2, 0] = off * v[:, 4]
    out[:, 1, 2] = out[:, 2, 1] = off * v[:, 5]
    return out


def modal_amor_closed_flags_host_batch(basis, eps):
    """Per-voxel closed traceful sets, ``(k, 6)`` bool."""
    weighted = np.asarray(basis.weighted_modes, dtype=np.float64)
    coefficients = mandel_from_tensor_host_batch(eps) @ weighted.T
    traces = np.asarray(basis.traces, dtype=np.float64)
    flags = np.zeros(coefficients.shape, dtype=bool)
    for a in basis.traceful_indices:
        flags[:, a] = traces[a] * coefficients[:, a] <= 0.0
    return flags


def modal_amor_closed_mask_host_batch(basis, eps):
    """Closed set of every voxel as an int bitmask ``(k,)``; bit ``a`` set iff mode ``a`` is closed."""
    flags = modal_amor_closed_flags_host_batch(basis, eps)
    weights = (1 << np.arange(6)).astype(np.int64)
    return (flags.astype(np.int64) * weights[None, :]).sum(axis=1).astype(np.int32)


def modal_amor_split_host_batch(basis, eps, g):
    """Vectorised ``modal_amor_split_host`` over ``(k, 3, 3)`` strains and ``(k,)`` degradations."""
    eps_mandel = mandel_from_tensor_host_batch(eps)
    k = eps_mandel.shape[0]
    g = np.asarray(g, dtype=np.float64).reshape(k)
    weighted = np.asarray(basis.weighted_modes, dtype=np.float64)
    C_mandel = np.asarray(basis.C_mandel, dtype=np.float64)
    coefficients = eps_mandel @ weighted.T
    flags = modal_amor_closed_flags_host_batch(basis, eps)

    terms = 0.5 * coefficients * coefficients
    psi_minus = np.where(flags, terms, 0.0).sum(axis=1)
    psi_plus = np.where(flags, 0.0, terms).sum(axis=1)

    stress_m = g[:, None] * (eps_mandel @ C_mandel.T)
    tangent_m = g[:, None, None] * C_mandel[None, :, :]
    one_minus_g = 1.0 - g
    for a in basis.traceful_indices:
        v = weighted[a]
        closed = flags[:, a].astype(np.float64)
        stress_m = stress_m + (one_minus_g * coefficients[:, a] * closed)[:, None] * v[None, :]
        tangent_m = tangent_m + (one_minus_g * closed)[:, None, None] * np.outer(v, v)[None, :, :]
    return tensor_from_mandel_host_batch(stress_m), tangent_m, psi_plus, psi_minus

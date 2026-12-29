"""Stress and crack drive of a damaged elastic point with every first derivative.

:class:`ElasticDamagePoint` reads a bound elastic law with one phase-field model and returns, for
a small strain and a damage value,

* the stress ``sigma(eps, d)`` with ``d sigma/d eps`` and ``d sigma/d d``;
* the undegraded drive ``psi+(eps)`` with ``d psi+/d eps``.

These are the point terms of a Newton method that solves displacement and damage together. The
stress and the drive are the ones the staggered route uses: the law's own degradation
(isotropic, spectral or modal-Amor) and the split of its ``pf_type``. The two can differ, for
instance an isotropic degradation with a deviatoric drive. Then ``d sigma/d d`` is not
``g'(d) d psi+/d eps`` and the coupled tangent is not symmetric.

Voigt order (xx, yy, zz, xy, xz, yz) with tensorial shears. ``C`` maps such a strain to the
stress. ``d psi+/d eps`` is a stress: ``d psi+ = sum_a w_a s_a d eps_a`` with ``w = 2`` on shears.
"""

import math

import taichi as ti

from ..utils.tensor_spectral import r4_to_voigt6_minor_sym
from .decomposition_adapter import ASB, MODAL_AMOR, SPALL, SPECTRAL
from .ElasticSpectralDamage import ElasticSpectralDamage

_ROOT_WEIGHT = (1.0, 1.0, 1.0, math.sqrt(2.0), math.sqrt(2.0), math.sqrt(2.0))
_DRIVES = {ASB: "deviatoric", SPALL: "volumetric", SPECTRAL: "spectral", MODAL_AMOR: "modal"}


@ti.data_oriented
class ElasticDamagePoint:
    """Coupled small-strain response of an elastic law with one phase-field model.

    Args:
        law: a law of ``Mat_Obj_builder`` with isotropic elasticity and one ``PF_model`` of type
            ``asb``, ``spall``, ``spectral`` or ``modal_amor``.

    Attributes:
        pf: the phase-field model (``UniPF_Frac``): degradation and damage terms.

    Raises:
        NotImplementedError: two phase-field models, a drive with a plastic or an EOS term, a
            second degradation (``dev_degradation_beta``), or an elastic law without scalar
            ``K`` and ``mu``.
    """

    def __init__(self, law):
        has_asb, has_spall = bool(law.has_asb), bool(law.has_spall)
        if has_asb == has_spall:
            raise NotImplementedError("ElasticDamagePoint needs a law with one phase-field model")
        self.pf = law.PF_ASB if has_asb else law.PF_Spall
        drive = getattr(self.pf, "drive", None)
        if drive is not None and (drive.plastic or drive.eos_energy is not None):
            raise NotImplementedError("ElasticDamagePoint: the drive must be the elastic energy")
        if self.pf.has_dev_degradation:
            raise NotImplementedError("ElasticDamagePoint: dev_degradation_beta must be 1")
        self.drive_split = _DRIVES.get(type(self.pf.decomp))
        if self.drive_split is None:
            raise NotImplementedError(
                f"ElasticDamagePoint: no derivative of the drive {type(self.pf.decomp).__name__}"
            )
        self.elastic = law.StressModel.elastic
        if not (hasattr(self.elastic, "K") and hasattr(self.elastic, "mu")):
            raise NotImplementedError("ElasticDamagePoint needs isotropic elasticity")
        self.K, self.mu = float(self.elastic.K), float(self.elastic.mu)
        self.is_eng = law.is_eng
        self.float_ti = law.float_ti
        self.energies = self.pf.decomp.decomp
        # "isotropic": every stress component carries g(d).
        self.stress_split = getattr(law, "mechanical_degradation", None) or "isotropic"
        if self.stress_split not in ("isotropic", "spectral", "modal_amor"):
            raise NotImplementedError(
                f"ElasticDamagePoint: no tangent for the degradation {self.stress_split!r}"
            )
        self.modes = None
        if self.stress_split == "modal_amor":
            self.modes = law.modal_amor_pf.modes
        elif self.drive_split == "modal":
            self.modes = self.pf.decomp.modes
        self.spectral = getattr(law, "spectral_pf", None)
        if self.spectral is None and self.drive_split == "spectral":
            self.spectral = ElasticSpectralDamage(
                self.K, self.mu, self.pf.degradation, ti_type=self.float_ti
            )

    @property
    def symmetric(self) -> bool:
        """True when the stress is ``g(d) d psi+/d eps`` plus a part without damage."""
        return (self.stress_split, self.drive_split) in (
            ("spectral", "spectral"),
            ("modal_amor", "modal"),
        )

    @ti.func
    def _tensor(self, v):
        return ti.Matrix(
            [[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]], dt=self.float_ti
        )

    @ti.func
    def _voigt(self, s):
        return ti.Vector([s[0, 0], s[1, 1], s[2, 2], s[0, 1], s[0, 2], s[1, 2]], dt=self.float_ti)

    @ti.func
    def _modal_parts(self, strain):
        """``(sigma+, sigma-, C+, C-)`` of the modal-Amor split in Voigt form."""
        eps = self.modes.mandel_from_voigt(strain)
        coefficients = self.modes.modal_coefficients(eps)
        flags = self.modes.closed_flags(coefficients)
        zero = ti.cast(ti.f64(0.0), self.float_ti)
        closed = self.modes.stress_mandel(eps, coefficients, flags, zero)
        C_closed = self.modes.tangent_mandel(flags, zero)
        opened = self.modes.C_mandel @ eps - closed
        C_open = self.modes.C_mandel - C_closed
        s_plus = self.modes.voigt_from_mandel(opened)
        s_minus = self.modes.voigt_from_mandel(closed)
        C_plus = ti.Matrix.zero(self.float_ti, 6, 6)
        C_minus = ti.Matrix.zero(self.float_ti, 6, 6)
        for a in ti.static(range(6)):
            for b in ti.static(range(6)):
                ratio = ti.cast(ti.f64(ti.static(_ROOT_WEIGHT[b] / _ROOT_WEIGHT[a])), self.float_ti)
                C_plus[a, b] = ratio * C_open[a, b]
                C_minus[a, b] = ratio * C_closed[a, b]
        return s_plus, s_minus, C_plus, C_minus

    @ti.func
    def drive(self, strain):
        """Return ``(psi+, d psi+/d eps)``."""
        psi = ti.cast(ti.f64(0.0), self.float_ti)
        slope = ti.Vector.zero(self.float_ti, 6)
        if ti.static(self.drive_split == "deviatoric"):
            mu = ti.cast(ti.f64(self.mu), self.float_ti)
            psi = self.energies.deviatoric_energy(mu, strain)
            slope = self.energies.stress_deviatoric(mu, strain)
        elif ti.static(self.drive_split == "volumetric"):
            K = ti.cast(ti.f64(self.K), self.float_ti)
            psi = self.energies.volumetric_energy_tensile(K, strain)
            slope = self.energies.stress_volumetric_tensile(K, strain)
        elif ti.static(self.drive_split == "spectral"):
            s_plus, _sm, _Cp, _Cm, psi_plus, _pm = self.spectral.split_small_strain(
                self._tensor(strain)
            )
            psi = psi_plus
            slope = self._voigt(s_plus)
        else:
            eps = self.modes.mandel_from_voigt(strain)
            psi_plus, _pm = self.modes.energy_parts(eps)
            m_plus, _mm, _Mp, _Mm = self._modal_parts(strain)
            psi = psi_plus
            slope = m_plus
        return psi, slope

    @ti.func
    def stress(self, strain, d):
        """Return ``(sigma, d sigma/d eps, d sigma/d d)``; the strain derivative is 6 x 6."""
        g = self.pf.degradation(d)
        slope = self.pf.degradation_slope(d)
        sigma = ti.Vector.zero(self.float_ti, 6)
        dsigma_dd = ti.Vector.zero(self.float_ti, 6)
        C = ti.Matrix.zero(self.float_ti, 6, 6)
        if ti.static(self.stress_split == "isotropic"):
            C_el = self.elastic.get_Lmat(self.is_eng)
            full = C_el @ strain
            sigma = g * full
            dsigma_dd = slope * full
            C = g * C_el
        elif ti.static(self.stress_split == "spectral"):
            s_plus, s_minus, R_plus, R_minus, _pp, _pm = self.spectral.split_small_strain(
                self._tensor(strain)
            )
            sigma = self._voigt(g * s_plus + s_minus)
            dsigma_dd = slope * self._voigt(s_plus)
            # The increments are symmetric strains, so only the symmetric part of the last pair acts.
            C = r4_to_voigt6_minor_sym(g * R_plus + R_minus)
        else:
            m_plus, m_minus, M_plus, M_minus = self._modal_parts(strain)
            sigma = g * m_plus + m_minus
            dsigma_dd = slope * m_plus
            C = g * M_plus + M_minus
        return sigma, C, dsigma_dd

"""Isotropic strain-energy splits for phase-field fracture (``StrainEnergyDecomposition``).

Amor volumetric/deviatoric (``psi+ = K/2 <tr eps>+^2 + mu eps_dev:eps_dev``) and Miehe spectral
splits, plus NumPy ``*_host`` twins (INV-IMP-4). Voigt order (xx, yy, zz, xy, xz, yz) with
TENSORIAL shears (not engineering); energies in Pa = J/m^3.
"""

import numpy as np
import taichi as ti

from ..MechBase import MechBase
from ..utils.math_utils import Voigt, mult_voigt
from ..utils.tensor_spectral import principal_values_nw, sym_eig3, use_native_spectral_damage


def volumetric_strain_host(strain_voigt):
    """NumPy twin of ``volumetric_strain``: ``tr(eps)`` over ``(..., 6)`` Voigt."""
    e = np.asarray(strain_voigt, dtype=np.float64)
    return e[..., 0] + e[..., 1] + e[..., 2]


def volumetric_energy_tensile_host(bulk_modulus, strain_voigt):
    """NumPy twin of ``volumetric_energy_tensile``: ``K/2 <tr eps>+^2``."""
    v_pos = np.maximum(volumetric_strain_host(strain_voigt), 0.0)
    return 0.5 * np.asarray(bulk_modulus, dtype=np.float64) * v_pos * v_pos


def volumetric_energy_compressive_host(bulk_modulus, strain_voigt):
    """NumPy twin of ``volumetric_energy_compressive``: ``K/2 <tr eps>-^2``."""
    v_neg = np.minimum(volumetric_strain_host(strain_voigt), 0.0)
    return 0.5 * np.asarray(bulk_modulus, dtype=np.float64) * v_neg * v_neg


def deviatoric_energy_host(mu, strain_voigt):
    """NumPy twin of ``deviatoric_energy``: ``mu eps_dev:eps_dev`` with tensorial shears.

    Shear slots count twice in the inner product; engineering shears would double the drive.
    """
    e = np.asarray(strain_voigt, dtype=np.float64)
    v_third = volumetric_strain_host(e) / 3.0
    d0 = e[..., 0] - v_third
    d1 = e[..., 1] - v_third
    d2 = e[..., 2] - v_third
    inner = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * (e[..., 3] ** 2 + e[..., 4] ** 2 + e[..., 5] ** 2)
    return np.asarray(mu, dtype=np.float64) * inner


def amor_crack_driving_energy_host(bulk_modulus, mu, strain_voigt):
    """NumPy Amor driving energy ``K/2 <tr eps>+^2 + mu eps_dev:eps_dev`` as one scalar.

    Isotropic ``(K, mu)`` only; for anisotropic stiffness use ``ModalAmorDamage``.
    """
    return volumetric_energy_tensile_host(bulk_modulus, strain_voigt) + deviatoric_energy_host(
        mu, strain_voigt
    )


@ti.data_oriented
class StrainEnergyDecomposition(MechBase):
    """Volumetric/deviatoric and spectral strain-energy splits:
    ``psi = psi_vol+ + psi_vol- + psi_dev``; only ``psi_vol+`` and ``psi_dev`` drive cracks."""

    def __init__(self, Use_Is=True, ti_type=ti.f64):
        super().__init__(Use_Is=Use_Is, ti_type=ti_type)

    @ti.func
    def macaulay_positive(self, x):
        """``<x>+ = max(x, 0)``."""
        return ti.max(x, 0.0)

    @ti.func
    def macaulay_negative(self, x):
        """``<x>- = min(x, 0)``."""
        return ti.min(x, 0.0)

    @ti.func
    def volumetric_strain(self, strain_voigt):
        """``tr(eps)`` of a Voigt strain."""
        return strain_voigt[0] + strain_voigt[1] + strain_voigt[2]

    @ti.func
    def deviatoric_strain(self, strain_voigt):
        """Deviatoric strain ``eps - tr(eps)/3 I`` (Voigt)."""
        V = self.volumetric_strain(strain_voigt)
        V_third = V / 3.0

        dev_strain = Voigt(
            [
                strain_voigt[0] - V_third,
                strain_voigt[1] - V_third,
                strain_voigt[2] - V_third,
                strain_voigt[3],
                strain_voigt[4],
                strain_voigt[5],
            ]
        )

        return dev_strain

    @ti.func
    def deviatoric_stress(self, stress_voigt):
        """Deviatoric stress ``sigma - p I``, ``p = tr(sigma)/3`` (Voigt)."""
        p = (stress_voigt[0] + stress_voigt[1] + stress_voigt[2]) / 3.0

        dev_stress = Voigt(
            [
                stress_voigt[0] - p,
                stress_voigt[1] - p,
                stress_voigt[2] - p,
                stress_voigt[3],
                stress_voigt[4],
                stress_voigt[5],
            ]
        )

        return dev_stress

    @ti.func
    def volumetric_energy_tensile(self, bulk_modulus, strain_voigt):
        """``psi_vol+ = K/2 <tr eps>+^2``."""
        V = self.volumetric_strain(strain_voigt)
        V_pos = self.macaulay_positive(V)

        return 0.5 * bulk_modulus * V_pos * V_pos

    @ti.func
    def volumetric_energy_compressive(self, bulk_modulus, strain_voigt):
        """``psi_vol- = K/2 <tr eps>-^2`` (does not drive cracks)."""
        V = self.volumetric_strain(strain_voigt)
        V_neg = self.macaulay_negative(V)

        return 0.5 * bulk_modulus * V_neg * V_neg

    @ti.func
    def deviatoric_energy(self, mu, strain_voigt):
        """``psi_dev = mu eps_dev:eps_dev`` (tensorial shears, counted twice)."""
        dev_strain = self.deviatoric_strain(strain_voigt)

        dev_energy = mult_voigt(dev_strain, dev_strain)

        return mu * dev_energy

    @ti.func
    def deviatoric_energy_from_stress(self, mu, stress_voigt):
        r"""``psi_dev = sigma':sigma' / (4 mu)`` [Pa = J/m^3] from the stress (``sigma' = 2 mu eps'``)."""
        dev_stress = self.deviatoric_stress(stress_voigt)
        dev_energy = mult_voigt(dev_stress, dev_stress) / (4.0 * mu)

        return dev_energy

    @ti.func
    def all_energy_components(self, K, mu, strain_voigt):
        """Return ``(psi_vol_minus, psi_vol_plus, psi_dev)``."""
        psi_vol_plus, psi_dev = self.crack_driving_energy(K, mu, strain_voigt)
        psi_vol_minus = self.non_crack_driving_energy(K, strain_voigt)

        return psi_vol_minus, psi_vol_plus, psi_dev

    @ti.func
    def crack_driving_energy(self, K, mu, strain_voigt):
        """Crack-driving energies ``(psi_vol_plus, psi_dev)``."""
        psi_vol_plus = self.volumetric_energy_tensile(K, strain_voigt)
        psi_dev = self.deviatoric_energy(mu, strain_voigt)

        return psi_vol_plus, psi_dev

    @ti.func
    def non_crack_driving_energy(self, K, strain_voigt):
        """Non-driving energy ``psi_vol- = K/2 <tr eps>-^2``."""
        return self.volumetric_energy_compressive(K, strain_voigt)

    @ti.func
    def stress_volumetric_tensile(self, K, strain_voigt):
        """``sigma_vol+ = K <tr eps>+ I`` (Voigt)."""
        V = self.volumetric_strain(strain_voigt)
        V_pos = self.macaulay_positive(V)

        stress_hydro = K * V_pos

        return Voigt([stress_hydro, stress_hydro, stress_hydro, 0.0, 0.0, 0.0])

    @ti.func
    def stress_volumetric_compressive(self, K, strain_voigt):
        """``sigma_vol- = K <tr eps>- I`` (Voigt)."""
        V = self.volumetric_strain(strain_voigt)
        V_neg = self.macaulay_negative(V)

        stress_hydro = K * V_neg

        return Voigt([stress_hydro, stress_hydro, stress_hydro, 0.0, 0.0, 0.0])

    @ti.func
    def stress_deviatoric(self, mu, strain_voigt):
        """``sigma_dev = 2 mu eps_dev`` (Voigt, tensorial shears)."""
        dev_strain = self.deviatoric_strain(strain_voigt)

        return Voigt(
            [
                2.0 * mu * dev_strain[0],
                2.0 * mu * dev_strain[1],
                2.0 * mu * dev_strain[2],
                2.0 * mu * dev_strain[3],
                2.0 * mu * dev_strain[4],
                2.0 * mu * dev_strain[5],
            ]
        )

    @ti.func
    def _principal_strains(self, strain_tensor):
        """Ascending principal strains: ``principal_values_nw`` when
        ``use_native_spectral_damage`` selects it when the kernel is compiled (the default on
        the engine), else the ``tensor_spectral`` reference (isotropy guard 8 eps instead of 1e-12; NaN for non-finite input)."""
        if ti.static(use_native_spectral_damage()):
            return principal_values_nw(strain_tensor)
        else:
            values, _ = sym_eig3(strain_tensor)
            return values

    @ti.func
    def _spectral_energy_parts(self, K, mu, strain_voigt):
        """Return the Miehe spectral ``(psi_plus, psi_minus)`` [Pa].

        A zero principal strain goes to zero in the Macaulay bracket (no deadband); the
        reference eigensolver treats relative deviatoric norm <= 1e-12 as an isotropic
        spectrum (see :meth:`_principal_strains` for the engine path).
        """
        strain_tensor = self.mat3type(0)
        strain_tensor[0, 0] = strain_voigt[0]
        strain_tensor[1, 1] = strain_voigt[1]
        strain_tensor[2, 2] = strain_voigt[2]
        strain_tensor[0, 1] = strain_voigt[3]
        strain_tensor[1, 0] = strain_voigt[3]
        strain_tensor[0, 2] = strain_voigt[4]
        strain_tensor[2, 0] = strain_voigt[4]
        strain_tensor[1, 2] = strain_voigt[5]
        strain_tensor[2, 1] = strain_voigt[5]
        # Scale-aware eigensolver needed for near-zero/repeated roots; see lesson L018.
        principal_strains = self._principal_strains(strain_tensor)
        lam = K - 2.0 * mu / 3.0

        tr_eps = self.volumetric_strain(strain_voigt)
        tr_eps_plus = self.macaulay_positive(tr_eps)
        tr_eps_minus = self.macaulay_negative(tr_eps)

        psi_plus = 0.5 * lam * tr_eps_plus * tr_eps_plus
        psi_minus = 0.5 * lam * tr_eps_minus * tr_eps_minus
        for a in ti.static(range(3)):
            eps_a_plus = self.macaulay_positive(principal_strains[a])
            eps_a_minus = self.macaulay_negative(principal_strains[a])
            psi_plus += mu * eps_a_plus * eps_a_plus
            psi_minus += mu * eps_a_minus * eps_a_minus

        return psi_plus, psi_minus

    @ti.func
    def spectral_psi_plus(self, K, mu, strain_voigt):
        r"""Spectral driving energy ``psi+ = lam/2 <tr eps>+^2 + mu sum_a <eps_a>+^2``, ``lam = K - 2mu/3``.

        Input is strain (never damaged stress); does not change stress degradation.
        """
        psi_plus, _ = self._spectral_energy_parts(K, mu, strain_voigt)
        return psi_plus

    @ti.func
    def spectral_decomposition_energy(self, mu, K, strain_voigt):
        """Miehe spectral ``(psi_plus, psi_minus)``; note the ``(mu, K)`` argument order."""
        return self._spectral_energy_parts(K, mu, strain_voigt)

    @ti.func
    def spectral_decomposition_all_components(self, mu, K, strain_voigt):
        """Return ``(psi_vol+, psi_vol-, psi_dev+, psi_dev-, psi_total+, psi_total-)`` (spectral)."""
        PS = self.calculate_principal_strain_values(strain_voigt)

        lam = K - 2.0 * mu / 3.0

        tr_eps = PS[0] + PS[1] + PS[2]
        tr_eps_plus = self.macaulay_positive(tr_eps)
        tr_eps_minus = self.macaulay_negative(tr_eps)

        psi_vol_plus = 0.5 * lam * tr_eps_plus * tr_eps_plus
        psi_vol_minus = 0.5 * lam * tr_eps_minus * tr_eps_minus

        eps1_plus = self.macaulay_positive(PS[0])
        eps2_plus = self.macaulay_positive(PS[1])
        eps3_plus = self.macaulay_positive(PS[2])

        eps1_minus = self.macaulay_negative(PS[0])
        eps2_minus = self.macaulay_negative(PS[1])
        eps3_minus = self.macaulay_negative(PS[2])

        psi_dev_plus = mu * (eps1_plus * eps1_plus + eps2_plus * eps2_plus + eps3_plus * eps3_plus)

        psi_dev_minus = mu * (
            eps1_minus * eps1_minus + eps2_minus * eps2_minus + eps3_minus * eps3_minus
        )

        psi_total_plus = psi_vol_plus + psi_dev_plus
        psi_total_minus = psi_vol_minus + psi_dev_minus

        return (
            psi_vol_plus,
            psi_vol_minus,
            psi_dev_plus,
            psi_dev_minus,
            psi_total_plus,
            psi_total_minus,
        )

    @ti.func
    def spectral_decomposition_with_history(self, mu, K, strain_voigt, psi_plus_history):
        """Return ``(psi_plus, max(psi_plus, psi_plus_history))`` (irreversibility history)."""
        psi_plus, _psi_minus = self.spectral_decomposition_energy(mu, K, strain_voigt)

        psi_plus_max = ti.max(psi_plus, psi_plus_history)

        return psi_plus, psi_plus_max

    @ti.func
    def get_all_energy_components(self, mu, K, strain_voigt):
        """Return ``(psi_vol+, psi_vol-, psi_dev, psi_total)`` (Amor split)."""
        psi_vol_plus = self.volumetric_energy_tensile(K, strain_voigt)
        psi_vol_minus = self.volumetric_energy_compressive(K, strain_voigt)
        psi_dev = self.deviatoric_energy(mu, strain_voigt)
        psi_total = psi_vol_plus + psi_vol_minus + psi_dev

        return psi_vol_plus, psi_vol_minus, psi_dev, psi_total

    @ti.func
    def get_all_stress_components(self, mu, K, strain_voigt):
        """Return ``(sigma_vol+, sigma_vol-, sigma_dev, sigma_total)`` (Voigt)."""
        sigma_vol_plus = self.stress_volumetric_tensile(K, strain_voigt)
        sigma_vol_minus = self.stress_volumetric_compressive(K, strain_voigt)
        sigma_dev = self.stress_deviatoric(mu, strain_voigt)

        sigma_total = Voigt(
            [
                sigma_vol_plus[0] + sigma_vol_minus[0] + sigma_dev[0],
                sigma_vol_plus[1] + sigma_vol_minus[1] + sigma_dev[1],
                sigma_vol_plus[2] + sigma_vol_minus[2] + sigma_dev[2],
                sigma_vol_plus[3] + sigma_vol_minus[3] + sigma_dev[3],
                sigma_vol_plus[4] + sigma_vol_minus[4] + sigma_dev[4],
                sigma_vol_plus[5] + sigma_vol_minus[5] + sigma_dev[5],
            ]
        )

        return sigma_vol_plus, sigma_vol_minus, sigma_dev, sigma_total

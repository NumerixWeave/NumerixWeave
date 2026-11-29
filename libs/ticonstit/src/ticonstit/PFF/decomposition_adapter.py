"""Phase-field driving-energy adapters ``ASB``, ``SPALL``, ``SPECTRAL``, ``COUPLED``, ``MODAL_AMOR``.

All share ``psi_drive_instant(K, mu, state, J)`` / ``psi_drive(..., history)`` so ``UniPF_Frac``
binds them uniformly; unused ``K``/``mu`` are kept for that symmetry. ``psi_drive`` applies the
irreversibility ``max(J psi, history)``. Voigt order (xx, yy, zz, xy, xz, yz), tensorial shears.
"""

import taichi as ti


@ti.data_oriented
class ASB:
    """Deviatoric (shear-band) drive from Cauchy stress."""

    def __init__(self, decomp):
        self.decomp = decomp

    @ti.func
    def psi_drive_instant(self, K, mu, sigma, J):
        """Raw deviatoric drive ``J psi_dev(sigma)``, no history max."""
        dv = self.decomp.deviatoric_energy_from_stress(mu, sigma)
        return J * dv

    @ti.func
    def psi_drive(self, K, mu, sigma, J, history):
        """Deviatoric drive with history max."""
        return ti.max(self.psi_drive_instant(K, mu, sigma, J), history)

    @ti.func
    def psi_drive_instant_effective(self, K, mu, sigma_degraded, J, g):
        r"""Deviatoric drive of the EFFECTIVE stress recovered from a ``g``-degraded stress.

        ``psi`` is quadratic in stress, so a degraded stress would give ``g^2 psi_eff`` and damage
        would suppress its own drive. Dividing the stress (not the energy) by ``g >= kappa > 0``
        avoids f32 underflow of ``sigma':sigma'``. ``mu`` is the undegraded modulus.
        """
        return self.psi_drive_instant(K, mu, sigma_degraded / g, J)

    @ti.func
    def psi_drive_effective(self, K, mu, sigma_degraded, J, g, history):
        """History-clamped ``psi_drive_instant_effective``."""
        return ti.max(self.psi_drive_instant_effective(K, mu, sigma_degraded, J, g), history)


@ti.data_oriented
class SPALL:
    """Tensile volumetric (spall) drive from strain."""

    def __init__(self, decomp, use_EOS=False):
        self.decomp = decomp
        self.use_EOS = use_EOS

    @ti.func
    def psi_drive_instant(self, K, mu, eps, J):
        """Raw tensile volumetric drive ``J psi_vol+(eps)``, no history max."""
        vp = self.decomp.volumetric_energy_tensile(K, eps)
        return J * vp

    @ti.func
    def psi_drive(self, K, mu, eps, J, history):
        """Tensile volumetric drive with history max; see lesson L016."""
        return ti.max(self.psi_drive_instant(K, mu, eps, J), history)


@ti.data_oriented
class SPECTRAL:
    """Miehe tensile spectral drive; changes only the PF drive, not the stress degradation."""

    def __init__(self, decomp):
        self.decomp = decomp

    @ti.func
    def psi_drive_instant(self, K, mu, strain, J):
        """Return ``J * psi_plus(strain)`` without a history maximum."""
        return J * self.decomp.spectral_psi_plus(K, mu, strain)

    @ti.func
    def psi_drive(self, K, mu, strain, J, history):
        """Irreversible spectral drive; ``strain`` is tensorial Voigt strain, not damaged stress."""
        return ti.max(self.psi_drive_instant(K, mu, strain, J), history)


@ti.data_oriented
class COUPLED:
    """Coupled ASB + spall adapter: ``drive_mode='dev'`` (stress input) or ``'vol+'`` (strain input)."""

    def __init__(self, decomp, use_EOS=False, drive_mode="dev"):
        self.decomp = decomp
        self.use_EOS = use_EOS
        if drive_mode not in ("dev", "vol+"):
            raise ValueError(f"COUPLED drive_mode must be 'dev' or 'vol+', got {drive_mode!r}")
        self.drive_mode = drive_mode

    @ti.func
    def psi_drive_instant(self, K, mu, state, J):
        """Raw drive of the configured branch, no history max."""
        raw = 0.0
        if ti.static(self.drive_mode == "dev"):
            dv = self.decomp.deviatoric_energy_from_stress(mu, state)
            raw = J * dv
        else:
            vp = self.decomp.volumetric_energy_tensile(K, state)
            raw = J * vp
        return raw

    @ti.func
    def psi_drive(self, K, mu, state, J, history):
        """Drive of the configured branch with history max."""
        return ti.max(self.psi_drive_instant(K, mu, state, J), history)

    @ti.func
    def psi_drive_instant_effective(self, K, mu, state_degraded, J, g):
        """Undegraded drive: ``'dev'`` divides the stress by ``g`` (as ASB); ``'vol+'`` ignores ``g``
        (strain carries no degradation)."""
        raw = 0.0
        if ti.static(self.drive_mode == "dev"):
            raw = self.psi_drive_instant(K, mu, state_degraded / g, J)
        else:
            raw = self.psi_drive_instant(K, mu, state_degraded, J)
        return raw

    @ti.func
    def psi_drive_effective(self, K, mu, state_degraded, J, g, history):
        """History-clamped twin of :meth:`psi_drive_instant_effective`."""
        return ti.max(self.psi_drive_instant_effective(K, mu, state_degraded, J, g), history)

    @ti.func
    def psi_drive_asb(self, K, mu, sigma, J, history):
        """Deviatoric drive with history max."""
        dv = self.decomp.deviatoric_energy_from_stress(mu, sigma)
        return ti.max(J * dv, history)

    @ti.func
    def psi_drive_spall(self, K, mu, eps, J, history):
        """Tensile volumetric drive with history max."""
        vp = self.decomp.volumetric_energy_tensile(K, eps)
        return ti.max(J * vp, history)


@ti.data_oriented
class MODAL_AMOR:
    """Modal-Amor tensile drive (isotropic limit Amor, not Miehe) from a ``ModalAmorModes`` image.

    ``modes`` must be the same object ``ModalAmorDamage`` uses, else ``sigma != dpsi/deps``.
    """

    def __init__(self, decomp, modes):
        self.decomp = decomp
        self.modes = modes

    @ti.func
    def psi_drive_instant(self, K, mu, strain, J):
        """Return ``J psi_plus(strain)`` (tensorial Voigt strain), no history max."""
        psi_plus, _ = self.modes.energy_parts(self.modes.mandel_from_voigt(strain))
        return J * psi_plus

    @ti.func
    def psi_drive_parts_instant(self, K, mu, strain, J):
        """Return ``J (psi_traceful_open, psi_traceless)``, the two halves of ``psi_plus``."""
        traceful_open, traceless, _ = self.modes.energy_parts_dev(
            self.modes.mandel_from_voigt(strain)
        )
        return J * traceful_open, J * traceless

    @ti.func
    def psi_drive(self, K, mu, strain, J, history):
        """Irreversible modal-Amor drive with history max."""
        return ti.max(self.psi_drive_instant(K, mu, strain, J), history)

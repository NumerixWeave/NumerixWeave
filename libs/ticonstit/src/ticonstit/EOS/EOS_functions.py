"""Mie-Grueneisen equation of state (``EOS_functions``) for pressure from volumetric strain and energy.

``Vol_strain = rho/rho0 - 1`` (compression positive); pressure is positive in compression.
The tensile volumetric energies of the phase-field spall drive (Zhang 2023 eq. 19,
``psi+ = -int H(-p) p d ln J``) sit next to the pressure: the closed-form cold branch
``cold_tensile_energy`` and the path increment ``tensile_energy_increment``.
"""

import taichi as ti
import taichi.math as tm


@ti.func
def cold_tensile_energy(K_vol, lnJ):
    r"""Tensile cold energy ``psi+ = K_vol (ln J + 1/J - 1)`` for ``J > 1``, else 0 [J/m^3].

    The integral ``-int_0^{ln J} p_c d(ln J')`` of the tensile cold branch
    ``p_c = K_vol (1/J' - 1)`` (``Vol_strain = 1/J - 1 < 0``). It is ``K_vol/2 ln^2 J`` to second
    order, the small-strain ``K/2 <tr eps>+^2``. Below ``ln J = 0.01`` the closed form cancels
    (``x + e^-x - 1 ~ x^2/2``), so the Taylor series to ``x^5`` (truncation ``< 1e-10`` rel.) is used.
    A function of J alone, so heated material at J > 1 and p >= 0 reads as tension (see lesson
    L20261107-tkzt).
    """
    x = ti.max(lnJ, 0.0)
    series = x * x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0 - x / 120.0)))
    return K_vol * ti.select(x < 0.01, series, x + tm.exp(-x) - 1.0)


# Parameter keys of ``EOS_functions`` (ticonstit spelling; apps translate their schema keys).
_PARAM_KEYS = ("rho0", "C0", "S1", "S2", "S3", "Gamma0", "a", "PSH")


@ti.data_oriented
class EOS_functions:
    def __init__(self, params, eos_type, float_ti=ti.f64, energy="plastic_work"):
        """``energy`` (Python str, read at JIT) selects the internal-energy update of the EOS return.

        ``"plastic_work"``: ``E`` gains the dissipated plastic work only; ``"full"``: also the
        volumetric work ``-p dJ`` per reference volume of the pressure the material carries
        (tension degraded by the spall factor; ``full_energy_update``,
        ``EVP_Uni._CPP_EOS_eff_impl``).
        """
        if energy not in ("plastic_work", "full"):
            raise ValueError(f"EOS energy must be 'plastic_work' or 'full'; got {energy!r}")
        self.energy_mode = energy
        self.float_ti = float_ti
        self.EOS_tmpl = ti.types.argpack(
            rho0=self.float_ti,  # reference density
            C0=self.float_ti,  # bulk sound speed
            S1=self.float_ti,  # S1..S3: Us-Up polynomial coefficients
            S2=self.float_ti,
            S3=self.float_ti,
            Gamma0=self.float_ti,  # reference Grueneisen parameter
            a=self.float_ti,  # volume correction to Gamma0 (0 recovers Zhang 2023)
            PSH=self.float_ti,  # pressure shift
        )

        self.params = self.fill_params(params)
        self._linear_hugoniot = params.get("S2", 0.0) == params.get("S3", 0.0) == 0.0
        self.eos_type = eos_type

        if eos_type == "Gruneisen":
            self.get_pressure = self.Gruneisen_eos
        else:
            raise ValueError(f"EOS type {eos_type} not recognized.")

    def fill_params(self, param_dict):
        """Pack ``param_dict`` (keys of ``_PARAM_KEYS``; absent ones take the defaults below).

        An unknown key raises: a misspelt one (``gamma0`` for ``Gamma0``) would otherwise fall back
        to its default silently.
        """
        unknown = sorted(set(param_dict) - set(_PARAM_KEYS))
        if unknown:
            raise ValueError(f"EOS params: unknown key(s) {unknown}; allowed {list(_PARAM_KEYS)}")
        return self.EOS_tmpl(
            rho0=param_dict.get("rho0", 1000.0),
            C0=param_dict.get("C0", 1500.0),
            S1=param_dict.get("S1", 1.0),
            S2=param_dict.get("S2", 0.0),
            S3=param_dict.get("S3", 0.0),
            Gamma0=param_dict.get("Gamma0", 1.5),
            a=param_dict.get("a", 0.0),
            PSH=param_dict.get("PSH", 0.0),
        )

    @ti.func
    def Gruneisen_eos(self, Vol_strain, Int_energy):
        r"""Pressure from ``chi = Vol_strain = rho/rho0 - 1`` and ``E = Int_energy`` [J/m^3].

        ``p = beta rho0 C0^2 chi + (Gamma0 + a chi) E + PSH``, ``E`` per unit REFERENCE volume,
        ``beta = 1`` in tension and in compression
        ``(1 + (1 - Gamma0/2) chi - (a/2) chi^2) / (1 - (S1 - 1) chi - S2 chi^2/(chi+1)
        - S3 chi^3/(chi+1)^2)^2`` (Zhang 2023 eqs. 29-30 with ``S2 = S3 = PSH = 0``; the
        LS-DYNA ``*EOS_GRUNEISEN`` form).

        see lesson L20261105-ykfs
        """
        # The branch temporary follows the EOS dtype. See lesson L20261112-mrea.
        beta = ti.cast(1.0, self.float_ti)
        if Vol_strain > 0.0:
            a, gamma = self.params.a, self.params.Gamma0
            numerator = 1 + (1 - 0.5 * gamma) * Vol_strain - 0.5 * a * Vol_strain * Vol_strain
            beta = numerator / tm.pow(self._compression_base(Vol_strain), 2.0)
        return (
            self.params.rho0 * self.params.C0 * self.params.C0 * Vol_strain * beta
            + self.energy_slope(Vol_strain) * Int_energy
            + self.params.PSH
        )

    @ti.func
    def _compression_base(self, chi):
        slope = self.params.S1 - 1.0
        if ti.static(not self._linear_hugoniot):
            ratio = chi / (chi + 1.0)
            slope += self.params.S2 * ratio + self.params.S3 * ratio * ratio
        return 1.0 - slope * chi

    @ti.func
    def _is_finite(self, value):
        # Check the exponent bits so this also works with fast math enabled.
        finite = False
        if ti.static(self.float_ti == ti.f32):
            bits = ti.bit_cast(ti.cast(value, ti.f32), ti.u32)
            finite = ((bits >> 23) & 0xFF) != 0xFF
        else:
            bits = ti.bit_cast(ti.cast(value, ti.f64), ti.u64)
            finite = ((bits >> 52) & 0x7FF) != 0x7FF
        return finite

    @ti.func
    def _valid_cold_endpoint(self, chi):
        valid = self._is_finite(chi)
        if valid and chi > 0.0:
            base = self._compression_base(chi)
            valid = self._is_finite(base) and base > 0.0
        return valid

    @ti.func
    def full_energy_denominator(self, J_n, J_np1, chi_np1, weight=1.0):
        """Denominator ``1 + weight Gamma dJ / 2`` of the affine end-energy equation.

        ``weight`` is the factor on the end-of-step pressure in the trapezoidal work: 1 for the
        undegraded pressure, the spall degradation ``wt`` on the tensile branch. The denominator
        is affine in ``weight`` and equals 1 at ``weight = 0``, so a positive value at
        ``weight = 1`` implies a positive value for every ``weight`` in ``[0, 1]``.
        """
        return 1.0 + 0.5 * weight * self.energy_slope(chi_np1) * (J_np1 - J_n)

    @ti.func
    def full_energy_update(self, E_q, p_n_carried, J_n, J_np1, chi_np1, wt):
        r"""End-of-step energy of the trapezoidal first law with the carried pressure.

        Solves ``E = E_q - (p_n^c + p_np1^c) (J_np1 - J_n) / 2`` per reference volume, where
        ``E_q`` is the start-of-step energy plus the step's heat, ``p_n^c`` the start-of-step
        carried pressure and ``p_np1^c = c p(chi_np1, E)`` the end-of-step one, ``c = wt`` in
        tension (``p < 0``) and ``c = 1`` in compression: the pressure the degraded material
        carries. ``p = A + Gamma E`` is affine in ``E``, so each branch has the closed form
        ``E_c = (E_q - (p_n^c + c A) dJ / 2) / (1 + c Gamma dJ / 2)``.

        The end pressure of either branch is ``(A + Gamma R) / (1 + c Gamma dJ / 2)`` with
        ``R = E_q - p_n^c dJ / 2``, so with positive denominators both branches give the same
        sign and exactly one is consistent with its own sign assumption; at ``A + Gamma R = 0``
        both are, with the same ``E``. The compression branch is kept when its pressure is
        ``>= 0``, else the tension branch when its pressure is ``<= 0``; if neither holds (a
        nonpositive denominator, or round-off at ``p ~ 0``) the end pressure is taken as zero,
        ``E = -A / Gamma``. With ``wt = 1`` both branches coincide bit for bit with the
        undegraded update.
        """
        dJ = J_np1 - J_n
        A = self.get_pressure(chi_np1, 0.0)
        gamma = self.energy_slope(chi_np1)
        E_comp = (E_q - 0.5 * (p_n_carried + A) * dJ) / self.full_energy_denominator(
            J_n, J_np1, chi_np1
        )
        E_tens = (E_q - 0.5 * (p_n_carried + wt * A) * dJ) / self.full_energy_denominator(
            J_n, J_np1, chi_np1, wt
        )
        E_np1 = E_comp
        if A + gamma * E_comp >= 0.0:
            E_np1 = E_comp
        elif A + gamma * E_tens <= 0.0:
            E_np1 = E_tens
        else:
            # Only reachable with gamma != 0: at gamma = 0 both branches give p = A.
            E_np1 = -A / gamma
        return E_np1

    @ti.func
    def full_energy_step_is_valid(self, J_n, J_np1):
        """Check the reference-connected branch for a linear Us–Up Hugoniot.

        In compression the cold denominator base is affine in chi. Positive endpoint bases
        keep the path from the reference and the logarithmic midpoint on that branch.
        Higher-order Hugoniot curves require an interior check. See lesson L20261112-1d13.
        """
        valid = False
        if ti.static(self._linear_hugoniot):
            if self._is_finite(J_n) and self._is_finite(J_np1) and J_n > 0.0 and J_np1 > 0.0:
                chi_n, chi_np1 = 1.0 / J_n - 1.0, 1.0 / J_np1 - 1.0
                if self._valid_cold_endpoint(chi_n) and self._valid_cold_endpoint(chi_np1):
                    denominator = self.full_energy_denominator(J_n, J_np1, chi_np1)
                    valid = self._is_finite(denominator) and denominator > 0.0
        return valid

    @ti.func
    def energy_slope(self, Vol_strain):
        r"""``dp/dE = Gamma0 + a chi`` of ``Gruneisen_eos`` (the pressure is linear in ``E``)."""
        return self.params.Gamma0 + self.params.a * Vol_strain

    @ti.func
    def tensile_energy_increment(self, lnJ_n, lnJ_np1, Int_energy):
        r"""Path increment ``-H(-p) p dlnJ`` of the tensile volumetric energy (Zhang 2023 eq. 19).

        Midpoint rule: the full pressure (cold + ``Gamma0 (1 + mu) E``) at ``(ln J_n + ln J_np1)/2``
        and the end-of-step internal energy. Compression (``p > 0``) contributes nothing; a
        tensile unload (``dlnJ < 0`` at ``p < 0``) releases energy, so the running sum is the state
        energy and irreversibility belongs to the caller's history max.
        """
        lnJ_mid = 0.5 * (lnJ_n + lnJ_np1)
        p_mid = self.get_pressure(tm.exp(-lnJ_mid) - 1.0, Int_energy)
        return -ti.min(p_mid, 0.0) * (lnJ_np1 - lnJ_n)

    def volumetric_tangent_reference(self) -> float:
        """Reference-state bulk modulus ``rho0 * C0^2`` (``dp/dmu`` at ``mu = 0``), e.g. for ``l_ch``."""
        return float(self.params.rho0) * float(self.params.C0) ** 2

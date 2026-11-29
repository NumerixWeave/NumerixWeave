"""Chu-Needleman void-nucleation hooks for the GTN integrator.

Strain: ``A = fN/(sN sqrt(2 pi)) exp(-((peeq - epsN)/sN)^2 / 2)``, ``peeq`` = MATRIX eq. plastic
strain; ``A`` multiplies the matrix plastic strain increment and ``sN`` is dimensionless.
Stress: ``B`` is the same Gaussian form in ``(sig_bar + p - sigN)`` times the gate
``isnuc`` in {0, 1}; its amplitude, mean and width belong to the stress law alone (``sN`` and
``sigN`` in stress units). ``dB/dp = dB/dsig_bar``. Hooks return ``(rate, d rate)``. The
integrator multiplies ``B`` by ``max(sig_bar + p - chi, 0)`` with ``chi`` the running maximum
of ``sig_bar + p``, so the hook itself never sees the loading history; ``isnuc = 0`` only
switches the point off.
"""

import math

import taichi as ti

# Gaussian exponent floor: far tails underflow to 0 instead of inf/NaN; must match the oracle.
_EXP_ARG_MIN: float = -350.0
# Palette hooks form f_N / (s_N * sqrt(2 pi)) with the same grouping as the host
# prefactor so the single-group palette result is bit-identical.
_SQRT_2PI: float = math.sqrt(2.0 * math.pi)


@ti.data_oriented
class StrainNucleationGaussian:
    """Strain-controlled Chu-Needleman nucleation hook.

    Args:
        f_N: nucleable void volume fraction of the strain law.
        s_N: standard deviation of the matrix strain (dimensionless).
        eps_N: mean nucleation (matrix) strain.
        ti_type: must match the dtype of the values passed to the ``@ti.func``
            methods; every constant is cast through it.
    """

    def __init__(self, f_N: float, s_N: float, eps_N: float, ti_type=ti.f64):
        self.float_ti = ti_type
        self.f_N = float(f_N)
        self.s_N = float(s_N)
        self.eps_N = float(eps_N)
        self._prefactor = float(f_N) / (float(s_N) * math.sqrt(2.0 * math.pi))

    @ti.func
    def strain_rate(self, peeq):  # type: ignore[override]
        """``(A, dA/dpeeq)`` for matrix equivalent plastic strain ``peeq``."""
        prefactor = ti.cast(self._prefactor, self.float_ti)
        sN = ti.cast(self.s_N, self.float_ti)
        eN = ti.cast(self.eps_N, self.float_ti)
        exp_floor = ti.cast(_EXP_ARG_MIN, self.float_ti)

        z_arg = (peeq - eN) / sN
        z = ti.cast(-0.5, self.float_ti) * (z_arg * z_arg)
        z_clamped = ti.max(z, exp_floor)
        A = prefactor * ti.exp(z_clamped)
        dA = -(peeq - eN) / (sN * sN) * A
        return A, dA

    @ti.func
    def strain_rate_p(self, peeq, f_N, s_N, eps_N):  # type: ignore[override]
        """Palette ``(A, dA)`` with per-element ``(f_N, s_N, eps_N)``."""
        sqrt2pi = ti.cast(_SQRT_2PI, self.float_ti)
        exp_floor = ti.cast(_EXP_ARG_MIN, self.float_ti)
        prefactor = f_N / (s_N * sqrt2pi)
        z_arg = (peeq - eps_N) / s_N
        z = ti.cast(-0.5, self.float_ti) * (z_arg * z_arg)
        z_clamped = ti.max(z, exp_floor)
        A = prefactor * ti.exp(z_clamped)
        dA = -(peeq - eps_N) / (s_N * s_N) * A
        return A, dA


@ti.data_oriented
class StressNucleationGaussian:
    """Stress-controlled Chu-Needleman nucleation hook.

    Args:
        f_N: nucleable void volume fraction of the stress law.
        s_N: standard deviation of ``sig_bar + p``, in stress units.
        sig_N: mean nucleation stress, in ``sig_bar + p`` (stress units).
        ti_type: must match the dtype of the values passed to the ``@ti.func``
            methods; every constant is cast through it.
    """

    def __init__(self, f_N: float, s_N: float, sig_N: float, ti_type=ti.f64):
        self.float_ti = ti_type
        self.f_N = float(f_N)
        self.s_N = float(s_N)
        self.sig_N = float(sig_N)
        self._prefactor = float(f_N) / (float(s_N) * math.sqrt(2.0 * math.pi))

    @ti.func
    def stress_rate(self, sig_bar, p, isnuc):  # type: ignore[override]
        """``(B, dB/dp)``; ``p = sigma_kk / 3``; ``isnuc = 0`` returns ``(0, 0)``."""
        prefactor = ti.cast(self._prefactor, self.float_ti)
        sN = ti.cast(self.s_N, self.float_ti)
        sigN = ti.cast(self.sig_N, self.float_ti)
        exp_floor = ti.cast(_EXP_ARG_MIN, self.float_ti)

        z_arg = (sig_bar + p - sigN) / sN
        z = ti.cast(-0.5, self.float_ti) * (z_arg * z_arg)
        z_clamped = ti.max(z, exp_floor)
        gate = ti.cast(isnuc, self.float_ti)
        B = prefactor * ti.exp(z_clamped) * gate
        dB = -(sig_bar + p - sigN) / (sN * sN) * B
        return B, dB

    @ti.func
    def stress_rate_p(self, sig_bar, p, isnuc, f_N, s_N, sig_N):  # type: ignore[override]
        """Palette ``(B, dB)`` with per-element ``(f_N, s_N, sig_N)``."""
        sqrt2pi = ti.cast(_SQRT_2PI, self.float_ti)
        exp_floor = ti.cast(_EXP_ARG_MIN, self.float_ti)
        prefactor = f_N / (s_N * sqrt2pi)
        z_arg = (sig_bar + p - sig_N) / s_N
        z = ti.cast(-0.5, self.float_ti) * (z_arg * z_arg)
        z_clamped = ti.max(z, exp_floor)
        gate = ti.cast(isnuc, self.float_ti)
        B = prefactor * ti.exp(z_clamped) * gate
        dB = -(sig_bar + p - sig_N) / (s_N * s_N) * B
        return B, dB


@ti.data_oriented
class ZeroNucleation:
    """Disabled-nucleation stub: every rate returns ``(0, 0)`` in ``ti_type``."""

    def __init__(self, ti_type=ti.f64):
        self.float_ti = ti_type

    @ti.func
    def strain_rate(self, peeq):  # type: ignore[override]
        """Disabled strain nucleation — returns (0, 0)."""
        zero = ti.cast(0.0, self.float_ti)
        return zero, zero

    @ti.func
    def stress_rate(self, sig_bar, p, isnuc):  # type: ignore[override]
        """Disabled stress nucleation — returns (0, 0)."""
        zero = ti.cast(0.0, self.float_ti)
        return zero, zero

    @ti.func
    def strain_rate_p(self, peeq, f_N, s_N, eps_N):  # type: ignore[override]
        """Disabled palette strain nucleation — returns (0, 0)."""
        zero = ti.cast(0.0, self.float_ti)
        return zero, zero

    @ti.func
    def stress_rate_p(self, sig_bar, p, isnuc, f_N, s_N, sig_N):  # type: ignore[override]
        """Disabled palette stress nucleation — returns (0, 0)."""
        zero = ti.cast(0.0, self.float_ti)
        return zero, zero


@ti.data_oriented
class NucleationBundle:
    """Strain + stress nucleation hook; disable a side by injecting :class:`ZeroNucleation`.

    Use :meth:`both`, :meth:`strain_only` or :meth:`stress_only`.
    """

    def __init__(self, strain_hook, stress_hook, ti_type=ti.f64):
        self.float_ti = ti_type
        self._strain = strain_hook
        self._stress = stress_hook

    @classmethod
    def both(
        cls,
        f_N: float,
        s_N: float,
        eps_N: float,
        sig_N: float,
        ti_type=ti.f64,
        *,
        f_N_stress: float,
        s_N_stress: float,
    ) -> "NucleationBundle":
        """Both strain and stress Chu-Needleman laws active.

        ``f_N``/``s_N``/``eps_N`` are the strain law (``s_N`` dimensionless);
        ``f_N_stress``/``s_N_stress``/``sig_N`` are the stress law, with ``s_N_stress`` and
        ``sig_N`` in the model's stress unit. The stress amplitude and width are
        keyword-only and required: the strain values are never reused for the stress law.
        """
        return cls(
            StrainNucleationGaussian(f_N, s_N, eps_N, ti_type),
            StressNucleationGaussian(f_N_stress, s_N_stress, sig_N, ti_type),
            ti_type,
        )

    @classmethod
    def strain_only(
        cls,
        f_N: float,
        s_N: float,
        eps_N: float,
        ti_type=ti.f64,
    ) -> "NucleationBundle":
        """Strain nucleation only; stress nucleation is disabled (ZeroNucleation)."""
        return cls(
            StrainNucleationGaussian(f_N, s_N, eps_N, ti_type),
            ZeroNucleation(ti_type),
            ti_type,
        )

    @classmethod
    def stress_only(
        cls,
        f_N: float,
        s_N: float,
        sig_N: float,
        ti_type=ti.f64,
    ) -> "NucleationBundle":
        """Stress nucleation only; strain nucleation is disabled (ZeroNucleation)."""
        return cls(
            ZeroNucleation(ti_type),
            StressNucleationGaussian(f_N, s_N, sig_N, ti_type),
            ti_type,
        )

    @ti.func
    def strain_rate(self, peeq):  # type: ignore[override]
        """Aggregated strain nucleation rate ``(A, dA)``."""
        return self._strain.strain_rate(peeq)

    @ti.func
    def stress_rate(self, sig_bar, p, isnuc):  # type: ignore[override]
        """Aggregated stress nucleation rate ``(B, dB)``."""
        return self._stress.stress_rate(sig_bar, p, isnuc)

    @ti.func
    def strain_rate_p(self, peeq, f_N, s_N, eps_N):  # type: ignore[override]
        """Aggregated palette strain nucleation ``(A, dA)``."""
        return self._strain.strain_rate_p(peeq, f_N, s_N, eps_N)

    @ti.func
    def stress_rate_p(self, sig_bar, p, isnuc, f_N, s_N, sig_N):  # type: ignore[override]
        """Aggregated palette stress nucleation ``(B, dB)``."""
        return self._stress.stress_rate_p(sig_bar, p, isnuc, f_N, s_N, sig_N)

# HAND-AUTHORED TRANSITIONAL CARRIER — not machine-generated. source_hash: 7b5af3a8bb79c2e44e0055a7076dd2c9de2ce8c75eb2e262b80bb4e0232d557f
"""Swift–Voce isotropic hardening carrier :class:`SwiftVoce` (``VoceHardeningModel`` contract).

``R(p) = sigma0 + Qsat(1 − exp(−b p)) + K((p + p0)^n − p0^n)``; ``K = 0`` is exactly Voce.
Rate ``H = (1 + edot/edot0)^m`` and thermal ``Q = exp(−alpha(T − T_ref))`` factors are 1 when
their parameters are absent. ``H`` is 1 at ``edot = 0``, never below 1, has a finite slope there
and tends to ``(edot/edot0)^m`` for ``edot >> edot0``. ``source_hash`` is the SHA-256 of the formula string, not of
this file. ``exp(−b p)`` is unguarded: ``p ≥ 0`` is assumed. Imports only Taichi (``INV-DG-1``).
"""

import taichi as ti


@ti.data_oriented
class SwiftVoce:
    """Swift–Voce carrier.

    ``params_dict`` requires ``sigma0``, ``Q_inf`` (or ``Q``) and ``b``; optional
    ``K`` (default 0), ``n`` (0.5), ``p0`` (1e-4); ``edot0`` + ``m`` enable the
    rate factor, ``alpha`` + ``T_ref`` the thermal factor.
    """

    # The Swift base is shifted, max(p + p0, 0) + 1e-12, and get_dR is the exact derivative
    # of get_R: the form MechDSL's generator emits for a fractional power of the plastic
    # strain. A floor max(p + p0, 1e-12) applied to R and dR separately would leave R flat
    # below the floor for p0 = 0 while dR stayed K·n·1e-12^(n−1), and the radial return from
    # a virgin point stalls on that pair. The parameter power p0^n is not differentiated, so
    # it keeps the floor max(p0, 1e-12). R(0) = sigma0 + K((p0 + 1e-12)^n − max(p0, 1e-12)^n):
    # exactly sigma0 for p0 = 0, and about sigma0 + K·n·p0^(n−1)·1e-12 for p0 ≫ 1e-12.
    _POW_FLOOR: float = 1e-12

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type

        self.sigma0 = float(params_dict["sigma0"])
        # ``Qsat``, not ``Q``, to stay distinct from the thermal factor get_Q(T).
        if "Q_inf" in params_dict:
            self.Qsat = float(params_dict["Q_inf"])
        else:
            self.Qsat = float(params_dict["Q"])
        self.b = float(params_dict["b"])

        self.K = float(params_dict.get("K", 0.0))
        self.n = float(params_dict.get("n", 0.5))
        self.p0 = float(params_dict.get("p0", 1.0e-4))

        self._has_rate = ("edot0" in params_dict) and ("m" in params_dict)
        self.edot0 = float(params_dict.get("edot0", 1.0))
        self.m = float(params_dict.get("m", 0.0))

        self._has_thermal = ("alpha" in params_dict) and ("T_ref" in params_dict)
        self.alpha = float(params_dict.get("alpha", 0.0))
        self.T_ref = float(params_dict.get("T_ref", 0.0))

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        base = ti.max(peeq + self.p0, 0.0) + 1e-12
        p0_base = ti.max(self.p0, self._POW_FLOOR)
        return yield_scale * (
            self.sigma0
            + self.Qsat * (1.0 - ti.exp(-self.b * peeq))
            + self.K * (ti.pow(base, self.n) - ti.pow(p0_base, self.n))
        )

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        base = ti.max(peeq + self.p0, 0.0) + 1e-12
        return yield_scale * (
            self.Qsat * self.b * ti.exp(-self.b * peeq)
            + self.K * self.n * ti.pow(base, self.n - 1.0)
        )

    @ti.func
    def get_H(self, edot):
        result = 1.0
        if ti.static(self._has_rate):
            # ti.max keeps a round-off negative rate from putting the base below 1.
            result = ti.pow(1.0 + ti.max(edot, 0.0) / self.edot0, self.m)
        return result

    @ti.func
    def get_dH(self, edot):
        result = 0.0
        if ti.static(self._has_rate):
            base = 1.0 + ti.max(edot, 0.0) / self.edot0
            result = self.m * ti.pow(base, self.m - 1.0) / self.edot0
        return result

    @ti.func
    def get_Q(self, T):
        result = 1.0
        if ti.static(self._has_thermal):
            result = ti.exp(-self.alpha * (T - self.T_ref))
        return result

    @ti.func
    def get_dQ(self, T):
        result = 0.0
        if ti.static(self._has_thermal):
            result = -self.alpha * ti.exp(-self.alpha * (T - self.T_ref))
        return result

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        R = self.get_R(peeq, yield_scale)
        dR = self.get_dR(peeq, yield_scale)
        rate = self.get_H(edot)
        drate = self.get_dH(edot)
        thermal = self.get_Q(T)
        dthermal = self.get_dQ(T)
        return R, rate, thermal, dR, drate, dthermal

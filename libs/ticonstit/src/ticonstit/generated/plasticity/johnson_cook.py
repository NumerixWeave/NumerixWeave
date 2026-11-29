# HAND-AUTHORED TRANSITIONAL CARRIER — not machine-generated. source_hash: 596bd918bb02c7c8ae47fad17ac3e1d3033296d143519019e5b7f3f2b92b264f
"""Johnson–Cook isotropic hardening carrier for ``laws/plasticity/johnson_cook.yaml``.

``R = A + B·p^n_JC``, ``H = 1 + C_JC·log(edot/edot_ref)``, ``Q = 1 − T*^m_JC`` with
``T* = (T − T_ref)/(T_melt − T_ref)`` clamped to ``[0, 1]``. Registered as
``"JohnsonCookGenerated"``: the name ``"JohnsonCook"`` belongs to
``Stress_models.PlasticityModels.JohnsonCook``, which uses different parameter keys.
The constructor rejects parameters outside the spec's ``constraints``.
"""

import taichi as ti


@ti.data_oriented
class JohnsonCook:
    """Johnson–Cook carrier; ``params_dict`` needs ``A, B`` (Pa), ``n_JC, C_JC, m_JC``, ``T_ref, T_melt`` (K), ``edot_ref`` (1/s)."""

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.A = float(params_dict["A"])
        self.B = float(params_dict["B"])
        self.n_JC = float(params_dict["n_JC"])
        self.C_JC = float(params_dict["C_JC"])
        self.m_JC = float(params_dict["m_JC"])
        self.T_ref = float(params_dict["T_ref"])
        self.T_melt = float(params_dict["T_melt"])
        self.edot_ref = float(params_dict["edot_ref"])
        self._validate()

    def _validate(self):
        """Apply the ``constraints`` of ``laws/plasticity/johnson_cook.yaml``.

        The bounds match the hand-written ``Stress_models.PlasticityModels.JohnsonCook``.
        NaN fails every check.
        """
        # edot_ref divides the rate ratio; m_JC = 0 makes Q = 0 and removes all strength.
        for name in ("edot_ref", "m_JC"):
            value = getattr(self, name)
            if not (value > 0.0):
                raise ValueError(
                    f"JohnsonCookGenerated requires {name} > 0 (got {value!r}); a "
                    "non-positive value drives a divide-by-zero or an out-of-domain power"
                )
        # A negative exponent gives pow(0, negative) = inf at p = 0.
        for name in ("B", "n_JC", "C_JC"):
            value = getattr(self, name)
            if not (value >= 0.0):
                raise ValueError(
                    f"JohnsonCookGenerated requires {name} >= 0 (got {value!r}); a "
                    "negative coefficient or exponent violates the material contract"
                )
        if not (self.T_melt > self.T_ref):
            raise ValueError(
                "JohnsonCookGenerated requires T_melt > T_ref (got "
                f"T_melt={self.T_melt!r}, T_ref={self.T_ref!r}); a non-positive interval "
                "makes the thermal-softening denominator degenerate"
            )

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        # Floored base keeps the n_JC < 1 derivative finite at peeq -> 0.
        return yield_scale * (self.A + self.B * ti.pow(ti.max(peeq, 1e-12), self.n_JC))

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        peeq_safe = ti.max(peeq, 1e-12)
        return yield_scale * (self.B * self.n_JC * ti.pow(peeq_safe, self.n_JC) / peeq_safe)

    @ti.func
    def get_H(self, edot):
        edot_ratio = ti.max(edot / self.edot_ref, 1e-12)
        return 1.0 + self.C_JC * ti.log(edot_ratio)

    @ti.func
    def get_dH(self, edot):
        edot_floor = 1e-12 * self.edot_ref
        edot_safe = ti.max(edot, edot_floor)
        return ti.select(edot > edot_floor, self.C_JC / edot_safe, 0.0)

    @ti.func
    def get_Q(self, T):
        denom = self.T_melt - self.T_ref + 1e-30
        theta = (T - self.T_ref) / denom
        theta_c = ti.max(0.0, ti.min(theta, 1.0))
        return 1.0 - ti.pow(theta_c, self.m_JC)

    @ti.func
    def get_dQ(self, T):
        denom = self.T_melt - self.T_ref + 1e-30
        theta = (T - self.T_ref) / denom
        # Nonzero only on the open (0, 1) window; theta_safe avoids 0**(m-1).
        inwin = (theta > 0.0) & (theta < 1.0)
        theta_safe = ti.max(theta, 1e-30)
        return ti.select(
            inwin,
            -self.m_JC * (1.0 / theta_safe) * ti.pow(theta_safe, self.m_JC) / denom,
            0.0,
        )

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        R = self.get_R(peeq, yield_scale)
        dR = self.get_dR(peeq, yield_scale)
        rate = self.get_H(edot)
        drate = self.get_dH(edot)
        thermal = self.get_Q(T)
        dthermal = self.get_dQ(T)
        return R, rate, thermal, dR, drate, dthermal

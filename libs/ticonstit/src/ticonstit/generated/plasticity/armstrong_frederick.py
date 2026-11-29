# HAND-AUTHORED TRANSITIONAL CARRIER — not machine-generated. source_hash: d0a4b24ded3cc7f376d54b77b90faba60bf1331b0397e521bb29bdd99ddcb5dc
"""Armstrong–Frederick single-backstress kinematic hardening carrier for ``laws/plasticity/armstrong_frederick.yaml``.

:class:`ArmstrongFrederick` implements the ``KinematicHardening_v1`` surface shared with
``Chaboche``: ``n_back``, ``C``/``gamma`` tuples, ``get_X``/``get_dX`` (monotonic closed
form), ``get_backstress_increment`` (``dX = C·dep − γ·X·|dep|``, valid through reversal),
and a constant yield radius ``get_R = sigma0``. Imports only Taichi (``INV-DG-1``).
"""

import taichi as ti


@ti.data_oriented
class ArmstrongFrederick:
    """Armstrong–Frederick carrier; ``params_dict`` needs ``C`` (Pa), ``gamma`` (> 0) and ``sigma0`` (Pa)."""

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type
        C = float(params_dict["C"])
        gamma = float(params_dict["gamma"])
        if gamma <= 0.0:
            raise ValueError(
                f"ArmstrongFrederick: 'gamma' must be > 0 (saturation rate), got {gamma!r}."
            )
        self.sigma0 = float(params_dict["sigma0"])
        # Length-1 tuples: the single-backstress case of the Chaboche surface.
        self.n_back = 1
        self.C = (C,)
        self.gamma = (gamma,)

    @ti.func
    def get_X(self, peeq):
        # X = (C/γ)(1 − exp(−γp)); valid for monotonic loading only.
        X = 0.0
        for i in ti.static(range(self.n_back)):
            c = self.C[i]
            g = self.gamma[i]
            X = X + (c / g) * (1.0 - ti.exp(-g * peeq))
        return X

    @ti.func
    def get_dX(self, peeq):
        dX = 0.0
        for i in ti.static(range(self.n_back)):
            c = self.C[i]
            g = self.gamma[i]
            dX = dX + c * ti.exp(-g * peeq)
        return dX

    @ti.func
    def get_backstress_increment(self, i: ti.template(), X_i, dep):
        # dX_i = C_i·dep − γ_i·X_i·|dep| for a signed plastic-strain increment dep.
        return self.C[i] * dep - self.gamma[i] * X_i * ti.abs(dep)

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * self.sigma0

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        return 0.0

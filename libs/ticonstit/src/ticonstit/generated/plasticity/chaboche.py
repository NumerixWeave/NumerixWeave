# HAND-AUTHORED TRANSITIONAL CARRIER — not machine-generated. source_hash: 5bab848682bb94aa4c3c4ee2f619eec45dd37cc7a4314cfaee19c2596eb03aab
"""Chaboche multi-backstress kinematic hardening carrier for ``laws/plasticity/chaboche.yaml``.

:class:`Chaboche` sums ``n_back ≥ 2`` Armstrong–Frederick backstresses
(``X = Σ (C_i/γ_i)(1 − exp(−γ_i p))`` monotonic; ``dX_i = C_i·dep − γ_i·X_i·|dep|``
incremental) with a Voce yield radius ``R = sigma0 + Q(1 − exp(−b p))``. Same
``KinematicHardening_v1`` surface as ``ArmstrongFrederick``; imports only Taichi (``INV-DG-1``).
"""

import taichi as ti


@ti.data_oriented
class Chaboche:
    """Chaboche carrier (``n_back ≥ 2``).

    ``params_dict`` gives the backstresses as ``backstress_parameters`` (a list
    of ``[C_i, gamma_i]``) or flat ``C1, gamma1, C2, gamma2, …``, plus ``sigma0``,
    ``Q`` (Pa) and ``b``. Every ``gamma_i`` and ``b`` must be > 0.
    """

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type

        if "backstress_parameters" in params_dict:
            pairs = params_dict["backstress_parameters"]
            C_list = [float(pair[0]) for pair in pairs]
            gamma_list = [float(pair[1]) for pair in pairs]
        else:
            C_list = []
            gamma_list = []
            i = 1
            while f"C{i}" in params_dict and f"gamma{i}" in params_dict:
                C_list.append(float(params_dict[f"C{i}"]))
                gamma_list.append(float(params_dict[f"gamma{i}"]))
                i += 1

        if len(C_list) < 2:
            raise ValueError(
                "Chaboche requires n_back >= 2 backstresses (a non-trivial "
                f"multi-backstress example), got {len(C_list)}."
            )
        for g in gamma_list:
            if g <= 0.0:
                raise ValueError(
                    f"Chaboche: every 'gamma_i' must be > 0 (saturation rate), got {gamma_list!r}."
                )

        self.n_back = len(C_list)
        self.C = tuple(C_list)
        self.gamma = tuple(gamma_list)

        self.sigma0 = float(params_dict["sigma0"])
        self.Q = float(params_dict["Q"])
        self.b = float(params_dict["b"])
        # b ≤ 0 makes the Voce radius unbounded or sign-flipped for p ≥ 0.
        if self.b <= 0.0:
            raise ValueError(f"Chaboche: 'b' (Voce saturation rate) must be > 0, got {self.b!r}.")

    @ti.func
    def get_X(self, peeq):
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
        return yield_scale * (self.sigma0 + self.Q * (1.0 - ti.exp(-self.b * peeq)))

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * (self.Q * self.b * ti.exp(-self.b * peeq))

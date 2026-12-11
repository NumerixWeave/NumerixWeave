# HAND-AUTHORED TRANSITIONAL CARRIER — not machine-generated. source_hash: 8e1d40a3b23b01c64ae43abd514a3235b244920be6f7fea64a7fc701a7f7c1d3
"""Zerilli–Armstrong hardening carrier :class:`ZerilliArmstrong` for ``laws/plasticity/zerilli_armstrong.yaml``.

BCC: ``σy = C0 + C1·E + C5·p^n``; FCC: ``σy = C0 + C2·√p·E`` with ``E = exp((−C3 + C4·log edot)·T)``.
``E`` couples ``T`` and ``edot`` additively, so it does not factor into ``R·H·Q``: the
full stress is ``R``, ``H = Q = 1``, and ``get_R``/``get_dR`` take ``(peeq, edot, T)``.
``eval_components`` keeps the common signature. Imports only Taichi (``INV-DG-1``).

``p^n`` (``n < 1``) and ``√p`` have an infinite slope at ``p = 0``. Their base is shifted to
``max(p, 0) + 1e-12`` and ``get_dR`` is the exact derivative of ``get_R``, the form MechDSL's
generator emits for a fractional power of the plastic strain. A floor ``max(p, 1e-12)``
applied to ``R`` and ``dR`` separately would leave ``R`` flat below the floor with a large
``dR``, and the radial return from a virgin point stalls on that pair. ``R(0)`` equals the
floored value.
"""

import taichi as ti


@ti.data_oriented
class ZerilliArmstrong:
    """Zerilli–Armstrong carrier.

    ``params_dict`` requires ``C0, C1, C2, C5`` (Pa), ``C3, C4`` (1/K) and ``n``;
    ``variant`` is ``"BCC"`` (default) or ``"FCC"``, fixed at compile time.
    """

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.C0 = float(params_dict["C0"])
        self.C1 = float(params_dict["C1"])
        self.C2 = float(params_dict["C2"])
        self.C3 = float(params_dict["C3"])
        self.C4 = float(params_dict["C4"])
        self.C5 = float(params_dict["C5"])
        self.n = float(params_dict["n"])

        variant = str(params_dict.get("variant", "BCC")).upper()
        if variant not in ("BCC", "FCC"):
            raise ValueError(
                f"ZerilliArmstrong: 'variant' must be 'BCC' or 'FCC', got {variant!r}."
            )
        self.variant = variant
        self._is_bcc = variant == "BCC"

    @ti.func
    def _thermal_activation(self, edot, T):
        # log floored so edot -> 0 stays finite; the exp is unguarded.
        edot_safe = ti.max(edot, 1e-12)
        return ti.exp((-self.C3 + self.C4 * ti.log(edot_safe)) * T)

    @ti.func
    def get_R(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        E = self._thermal_activation(edot, T)
        result = 0.0
        if ti.static(self._is_bcc):
            result = self.C0 + self.C1 * E + self.C5 * ti.pow((ti.max(peeq, 0.0) + 1e-12), self.n)
        else:  # FCC
            result = self.C0 + self.C2 * ti.sqrt(ti.max(peeq, 0.0) + 1e-12) * E
        return yield_scale * result

    @ti.func
    def get_dR(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        result = 0.0
        base = ti.max(peeq, 0.0) + 1e-12
        if ti.static(self._is_bcc):
            result = self.C5 * self.n * ti.pow(base, self.n) / base
        else:  # FCC
            E = self._thermal_activation(edot, T)
            result = self.C2 * E * 0.5 / ti.sqrt(base)
        return yield_scale * result

    @ti.func
    def get_H(self, edot):
        return 1.0

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_Q(self, T):
        return 1.0

    @ti.func
    def get_dQ(self, T):
        return 0.0

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        R = self.get_R(peeq, edot, T, yield_scale)
        dR = self.get_dR(peeq, edot, T, yield_scale)
        rate = self.get_H(edot)
        drate = self.get_dH(edot)
        thermal = self.get_Q(T)
        dthermal = self.get_dQ(T)
        return R, rate, thermal, dR, drate, dthermal

# HAND-AUTHORED TRANSITIONAL CARRIER — not machine-generated. source_hash: 3f2f3f180f0e37fbbaaeb7c1757628ce51b7efea4612ab879c0bfe71b66acefe
"""Tabulated isotropic hardening carrier :class:`TabulatedIsotropic` for ``laws/plasticity/tabulated_isotropic.yaml``.

``R(p)`` is the piecewise-linear interpolant of a ``(p, sigma_y)`` table, held flat
(``dR = 0``) outside the table range; ``H = Q = 1`` (rate-independent, isothermal).
Knots are Python tuples folded into the kernel; no field is allocated. ``INV-DG-1``.
"""

import itertools

import taichi as ti


@ti.data_oriented
class TabulatedIsotropic:
    """Piecewise-linear tabulated hardening carrier.

    ``params_dict`` gives ``table`` (rows ``[p, sigma_y]``) or parallel ``p`` and
    ``sigma_y`` sequences; ``p`` must be strictly increasing with at least 2 knots.
    """

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type

        if "table" in params_dict:
            rows = params_dict["table"]
            p_vals = [float(row[0]) for row in rows]
            sigma_vals = [float(row[1]) for row in rows]
        elif "p" in params_dict and "sigma_y" in params_dict:
            p_vals = [float(v) for v in params_dict["p"]]
            sigma_vals = [float(v) for v in params_dict["sigma_y"]]
        else:
            raise ValueError(
                "TabulatedIsotropic requires a 'table' ([[p, sigma_y], ...]) or "
                "parallel 'p' and 'sigma_y' sequences in params_dict."
            )

        if len(p_vals) != len(sigma_vals):
            raise ValueError(
                "TabulatedIsotropic: 'p' and 'sigma_y' must have equal length "
                f"(got {len(p_vals)} and {len(sigma_vals)})."
            )
        if len(p_vals) < 2:
            raise ValueError(
                "TabulatedIsotropic: table must have >= 2 knots for a "
                f"piecewise-linear interpolant (got {len(p_vals)})."
            )
        for lo, hi in itertools.pairwise(p_vals):
            if not (hi > lo):
                raise ValueError(
                    "TabulatedIsotropic: table 'p' column must be strictly "
                    f"increasing, got {p_vals!r}."
                )

        self._p = tuple(p_vals)
        self._sigma = tuple(sigma_vals)
        self._n = len(p_vals)
        self._n_seg = self._n - 1

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        R = self._sigma[0]
        for i in ti.static(range(self._n_seg)):
            p_lo = self._p[i]
            p_hi = self._p[i + 1]
            s_lo = self._sigma[i]
            s_hi = self._sigma[i + 1]
            slope = (s_hi - s_lo) / (p_hi - p_lo)
            seg_val = s_lo + slope * (peeq - p_lo)
            in_seg = (peeq >= p_lo) & (peeq < p_hi)
            R = ti.select(in_seg, seg_val, R)
        R = ti.select(peeq >= self._p[self._n_seg], self._sigma[self._n_seg], R)
        return yield_scale * R

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        dR = 0.0
        for i in ti.static(range(self._n_seg)):
            p_lo = self._p[i]
            p_hi = self._p[i + 1]
            slope = (self._sigma[i + 1] - self._sigma[i]) / (p_hi - p_lo)
            in_seg = (peeq >= p_lo) & (peeq < p_hi)
            dR = ti.select(in_seg, slope, dR)
        return yield_scale * dR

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
        R = self.get_R(peeq, yield_scale)
        dR = self.get_dR(peeq, yield_scale)
        rate = self.get_H(edot)
        drate = self.get_dH(edot)
        thermal = self.get_Q(T)
        dthermal = self.get_dQ(T)
        return R, rate, thermal, dR, drate, dthermal

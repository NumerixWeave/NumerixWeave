# HAND-AUTHORED TRANSITIONAL CARRIER — not machine-generated. source_hash: 5079617d7ec5c848b01fdb48426ac082550eee4856580870d4befec1a600ad29
"""Johnson–Cook isotropic hardening carrier for ``laws/plasticity/johnson_cook.yaml``.

``R = A + B·p^n_JC``, ``H = 1 + C_JC·log(1 + edot/edot_ref)``, ``Q = 1 − T*^m_JC`` with
``T* = (T − T_ref)/(T_melt − T_ref)`` clamped to ``[0, 1]``. ``H`` is 1 at ``edot = 0``, never
below 1, has the finite slope ``C_JC/edot_ref`` there and tends to ``1 + C_JC·log(edot/edot_ref)``
for ``edot >> edot_ref``. Registered as ``"JohnsonCookGenerated"``. This carrier owns the
Johnson–Cook formulas: ``Stress_models.PlasticityModels.JohnsonCook`` (registry name
``"JohnsonCook"``, keys ``n, C, edot0, m``) is a deprecated subclass that only renames keys.

Parameters go through a typed row (:mod:`ticonstit.param_rows`): every value must be a
finite real, and the row must satisfy the spec's ``constraints``. ``PARAM_NAMES`` fixes each
parameter's position in a row; the positions are the same in the alias, whose palettes and
runtime rows use its own key names. ``eval_components`` evaluates the default row through
``eval_components_params``, so a palette row and the carrier's own values give the same bits.

The hardening base is shifted, ``R = A + B·(max(p, 0) + 1e-12)^n_JC``, and ``get_dR`` is
its exact derivative: the form MechDSL's generator emits for a fractional power of the
plastic strain. ``p^n_JC`` (``n_JC < 1``) has an infinite slope at ``p = 0``; a floor
``max(p, 1e-12)`` applied to ``R`` and ``dR`` separately would leave ``R`` flat below the
floor while ``dR`` stayed ``B·n_JC·1e-12^(n_JC − 1)``, and the radial return from a virgin
point stalls on that pair. ``R(0) = A + B·1e-12^n_JC`` as with the floor; for ``p ≫ 1e-12``
the shift moves ``R`` by about ``B·n_JC·1e-12·p^(n_JC − 1)``.
"""

from typing import ClassVar

import taichi as ti

from ticonstit.param_rows import (
    ImmutableParamRow,
    make_param_type,
    require_nonneg,
    require_positive,
)


@ti.data_oriented
class JohnsonCook:
    """Johnson–Cook carrier; ``params_dict`` needs ``A, B`` (Pa), ``n_JC, C_JC, m_JC``, ``T_ref, T_melt`` (K), ``edot_ref`` (1/s)."""

    # Positions: A, B, strain exponent, rate coefficient, reference rate, thermal exponent,
    # T_ref, T_melt. A subclass may rename the keys but must keep this order.
    PARAM_NAMES: ClassVar[tuple] = ("A", "B", "n_JC", "C_JC", "edot_ref", "m_JC", "T_ref", "T_melt")
    REQUIRED_PARAMS: ClassVar[tuple] = PARAM_NAMES
    _PARAM_DEFAULTS: ClassVar[dict] = {}
    #: Name used in parameter errors.
    MODEL_NAME: ClassVar[str] = "JohnsonCookGenerated"
    #: Shift of the hardening base, ``(max(p, 0) + P0)^n_JC``.
    P0: ClassVar[float] = 1e-12

    # see lesson L20261130-9z9j
    # Tests hold independent numpy copies of this law (palette oracles, closed-form helpers); a
    # formula change must reach every copy. see lesson L20261130-favn

    @classmethod
    def make_param_type(cls, ti_type=ti.f64):
        """Taichi vector type for one Johnson–Cook parameter row."""
        return make_param_type(cls.PARAM_NAMES, ti_type)

    @classmethod
    def make_params(cls, mapping):
        """Return a validated row: finite values and the ``constraints`` of the spec.

        ``edot_ref > 0`` (it divides the rate ratio), ``m_JC > 0`` (``m_JC = 0`` makes
        ``Q = 0`` and removes all strength), ``B, n_JC, C_JC >= 0`` (a negative exponent gives
        ``pow(0, negative) = inf`` at ``p = 0``) and ``T_melt > T_ref``.
        """
        names = cls.PARAM_NAMES
        row = ImmutableParamRow(names, cls.REQUIRED_PARAMS, mapping, cls._PARAM_DEFAULTS)
        require_positive(cls.MODEL_NAME, row, (names[4], names[5]))
        require_nonneg(cls.MODEL_NAME, row, (names[1], names[2], names[3]))
        if not (row[names[7]] > row[names[6]]):
            raise ValueError(
                f"{cls.MODEL_NAME} requires {names[7]} > {names[6]} (got "
                f"{names[7]}={row[names[7]]!r}, {names[6]}={row[names[6]]!r}); a "
                "non-positive interval makes the thermal-softening denominator "
                "degenerate"
            )
        return row

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.default_param_row = self.make_params({k: params_dict[k] for k in self.PARAM_NAMES})
        values = self.default_param_row.values
        (
            self.A,
            self.B,
            self.n_JC,
            self.C_JC,
            self.edot_ref,
            self.m_JC,
            self.T_ref,
            self.T_melt,
        ) = values
        self.default_params = self.default_param_row.as_vector(ti_type)

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * (self.A + self.B * ti.pow(ti.max(peeq, 0.0) + self.P0, self.n_JC))

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        base = ti.max(peeq, 0.0) + self.P0
        return yield_scale * (self.B * self.n_JC * ti.pow(base, self.n_JC) / base)

    @ti.func
    def get_H(self, edot):
        # ti.max keeps a round-off negative rate out of the log's domain.
        return 1.0 + self.C_JC * ti.log(1.0 + ti.max(edot, 0.0) / self.edot_ref)

    @ti.func
    def get_dH(self, edot):
        return self.C_JC / (self.edot_ref + ti.max(edot, 0.0))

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
    def eval_components_params(self, peeq, edot, T, yield_scale, params):
        """``(R, H, Q, dR, dH, dQ)`` from a row in ``PARAM_NAMES`` order; term for term ``get_*``."""
        A = params[0]
        B = params[1]
        n = params[2]
        C = params[3]
        edot_ref = params[4]
        m = params[5]
        T_ref = params[6]
        T_melt = params[7]

        base = ti.max(peeq, 0.0) + self.P0
        R = yield_scale * (A + B * ti.pow(base, n))
        dR = yield_scale * (B * n * ti.pow(base, n) / base)

        edot_pos = ti.max(edot, 0.0)
        rate = 1.0 + C * ti.log(1.0 + edot_pos / edot_ref)
        drate = C / (edot_ref + edot_pos)

        denom = T_melt - T_ref + 1e-30
        theta = (T - T_ref) / denom
        theta_c = ti.max(0.0, ti.min(theta, 1.0))
        thermal = 1.0 - ti.pow(theta_c, m)
        inwin = (theta > 0.0) & (theta < 1.0)
        theta_safe = ti.max(theta, 1e-30)
        dthermal = ti.select(
            inwin,
            -m * (1.0 / theta_safe) * ti.pow(theta_safe, m) / denom,
            0.0,
        )
        return R, rate, thermal, dR, drate, dthermal

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        return self.eval_components_params(peeq, edot, T, yield_scale, self.default_params)

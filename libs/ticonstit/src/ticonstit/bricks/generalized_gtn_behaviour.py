"""Registered spatial porous behaviour ``GeneralizedAnisotropicGTNBehaviour`` (generalized GTN).

Composes existing components and adds the adiabatic temperature update; applications own
all point history.
"""

import math
from collections.abc import Mapping

import taichi as ti

from ticonstit.criteria import criterion_param_values
from ticonstit.registry import LawSpec, register

from .behaviour_contracts import SPATIAL_POROUS_BEHAVIOUR_CONTRACT, BehaviourCompatibility


@ti.data_oriented
class GeneralizedAnisotropicGTNBehaviour:
    """Spatial-Cauchy GTN return with fixed old PF damage and external orientation.

    Commit ``sigma_pre`` and the scalar state only when ``mechanical.converged == 1``; ``sigma``
    is the assembly output. The implicit tangent is unsymmetric; explicit mode gives zero tangents.

    Material values travel as data: the core runs in payload mode, and the GTN row and the
    payload (criterion row, hardening row and rate floor, elastic matrix, heating factor) come
    from a :class:`~ticonstit.GTN.generalized_palette.GeneralizedGTNPalette`. ``palette`` holds
    the constructor card as row 0 and :meth:`gather` reads it; :meth:`make_palette` builds a
    palette over other cards for the same compiled behaviour. A new card therefore reuses the
    compiled kernel. A hardening carrier without row support (not one of the four typed laws)
    keeps its values compiled in.

    Adiabatic heating (``heat_factor = QT/(rho cp) > 0``, ``rho`` the dense matrix density):
    on every converged return that advances the point, including the physical-failure
    commit, ``T_(n+1) = T_n + heat_factor * Delta W / (1 - f_(n+1))``. The core's plastic
    work ``Delta W = (1 - f) S Delta alpha`` weights each piece by its end porosity, which is
    ``f_(n+1)`` for an unsplit step, so the rise is the matrix work ``S Delta alpha`` over the
    porous point's heat capacity ``(1 - f) rho cp``. ``S`` is evaluated at ``T_n``: the
    softening of the rise acts on the next step. A numerical failure or an already failed
    point leaves ``T`` (and ``W``) unchanged. Whether heating is compiled in is fixed by the
    constructor's ``heat_factor > 0``; the factor itself is read from the payload. With
    heating compiled out the step is isothermal and every card must have a zero factor.
    """

    contract = SPATIAL_POROUS_BEHAVIOUR_CONTRACT
    # Porous yield: the flow has a volumetric part (see MechBase.pressure_dependent_plasticity).
    pressure_dependent_plasticity = True
    compatibility = BehaviourCompatibility(
        criteria=frozenset({"j2", "hill48", "yld2004_18p", "yld2011_27p", "nixon_j2j3"}),
        requires_stress_model=False,
        requires_hardening=True,
    )

    def __init__(
        self,
        *,
        criterion,
        hardening,
        elastic,
        params,
        coupling,
        context=None,
        mode="implicit",
        ti_type=ti.f64,
        core_options=None,
        criterion_params=None,
        heat_factor=0.0,
    ):
        # Local imports avoid a cycle when GTN primitives import generic bricks.
        from ticonstit.GTN.generalized_anisotropic import GeneralizedAnisotropicGTNPotential
        from ticonstit.GTN.generalized_explicit import GeneralizedGTNExplicit
        from ticonstit.GTN.generalized_phase_field import GeneralizedGTNPhaseField
        from ticonstit.GTN.generalized_stress_return import STATE_FIELDS, STATUS_ALREADY_FAILED
        from ticonstit.GTN.generalized_tangent import GeneralizedGTNTangentReturn

        if mode not in ("implicit", "explicit"):
            raise ValueError("generalized GTN mode must be implicit or explicit")
        if core_options is not None and not isinstance(core_options, Mapping):
            raise TypeError("core_options must be a normalized mapping")
        options = {} if core_options is None else dict(core_options)
        if "ti_type" in options or "params" in options or "parameter_payload" in options:
            raise ValueError("core_options cannot override normalized dtype, GTN card or payload")
        self.criterion = criterion
        self.hardening = hardening
        self.elastic = elastic
        self.params = params
        self.coupling = coupling
        self.context = context
        self.float_ti = ti_type
        self.mode = mode
        self.implicit = mode == "implicit"
        # A Hill48 or Yld criterion carries its parameter row; the scalar placeholder (or
        # no value) selects it. This host row is the criterion row of the palette card.
        row = criterion_param_values(criterion)
        if row is not None and (
            criterion_params is None or isinstance(criterion_params, (int, float))
        ):
            criterion_params = row
        self.criterion_params = criterion_params
        if isinstance(heat_factor, bool) or not math.isfinite(float(heat_factor)):
            raise ValueError("heat_factor must be finite and nonnegative")
        if float(heat_factor) < 0.0:
            raise ValueError("heat_factor must be finite and nonnegative")
        self.heat_factor = float(heat_factor)
        self.heating = self.heat_factor > 0.0
        self._already_failed = STATUS_ALREADY_FAILED
        elastic_component = elastic
        if not hasattr(elastic, "raw_voigt_matrix"):
            if hasattr(elastic, "C_pattern2_np"):
                # This is already a raw tensorial operator, never lift it again.
                elastic_component = elastic.C_pattern2_np
            elif hasattr(elastic, "mu") and hasattr(elastic, "K"):
                from ticonstit.Stress_models.HillPlasticity import _LegacyElasticAdapter

                elastic_component = _LegacyElasticAdapter(elastic)
        potential = GeneralizedAnisotropicGTNPotential(criterion, params, ti_type)
        cls = GeneralizedGTNTangentReturn if self.implicit else GeneralizedGTNExplicit
        self.core = cls(
            potential,
            hardening,
            elastic_component,
            ti_type=ti_type,
            parameter_payload=True,
            **options,
        )
        self.consumer = GeneralizedGTNPhaseField(self.core, coupling)
        self.state_type = self.core.state_type
        self.mechanical_result_type = self.core.result_type
        self.result_type = self.consumer.result_type
        self.state_fields = STATE_FIELDS
        self.internal_variables = ("sigma_pre", *STATE_FIELDS)
        self.ff = params.ff
        # Builds fields: the behaviour must be constructed after ti.init.
        self.palette = self.make_palette([self.card()])

    def card(self):
        """The constructor's material card as a :class:`GeneralizedGTNCard`."""
        from ticonstit.GTN.generalized_palette import GeneralizedGTNCard

        hardening_row = None
        rate_floor = None
        if self.core.hardening_rows:
            hardening_row = self.hardening.carrier.default_param_row.as_dict()
            rate_floor = self.hardening.rate_floor
        criterion_row = None
        if (
            not isinstance(self.criterion_params, (int, float))
            and self.criterion_params is not None
        ):
            criterion_row = tuple(float(v) for v in self.criterion_params)
        return GeneralizedGTNCard(
            gtn=self.params,
            criterion_row=criterion_row,
            hardening_row=hardening_row,
            rate_floor=rate_floor,
            elastic=self.core.C_raw_host,
            heat_factor=self.heat_factor,
        )

    def make_palette(self, cards, orientation=None):
        """A :class:`GeneralizedGTNPalette` over ``cards`` for this compiled behaviour.

        Refuses a card with a positive heating factor when heating is compiled out, and
        a card that combines heating with stress nucleation.
        """
        from ticonstit.GTN.generalized_palette import GeneralizedGTNPalette

        cards = list(cards)
        if not self.heating and any(float(card.heat_factor) != 0.0 for card in cards):
            raise ValueError(
                "this behaviour was built isothermal (heat_factor = 0); a card with "
                "adiabatic heating needs a behaviour built with heating"
            )
        return GeneralizedGTNPalette.from_cards(self.core, cards, orientation)

    @ti.func
    def gather(self):
        """``(row, payload)`` of the constructor card (row 0 of ``palette``)."""
        return self.palette.gather(0, 0, 0)

    @ti.func
    def initial_peak(self, sigma_pre, alpha, temperature, d_s_old, d_t_old, yield_scale, payload):
        """Initial detector strength at old PF/temperature plus pressure (seeds fresh history only)."""
        ws, _wt = self.coupling.degradation_pair(d_s_old, d_t_old)
        strength, _slope = self.core._static_strength_p(
            alpha, temperature, yield_scale * ws, payload
        )
        return strength + (sigma_pre[0] + sigma_pre[1] + sigma_pre[2]) / 3.0

    @ti.func
    def update(
        self,
        sigma_pre,
        delta_eps,
        state,
        dt,
        d_s_old,
        d_t_old,
        yield_scale,
        payload,
        row,
        rotation,
    ):
        """:meth:`update_p` with the configured iteration limit and tolerance."""
        return self.update_p(
            sigma_pre,
            delta_eps,
            state,
            dt,
            d_s_old,
            d_t_old,
            yield_scale,
            payload,
            row,
            -1,
            ti.cast(-1.0, self.float_ti),
            rotation,
        )

    @ti.func
    def update_p(
        self,
        sigma_pre,
        delta_eps,
        state,
        dt,
        d_s_old,
        d_t_old,
        yield_scale,
        payload,
        row,
        max_iter,
        tol,
        rotation,
    ):
        """One spatial step with a gathered ``(row, payload)``, one external rotation, and
        ``max_iter``/``tol`` overrides (negative values keep the configured controls)."""
        out = self.consumer.integrate_step_p(
            sigma_pre,
            delta_eps,
            state,
            dt,
            d_s_old,
            d_t_old,
            yield_scale,
            payload,
            row,
            max_iter,
            tol,
            rotation,
        )
        self._heat(out, state, payload)
        return out

    @ti.func
    def _heat(self, out: ti.template(), state, payload):
        """Adiabatic temperature rise of a converged advancing return (see the class docs)."""
        if ti.static(self.heating):
            mech = out.mechanical
            if mech.converged == 1 and mech.status != ti.static(self._already_failed):
                one = ti.cast(1.0, self.float_ti)
                out.mechanical.T = state.T + payload.heat_factor * (mech.W - state.W) / (
                    one - mech.f
                )


register(
    LawSpec(
        name="GeneralizedAnisotropicGTN",
        kind="brick",
        cls=GeneralizedAnisotropicGTNBehaviour,
        required=("criterion", "hardening", "elastic", "params", "coupling", "context"),
        optional=("mode", "core_options", "criterion_params", "heat_factor"),
        contract=SPATIAL_POROUS_BEHAVIOUR_CONTRACT,
    )
)

__all__ = ["GeneralizedAnisotropicGTNBehaviour"]

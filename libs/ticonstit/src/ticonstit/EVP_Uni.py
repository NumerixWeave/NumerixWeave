"""Unified elasto-viscoplastic constitutive model with struct (``ti.types.struct``) I/O.

``constitutive_model.Stress_Update`` dispatches at compile time to Cut_Plane_Visco
(Ortiz-Simo), Closest_Point_Projection (radial return) or CPP_EOS. Stress and strain
rate are 6-component Voigt; the tuple-returning methods are deprecated wrappers.
"""

import taichi as ti
import taichi.math as tm

from .bricks.damage_coupling import (
    DEFAULT_DEVIATORIC_SPALL_CLOSURE,
    PFDegradationMixin,
    spall_closure_active,
)
from .MechBase import MechBase
from .utils.math_utils import Voigt, mult_voigt

# Struct types are built per ``ti_type`` (a ``@ti.dataclass`` fixes dtypes at import);
# float members follow ``ti_type``, flags stay ``ti.i32``. ``@ti.func`` methods take the
# struct as ``ti.template()``. Module-level names are the f64 instantiation.


def _make_stress_update_input_type(ti_type):
    """Build the StressUpdateInput struct type for a given floating dtype.

    Fields: ``D`` rate of deformation (Voigt 6), ``stress`` the EFFECTIVE (undegraded) Cauchy
    stress at the start of the step (Voigt 6; the previous ``stress_eff``), ``d_s``/``d_t``
    ASB/spall damage (0 = intact), ``Jn = V/V0`` and ``int_energy`` per volume (EOS),
    ``yield_scale`` per-element yield multiplier (1 = none). Flags: ``do_rate`` (1 =
    rate-dependent), ``local_temp_update`` (1 = apply local dT_plast), ``D_is_mech``
    (1 = D excludes thermal strain rate). The return map stops on the relative residual
    ``|g| <= tol_res * flow stress`` and then takes one more Newton update; ``tol_inc`` is kept
    for the layout and not read.
    """
    vec6 = ti.types.vector(6, ti_type)
    return ti.types.struct(
        D=vec6,
        stress=vec6,
        peeq=ti_type,
        El_Temp=ti_type,
        dt=ti_type,
        d_s=ti_type,
        d_t=ti_type,
        Jn=ti_type,
        int_energy=ti_type,
        dT=ti_type,
        # Scales R(peeq) and dR/dpeeq at the source so yield and tangent stay consistent.
        yield_scale=ti_type,
        max_iter=ti.i32,
        tol_res=ti_type,
        tol_inc=ti_type,
        line_iter_max=ti.i32,
        do_rate=ti.i32,
        local_temp_update=ti.i32,
        D_is_mech=ti.i32,
    )


def _make_stress_update_output_type(ti_type):
    """Build the StressUpdateOutput struct type; EOS fields are valid only with an EOS.

    ``stress`` is the physical (PF-degraded) Cauchy stress, ``stress_eff`` the effective
    (undegraded) one the next step's ``StressUpdateInput.stress`` must carry; they coincide
    without phase field.
    """
    vec6 = ti.types.vector(6, ti_type)
    return ti.types.struct(
        stress=vec6,
        stress_eff=vec6,
        peeq=ti_type,
        edot=ti_type,
        El_Temp=ti_type,
        VM=ti_type,
        plastic_strain_inc=vec6,
        p_eos=ti_type,
        Jnp1=ti_type,
        int_energy_np1=ti_type,
        stored=ti_type,
        dissipated=ti_type,
        converged=ti.i32,
    )


StressUpdateInput = _make_stress_update_input_type(ti.f64)
StressUpdateOutput = _make_stress_update_output_type(ti.f64)


# f64 test-only factories; production uses the per-instance ``self.SUInput``/``self.SUOutput``.


@ti.func
def make_stress_update_input(
    D: ti.types.vector(6, ti.f64),
    stress: ti.types.vector(6, ti.f64),
    peeq: ti.f64,
    El_Temp: ti.f64,
    dt: ti.f64,
) -> StressUpdateInput:
    """Create a StressUpdateInput with only the required fields (f64, defaults elsewhere)."""
    inp = StressUpdateInput(
        D=D,
        stress=stress,
        peeq=peeq,
        El_Temp=El_Temp,
        dt=dt,
        d_s=0.0,
        d_t=0.0,
        Jn=1.0,
        int_energy=0.0,
        dT=0.0,
        yield_scale=1.0,
        max_iter=30,
        tol_res=1e-6,
        tol_inc=1e-10,
        line_iter_max=6,
        do_rate=1,
        local_temp_update=0,
        D_is_mech=1,
    )
    return inp


@ti.func
def make_stress_update_input_with_pf(
    D: ti.types.vector(6, ti.f64),
    stress: ti.types.vector(6, ti.f64),
    peeq: ti.f64,
    El_Temp: ti.f64,
    dt: ti.f64,
    d_s: ti.f64,
    d_t: ti.f64,
    yield_scale: ti.f64 = 1.0,
) -> StressUpdateInput:
    """Create a StressUpdateInput with phase-field damage variables."""
    inp = StressUpdateInput(
        D=D,
        stress=stress,
        peeq=peeq,
        El_Temp=El_Temp,
        dt=dt,
        d_s=d_s,
        d_t=d_t,
        Jn=1.0,
        int_energy=0.0,
        dT=0.0,
        yield_scale=yield_scale,
        max_iter=30,
        tol_res=1e-6,
        tol_inc=1e-10,
        line_iter_max=6,
        do_rate=1,
        local_temp_update=0,
        D_is_mech=1,
    )
    return inp


@ti.func
def make_stress_update_input_with_eos(
    D: ti.types.vector(6, ti.f64),
    stress: ti.types.vector(6, ti.f64),
    peeq: ti.f64,
    El_Temp: ti.f64,
    dt: ti.f64,
    d_s: ti.f64,
    d_t: ti.f64,
    Jn: ti.f64,
    int_energy: ti.f64,
    dT: ti.f64,
    yield_scale: ti.f64 = 1.0,
) -> StressUpdateInput:
    """Create a StressUpdateInput with EOS fields."""
    inp = StressUpdateInput(
        D=D,
        stress=stress,
        peeq=peeq,
        El_Temp=El_Temp,
        dt=dt,
        d_s=d_s,
        d_t=d_t,
        Jn=Jn,
        int_energy=int_energy,
        dT=dT,
        yield_scale=yield_scale,
        max_iter=30,
        tol_res=1e-6,
        tol_inc=1e-10,
        line_iter_max=6,
        do_rate=1,
        local_temp_update=0,
        D_is_mech=1,
    )
    return inp


@ti.func
def make_stress_update_output_default() -> StressUpdateOutput:
    """Create a StressUpdateOutput with default values."""
    out = StressUpdateOutput(
        stress=Voigt([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        stress_eff=Voigt([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        peeq=0.0,
        edot=0.0,
        El_Temp=0.0,
        VM=0.0,
        plastic_strain_inc=Voigt([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        p_eos=0.0,
        Jnp1=1.0,
        int_energy_np1=0.0,
        stored=0.0,
        dissipated=0.0,
        converged=0,
    )
    return out


@ti.data_oriented
class constitutive_model(PFDegradationMixin, MechBase):
    """Unified elasto-viscoplastic constitutive model with struct-based interface.

    ``Stress_Update_Flag`` (``"Cut_Plane_Visco"`` or ``"Closest_Point_Projection"``)
    and ``StressModel.EOS`` (non-None selects CPP_EOS) fix the dispatch at compile time.
    """

    # Dual-damage coupling of the mechanical degradation (Zhang 2023 Eq. 11), a plain
    # bool for ti.static. False: ws = omega_s(d_s), wt = omega_t(d_t). True: both evaluated
    # at d_comb = 1-(1-d_t)(1-d_s). The app sets it on the instance before the first JIT.
    _pf_coupling_combined = False

    def __init__(
        self,
        StressModel,
        is_eng=2,
        Stress_Update_Flag="Closest_Point_Projection",
        Use_Is=False,
        do_rate=1,
        ti_type=ti.f64,
        deviatoric_spall_closure=DEFAULT_DEVIATORIC_SPALL_CLOSURE,
    ):
        super().__init__(Use_Is, is_eng, ti_type)
        self.StressModel = StressModel
        self.do_rate = do_rate
        self.set_deviatoric_spall_closure(deviatoric_spall_closure)

        # At ti_type == f32 only struct storage is f32: MechBase helpers and the plasticity
        # ``eval_components`` still compute in f64 (matches f64 at rtol~1e-5).
        self.SUInput = _make_stress_update_input_type(self.float_ti)
        self.SUOutput = _make_stress_update_output_type(self.float_ti)

        # Relative residual stop of the radial return. The residual cannot fall below a few eps
        # of VM_trial / flow (~1e-15 in f64, ~5e-7 in f32), so f32 stops at 1e-5 to stay reachable.
        # The final Newton update after the stop leaves an error ~tol_res^2, below round-off in
        # both; a tighter f64 stop gains nothing and widens the window where a singular hardening
        # slope (Johnson-Cook at peeq = 0) stalls the line search. ``_tol_inc_default`` only fills
        # the unused ``tol_inc`` field.
        if self.float_ti == ti.f32:
            self._tol_res_default = 1e-5
            self._tol_inc_default = 1e-7
        else:
            self._tol_res_default = 1e-6
            self._tol_inc_default = 1e-10

        self.sqrt_2pi = ti.sqrt(2.0 * ti.math.pi)
        self.simulation_failed_flag = ti.field(dtype=ti.i32, shape=())
        # Diagnostics of failed local returns since the last reset: their number and the largest
        # relative residual |g| / flow they stopped at. Only the failure branches write them.
        self.failed_point_count = ti.field(dtype=ti.i32, shape=())
        self.failed_point_residual = ti.field(dtype=self.float_ti, shape=())
        self.has_asb = False
        self.has_spall = False
        self.has_eos = self.StressModel.EOS is not None
        self.Stress_Update_Flag = Stress_Update_Flag

        if ti.static(self.Stress_Update_Flag == "Cut_Plane_Visco"):
            if self.has_eos:
                raise ValueError(
                    "Cut_Plane_Visco update not implemented for EOS-coupled materials."
                )
            self.get_Cep = self.get_Cep_cut_plane
        elif ti.static(self.Stress_Update_Flag == "Closest_Point_Projection"):
            self.get_Cep = self.get_Cep_cpp
        else:
            raise ValueError(f"Unknown Stress_Update_Flag: {self.Stress_Update_Flag}")

        # Expose the inner elastic law's stateless ``eval_pk2(F) -> (S, C6)`` on the wrapper;
        # plain bool for ti.static. ``requires_history = False`` marks the wrapped law stateless.
        self._has_aniso_elastic_eval_pk2 = callable(
            getattr(getattr(self.StressModel, "elastic", None), "eval_pk2", None)
        ) and not getattr(getattr(self.StressModel, "elastic", None), "requires_history", True)
        if self._has_aniso_elastic_eval_pk2:
            self.requires_history = False
        # Separate flag for ``eval_pk2_gp``-only laws (ElasticField) so ``eval_pk2`` stays False for them.
        _elastic = getattr(self.StressModel, "elastic", None)
        self._has_gp_elastic_eval_pk2 = bool(
            getattr(_elastic, "requires_gp_index", False)
            and callable(getattr(_elastic, "eval_pk2_gp", None))
            and not getattr(_elastic, "requires_history", True)
        )
        if self._has_gp_elastic_eval_pk2:
            self.requires_history = False

        if self.StressModel.PF_model is not None:
            if len(self.StressModel.PF_model) == 2:
                self.PF_Spall = self.StressModel.PF_model[1]
                self.PF_ASB = self.StressModel.PF_model[0]
                self.has_asb = True
                self.has_spall = True
            else:
                if self.StressModel.PF_model[0].drive_mode == "vol+":
                    self.PF_Spall = self.StressModel.PF_model[0]
                    self.has_spall = True
                    self.PF_ASB = None
                elif self.StressModel.PF_model[0].drive_mode == "dev":
                    self.PF_ASB = self.StressModel.PF_model[0]
                    self.has_asb = True
                    self.PF_Spall = None
                else:
                    raise ValueError(
                        f"Unknown PF_model drive_mode: {self.StressModel.PF_model[0].drive_mode}"
                    )

    @ti.func
    def effective_flow_stress(self, peeq, edot, El_Temp, yield_scale=1.0):
        """Undegraded flow stress ``Sy Tsoft r`` the radial return converges to (``r`` the
        overstress rate factor of :meth:`_rate_factor`; dropped when ``do_rate == 0``). With
        ``dpeeq`` it is the effective deviatoric plastic work ``s_eff : d eps_p`` of the PF shear
        drive, whatever the damage."""
        Sy, rate, Tsoft, _H, drate, _dT = self.StressModel.eval_components(
            peeq, edot, El_Temp, yield_scale
        )
        flow = Sy * Tsoft
        if ti.static(self.do_rate == 1):
            r, _dr = self._rate_factor(rate, drate)
            flow = flow * r
        return flow

    @ti.func
    def _rate_factor(self, rate, drate):
        """Rate factor ``r = min(max(H, 1), 1e8)`` of every EVP_Uni update and tangent, and
        ``dr/dedot`` (the carrier's ``dH`` for ``1 <= H < 1e8``, zero where clamped).

        Overstress convention: ``R(p) Q(T)`` is the static yield surface and the rate law only
        adds stress above it, so the flow stress at zero increment is ``R Q``, the elastic
        check's threshold, and the return map is continuous at plastic onset. The rate laws in
        ``Stress_models.PlasticityModels`` and the generated Johnson-Cook and Swift-Voce
        carriers satisfy this by construction (``H(0) = 1``, ``H >= 1``), so the lower clamp
        does nothing for them. It stays as a guard for laws that do not: Nixon's power law
        with its rate floor, and user-supplied laws. Zerilli-Armstrong and the tabulated law
        have ``H = 1``.

        ``dr`` is kept at ``H = 1`` (``>=``, not ``>``): at ``edot = 0`` a smooth law has
        ``H = 1`` exactly, and dropping its finite slope there would make the radial return's
        first Newton step from a zero increment overshoot the root.

        The clamp does not make a law with ``H < 1`` at low rate safe: it puts a kink in the
        flow stress that the local Newton cannot cross. see lesson L20261130-2dsv
        """
        r = ti.min(ti.max(rate, 1.0), 1e8)
        dr = ti.select((rate >= 1.0) & (rate < 1e8), drate, 0.0)
        return r, dr

    @ti.func
    def _flow_stress_and_slope(self, peeq_n, dlambda, El_Temp, dt, yield_scale):
        """Undegraded flow stress at ``p = peeq_n + dlambda``, ``edot = dlambda / dt`` and its
        exact derivative in ``dlambda`` (the rate term carries ``1/dt``).

        At ``dlambda = 0`` the flow stress is ``R(peeq_n) Q(T)`` (see :meth:`_rate_factor`),
        the threshold of the elastic check.
        """
        Sy, rate, Tsoft, H, drate, _ = self.StressModel.eval_components(
            peeq_n + dlambda, dlambda / dt, El_Temp, yield_scale
        )
        flow = Sy * Tsoft
        slope = Tsoft * H
        if ti.static(self.do_rate == 1):
            r, dr = self._rate_factor(rate, drate)
            flow = Sy * Tsoft * r
            slope = Tsoft * (H * r + Sy * dr / dt)
        return flow, slope

    @ti.func
    def _radial_return_multiplier(
        self, VM_tr, mu, peeq, El_Temp, dt, yield_scale, max_iter, tol_res, line_iter_max
    ):
        """Radial-return multiplier ``(dlambda, converged)`` against the UNDEGRADED yield.

        Solves ``g(dlambda) = VM_tr - 3 mu dlambda - flow(dlambda) = 0`` (``VM_tr`` the effective
        trial von Mises stress) by Newton with backtracking. The step is elastic exactly when
        ``VM_tr <= flow(0)``, the same function the plastic branch evaluates. Newton stops at
        ``|g| <= tol_res * flow`` (relative; an absolute increment test stopped a stiff rate law
        at a ~10 MPa residual) and then takes one more full Newton update. That update makes
        the error second order in the stop, so the returned multiplier does not step where the
        iteration count changes or at onset (where the count goes from zero to one): a stop
        without it moves the stress by up to ``tol_res * flow``, which a global Newton solve
        sees as a residual discontinuity. A line search that cannot reduce ``|g|``, or
        ``max_iter`` iterations, end the solve as not converged (no final update) and set
        ``simulation_failed_flag``.
        """
        # see lesson L20261130-9z9j
        flow0, _slope0 = self._flow_stress_and_slope(peeq, 0.0, El_Temp, dt, yield_scale)
        f_tr = VM_tr - flow0

        itr = 0
        dlambda = 0.0
        plastic = f_tr > 0.0
        converged = (not plastic) or (f_tr <= tol_res * flow0)
        stalled = False
        converged_flag = 1
        g_rel = f_tr / flow0

        while (not converged) and (not stalled) and (itr <= max_iter):
            itr += 1
            flow, slope = self._flow_stress_and_slope(peeq, dlambda, El_Temp, dt, yield_scale)
            g = (VM_tr - 3.0 * mu * dlambda) - flow
            gp = ti.min(-3.0 * mu - slope, -1e-24)
            ddlambda = -g / gp

            alpha = 1.0
            line_it = 0
            dlambda_acc = dlambda
            g_acc = g
            flow_acc = flow
            Stop_line = False

            while (line_it < line_iter_max) and (not Stop_line):
                line_it += 1
                dlambda_try = ti.max(dlambda + alpha * ddlambda, 0.0)
                flow_try, _slope_try = self._flow_stress_and_slope(
                    peeq, dlambda_try, El_Temp, dt, yield_scale
                )
                g_try = (VM_tr - 3.0 * mu * dlambda_try) - flow_try
                cond = ti.abs(g_try) <= ti.abs(g) * (1.0 - 1e-3 * alpha)
                dlambda_acc = ti.select(cond, dlambda_try, dlambda_acc)
                g_acc = ti.select(cond, g_try, g_acc)
                flow_acc = ti.select(cond, flow_try, flow_acc)
                Stop_line = cond
                alpha *= 0.5

            dlambda = dlambda_acc
            converged = ti.abs(g_acc) <= tol_res * flow_acc
            stalled = not Stop_line
            g_rel = ti.abs(g_acc) / flow_acc

        if not converged:
            self._record_local_failure(g_rel)
            converged_flag = 0
        elif plastic:
            flow, slope = self._flow_stress_and_slope(peeq, dlambda, El_Temp, dt, yield_scale)
            g = (VM_tr - 3.0 * mu * dlambda) - flow
            gp = ti.min(-3.0 * mu - slope, -1e-24)
            dlambda = ti.max(dlambda - g / gp, 0.0)

        return dlambda, converged_flag

    @ti.func
    def _record_local_failure(self, residual_rel):
        """Mark a local return that did not converge: set the flag, count the point and keep the
        largest relative residual."""
        ti.atomic_max(self.simulation_failed_flag[None], 1)
        ti.atomic_add(self.failed_point_count[None], 1)
        ti.atomic_max(self.failed_point_residual[None], ti.cast(residual_rel, self.float_ti))

    def reset_failed_flag(self):
        """Reset ``simulation_failed_flag`` and the failure diagnostics to 0; call at the start of
        each time step."""
        self.simulation_failed_flag[None] = 0
        self.reset_failure_diagnostics()

    def reset_failure_diagnostics(self):
        """Reset ``failed_point_count`` and ``failed_point_residual`` to 0."""
        self.failed_point_count[None] = 0
        self.failed_point_residual[None] = 0.0

    @ti.func
    def eval_pk2(self, F):
        """Finite-strain ``(S, dS/dE)`` delegated to the stateless inner elastic law.

        Compiles to returning zero sentinels unless ``_has_aniso_elastic_eval_pk2``; the
        caller rotates ``F`` into the material frame and the result back.
        """
        S = ti.Matrix.zero(self.float_ti, 3, 3)
        C6 = ti.Matrix.zero(self.float_ti, 6, 6)
        if ti.static(self._has_aniso_elastic_eval_pk2):
            S, C6 = self.StressModel.elastic.eval_pk2(F)
        return S, C6

    @ti.func
    def eval_pk2_gp(self, F, element, gp):
        """Per-(element, GP) finite-strain PK2 delegation (``ElasticField``); zeros otherwise."""
        S = ti.Matrix.zero(self.float_ti, 3, 3)
        C6 = ti.Matrix.zero(self.float_ti, 6, 6)
        if ti.static(self._has_gp_elastic_eval_pk2):
            S, C6 = self.StressModel.elastic.eval_pk2_gp(F, element, gp)
        return S, C6

    @ti.func
    def get_Lmat_gp(self, element, gp):
        """Per-(element, GP) small-strain stiffness from ``ElasticField`` (Pattern-2); zeros otherwise."""
        C6 = ti.Matrix.zero(self.float_ti, 6, 6)
        if ti.static(self._has_gp_elastic_eval_pk2):
            C6 = self.StressModel.elastic.get_Lmat_gp(element, gp)
        return C6

    @ti.func
    def _make_input(self, D, stress, peeq, El_Temp, dt):
        """Dtype-generic StressUpdateInput with only the required fields."""
        return self.SUInput(
            D=D,
            stress=stress,
            peeq=peeq,
            El_Temp=El_Temp,
            dt=dt,
            d_s=0.0,
            d_t=0.0,
            Jn=1.0,
            int_energy=0.0,
            dT=0.0,
            yield_scale=1.0,
            max_iter=30,
            tol_res=self._tol_res_default,
            tol_inc=self._tol_inc_default,
            line_iter_max=6,
            do_rate=1,
            local_temp_update=0,
            D_is_mech=1,
        )

    @ti.func
    def _make_input_pf(self, D, stress, peeq, El_Temp, dt, d_s, d_t):
        """Dtype-generic StressUpdateInput with phase-field damage variables."""
        return self.SUInput(
            D=D,
            stress=stress,
            peeq=peeq,
            El_Temp=El_Temp,
            dt=dt,
            d_s=d_s,
            d_t=d_t,
            Jn=1.0,
            int_energy=0.0,
            dT=0.0,
            yield_scale=1.0,
            max_iter=30,
            tol_res=self._tol_res_default,
            tol_inc=self._tol_inc_default,
            line_iter_max=6,
            do_rate=1,
            local_temp_update=0,
            D_is_mech=1,
        )

    @ti.func
    def _make_input_eos(self, D, stress, peeq, El_Temp, dt, d_s, d_t, Jn, int_energy, dT):
        """Dtype-generic StressUpdateInput with EOS fields."""
        return self.SUInput(
            D=D,
            stress=stress,
            peeq=peeq,
            El_Temp=El_Temp,
            dt=dt,
            d_s=d_s,
            d_t=d_t,
            Jn=Jn,
            int_energy=int_energy,
            dT=dT,
            yield_scale=1.0,
            max_iter=30,
            tol_res=self._tol_res_default,
            tol_inc=self._tol_inc_default,
            line_iter_max=6,
            do_rate=1,
            local_temp_update=0,
            D_is_mech=1,
        )

    @ti.func
    def _make_output_default(self):
        """Dtype-generic StressUpdateOutput with default values."""
        zero6 = self.Voigt([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return self.SUOutput(
            stress=zero6,
            stress_eff=zero6,
            peeq=0.0,
            edot=0.0,
            El_Temp=0.0,
            VM=0.0,
            plastic_strain_inc=zero6,
            p_eos=0.0,
            Jnp1=1.0,
            int_energy_np1=0.0,
            stored=0.0,
            dissipated=0.0,
            converged=0,
        )

    @ti.func
    def Stress_Update(self, inp: ti.template()):
        """Unified stress update: CPP_EOS with an EOS, else Cut_Plane_Visco or CPP by flag."""
        out = self._make_output_default()

        if ti.static(self.has_eos):
            if inp.Jn <= 0.0:
                ti.atomic_max(self.simulation_failed_flag[None], 1)
            out = self._CPP_EOS_impl(inp)
        elif ti.static(self.Stress_Update_Flag == "Cut_Plane_Visco"):
            out = self._Cut_Plane_Visco_impl(inp)
        else:
            out = self._Closest_Point_Projection_impl(inp)

        return out

    @ti.func
    def _Cut_Plane_Visco_impl(self, inp: ti.template()):
        """Ortiz-Simo cut-plane J2 update (struct I/O)."""
        D = inp.D
        stress = inp.stress
        peeq = inp.peeq
        El_Temp = inp.El_Temp
        dt = inp.dt
        yield_scale = inp.yield_scale
        max_iter = inp.max_iter
        tol_res = inp.tol_res

        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        thermal = self.StressModel.thermal

        Stiffness = self.StressModel.elastic.get_Lmat(self.is_eng)

        Trial, _Sij, VM_stress, normal = self._elastic_predictor(Stiffness, stress, D, dt)

        # Same flow stress (and onset threshold) as the radial return: see ``_rate_factor``.
        flow0, _slope0 = self._flow_stress_and_slope(peeq, 0.0, El_Temp, dt, yield_scale)
        f = VM_stress - flow0

        # Elastic exactly when f <= 0. The loop applies the update computed from the residual it
        # tests, so the returned multiplier is one Newton update past the stop and continuous.
        itr = 0
        dlambda = 0.0
        converged = f <= 0.0
        converged_flag = 1
        residual_rel = f / flow0

        while (not converged) and (itr <= max_iter):
            itr += 1
            flow, slope = self._flow_stress_and_slope(peeq, dlambda, El_Temp, dt, yield_scale)

            nLn = mult_voigt(Stiffness @ normal, normal)
            denom = ti.min(-(nLn + slope), -1e-24)
            stress_cp = Trial - dlambda * (Stiffness @ normal)
            Sij_cp = stress_cp - (1.0 / 3.0) * (stress_cp[0] + stress_cp[1] + stress_cp[2]) * eye
            # Named: ``_`` above holds a scalar, and a Tensor(6) stored into that slot aborts
            # the Linux LLVM backend (StoreInst). see lesson L494
            VM_stress_cp, _n_cp = self._vm_and_normal(Sij_cp)

            residual = VM_stress_cp - flow
            ddlambda = -residual / denom
            dlambda = ti.max(dlambda + ddlambda, 0.0)
            converged = ti.abs(residual) <= tol_res * flow
            residual_rel = ti.abs(residual) / flow

        if not converged:
            self._record_local_failure(residual_rel)
            converged_flag = 0

        stress_final = Trial - dlambda * (Stiffness @ normal)
        HYDRO_final = (1.0 / 3.0) * (stress_final[0] + stress_final[1] + stress_final[2])
        Sij_final = stress_final - HYDRO_final * eye
        VM_final, _n_final = self._vm_and_normal(Sij_final)  # named, not ``_``: L494
        p_final = peeq + dlambda
        El_Temp_final = El_Temp + thermal.QT * dlambda * VM_final / (
            thermal.Cp * self.StressModel.elastic.rho
        )
        plastic_strain_inc = dlambda * normal

        out = self.SUOutput(
            stress=stress_final,
            stress_eff=stress_final,
            peeq=p_final,
            edot=dlambda / dt,
            El_Temp=El_Temp_final,
            VM=VM_final,
            plastic_strain_inc=plastic_strain_inc,
            p_eos=0.0,
            Jnp1=1.0,
            int_energy_np1=0.0,
            stored=0.0,
            dissipated=0.0,
            converged=converged_flag,
        )
        return out

    @ti.func
    def _Closest_Point_Projection_impl(self, inp: ti.template()):
        """Implicit radial-return J2 update (struct I/O).

        Effective-stress plasticity (Zhang 2023 Eqs. 24/28/32): the return maps the effective
        stress against the UNDEGRADED yield, and the damage degrades the result once
        (``s = ws_eff s_eff``, tensile ``h = wt h_eff``), so ``VM = ws_eff sigma_y`` in flow.
        ``VM`` and the heating are physical; ``stress_eff`` is the state to carry.
        """
        D = inp.D
        stress = inp.stress
        peeq = inp.peeq
        El_Temp = inp.El_Temp
        dt = inp.dt
        d_s = inp.d_s
        d_t = inp.d_t
        yield_scale = inp.yield_scale
        max_iter = inp.max_iter
        tol_res = inp.tol_res
        line_iter_max = inp.line_iter_max

        ws, wt = self._pf_degradation_pair(d_s, d_t)

        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        thermal = self.StressModel.thermal
        mu = self.StressModel.elastic.mu
        Stiffness = self.StressModel.elastic.get_Lmat(self.is_eng)

        Trial, _Sij, VM_stress, normal = self._elastic_predictor(Stiffness, stress, D, dt)
        # Closure at the trial mean stress: J2 flow is isochoric, so it is also the final one.
        ws = self._pf_deviatoric_weight(ws, wt, (1.0 / 3.0) * (Trial[0] + Trial[1] + Trial[2]))

        dlambda, converged_flag = self._radial_return_multiplier(
            VM_stress, mu, peeq, El_Temp, dt, yield_scale, max_iter, tol_res, line_iter_max
        )

        cor = -dlambda * (Stiffness @ normal)
        stress_dev_final = Trial + cor
        tr_intact = stress_dev_final[0] + stress_dev_final[1] + stress_dev_final[2]
        Sij_final = stress_dev_final - (1.0 / 3.0) * tr_intact * eye
        p_final = peeq + dlambda

        HYDRO_bar = (1.0 / 3.0) * tr_intact
        # Partition-of-unity tension/compression split, same as ``get_Cep_cpp``.
        Ht_h = ti.select(HYDRO_bar >= 0.0, 1.0, 0.0)
        Hp_h = 1.0 - Ht_h
        HYDRO_final = (wt * Ht_h + Hp_h) * HYDRO_bar

        Sij_phys = Sij_final * ws
        VM_final, _n_final = self._vm_and_normal(Sij_phys)  # named, not ``_``: L494
        stress_final = Sij_phys + HYDRO_final * eye
        stress_eff = Sij_final + HYDRO_bar * eye

        # Physical dissipation s : d eps_p = ws_eff sigma_y,eff dlambda.
        Wp_inc = dlambda * VM_final
        El_Temp_final = El_Temp + thermal.QT * Wp_inc / (thermal.Cp * self.StressModel.elastic.rho)
        plastic_strain_inc = dlambda * normal

        out = self.SUOutput(
            stress=stress_final,
            stress_eff=stress_eff,
            peeq=p_final,
            edot=dlambda / dt,
            El_Temp=El_Temp_final,
            VM=VM_final,
            plastic_strain_inc=plastic_strain_inc,
            p_eos=0.0,
            Jnp1=1.0,
            int_energy_np1=0.0,
            stored=0.0,
            dissipated=0.0,
            converged=converged_flag,
        )
        return out

    @ti.func
    def _CPP_EOS_impl(self, inp: ti.template()):
        """Closest point projection with EOS: ``sigma = s_dev - p_eos I`` (pressure only from EOS).

        Effective-stress return as in ``_Closest_Point_Projection_impl``; only the deviator of
        the input (effective) stress is read.
        """
        D = inp.D
        stress = inp.stress
        peeq = inp.peeq
        El_Temp = inp.El_Temp
        dt = inp.dt
        Jn = inp.Jn
        int_energy = inp.int_energy
        dT = inp.dT
        d_s = inp.d_s
        d_t = inp.d_t
        yield_scale = inp.yield_scale
        max_iter = inp.max_iter
        tol_res = inp.tol_res
        line_iter_max = inp.line_iter_max
        local_temp_update = inp.local_temp_update
        D_is_mech = inp.D_is_mech

        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        thermal = self.StressModel.thermal
        eos = self.StressModel.EOS

        ws, wt = self._pf_degradation_pair(d_s, d_t)

        C_full = self.StressModel.elastic.get_Lmat(self.is_eng)
        mu = self.StressModel.elastic.mu

        v = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        K_el = v.dot(C_full @ v) / 9.0
        C_dev = C_full - K_el * v.outer_product(v)

        Trial, _Sij_tr, VM_tr, normal = self._elastic_predictor(C_full, stress, D, dt)

        # J_{n+1} is kinematic (independent of the return), so the closure can test the EOS
        # pressure at the start-of-step energy: mean stress h = -p.
        trD_dt = dt * (D[0] + D[1] + D[2])
        dlnJ = trD_dt + (3.0 * thermal.alpha_T * dT if D_is_mech == 1 else 0.0)
        Jnp1 = Jn * tm.exp(dlnJ)
        mu_np1 = 1.0 / Jnp1 - 1.0
        ws = self._pf_deviatoric_weight(ws, wt, -eos.get_pressure(mu_np1, int_energy))

        dlambda, converged_flag = self._radial_return_multiplier(
            VM_tr, mu, peeq, El_Temp, dt, yield_scale, max_iter, tol_res, line_iter_max
        )

        stress_dev_final = Trial - dlambda * (C_dev @ normal)
        Sij_final = (
            stress_dev_final
            - (1.0 / 3.0) * (stress_dev_final[0] + stress_dev_final[1] + stress_dev_final[2]) * eye
        )
        VM_eff, _n_final = self._vm_and_normal(Sij_final)  # named, not ``_``: L494
        VM_final = ws * VM_eff

        # Physical dissipation s : d eps_p = ws_eff sigma_y,eff dlambda.
        Wp_inc = dlambda * VM_final
        stored = (1 - thermal.QT) * Wp_inc
        dissipated = thermal.QT * Wp_inc

        int_energy_np1 = int_energy
        El_Temp_final = El_Temp
        if local_temp_update == 1:
            int_energy_np1 = int_energy + dissipated
            El_Temp_final = El_Temp + dissipated / (thermal.Cp * self.StressModel.elastic.rho)

        p_eos = eos.get_pressure(mu_np1, int_energy_np1)
        p_phys = (wt * tm.step(0.0, -p_eos) + tm.step(0.0, p_eos)) * p_eos
        stress_np1 = ws * Sij_final - p_phys * eye
        stress_eff = Sij_final - p_eos * eye

        edot = dlambda / dt
        p_final = peeq + dlambda
        plastic_strain_inc = dlambda * normal

        out = self.SUOutput(
            stress=stress_np1,
            stress_eff=stress_eff,
            peeq=p_final,
            edot=edot,
            El_Temp=El_Temp_final,
            VM=VM_final,
            plastic_strain_inc=plastic_strain_inc,
            p_eos=p_eos,
            Jnp1=Jnp1,
            int_energy_np1=int_energy_np1,
            stored=stored,
            dissipated=dissipated,
            converged=converged_flag,
        )
        return out

    @ti.func
    def Cut_Plane_Visco(
        self,
        D,
        stress,
        peeq,
        El_Temp,
        dt,
        max_iter=30,
        tol_res=1e-6,
        tol_inc=1e-10,
    ):
        """Deprecated tuple interface; use ``Stress_Update``."""
        inp = self._make_input(D, stress, peeq, El_Temp, dt)
        inp.max_iter = max_iter
        inp.tol_res = tol_res
        inp.tol_inc = tol_inc
        out = self._Cut_Plane_Visco_impl(inp)
        return (
            out.stress,
            out.peeq,
            out.edot,
            out.El_Temp,
            out.VM,
            out.plastic_strain_inc,
        )

    @ti.func
    def Closest_Point_Projection(
        self,
        D,
        stress,
        peeq,
        El_Temp,
        dt,
        d_s=0.0,
        d_t=0.0,
        max_iter=30,
        tol_res=-1.0,
        tol_inc=-1.0,
        line_iter_max=6,
        yield_scale=1.0,
    ):
        """Deprecated tuple interface; use ``Stress_Update``.

        ``tol_res`` = -1 selects the dtype default (1e-6 f64, 1e-5 f32), relative to the flow
        stress. ``tol_inc`` is accepted for the old signature and no longer stops the solve.
        """
        inp = self._make_input_pf(D, stress, peeq, El_Temp, dt, d_s, d_t)
        inp.yield_scale = yield_scale
        inp.max_iter = max_iter
        if tol_res > 0.0:
            inp.tol_res = tol_res
        if tol_inc > 0.0:
            inp.tol_inc = tol_inc
        inp.line_iter_max = line_iter_max
        out = self._Closest_Point_Projection_impl(inp)
        return (
            out.stress,
            out.peeq,
            out.edot,
            out.El_Temp,
            out.VM,
            out.plastic_strain_inc,
        )

    @ti.func
    def Closest_Point_Projection_eff(
        self,
        D,
        stress_eff,
        peeq,
        El_Temp,
        dt,
        d_s=0.0,
        d_t=0.0,
        yield_scale=1.0,
    ):
        """``Closest_Point_Projection`` that also returns the effective stress to carry.

        Returns ``(stress, stress_eff, peeq, edot, El_Temp, VM, plastic_strain_inc)``: the
        physical stress for assembly and the effective state for the next step's input.
        see lesson L20261105-hgh1
        """
        inp = self._make_input_pf(D, stress_eff, peeq, El_Temp, dt, d_s, d_t)
        inp.yield_scale = yield_scale
        out = self._Closest_Point_Projection_impl(inp)
        return (
            out.stress,
            out.stress_eff,
            out.peeq,
            out.edot,
            out.El_Temp,
            out.VM,
            out.plastic_strain_inc,
        )

    @ti.func
    def CPP_EOS(
        self,
        D,
        stress,
        peeq,
        El_Temp,
        dt,
        Jn,
        int_energy,
        dT,
        eos,
        d_s=0.0,
        d_t=0.0,
        max_iter=30,
        tol_res=-1.0,
        tol_inc=-1.0,
        line_iter_max=6,
        do_rate=1,
        local_temp_update=0,
        D_is_mech=1,
        yield_scale=1.0,
    ):
        """Deprecated tuple interface; use ``Stress_Update``. ``eos`` is ignored (uses ``StressModel.EOS``)."""
        inp = self._make_input_eos(D, stress, peeq, El_Temp, dt, d_s, d_t, Jn, int_energy, dT)
        inp.yield_scale = yield_scale
        inp.max_iter = max_iter
        if tol_res > 0.0:
            inp.tol_res = tol_res
        if tol_inc > 0.0:
            inp.tol_inc = tol_inc
        inp.line_iter_max = line_iter_max
        inp.do_rate = do_rate
        inp.local_temp_update = local_temp_update
        inp.D_is_mech = D_is_mech
        out = self._CPP_EOS_impl(inp)
        return (
            out.stress,
            out.peeq,
            out.edot,
            out.El_Temp,
            out.VM,
            out.plastic_strain_inc,
            out.p_eos,
            out.Jnp1,
            out.int_energy_np1,
            out.stored,
            out.dissipated,
        )

    @ti.func
    def _CPP_EOS_eff_impl(self, inp: ti.template(), J_np1):
        """Effective-stress EOS return at a KINEMATIC end-of-step volume ratio ``J_np1``.

        Deviator: the radial return of ``_CPP_EOS_impl`` from the effective stress against the
        undegraded yield. Pressure (Zhang 2023 eqs. 29-32): ``p_eos(chi, E_np1)`` with
        ``chi = 1/J_np1 - 1`` and ``E_np1 = E_n + chi_TQ J_np1 ws sigma_y,eff d eps_p`` per
        reference volume: the dissipated part of the work done by the carried deviator
        ``ws s_eff`` (``ws`` after the spall closure), so a sheared-out point is not heated by work
        it does not do. Tension is degraded by ``wt``, compression is not, the deviator by ``ws``.
        ``El_Temp`` heats by the same work per current volume, ``chi_TQ ws s_eff : d eps_p``, as in
        the non-EOS return. The PF shear drive's history is the undegraded work
        ``J sigma_y,eff d eps_p`` (``ticonstit.PFF.pf_drive.plastic_work_dev_increment``), kept
        in its own accumulator, so damage never throttles its own drive.

        With ``EOS.energy_mode == "full"`` the energy also takes the volumetric work per reference
        volume of the pressure the material carries, trapezoidal from ``J_n = inp.Jn`` to
        ``J_np1``: ``E_np1 = E_n + dQ - (p_n^c + p_np1^c) (J_np1 - J_n) / 2`` with
        ``p^c = wt p`` in tension and ``p`` in compression, ``p_n = p(1/J_n - 1, E_n)`` and
        ``p_np1 = p(chi_np1, E_np1)``, both at this step's ``wt``. The Mie-Grueneisen pressure is
        affine in ``E``, so ``EOS_functions.full_energy_update`` solves it per pressure branch in
        closed form. ``E`` is the first-law state of the damaged material; the spall drive reads
        it with the undegraded tensile pressure law.
        """
        D = inp.D
        stress = inp.stress
        peeq = inp.peeq
        El_Temp = inp.El_Temp
        dt = inp.dt
        int_energy = inp.int_energy
        yield_scale = inp.yield_scale

        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        thermal = self.StressModel.thermal
        eos = self.StressModel.EOS

        ws, wt = self._pf_degradation_pair(inp.d_s, inp.d_t)

        C_full = self.StressModel.elastic.get_Lmat(self.is_eng)
        mu = self.StressModel.elastic.mu
        v = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        K_el = v.dot(C_full @ v) / 9.0
        C_dev = C_full - K_el * v.outer_product(v)

        Trial, _Sij_tr, VM_tr, normal = self._elastic_predictor(C_full, stress, D, dt)

        mu_np1 = 1.0 / J_np1 - 1.0
        ws = self._pf_deviatoric_weight(ws, wt, self.eos_closure_mean_stress(J_np1, int_energy))

        dlambda, converged_flag = self._radial_return_multiplier(
            VM_tr,
            mu,
            peeq,
            El_Temp,
            dt,
            yield_scale,
            inp.max_iter,
            inp.tol_res,
            inp.line_iter_max,
        )

        stress_dev_final = Trial - dlambda * (C_dev @ normal)
        Sij_final = (
            stress_dev_final
            - (1.0 / 3.0) * (stress_dev_final[0] + stress_dev_final[1] + stress_dev_final[2]) * eye
        )
        VM_eff, _n_final = self._vm_and_normal(Sij_final)  # named, not ``_``: L494
        VM_final = ws * VM_eff

        p_final = peeq + dlambda
        edot = dlambda / dt
        # Internal energy: the dissipated fraction of the plastic work the carried (degraded)
        # deviator actually does, per reference volume: chi_TQ J ws sigma_y,eff d eps_p. Heating
        # by the undegraded work would let a sheared-out point (ws -> kappa) gain energy for work
        # it never does, and E feeds the undegraded compressive pressure. The PF shear drive keeps
        # the effective work in its own history (plastic_work_dev_increment).
        flow_eff = self.effective_flow_stress(p_final, edot, El_Temp, yield_scale)
        int_energy_np1 = int_energy + thermal.QT * J_np1 * dlambda * ws * flow_eff
        if ti.static(getattr(eos, "energy_mode", "plastic_work") == "full"):
            # + volumetric work -p dJ of the pressure the material carries (tension degraded by
            # wt, compression not), trapezoidal; implicit in E_np1 through p_np1, solved per
            # pressure branch in closed form because p is affine in E.
            p_n = eos.get_pressure(1.0 / inp.Jn - 1.0, int_energy)
            int_energy_np1 = eos.full_energy_update(
                int_energy_np1, self._carried_pressure(p_n, wt), inp.Jn, J_np1, mu_np1, wt
            )
        # Physical dissipation s : d eps_p = ws_eff sigma_y,eff dlambda (as the non-EOS return).
        Wp_inc = dlambda * VM_final
        El_Temp_final = El_Temp + thermal.QT * Wp_inc / (thermal.Cp * self.StressModel.elastic.rho)

        p_eos = eos.get_pressure(mu_np1, int_energy_np1)
        p_phys = self._carried_pressure(p_eos, wt)
        stress_np1 = ws * Sij_final - p_phys * eye
        stress_eff = Sij_final - p_eos * eye

        out = self.SUOutput(
            stress=stress_np1,
            stress_eff=stress_eff,
            peeq=p_final,
            edot=edot,
            El_Temp=El_Temp_final,
            VM=VM_final,
            plastic_strain_inc=dlambda * normal,
            p_eos=p_eos,
            Jnp1=J_np1,
            int_energy_np1=int_energy_np1,
            stored=(1 - thermal.QT) * Wp_inc,
            dissipated=thermal.QT * Wp_inc,
            converged=converged_flag,
        )
        return out

    @ti.func
    def _carried_pressure(self, p_eos, wt):
        """Pressure the degraded material carries: ``wt p`` in tension (``p < 0``), ``p`` otherwise."""
        return (wt * tm.step(0.0, -p_eos) + tm.step(0.0, p_eos)) * p_eos

    @ti.func
    def eos_closure_mean_stress(self, J_np1, int_energy_n):
        """Mean stress at which ``CPP_EOS_eff`` tests the deviatoric spall closure.

        ``-p_eos(chi, E_n)`` with ``chi = 1/J_np1 - 1`` and the START-of-step internal energy
        ``E_n`` (the deviatoric return runs before the energy update), not the returned
        ``-p_eos(chi, E_n+1)`` of ``stress_eff``. A caller that degrades like the EOS return's
        deviator (e.g. the one-point HEX8 hourglass stiffness) takes its closure mean from here.
        """
        return -self.StressModel.EOS.get_pressure(1.0 / J_np1 - 1.0, int_energy_n)

    @ti.func
    def compression_only_pressure(self, J, int_energy):
        """Pressure (compression positive, >= 0) of a pressure-only (eroded) material point.

        The volumetric law of the live point, without its deviator and without tension: with an
        EOS ``max(p_eos(1/J - 1, E), 0)`` at the internal energy ``E`` per reference volume
        (frozen by the caller), else ``max(-K ln J, 0)`` with the elastic bulk modulus ``K``
        (the hypoelastic rate law's ``p``). Both are functions of ``J`` alone at fixed ``E``,
        continuous through ``p = 0``, so a point unloading from compression returns its work.
        The phase field never degrades compression, so this is the compressive response the
        point had before it was eroded. The caller keeps ``J > 0``.
        """
        return ti.max(self._volumetric_pressure(J, int_energy), 0.0)

    @ti.func
    def _volumetric_pressure(self, J, int_energy):
        """Pressure of the volumetric law without the tension cut (EOS, else ``-K ln J``)."""
        p = J * 0.0
        if ti.static(self.has_eos):
            p = self.StressModel.EOS.get_pressure(1.0 / J - 1.0, int_energy)
        else:
            C_full = self.StressModel.elastic.get_Lmat(self.is_eng)
            v = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            p = -v.dot(C_full @ v) / 9.0 * ti.log(J)
        return p

    @ti.func
    def compression_only_bulk_tangent(self, J, int_energy):
        """Spatial bulk tangent ``-J dp/dJ`` of ``compression_only_pressure`` [Pa], for its wave speed.

        Evaluated at ``min(J, 1)``, so an element in tension reports the stiffness it meets on
        closing (the compressive branch at ``J = 1``) rather than zero; central difference of the
        uncut volumetric law (``K`` for ``-K ln J``). The caller keeps ``J > 0``.
        """
        Jc = ti.min(J, 1.0)
        h = 1.0e-6 * Jc
        dp = self._volumetric_pressure(Jc + h, int_energy) - self._volumetric_pressure(
            Jc - h, int_energy
        )
        return ti.max(-Jc * dp / (2.0 * h), 0.0)

    @ti.func
    def CPP_EOS_eff(
        self,
        D,
        stress_eff,
        peeq,
        El_Temp,
        dt,
        J_np1,
        int_energy,
        d_s=0.0,
        d_t=0.0,
        yield_scale=1.0,
    ):
        """EOS twin of ``Closest_Point_Projection_eff`` for the FE routes (``_CPP_EOS_eff_impl``).

        ``J_np1`` is the end-of-step volume ratio (``det F``, or ``exp(tr eps)`` on small strain)
        and ``int_energy`` the start-of-step internal energy per reference volume. Returns
        ``(stress, stress_eff, peeq, edot, El_Temp, VM, plastic_strain_inc, p_eos, int_energy_np1)``.
        An EOS with ``energy_mode == "full"`` needs the start-of-step ``J_n``: ``CPP_EOS_eff_full``.
        """
        ti.static_assert(
            getattr(self.StressModel.EOS, "energy_mode", "plastic_work") != "full",
            "EOS energy 'full' needs the start-of-step J_n: call CPP_EOS_eff_full",
        )
        inp = self._make_input_eos(
            D, stress_eff, peeq, El_Temp, dt, d_s, d_t, J_np1, int_energy, 0.0
        )
        inp.yield_scale = yield_scale
        out = self._CPP_EOS_eff_impl(inp, J_np1)
        return (
            out.stress,
            out.stress_eff,
            out.peeq,
            out.edot,
            out.El_Temp,
            out.VM,
            out.plastic_strain_inc,
            out.p_eos,
            out.int_energy_np1,
        )

    @ti.func
    def check_full_eos_step(self, J_n, J_np1):
        """Flag an inadmissible full-energy step before evaluating the EOS return."""
        valid = self.StressModel.EOS.full_energy_step_is_valid(J_n, J_np1)
        if not valid:
            ti.atomic_max(self.simulation_failed_flag[None], 1)
        return valid

    @ti.func
    def CPP_EOS_eff_full(
        self,
        D,
        stress_eff,
        peeq,
        El_Temp,
        dt,
        J_n,
        J_np1,
        int_energy,
        d_s=0.0,
        d_t=0.0,
        yield_scale=1.0,
    ):
        """``CPP_EOS_eff`` for ``EOS.energy_mode == "full"``: the energy also takes ``-p dJ`` from ``J_n``.

        Same returns as ``CPP_EOS_eff``; ``J_n`` is the start-of-step volume ratio (through the
        same volumetric seam as ``J_np1``).
        """
        ti.static_assert(
            getattr(self.StressModel.EOS, "energy_mode", "plastic_work") == "full",
            "CPP_EOS_eff_full is the EOS energy 'full' return; use CPP_EOS_eff",
        )
        inp = self._make_input_eos(D, stress_eff, peeq, El_Temp, dt, d_s, d_t, J_n, int_energy, 0.0)
        inp.yield_scale = yield_scale
        out = self._CPP_EOS_eff_impl(inp, J_np1)
        return (
            out.stress,
            out.stress_eff,
            out.peeq,
            out.edot,
            out.El_Temp,
            out.VM,
            out.plastic_strain_inc,
            out.p_eos,
            out.int_energy_np1,
        )

    @ti.func
    def get_Cep_cut_plane(self, stress, peeq, El_Temp, edot, dt, yield_scale: ti.f64 = 1.0):
        """Cut-plane tangent ``C - a (x) (C^T G n) / (n.(G a) + H_eff)``, ``a = C n``.

        Do not simplify the rhs to ``G a``: the general form keeps ``G Cep`` metric-symmetric,
        which CG on ``K = int B^T G Cep B`` requires. ``yield_scale`` scales Sy and dr.
        """
        C = self.StressModel.elastic.get_Lmat(self.is_eng)
        Gv = self._voigt_metric()

        Sy, r, Tsoft, H, dr, _ = self.StressModel.eval_components(peeq, edot, El_Temp, yield_scale)
        r, dr = self._rate_factor(r, dr)
        normal = self._normal_from_stress(stress)

        a = C @ normal
        rhs = C.transpose() @ (Gv @ normal)
        denom = normal.dot(Gv @ a) + Tsoft * (H * r + Sy * dr / dt) + 1e-24

        Cep = C - a.outer_product(rhs) / denom
        return Cep

    @ti.func
    def get_Cep_cpp(
        self,
        stress,
        peeq,
        El_Temp,
        edot,
        dt,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
    ):
        """Metric-consistent continuum CPP tangent (chord / modified Newton in the plastic regime).

        ``stress`` is the EFFECTIVE stress (the yield test is undegraded). Without the strain
        increment it cannot be the algorithmic derivative of the return map; Newton assembly
        should use :meth:`get_Cep_cpp_alg`.
        """
        C_full = self.StressModel.elastic.get_Lmat(self.is_eng)
        GM = self._voigt_metric()
        v = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        K_el = v.dot(C_full @ v) / 9.0
        C_dev = C_full - K_el * v.outer_product(v)

        Sy, r, Tsoft, H, dr, _ = self.StressModel.eval_components(peeq, edot, El_Temp, yield_scale)
        r, dr = self._rate_factor(r, dr)

        normal = self._normal_from_stress(stress)

        # Below static yield Sy = R(peeq) the tangent must be elastic (the rank-1 term is
        # magnitude-independent). Static Sy is conservative: it never disables the correction
        # inside a flowing state.
        vm = self._vm_from_stress(stress)
        plastic = ti.select(vm >= Sy, 1.0, 0.0)

        H_eff = Tsoft * H
        if ti.static(self.do_rate == 1):
            H_eff = Tsoft * (H * r + Sy * dr / dt)

        # a = C_dev n, rhs = C_dev^T (G n), den = n.(G a) + H_eff; do not simplify rhs to G a.
        a = C_dev @ normal
        rhs = C_dev.transpose() @ (GM @ normal)
        denom = normal.dot(GM @ a) + H_eff + 1e-24
        Cep_dev_eff = C_dev - plastic * a.outer_product(rhs) / denom

        ws, wt = self._pf_degradation_pair(d_s, d_t)

        tr_sigma = stress[0] + stress[1] + stress[2]
        h = (1.0 / 3.0) * tr_sigma
        # Hp + Ht == 1 including h == 0 (step() is non-strict and would double the bulk term).
        Ht = ti.select(h >= 0.0, 1.0, 0.0)
        Hp = 1.0 - Ht
        # Degraded stress keeps the sign of its mean, so this is the stress update's branch.
        ws = self._pf_deviatoric_weight(ws, wt, h)

        Cep_dev = ws * Cep_dev_eff
        Cep_vol = (wt * Ht + Hp) * K_el * v.outer_product(v)

        return Cep_dev + Cep_vol

    @ti.func
    def _alg_dev_tangent_eff(self, stress_np1, peeq_n, peeq_np1, T_np1, dt, yield_scale):
        """Effective algorithmic deviatoric tangent of a converged radial return, ``(Cep_dev_eff, K_el, v)``.

        ``stress_np1`` is the returned EFFECTIVE stress, ``peeq_np1 - peeq_n`` its ``dlambda``.
        The deviatoric base is scaled by ``beta = 1 - 3 mu dlambda / VM_trial`` and the rank-1
        term by ``rho = 1 - dlambda (3 mu + H_eff) / VM_trial`` (both -> 1 as dlambda -> 0).
        """
        vm_np1 = self._vm_from_stress(stress_np1)
        delta_lambda = peeq_np1 - peeq_n

        C_full = self.StressModel.elastic.get_Lmat(self.is_eng)
        mu = self.StressModel.elastic.mu
        GM = self._voigt_metric()
        v = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        K_el = v.dot(C_full @ v) / 9.0
        C_dev = C_full - K_el * v.outer_product(v)

        # edot = dlambda/dt matches the return map's converged rate.
        Sy, r, Tsoft, H, dr, _ = self.StressModel.eval_components(
            peeq_np1, delta_lambda / dt, T_np1, yield_scale
        )
        r, dr = self._rate_factor(r, dr)

        normal = self._normal_from_stress(stress_np1)
        # Gate on dlambda > 0 (the return map's own flag).
        plastic = ti.select(delta_lambda > 0.0, 1.0, 0.0)

        H_eff = Tsoft * H
        if ti.static(self.do_rate == 1):
            H_eff = Tsoft * (H * r + Sy * dr / dt)

        a = C_dev @ normal
        rhs = C_dev.transpose() @ (GM @ normal)
        denom = normal.dot(GM @ a) + H_eff + 1e-24
        rank1 = a.outer_product(rhs) / denom

        # Simo-Hughes split with normal = sqrt(3/2) n_unit, VM = sqrt(3/2)|s|, dlambda = dp:
        # beta = 1 - 3 mu dl / VM_trial, rho = 1 - dl (3 mu + H_eff) / VM_trial.
        VM_trial = vm_np1 + 3.0 * mu * delta_lambda
        beta = vm_np1 / (VM_trial + 1e-24)
        rho = 1.0 - delta_lambda * (3.0 * mu + H_eff) / (VM_trial + 1e-24)
        scale_dev_base = 1.0 - plastic * (1.0 - beta)
        scale_rank1 = plastic * rho
        Cep_dev_eff = scale_dev_base * C_dev - scale_rank1 * rank1
        return Cep_dev_eff, K_el, v

    @ti.func
    def deviatoric_tangent_shear_ratio(
        self, stress_eff_np1, peeq_n, peeq_np1, T_np1, dt, yield_scale: ti.f64 = 1.0
    ):
        """``tr(Cep_dev_eff) / tr(C_dev)`` in [0, 1]: the mean deviatoric eigenvalue of the step's
        effective algorithmic tangent relative to the elastic ``2 mu`` (exactly 1 when elastic).

        Undegraded (the damage weight is applied by the caller, once). For an isotropic
        stiffness of the step state, e.g. the one-point HEX8 hourglass stabilisation;
        clamped to [0, 1] (thermal softening can drive the flow-normal eigenvalue negative).
        """
        Cep_dev_eff, K_el, v = self._alg_dev_tangent_eff(
            stress_eff_np1, peeq_n, peeq_np1, T_np1, dt, yield_scale
        )
        C_full = self.StressModel.elastic.get_Lmat(self.is_eng)
        C_dev = C_full - K_el * v.outer_product(v)
        tr_ep = Cep_dev_eff[0, 0] * 0.0
        tr_el = Cep_dev_eff[0, 0] * 0.0
        for i in ti.static(range(6)):
            tr_ep += Cep_dev_eff[i, i]
            tr_el += C_dev[i, i]
        return ti.min(ti.max(tr_ep / tr_el, 0.0), 1.0)

    @ti.func
    def get_Cep_cpp_alg(
        self, D, stress_n, peeq_n, T_n, dt, d_s=0.0, d_t=0.0, yield_scale: ti.f64 = 1.0
    ):
        """Algorithmic CPP tangent: re-solves the return map, then scales the continuum tangent.

        Evaluated at the updated stress; the deviatoric base is scaled by
        ``beta = 1 - 3 mu dlambda / VM_trial`` and the rank-1 term by
        ``rho = 1 - dlambda (3 mu + H_eff) / VM_trial`` (both -> 1 as dlambda -> 0).
        ``D`` is forwarded verbatim to CPP, which multiplies it by ``dt``: a rate on explicit
        and TL paths, the strain increment with ``dt = 1`` on implicit small-strain paths.
        ``stress_n``/``peeq_n``/``T_n`` are the archived converged state, ``stress_n``
        effective. ``beta``/``rho`` are effective-space ratios; the damage scales the result.
        """
        inp = self._make_input_pf(D, stress_n, peeq_n, T_n, dt, d_s, d_t)
        inp.yield_scale = yield_scale
        out = self._Closest_Point_Projection_impl(inp)
        stress_np1 = out.stress_eff
        Cep_dev_eff, K_el, v = self._alg_dev_tangent_eff(
            stress_np1, peeq_n, out.peeq, out.El_Temp, dt, yield_scale
        )

        ws, wt = self._pf_degradation_pair(d_s, d_t)

        tr_sigma = stress_np1[0] + stress_np1[1] + stress_np1[2]
        h = (1.0 / 3.0) * tr_sigma
        Ht = ti.select(h >= 0.0, 1.0, 0.0)
        Hp = 1.0 - Ht
        ws = self._pf_deviatoric_weight(ws, wt, h)

        Cep_dev = ws * Cep_dev_eff
        Cep_vol = (wt * Ht + Hp) * K_el * v.outer_product(v)

        return Cep_dev + Cep_vol

    def cpp_update_jacobians_refusal(self) -> str:
        """Why :meth:`cpp_update_jacobians` is unavailable for this model ("" when it is available).

        The Jacobians cover the undamaged closest-point update only: an EOS or a phase-field
        model changes the stress map, and the cut-plane update is a different algorithm. A
        phase-field model is covered by :meth:`cpp_update_jacobians_eff`.
        """
        if self.Stress_Update_Flag != "Closest_Point_Projection":
            return f"stress update '{self.Stress_Update_Flag}' is not the closest-point projection"
        if self.has_eos:
            return "the model carries an equation of state"
        if self.StressModel.PF_model is not None:
            return "the model carries a phase-field degradation"
        return ""

    def cpp_update_jacobians_eff_refusal(self) -> str:
        """Why :meth:`cpp_update_jacobians_eff` is unavailable for this model ("" when it is available).

        Covered: the closest-point update, with or without a phase-field degradation at fixed
        damage. Not covered: the cut-plane update (a different algorithm), an equation of state
        (the pressure then depends on the volume and energy history), and a deviatoric spall
        closure whose slope in the mean stress is not registered.
        """
        if self.Stress_Update_Flag != "Closest_Point_Projection":
            return f"stress update '{self.Stress_Update_Flag}' is not the closest-point projection"
        if self.has_eos:
            return "the model carries an equation of state"
        if self._pf_closure_active() and self._dev_spall_closure_slope is None:
            return (
                f"the deviatoric spall closure {self.deviatoric_spall_closure!r} has no "
                "registered mean-stress slope (register_deviatoric_spall_closure_slope)"
            )
        return ""

    def _pf_closure_active(self) -> bool:
        """Python bool: the deviatoric spall closure takes part in this model's stress update."""
        return spall_closure_active(self.has_asb, self.has_spall, self._pf_coupling_combined)

    @ti.func
    def _radial_return_trial_jacobian(self, D, stress_n, peeq_n, T_n, dt):
        """Radial return from ``stress_n`` and its derivative in the trial stress.

        Returns ``(Trial, stress_np1, dstress_dtrial, Stiffness, converged)``: the elastic trial
        stress, the returned (undegraded) stress, the 6x6 derivative of the second in the first
        and the elastic stiffness, so ``d stress_np1 / d stress_n = dstress_dtrial`` and
        ``d stress_np1 / d (D dt) = dstress_dtrial @ Stiffness``. The branch and slope rules
        are those documented on :meth:`cpp_update_jacobians`.
        """
        inp = self._make_input_pf(D, stress_n, peeq_n, T_n, dt, 0.0, 0.0)
        v = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        mu = self.StressModel.elastic.mu
        Stiffness = self.StressModel.elastic.get_Lmat(self.is_eng)

        Trial, Sij, VM_trial, normal = self._elastic_predictor(Stiffness, stress_n, D, dt)
        dlambda, converged = self._radial_return_multiplier(
            VM_trial,
            mu,
            peeq_n,
            T_n,
            dt,
            inp.yield_scale,
            inp.max_iter,
            inp.tol_res,
            inp.line_iter_max,
        )
        stress_np1 = Trial - dlambda * (Stiffness @ normal)

        # d stress_np1 / d Trial = vol + b dev + gamma s (x) s, with s the trial deviator.
        vol = v.outer_product(v) / 3.0
        dev = ti.Matrix.identity(self.float_ti, 6) - vol
        b = 1.0 - 3.0 * mu * dlambda / VM_trial
        gamma = b * 0.0
        flow0, _slope0 = self._flow_stress_and_slope(peeq_n, 0.0, T_n, dt, inp.yield_scale)
        if VM_trial - flow0 > 0.0:
            _flow, slope = self._flow_stress_and_slope(peeq_n, dlambda, T_n, dt, inp.yield_scale)
            denom = 3.0 * mu + slope
            if not (denom > 0.0):
                ti.atomic_max(self.simulation_failed_flag[None], 1)
                converged = 0
            elif mult_voigt(Sij, Sij) > 1e-20:
                gamma = (4.5 * mu / (VM_trial * VM_trial)) * (dlambda / VM_trial - 1.0 / denom)
        dstress_dtrial = vol + b * dev + gamma * Sij.outer_product(self._voigt_metric() @ Sij)
        return Trial, stress_np1, dstress_dtrial, Stiffness, converged

    @ti.func
    def cpp_update_jacobians(self, D, stress_n, peeq_n, T_n, dt):
        """Closest-point stress update and its Jacobians in the two mechanical inputs.

        Returns ``(stress_np1, dstress_dstress_n, dstress_dstrain_inc, converged)`` for the
        update ``Closest_Point_Projection(D, stress_n, peeq_n, T_n, dt)`` without damage:
        ``stress_np1`` (Pa), its derivative with respect to the carried stress ``stress_n``
        (6x6, dimensionless) and with respect to the strain increment ``D dt`` (6x6, Pa), at
        fixed ``peeq_n``, ``T_n`` and ``dt``. All tensors are tensorial Voigt in the caller's
        frame; the matrices act on Voigt vectors of symmetric tensors. Nothing is stored.

        The derivative is that of the branch the update accepts: identity in the trial stress
        when ``VM_trial <= flow(0)``, else the implicit derivative of the
        converged radial return with the slope ``d flow / d dlambda`` the return itself uses
        (rate term and clamps included) at the incoming temperature. Where the von Mises
        floor is active the norm does not vary. It is exact up to the local residual the
        return stops at, and one-sided at the yield transition, the rate clamps and the floor.
        A non-positive ``3 mu + slope`` sets ``simulation_failed_flag`` and returns
        ``converged = 0`` with the rank-one term left out. At fixed temperature the shipped
        carriers harden (``slope >= 0``), so only a card that softens in plastic strain faster
        than ``3 mu`` reaches this; the return map itself is ill-posed there.
        """
        ti.static_assert(
            self.cpp_update_jacobians_refusal() == "",
            "cpp_update_jacobians: " + self.cpp_update_jacobians_refusal(),
        )
        _Trial, stress_np1, dstress_dtrial, Stiffness, converged = (
            self._radial_return_trial_jacobian(D, stress_n, peeq_n, T_n, dt)
        )
        return stress_np1, dstress_dtrial, dstress_dtrial @ Stiffness, converged

    @ti.func
    def cpp_update_jacobians_eff(self, D, stress_eff_n, peeq_n, T_n, dt, d_s=0.0, d_t=0.0):
        """Damage-degraded closest-point update and its Jacobians at fixed damage.

        Returns ``(stress, stress_eff, dstress_dstress_eff_n, dstress_dstrain_inc, converged)``
        for ``Closest_Point_Projection_eff(D, stress_eff_n, peeq_n, T_n, dt, d_s, d_t)``: the
        physical (degraded) stress, the effective stress to carry, and the derivatives of the
        PHYSICAL stress with respect to the carried EFFECTIVE stress (6x6, dimensionless) and
        the strain increment ``D dt`` (6x6, Pa), at fixed ``peeq_n``, ``T_n``, ``dt``, ``d_s``
        and ``d_t``. Tensorial Voigt throughout; nothing is stored.

        With ``J = d stress_eff / d Trial`` of :meth:`cpp_update_jacobians`, ``s`` and ``h`` the
        deviator and mean of the returned effective stress and ``h_tr = tr(Trial) / 3``:

            stress = ws s + c h I,    c = wt [h >= 0] + [h < 0],
            d stress / d Trial = (ws P_dev + c P_vol) J + (ws' / 3) s (x) I,

        where ``ws`` is the deviatoric weight after the spall closure at ``h_tr`` and
        ``ws' = d ws / d h_tr`` its registered slope (zero for the shipped closures, which are
        piecewise constant). The strain Jacobian is this matrix times the elastic stiffness.
        The tension switch on ``h`` and a closure's own switches contribute no derivative: the
        Jacobians are those of the branch the update takes and are one-sided where it changes
        (at ``h = 0`` the mean part is continuous, a ``mean_stress_unilateral`` deviator jumps).
        Everything stated for :meth:`cpp_update_jacobians` about the return itself holds here.
        """
        ti.static_assert(
            self.cpp_update_jacobians_eff_refusal() == "",
            "cpp_update_jacobians_eff: " + self.cpp_update_jacobians_eff_refusal(),
        )
        Trial, stress_eff, dstress_dtrial, Stiffness, converged = (
            self._radial_return_trial_jacobian(D, stress_eff_n, peeq_n, T_n, dt)
        )
        v = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        ws_raw, wt = self._pf_degradation_pair(d_s, d_t)
        h_trial = (1.0 / 3.0) * (Trial[0] + Trial[1] + Trial[2])
        ws = self._pf_deviatoric_weight(ws_raw, wt, h_trial)
        dws_dh = ws * 0.0
        if ti.static(self._pf_closure_active()):
            dws_dh = self._dev_spall_closure_slope(ws_raw, wt, h_trial)

        # Same split as ``_Closest_Point_Projection_impl``.
        h = (1.0 / 3.0) * (stress_eff[0] + stress_eff[1] + stress_eff[2])
        Sij = stress_eff - h * v
        Ht_h = ti.select(h >= 0.0, 1.0, 0.0)
        c = wt * Ht_h + (1.0 - Ht_h)
        stress = ws * Sij + (c * h) * v

        vol = v.outer_product(v) / 3.0
        dev = ti.Matrix.identity(self.float_ti, 6) - vol
        dstress_dtrial_phys = (ws * dev + c * vol) @ dstress_dtrial + (
            dws_dh / 3.0
        ) * Sij.outer_product(v)
        return stress, stress_eff, dstress_dtrial_phys, dstress_dtrial_phys @ Stiffness, converged

    @ti.func
    def get_Cep_cpp_dev_only(self, stress, peeq, T, edot, dt, d_s=0.0, yield_scale: ti.f64 = 1.0):
        """Deviatoric consistent CPP tangent (no bulk)."""
        C_full = self.StressModel.elastic.get_Lmat(self.is_eng)
        v = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        K_el = v.dot(C_full @ v) / 9.0
        C_dev = C_full - K_el * v.outer_product(v)

        Sy, r, Tsoft, H, dr, _ = self.StressModel.eval_components(peeq, edot, T, yield_scale)
        r, dr = self._rate_factor(r, dr)

        GM = self._voigt_metric()
        normal = self._normal_from_stress(stress)

        H_eff = Tsoft * H
        if ti.static(self.do_rate == 1):
            H_eff = Tsoft * (H * r + Sy * dr / dt)

        a = C_dev @ normal
        rhs = C_dev.transpose() @ (GM @ normal)
        denom = normal.dot(GM @ a) + H_eff + 1e-24
        Cep_dev = C_dev - a.outer_product(rhs) / denom

        if ti.static(self.has_asb):
            Cep_dev = self.PF_ASB.degradation(d_s) * Cep_dev

        return Cep_dev

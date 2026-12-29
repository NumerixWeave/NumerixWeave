"""Unified Gurson-Tvergaard-Needleman (GTN) ductile-damage model, mirroring :mod:`EVP_Uni`.

``constitutive_model.Stress_Update[_elem]`` dispatches at JIT to ``"Implicit"`` (Aravas
two-scalar return map) or ``"Rate_Tangent"`` (Peirce-Needleman theta-method). ``peeq``
is the MATRIX equivalent plastic strain; sigma_bar comes only from
``StressModel.eval_components``. Physics hooks (``fstar``, ``nucleation``,
``porous_potential``, ``void_growth``) are called directly, never via ``ti.static``.
"""

import numpy as np
import taichi as ti

from .bricks.damage_coupling import (
    DEFAULT_DEVIATORIC_SPALL_CLOSURE,
    PFDegradationMixin,
    spall_closure_active,
)
from .generated.plasticity.johnson_cook import JohnsonCook as GeneratedJohnsonCook
from .generated.plasticity.swift_voce import SwiftVoce
from .generated.plasticity.tabulated_isotropic import TabulatedIsotropic
from .GTN import (
    FStarTvergaard,
    GursonGrowth,
    GursonTvergaardNeedleman,
    NucleationBundle,
    StrainNucleationGaussian,
    StressNucleationGaussian,
    ZeroNucleation,
)
from .MechBase import MechBase
from .Stress_models.ElasticIsotropic import ElasticIsotropic
from .Stress_models.NixonRateHardening import NixonRateHardening
from .Stress_models.PlasticityModels import (
    JohnsonCook,
    PowerLawModel,
    PowerLawSimp,
    PureElastic,
    VoceHardeningModel,
)

# ``chi_n`` default when the caller carries no stress-nucleation history: below any physical
# ``sigma_bar + p`` (stress units), so the start-of-step state sets the threshold. Finite in f32.
CHI_UNSET = -1.0e30

# Iteration cap of the scalar work-closure solve and of the search for its upper bracket end. Newton
# from that end converges in a few steps; the cap bounds the bisection fallback (about 50 halvings,
# each after at most one Newton step, reach f64 round-off).
_WORK_CLOSURE_MAX_ITER = 120
# Largest residual, in units of the stopping tolerance, with which a bracket that has closed counts as
# solved for a law of unknown type.
_WORK_CLOSURE_ACCEPT = 100.0
# Newton steps of the work closure that are tried before its root is bracketed.
_WORK_CLOSURE_NEWTON = 4
# Without a certainty that the matrix work rises, its first branch is looked for from this share of
# the upper end, at increments that double.
_WORK_CLOSURE_FIRST_SHARE = 1.0 / 64.0
# Without that certainty, a root counts only while the strength there is at least this share of the
# largest one met on the way. While the work ``x sigma_bar`` rises, the strength falls at most as
# ``1 / x``, so by half from one increment looked at to the next.
_WORK_CLOSURE_LEAST_SHARE = 0.5

# First equilibrium state (:meth:`constitutive_model._first_equilibrium`).
# Evaluations of its outer equation: enough for a long table and the bisection of a bracket.
_EQUILIBRIUM_MAX_ITER = 400
# Largest residual of that equation, relative to the strain increment, with which its root counts as
# found ``(f64, f32)``. A larger one at the end of the bisection marks a jump, not a root.
_EQUILIBRIUM_ACCEPT = (1e-9, 1e-3)
# Steps from the trial mean stress towards 0 in which the first state at a given strength is sought.
_MEAN_STRESS_STEPS = 8
# Parts into which a steep piece of a table is divided. A load within about 1e-3 of the largest one
# that such a piece carries can miss that state.
_STEEP_PIECE_PARTS = 16
# Softening slope, relative to the slope of elastic unloading, from which a step may have several
# states. The elastic slope is that of a held porosity; growing voids lower it, hence the margin.
_STEEP_SOFTENING = 0.25
# Bound on ``|p| / sigma_bar`` in that slope: the yield surface of a porosity of 1e-13 ends there.
_STEEP_MEAN_STRESS = 20.0
# Initial strength, relative to ``3 mu``, below which Newton can run out of steps: with voids at a
# strain increment of about 1e-2, without voids at 1e-6 and below.
_SMALL_STRENGTH = 2e-4

# Largest relative residual ``(f64, f32)`` with which the implicit return may end: |R1| over the sum
# of the sizes of its two terms, at every exit, and |Phi| over that of its terms, at the exit after
# a small Newton increment. R1 has the unit strain/stress, so only its relative size means the same
# in every system of units. A relative error e of Phi moves the returned von Mises stress by about
# e sigma_bar, so the state is within 1e-4 (f32: 1e-3) of the flow stress of the yield surface.
# That is some hundred times the round-off of the terms in f32 (about 1e-5 at a trial stress of a
# hundred flow stresses), so a return at its numerical floor passes, also with a stiff rate term,
# while a stalled one has a relative residual of order one.
_RETURN_RESIDUAL_REL = (1e-4, 1e-3)
# Relative R1 allowed per unit of ``tol_res`` at the exit on the residuals, up to the limit above.
# The default ``tol_res`` gives that limit; a tighter one tightens the flow rule with the yield
# function.
_FLOW_REL_PER_TOL_RES = 100.0
# Floor ``(f64, f32)`` of the R1 test, relative to the product of the norms of the flow increment
# and of the normal to the potential. Both terms of R1 are round-off where the mean stress
# vanishes (pure shear), and only this product still measures them.
_RETURN_FLOW_FLOOR = (1e-10, 1e-5)
# Round-off ``(f64, f32)`` of the returned ``p`` and ``q``, relative to the trial values they are
# differences of: four machine epsilons. It is the floor of the R1 test where the trial stress is
# thousands of times the strength (a coalesced point near the end of its drop).
_RETURN_STRESS_ROUND_OFF = (8.9e-16, 4.8e-7)

# Values of ``failure`` in the output struct: why a return has ``converged = 0`` (0: it has not).
FAILURE_NONE = 0
FAILURE_NO_STRENGTH = 1
FAILURE_WORK_CLOSURE = 2
FAILURE_ITERATIONS = 3
FAILURE_INADMISSIBLE = 4
FAILURE_POROSITY_ABOVE_FF = 5
FAILURE_NO_MULTIPLIER = 6
FAILURE_STEEP_SOFTENING = 7
#: The text of each value.
RETURN_FAILURES = {
    FAILURE_NONE: "no failure",
    FAILURE_NO_STRENGTH: "the matrix has no strength (at melt)",
    FAILURE_WORK_CLOSURE: (
        "no matrix strain balances the plastic work (the matrix loses its strength within the step)"
    ),
    FAILURE_ITERATIONS: "the local iteration did not converge",
    FAILURE_INADMISSIBLE: "the plastic increment is inadmissible (porosity below 0 or reversed flow)",
    FAILURE_POROSITY_ABOVE_FF: "the increment takes the porosity above ff",
    FAILURE_NO_MULTIPLIER: "the plastic multiplier is undefined",
    FAILURE_STEEP_SOFTENING: (
        "the matrix softens so steeply that the step may have several states, and the model has no "
        "search for the first one"
    ),
}

# Response of a coalesced point (f* at its failure value 0.9/q1) in the implicit return.
COALESCED_RESPONSES = ("frozen", "limit_surface")
# Porosities within this relative distance ``(f64, f32)`` of the coalescence limit count as at the
# limit, so that the stored porosity of a coalesced point is recognised in the next step.
_LIMIT_POROSITY_REL = (1e-12, 1e-6)
# Largest change of ``f*`` over that distance, relative to the failure value. Where ``ff`` is close to
# ``fc``, ``f*`` is so steep that the distance alone would reach porosities of full strength.
_LIMIT_FSTAR_REL = (1e-10, 1e-4)
# Smallest ``ff - fc`` in units in the last place of ``ff``.
_MIN_COALESCENCE_ULPS = 4
# Halvings of the bracket in the limit-surface solve: past the round-off of f64.
_LIMIT_SURFACE_HALVINGS = 60
# Passes of that solve with the flow stress at the matrix strain and rate of the pass before. The
# flow stress varies little with either over a step, so each pass gains one or two digits; the
# Newton iteration of the return removes the rest.
_LIMIT_SURFACE_PASSES = 4
# Default plastic strain, counted from coalescence, over which a coalesced point on the limit
# surface loses its strength.
COALESCENCE_DROP_STRAIN = 0.05
# Smallest share ``(f64, f32)`` of the matrix flow stress left on that surface. The shear strength
# of the surface is 0.1 of the flow stress, so 1e-6 of the flow stress remains. The returned von
# Mises stress is the difference of two terms of the size of the trial stress; in f32 their
# round-off would exceed a strength that small.
_LIMIT_SURFACE_MIN_STRENGTH = (1e-5, 1e-3)
# Share of the elastic stiffness added to the tangent of a point flowing on that surface, whose own
# stiffness vanishes with its strength. It never enters the stress.
_LIMIT_SURFACE_TANGENT_FLOOR = 1e-6

# Per-element-group parameter palette: kernels gather ``param_field[group_ids[element]]``,
# a branchless read whose IR is independent of ``n_groups``. Canonical column order:
_GTN_PARAM_NAMES = (
    "q1",
    "q2",
    "q3",
    "fc",
    "ff",
    "xk",  # Tvergaard accelerated-coalescence slope (1/q1 - fc)/(ff - fc)
    "fstar_fail",  # f* coalescence-freeze band 0.9/q1
    "f_N",  # strain law: nucleable fraction
    "s_N",  # strain law: standard deviation (dimensionless)
    "eps_N",  # strain law: mean matrix strain
    "sig_N",  # stress law: mean of sigma_bar + p (stress units)
    "f_N_stress",  # stress law: nucleable fraction (0 = off for the group)
    "s_N_stress",  # stress law: standard deviation (stress units)
)
_GTN_N_PARAMS = len(_GTN_PARAM_NAMES)

# Material columns that ``constitutive_model`` appends to every palette row, after the GTN
# columns: the isotropic elastic constants (``lame_2mu = lame + 2 mu`` is formed on the host,
# as ``ElasticIsotropic.get_Lmat`` forms it), then the adiabatic-heating values, then the
# hardening row of a typed law in its ``PARAM_NAMES`` order. Palette kernels read these
# values from the row, so a change of value does not change the compiled kernel.
_GTN_MATERIAL_NAMES = ("K", "mu", "lame", "lame_2mu", "QT", "Cp", "rho")
_GTN_MATERIAL_COL = {name: _GTN_N_PARAMS + index for index, name in enumerate(_GTN_MATERIAL_NAMES)}
_GTN_HARDENING_COL0 = _GTN_N_PARAMS + len(_GTN_MATERIAL_NAMES)

# Hardening laws whose row is read at run time on the palette path (``eval_components_params``
# with the gathered row). Any other law keeps its values compiled into the kernel.
_RUNTIME_HARDENING_TYPES = (
    GeneratedJohnsonCook,
    JohnsonCook,
    PowerLawModel,
    PowerLawSimp,
    VoceHardeningModel,
)


def _initial_strength(plastic):
    """Flow stress of a virgin matrix whose strength does not fall with its strain, else ``None``.

    ``None`` also for a law of a type not known here.
    """
    amplitudes = ()
    if type(plastic) in (GeneratedJohnsonCook, JohnsonCook):
        strength, amplitude = plastic.default_param_row.values[:2]
        amplitudes = (amplitude,)
    elif type(plastic) is VoceHardeningModel:
        row = dict(zip(plastic.PARAM_NAMES, plastic.default_param_row.values, strict=True))
        strength, amplitudes = row["sigma0"], (row["Q_inf"], row["b"])
    elif type(plastic) in (PowerLawModel, PowerLawSimp):
        row = dict(zip(plastic.PARAM_NAMES, plastic.default_param_row.values, strict=True))
        strength, amplitudes = row["sigma0"], (row["n"], row.get("K", 0.0))
    elif type(plastic) is SwiftVoce:
        strength, amplitudes = plastic.sigma0, (plastic.Qsat, plastic.b, plastic.K, plastic.n)
    elif type(plastic) is PureElastic:
        strength = plastic.sigma0
    elif type(plastic) is TabulatedIsotropic:
        strength = min(plastic._sigma)
    else:
        return None
    return None if min(amplitudes, default=0.0) < 0.0 else float(strength)


class GTNParamPalette:
    """Per-group GTN parameter palette plus per-element group index.

    ``params`` is ``(n_groups, _GTN_N_PARAMS)`` in ``_GTN_PARAM_NAMES`` order; ``xk`` and
    ``fstar_fail`` (= 0.9/q1) are derived per group. Each group dict needs ``q1, q2, fc,
    ff``; ``q3`` defaults to ``q1**2`` and the strain-nucleation keys ``f_N, s_N, eps_N`` to
    (0.04, 0.1, 0.3). Stress nucleation is off for a group unless it sets ``f_N_stress > 0``,
    which then also needs ``s_N_stress > 0`` and ``sig_N`` (both in stress units); absent
    stress keys are stored as ``f_N_stress = 0``, ``s_N_stress = 1``, ``sig_N = 0``. A group
    only nucleates under stress when the model enables stress nucleation.
    ``group_ids`` are 0-based per-element indices or ``None``.

    Raises:
        ValueError: empty palette, missing key, ``q1 <= 0``, ``ff <= fc``, an incomplete
            stress-nucleation group or bad id.
    """

    def __init__(self, groups, group_ids=None):
        groups = list(groups)
        if len(groups) == 0:
            raise ValueError("GTNParamPalette needs at least one group")

        rows = []
        for gi, g in enumerate(groups):
            try:
                q1 = float(g["q1"])
                q2 = float(g["q2"])
                fc = float(g["fc"])
                ff = float(g["ff"])
            except KeyError as exc:
                raise ValueError(f"group {gi} missing required GTN parameter {exc}") from exc
            q3 = float(g["q3"]) if g.get("q3") is not None else q1 * q1
            f_N = float(g.get("f_N", 0.04))
            s_N = float(g.get("s_N", 0.1))
            eps_N = float(g.get("eps_N", 0.3))
            f_N_stress = float(g.get("f_N_stress") or 0.0)
            s_N_stress = g.get("s_N_stress")
            sig_N = g.get("sig_N")
            if s_N_stress is not None and not float(s_N_stress) > 0.0:
                raise ValueError(f"group {gi}: s_N_stress must be > 0 (got {s_N_stress})")
            if f_N_stress < 0.0:
                raise ValueError(f"group {gi}: f_N_stress must be >= 0 (got {f_N_stress})")
            if f_N_stress > 0.0 and (s_N_stress is None or sig_N is None):
                raise ValueError(
                    f"group {gi}: f_N_stress > 0 needs s_N_stress and sig_N (stress units)"
                )
            s_N_stress = 1.0 if s_N_stress is None else float(s_N_stress)
            sig_N = 0.0 if sig_N is None else float(sig_N)
            if q1 <= 0.0:
                raise ValueError(f"group {gi}: q1 must be > 0 (got {q1})")
            if ff <= fc:
                raise ValueError(f"group {gi}: ff must exceed fc (got fc={fc}, ff={ff})")
            f_u = 1.0 / q1
            xk = (f_u - fc) / (ff - fc)
            fstar_fail = 0.9 / q1
            rows.append(
                [q1, q2, q3, fc, ff, xk, fstar_fail, f_N, s_N, eps_N, sig_N, f_N_stress, s_N_stress]
            )

        self._params = np.asarray(rows, dtype=float)  # (n_groups, _GTN_N_PARAMS)

        if group_ids is not None:
            raw = np.asarray(group_ids)
            if not np.issubdtype(raw.dtype, np.integer):
                if not (np.all(np.isfinite(raw)) and np.all(raw == np.floor(raw))):
                    raise ValueError("group_ids must be integer-valued")
            n = self.n_groups
            lo, hi = raw.min(), raw.max()
            if lo < 0 or hi >= n:
                raise ValueError(f"group_ids must be in [0, {n}); got range [{lo}, {hi}]")
            self._group_ids = raw.astype(np.int32, copy=False)
        else:
            self._group_ids = None

    @property
    def n_groups(self) -> int:
        """Number of distinct parameter groups in the palette."""
        return self._params.shape[0]

    @property
    def params(self) -> np.ndarray:
        """``(n_groups, _GTN_N_PARAMS)`` array of group parameter rows."""
        return self._params

    @property
    def has_stress_nucleation(self) -> bool:
        """True when any group sets a positive stress-nucleation fraction ``f_N_stress``."""
        return bool(np.any(self._params[:, _GTN_PARAM_NAMES.index("f_N_stress")] > 0.0))

    @property
    def group_ids(self):
        """Per-element group-index array, or ``None`` if not set."""
        return self._group_ids

    def resolve(self, group_id: int) -> np.ndarray:
        """Return the parameter row (``_GTN_N_PARAMS``,) for ``group_id``."""
        if group_id < 0 or group_id >= self.n_groups:
            raise IndexError(f"group_id {group_id} out of range [0, {self.n_groups})")
        return self._params[group_id]

    def __repr__(self) -> str:
        ids_shape = None if self._group_ids is None else self._group_ids.shape
        return f"GTNParamPalette(n_groups={self.n_groups}, group_ids_shape={ids_shape})"


def _make_gtn_param_type(ti_type, n_hardening=0, limit_surface=False):
    """Build the per-element GTN-parameter struct type (scalar fill or palette gather).

    The struct carries the GTN values, the material values of :data:`_GTN_MATERIAL_NAMES`,
    the hardening row ``hard`` of a typed law when ``n_hardening > 0``, and, where coalesced
    points flow on the limit surface, the share ``strength`` of the matrix flow stress that is
    left at the point during the step.
    """
    fields = dict.fromkeys(_GTN_PARAM_NAMES + _GTN_MATERIAL_NAMES, ti_type)
    if n_hardening > 0:
        fields["hard"] = ti.types.vector(n_hardening, ti_type)
    if limit_surface:
        fields["strength"] = ti_type
    return ti.types.struct(**fields)


# Struct types are built per ``ti_type`` (as in EVP_Uni); module-level names are f64.
# Reserved, defaulted fields (EOS ``Jn/int_energy/dT``, void shape, micro-inertia) are
# inert on the base path; shear (Nahshon-Hutchinson) is a ``void_growth`` parameter.


def _make_gtn_input_type(ti_type):
    """Build the GTNInput struct type for a given floating dtype.

    ``peeq`` is the matrix strain eps_M (not macroscopic), ``f`` the porosity; ``D`` and
    ``stress`` are Voigt 6. ``theta`` weights the Rate_Tangent consistency gradient
    (1 = implicit-rate limit, 0 = forward Euler; ignored by Implicit). ``f_N_strain`` /
    ``f_N_stress`` are per-GP nucleation strengths read only with ``per_gp_f_N_*=True``.
    ``chi_n`` is the running maximum of ``sigma_bar + p`` (stress units) over the accepted
    history, read only when stress nucleation is on; ``CHI_UNSET`` means no history is
    carried. ``isnuc`` permits stress nucleation at the point (1, the default) or suppresses
    it (0); whether it acts in a step is decided by ``chi_n``. ``local_temp_update`` affects
    the EOS path only; non-EOS paths always apply adiabatic heating. ``coalesced_strain`` is the
    plastic strain since coalescence at the start of the step, read only with
    ``coalesced_response="limit_surface"``.
    """
    vec6 = ti.types.vector(6, ti_type)
    return ti.types.struct(
        D=vec6,
        stress=vec6,
        peeq=ti_type,
        f=ti_type,
        El_Temp=ti_type,
        dt=ti_type,
        theta=ti_type,
        f_N_strain=ti_type,
        f_N_stress=ti_type,
        d_s=ti_type,
        d_t=ti_type,
        yield_scale=ti_type,
        Jn=ti_type,
        int_energy=ti_type,
        dT=ti_type,
        void_radius_b=ti_type,
        void_b_dot=ti_type,
        void_aspect_S=ti_type,
        void_axis=vec6,
        max_iter=ti.i32,
        tol_res=ti_type,
        tol_inc=ti_type,
        line_iter_max=ti.i32,
        do_rate=ti.i32,
        local_temp_update=ti.i32,
        D_is_mech=ti.i32,
        isnuc=ti.i32,
        chi_n=ti_type,
        coalesced_strain=ti_type,
    )


def _make_gtn_output_type(ti_type):
    """Build the GTNOutput struct type for a given floating dtype.

    ``El_Temp`` includes Taylor-Quinney heating ``chi sigma:deps_p/(rho c_p)`` when a
    thermal model is set. ``p`` is ``sigma_kk/3``; ``sigbar`` is the end-of-step matrix
    flow stress (drives the app's ``sigbar + p`` nucleation detector); ``fstar`` is
    f*(f) at the committed porosity (drives element deletion). ``dEp``/``dEq`` are the
    Aravas volumetric/deviatoric increments. ``converged = 0`` also marks a plastic
    increment that landed on an inadmissible root (``f < 0``; on the Implicit map also
    ``dEq < 0``, ``q < 0``, a falling matrix strain or a porosity above ``ff``), and on the
    Implicit map a matrix without strength (at melt) or one that loses it within the step; :meth:`constitutive_model.Stress_Update_substepped_elem`
    retries such an increment in sub-steps. ``failure`` holds the reason, a key of
    :data:`RETURN_FAILURES` (0 where ``converged = 1``). ``search`` is 1 where the state was found
    by the search instead of Newton and 2 where it lies behind a drop of the strength that the load
    could not follow (the larger value of the sub-steps). ``chi`` is the running maximum of
    ``sigma_bar + p`` after the step, the next step's ``chi_n``; it is set only when stress
    nucleation is on (0 otherwise). ``coalesced_strain`` is the plastic strain since
    coalescence after the step, the next step's input of that name; it is set only with
    ``coalesced_response="limit_surface"`` (0 otherwise), where ``sigbar`` is the flow stress
    times the share of the strength that is left.
    """
    vec6 = ti.types.vector(6, ti_type)
    return ti.types.struct(
        stress=vec6,
        peeq=ti_type,
        f=ti_type,
        edot=ti_type,
        El_Temp=ti_type,
        VM=ti_type,
        p=ti_type,
        sigbar=ti_type,
        fstar=ti_type,
        dEp=ti_type,
        dEq=ti_type,
        plastic_strain_inc=vec6,
        theta=ti_type,
        p_eos=ti_type,
        Jnp1=ti_type,
        int_energy_np1=ti_type,
        stored=ti_type,
        dissipated=ti_type,
        void_aspect_S_np1=ti_type,
        void_radius_b_np1=ti_type,
        chi=ti_type,
        coalesced_strain=ti_type,
        converged=ti.i32,
        failure=ti.i32,
        search=ti.i32,
    )


GTNInput = _make_gtn_input_type(ti.f64)
GTNOutput = _make_gtn_output_type(ti.f64)


def limit_surface_min_strength(single: bool = False) -> float:
    """Smallest share of the matrix flow stress a coalesced point keeps on the limit surface.

    ``single`` selects the value of single precision, which is larger (round-off).
    """
    return _LIMIT_SURFACE_MIN_STRENGTH[1 if single else 0]


def _hook_has_stress_law(nucleation) -> bool:
    """Whether an injected nucleation hook can return a nonzero stress rate ``B``.

    A bundle whose stress side is :class:`ZeroNucleation` cannot; an opaque hook is assumed
    to, so it gets the running-maximum history that bounds its increments.
    """
    if isinstance(nucleation, ZeroNucleation):
        return False
    stress = getattr(nucleation, "_stress", None)
    return stress is None or not isinstance(stress, ZeroNucleation)


@ti.data_oriented
class constitutive_model(PFDegradationMixin, MechBase):
    """Unified GTN ductile-damage model; ``GTN_Update_Flag`` is ``"Implicit"`` or ``"Rate_Tangent"``.

    ``coalesced_response`` chooses what the implicit return does with a point whose ``f*`` has
    reached the failure value ``0.9/q1``. ``"frozen"`` (default): no more plastic flow, the elastic
    trial stress is returned and ``simulation_failed_flag`` is raised; for callers that remove such
    points themselves. ``"limit_surface"``: the point keeps flowing on the yield surface with
    ``f*`` held at ``0.9/q1`` and its porosity held, so its stress stays within the small strength
    of that surface; no flag is raised.

    On that surface the matrix flow stress is multiplied by ``g = max(1 - e / e_drop, g_min)``.
    ``e`` (``coalesced_strain`` of the input and output structs) is the plastic strain
    ``sum sqrt(dEq^2 + 2/9 dEp^2)`` of the steps that start coalesced, and ``e_drop`` is
    ``coalescence_drop_strain``. A step takes ``g`` at its start, so the loss of strength lags by
    one step: the error is proportional to the step. The hardening of the matrix does not lag.

    ``state_search`` compiles the implicit return with (``True``) or without (``False``) the search
    that takes over from Newton (:meth:`_first_equilibrium`). ``None`` decides by the hardening law
    (:meth:`_resolve_state_search`). Without it a step that Newton does not solve is not converged.
    """

    # Dual-damage coupling mode as in EVP_Uni (plain bool for ti.static).
    _pf_coupling_combined = False
    # Porous yield: the flow has a volumetric part dEp (see MechBase).
    pressure_dependent_plasticity = True

    @staticmethod
    def _resolve_stress_nucleation(sig_N, f_N_stress, s_N_stress, per_gp_f_N_stress) -> bool:
        """Whether stress-controlled nucleation is on; validates its parameters.

        Stress nucleation is on only when ``sig_N`` is given, and then needs its own
        fraction ``f_N_stress >= 0`` and width ``s_N_stress > 0`` in the stress unit of
        ``sig_N``. Without ``sig_N`` only strain nucleation runs, so stress-law arguments and
        ``per_gp_f_N_stress`` are rejected instead of being ignored.
        """
        if sig_N is None:
            given = [
                name
                for name, value in (("f_N_stress", f_N_stress), ("s_N_stress", s_N_stress))
                if value is not None
            ]
            if given:
                raise ValueError(f"{given} set without sig_N; stress nucleation needs sig_N too.")
            if per_gp_f_N_stress:
                raise ValueError(
                    "per_gp_f_N_stress=True needs stress nucleation: pass sig_N, f_N_stress "
                    "and s_N_stress."
                )
            return False
        if f_N_stress is None or s_N_stress is None:
            raise ValueError(
                "sig_N enables stress nucleation, which needs its own f_N_stress and "
                "s_N_stress (stress units); the strain-law f_N and s_N are not reused."
            )
        if not float(s_N_stress) > 0.0:
            raise ValueError(f"s_N_stress must be > 0 (got {s_N_stress}).")
        if not float(f_N_stress) >= 0.0:
            raise ValueError(f"f_N_stress must be >= 0 (got {f_N_stress}).")
        return True

    @staticmethod
    def _positive_tolerance(name, value):
        """``value`` as a float, or ``ValueError`` unless it is finite and > 0."""
        value = float(value)
        if not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"{name} must be finite and > 0 (got {value}).")
        return value

    def _require_resolved_coalescence(self, fc, ff):
        """``ValueError`` where the float type of the model does not resolve ``fc < f < ff``."""
        real = np.float32 if self.float_ti == ti.f32 else np.float64
        if not real(ff) - real(fc) >= _MIN_COALESCENCE_ULPS * np.spacing(real(ff)):
            raise ValueError(
                f"ff must exceed fc by at least {_MIN_COALESCENCE_ULPS} units in the last place of "
                f"{real.__name__} (got fc={fc}, ff={ff}): f* rises from fc to 1/q1 between them."
            )

    def __init__(
        self,
        StressModel,
        is_eng=2,
        GTN_Update_Flag="Implicit",
        Use_Is=False,
        do_rate=1,
        ti_type=ti.f64,
        fstar=None,
        nucleation=None,
        porous_potential=None,
        void_growth=None,
        q1=1.5,
        q2=1.0,
        q3=None,
        fc=0.15,
        ff=0.25,
        f_N=0.04,
        s_N=0.1,
        eps_N=0.3,
        sig_N=None,
        f_N_stress=None,
        s_N_stress=None,
        param_palette=None,
        per_gp_f_N_strain=False,
        per_gp_f_N_stress=False,
        rate_tangent_corrector="picard",
        deviatoric_spall_closure=DEFAULT_DEVIATORIC_SPALL_CLOSURE,
        tol_res=None,
        tol_inc=None,
        coalesced_response="frozen",
        coalescence_drop_strain=None,
        state_search=None,
    ):
        super().__init__(Use_Is, is_eng, ti_type)
        self.StressModel = StressModel
        self.do_rate = do_rate
        self.set_deviatoric_spall_closure(deviatoric_spall_closure)

        self.GTNInput = _make_gtn_input_type(self.float_ti)
        self.GTNOutput = _make_gtn_output_type(self.float_ti)

        # f32 tolerances: 1e-6/1e-10 are below f32 round-off, so Newton would exhaust max_iter.
        if self.float_ti == ti.f32:
            self._tol_res_default = 1e-4
            self._tol_inc_default = 1e-7
        else:
            self._tol_res_default = 1e-6
            self._tol_inc_default = 1e-10
        # Relative residual at which the work closure is solved to round-off.
        self._work_closure_rel = 1e-6 if self.float_ti == ti.f32 else 1e-14
        precision = 1 if self.float_ti == ti.f32 else 0
        self._return_residual_rel = _RETURN_RESIDUAL_REL[precision]
        self._return_flow_floor = _RETURN_FLOW_FLOOR[precision]
        self._return_stress_round_off = _RETURN_STRESS_ROUND_OFF[precision]
        self._limit_porosity_rel = _LIMIT_POROSITY_REL[precision]
        self._limit_fstar_rel = _LIMIT_FSTAR_REL[precision]
        self._equilibrium_accept = _EQUILIBRIUM_ACCEPT[precision]
        self._epsilon = float(np.finfo(np.float32 if precision else np.float64).eps)
        self._min_strength = limit_surface_min_strength(single=self.float_ti == ti.f32)
        # Read when the kernels compile, like the tolerances below.
        self.coalescence_drop_strain = COALESCENCE_DROP_STRAIN
        if coalescence_drop_strain is not None:
            self.coalescence_drop_strain = self._positive_tolerance(
                "coalescence_drop_strain", coalescence_drop_strain
            )
        # Local return stopping tolerances: ``tol_res`` bounds the yield function Phi, the
        # relative flow residual (100 tol_res, at most 1e-4 in f64 and 1e-3 in f32) and the
        # plastic-onset test Phi_tr > tol_res; ``tol_inc`` bounds
        # the Newton increment norm and the porosity floor. ``None`` keeps the dtype default.
        # Both are read when the kernels compile, so they must be set before the first launch.
        if tol_res is not None:
            self._tol_res_default = self._positive_tolerance("tol_res", tol_res)
        if tol_inc is not None:
            self._tol_inc_default = self._positive_tolerance("tol_inc", tol_inc)

        self.simulation_failed_flag = ti.field(dtype=ti.i32, shape=())

        # Rate-tangent Picard non-convergence (numerical, distinct from the physical
        # ``simulation_failed_flag``): kernels record it here and
        # ``raise_on_rate_tangent_nonconvergence()`` raises after the launch.
        self.rate_tangent_nonconv_flag = ti.field(dtype=ti.i32, shape=())
        self.rate_tangent_worst_phi = ti.field(dtype=ti.f64, shape=())
        self.rate_tangent_nonconv_theta = ti.field(dtype=ti.f64, shape=())
        self.rate_tangent_nonconv_iters = ti.field(dtype=ti.i32, shape=())
        self.rate_tangent_nonconv_tol = ti.field(dtype=ti.f64, shape=())

        # q3 defaults to q1**2.
        self.q1 = float(q1)
        self.q2 = float(q2)
        self.q3 = float(q1) * float(q1) if q3 is None else float(q3)
        self.fc = float(fc)
        self.ff = float(ff)
        self._require_resolved_coalescence(self.fc, self.ff)
        if param_palette is not None:
            for row in param_palette.params:
                self._require_resolved_coalescence(
                    row[_GTN_PARAM_NAMES.index("fc")], row[_GTN_PARAM_NAMES.index("ff")]
                )

        # Hooks are called directly in kernels (ti.static fails on data_oriented instances).
        # Strain nucleation (f_N, s_N, eps_N) is driven by the matrix plastic strain. Stress
        # nucleation is a separate law on sigma_bar + p, on only when sig_N is given, and then
        # with its own fraction f_N_stress and width s_N_stress (stress units). The
        # ``stress_nucleation`` flag is a compile-time switch: when it is off, no running
        # maximum is read or written and the kernels are those of a strain-only law.
        self.stress_nucleation = self._resolve_stress_nucleation(
            sig_N, f_N_stress, s_N_stress, per_gp_f_N_stress
        )
        if (
            nucleation is None
            and not self.stress_nucleation
            and param_palette is not None
            and param_palette.has_stress_nucleation
        ):
            raise ValueError(
                "GTNParamPalette sets f_N_stress > 0 but stress nucleation is off; pass sig_N, "
                "f_N_stress and s_N_stress to enable it."
            )

        self._nuc_f_N = float(f_N)
        self._nuc_s_N = float(s_N)
        self._nuc_eps_N = float(eps_N)
        # Placeholders when stress nucleation is off: the ZeroNucleation hook never reads them.
        self._nuc_sig_N = float(sig_N) if self.stress_nucleation else 0.0
        self._nuc_f_N_stress = float(f_N_stress) if self.stress_nucleation else 0.0
        self._nuc_s_N_stress = float(s_N_stress) if self.stress_nucleation else 1.0

        self.fstar = (
            FStarTvergaard(self.q1, self.fc, self.ff, ti_type=self.float_ti)
            if fstar is None
            else fstar
        )
        self.porous_potential = (
            GursonTvergaardNeedleman(self.fstar, self.q1, self.q2, ti_type=self.float_ti)
            if porous_potential is None
            else porous_potential
        )
        if nucleation is not None:
            self.nucleation = nucleation
            # An injected hook with a live stress law needs the same running-maximum history.
            self.stress_nucleation = self.stress_nucleation or _hook_has_stress_law(nucleation)
        elif self.stress_nucleation:
            self.nucleation = NucleationBundle.both(
                float(f_N),
                float(s_N),
                float(eps_N),
                self._nuc_sig_N,
                ti_type=self.float_ti,
                f_N_stress=self._nuc_f_N_stress,
                s_N_stress=self._nuc_s_N_stress,
            )
        else:
            self.nucleation = NucleationBundle.strain_only(
                float(f_N), float(s_N), float(eps_N), ti_type=self.float_ti
            )
        self.void_growth = (
            GursonGrowth(ti_type=self.float_ti) if void_growth is None else void_growth
        )

        # f* saturates at f_u* = 1/q1; failure flag once f* >= 0.9/q1 (rates frozen).
        self._f_u_star = 1.0 / self.q1
        self._fstar_fail_threshold = 0.9 / self.q1

        # Missing thermal model compiles the adiabatic-heating block out.
        self._has_thermal = getattr(self.StressModel, "thermal", None) is not None

        # Palette switch is a model-level ti.static bool, not a per-group branch. On the palette
        # path the isotropic elastic constants, the heating values and the hardening row of a
        # typed law are read from the gathered row; other elastic or hardening models keep
        # their construction-time values in the kernel.
        self._has_param_palette = param_palette is not None
        elastic = self.StressModel.elastic
        plastic = getattr(self.StressModel, "plastic", None)
        self._runtime_elastic = self._has_param_palette and type(elastic) is ElasticIsotropic
        # A stress model that routes ``eval_components`` elsewhere keeps its own evaluation.
        self._runtime_hardening = (
            self._has_param_palette
            and type(plastic) in _RUNTIME_HARDENING_TYPES
            and getattr(self.StressModel, "eval_components", None) == plastic.eval_components
        )
        # ``(end strain, slope)`` of the pieces of a tabulated law, the first being the flat part
        # below the table; empty for other laws. The work closure walks them in order.
        self._table_pieces = ()
        self._table_strengths = ()  # at the ends of the pieces
        if (
            type(plastic) is TabulatedIsotropic
            and getattr(self.StressModel, "eval_components", None) == plastic.eval_components
        ):
            strain, stress = plastic._p, plastic._sigma
            slopes = [0.0] + [
                (stress[i + 1] - stress[i]) / (strain[i + 1] - strain[i])
                for i in range(len(strain) - 1)
            ]
            self._table_pieces = tuple(zip(strain, slopes, strict=True))
            self._table_strengths = tuple(stress)
        self._runtime_heating = self._has_param_palette and self._has_thermal
        self._material_values = self._material_scalars()
        hardening_names = plastic.PARAM_NAMES if self._runtime_hardening else ()
        self.param_row_names = (
            _GTN_PARAM_NAMES
            + _GTN_MATERIAL_NAMES
            + tuple(f"hardening_{name}" for name in hardening_names)
        )
        self._n_hardening = len(hardening_names)
        if self._has_param_palette:
            if param_palette.group_ids is None:
                raise ValueError(
                    "GTNParamPalette must carry group_ids to drive the "
                    "per-element gather (palette-only objects are not usable "
                    "as a constitutive_model param source)."
                )
            n_groups = int(param_palette.n_groups)
            group_ids = np.ascontiguousarray(param_palette.group_ids, dtype=np.int32)
            self._n_gtn_groups = n_groups
            self._n_gtn_elements = int(group_ids.size)
            # Every group gets the same material columns: one model has one stress model.
            material_row = [self._material_values[name] for name in _GTN_MATERIAL_NAMES]
            if self._runtime_hardening:
                material_row += list(plastic.default_param_row.values)
            rows = np.hstack(
                [
                    np.asarray(param_palette.params, dtype=np.float64),
                    np.tile(np.asarray(material_row, dtype=np.float64), (n_groups, 1)),
                ]
            )
            # Allocated once at construction, before any kernel JIT (arm64 SNode placement).
            self._gtn_param_field = ti.field(self.float_ti, shape=rows.shape)
            self._gtn_group_index = ti.field(ti.i32, shape=(self._n_gtn_elements,))
            np_dtype = np.float32 if self.float_ti == ti.f32 else np.float64
            self._gtn_param_field.from_numpy(np.ascontiguousarray(rows, dtype=np_dtype))
            # Palette precedes the mesh; ``set_param_group_index`` resizes the index to NELM.
            self._gtn_builder_group_ids = group_ids.ravel()
            self._gtn_group_index.from_numpy(self._gtn_builder_group_ids)

        # Per-GP nucleation strength opt-in: Chu-Needleman rates are linear in f_N, so the
        # per-GP value scales the rate branchlessly (f_N = 0 -> inert). Model-level ti.static.
        self._per_gp_f_N_strain = bool(per_gp_f_N_strain)
        self._per_gp_f_N_stress = bool(per_gp_f_N_stress)

        self.GTN_Update_Flag = GTN_Update_Flag
        if GTN_Update_Flag == "Implicit":
            self.get_Cep = self.get_Cep_implicit
            self.get_Cep_elem = self.get_Cep_implicit_elem
        elif GTN_Update_Flag == "Rate_Tangent":
            self.get_Cep = self.get_Cep_rate_tangent
            self.get_Cep_elem = self.get_Cep_rate_tangent_elem
        else:
            raise ValueError(f"Unknown GTN_Update_Flag: {self.GTN_Update_Flag}")

        # Rate-tangent corrector: "picard" (default) relaxes dlambda with sigma_bar lagged;
        # "newton_sbar" holds (q, p, f) and runs Newton on sigma_bar (different converged physics).
        if rate_tangent_corrector not in ("picard", "newton_sbar"):
            raise ValueError(
                f"Unknown rate_tangent_corrector: {rate_tangent_corrector!r} "
                '(expected "picard" or "newton_sbar")'
            )
        self.rate_tangent_corrector = rate_tangent_corrector
        # |d sigma_bar| <= 0.2 sigma_bar step cap for newton_sbar (as in the reference Fortran PHICHK).
        self._sbar_step_cap = 0.2

        self.has_asb = False
        self.has_spall = False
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

        self._limit_surface = self._resolve_coalesced_response(coalesced_response)
        self._may_soften_steeply = self._table_is_steep()
        self._has_equilibrium_search = self._resolve_state_search(state_search)
        self._work_rises, self._law_is_continuous = self._classify_matrix_work()
        self.GTNParamType = _make_gtn_param_type(
            self.float_ti, self._n_hardening, self._limit_surface
        )

    def _table_is_steep(self) -> bool:
        """Whether a piece of a tabulated law can fall steeply at some mean stress."""
        slope = min((slope for _end, slope in self._table_pieces), default=0.0)
        elastic = self.StressModel.elastic
        if slope >= 0.0 or type(elastic) is not ElasticIsotropic:
            return slope < 0.0
        rate = 1.0 / (3.0 * float(elastic.mu)) + _STEEP_MEAN_STRESS**2 / float(elastic.K)
        # Half the limit of ``_is_steep``: a yield scale and the porosity raise the value there.
        return -slope * rate > 0.5 * _STEEP_SOFTENING

    def _resolve_state_search(self, state_search) -> bool:
        """Whether the implicit return is compiled with the search for the first state.

        The search takes about as long to compile as the rest of the return. ``None`` leaves it out
        where Newton rarely needs it: for a law that does not soften, from a strength that is not
        small against the elastic stiffness.
        """
        available = (
            self.GTN_Update_Flag == "Implicit"
            and type(self.porous_potential) is GursonTvergaardNeedleman
            and type(self.void_growth) is GursonGrowth
        )
        if state_search is not None:
            if state_search and not available:
                raise ValueError(
                    "state_search=True needs the implicit return with the Gurson-Tvergaard-"
                    "Needleman potential and Gurson void growth"
                )
            return bool(state_search)
        plastic = getattr(self.StressModel, "plastic", None)
        strength = None
        # A stress model that routes the flow stress elsewhere is a law of unknown type.
        if (
            plastic is not None
            and getattr(self.StressModel, "eval_components", None) == plastic.eval_components
        ):
            strength = _initial_strength(plastic)
        elastic = self.StressModel.elastic
        needed = (
            self._may_soften_steeply
            or strength is None
            or type(elastic) is not ElasticIsotropic
            or strength < _SMALL_STRENGTH * 3.0 * float(elastic.mu)
        )
        return available and needed

    def _classify_matrix_work(self) -> tuple[bool, bool]:
        """``(rises, continuous)``: whether the work ``x sigma_bar(x)`` rises with the strain
        increment ``x`` in every state, and whether the flow stress is known to be continuous.

        The work rises where neither the strain factor nor the rate factor falls. The rate factors of
        the laws known here rise for a nonnegative exponent, which all but ``SwiftVoce`` enforce.
        """
        plastic = getattr(self.StressModel, "plastic", None)
        if (
            plastic is None
            or getattr(self.StressModel, "eval_components", None) != plastic.eval_components
        ):
            return False, False
        if type(plastic) is TabulatedIsotropic:
            return min(slope for _end, slope in self._table_pieces) >= 0.0, True
        if type(plastic) is NixonRateHardening:
            return True, True
        rises = _initial_strength(plastic) is not None
        if type(plastic) is SwiftVoce:
            rises = rises and plastic.m >= 0.0 and plastic.edot0 > 0.0
        return rises, rises or type(plastic) in (VoceHardeningModel, PowerLawSimp, SwiftVoce)

    @property
    def tracks_coalesced_strain(self) -> bool:
        """Whether the update reads and returns ``coalesced_strain``, the state of the drop."""
        return self._limit_surface

    def _resolve_coalesced_response(self, response) -> bool:
        """Whether coalesced points flow on the limit surface; ``ValueError`` where they cannot."""
        if response not in COALESCED_RESPONSES:
            raise ValueError(
                f"Unknown coalesced_response: {response!r} (expected one of {COALESCED_RESPONSES})"
            )
        if response == "frozen":
            return False
        reason = ""
        if self.GTN_Update_Flag != "Implicit":
            reason = f"stress update {self.GTN_Update_Flag!r} is not the implicit return map"
        elif self.has_asb or self.has_spall:
            reason = "a phase-field model degrades the stress of this material"
        elif type(self.porous_potential) is not GursonTvergaardNeedleman:
            reason = f"porous potential {type(self.porous_potential).__name__} is not supported"
        elif type(self.fstar) is not FStarTvergaard:
            reason = f"f* hook {type(self.fstar).__name__} is not supported"
        if reason:
            raise ValueError(f"coalesced_response='limit_surface' is not available: {reason}")
        return True

    def reset_failed_flag(self):
        """Reset ``simulation_failed_flag`` to 0; call at the start of each time step."""
        self.simulation_failed_flag[None] = 0

    def reset_rate_tangent_status(self):
        """Reset the rate-tangent non-convergence flag and diagnostics; call at step start."""
        self.rate_tangent_nonconv_flag[None] = 0
        self.rate_tangent_worst_phi[None] = 0.0
        self.rate_tangent_nonconv_theta[None] = 0.0
        self.rate_tangent_nonconv_iters[None] = 0
        self.rate_tangent_nonconv_tol[None] = 0.0

    def raise_on_rate_tangent_nonconvergence(self):
        """Raise ``RuntimeError`` if the blended-theta Picard iteration failed in the last launch.

        ``worst_phi`` is an atomic max; ``theta``/``iters`` come from whichever failed point
        wrote last.
        """
        if int(self.rate_tangent_nonconv_flag[None]) != 0:
            theta = float(self.rate_tangent_nonconv_theta[None])
            worst_phi = float(self.rate_tangent_worst_phi[None])
            iters = int(self.rate_tangent_nonconv_iters[None])
            tol = float(self.rate_tangent_nonconv_tol[None])
            raise RuntimeError(
                "Rate_Tangent blended-theta Picard inner iteration FAILED to "
                "satisfy the GTN flow potential: "
                f"theta={theta:.6g}, achieved |Phi|={worst_phi:.6e} > "
                f"tol_res={tol:.6e} after max_iter={iters} "
                "iterations. Reduce the time step (dt), raise the iteration "
                "budget (inp.max_iter), or use the fully-implicit Aravas return "
                'map (GTN_Update_Flag="Implicit") for this load increment.'
            )

    def validate_rate_tangent_theta(self, theta):
        """Validate a rate-tangent theta at the Python boundary: ``theta`` in ``[0, 1)``.

        ``theta = 1`` belongs to the Implicit path and is rejected here, though the kernel
        still accepts it.

        Raises:
            ValueError: ``theta == 1`` or outside ``[0, 1)``.
        """
        theta_f = float(theta)
        if theta_f == 1.0:
            raise ValueError(
                "Rate_Tangent with theta=1 is the fully-implicit limit; use "
                'GTN_Update_Flag="Implicit" (Aravas return map) instead.'
            )
        if theta_f < 0.0 or theta_f > 1.0:
            raise ValueError(
                f"Rate_Tangent theta={theta_f!r} is out of range; valid "
                "rate-tangent theta in [0, 1) (theta=0 explicit forward-Euler, "
                "0<theta<1 blended Picard; theta=1 is the Implicit/Aravas path)."
            )

    def _pf_closure_active(self) -> bool:
        """Python bool: the deviatoric spall closure takes part in this model's stress update."""
        return spall_closure_active(self.has_asb, self.has_spall, self._pf_coupling_combined)

    @ti.func
    def _make_input(self, D, stress, peeq, f, El_Temp, dt):
        """Dtype-generic GTNInput with only the required fields."""
        zero6 = self.Voigt([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return self.GTNInput(
            D=D,
            stress=stress,
            peeq=peeq,
            f=f,
            El_Temp=El_Temp,
            dt=dt,
            theta=1.0,
            f_N_strain=0.0,
            f_N_stress=0.0,
            d_s=0.0,
            d_t=0.0,
            yield_scale=1.0,
            Jn=1.0,
            int_energy=0.0,
            dT=0.0,
            void_radius_b=0.0,
            void_b_dot=0.0,
            void_aspect_S=1.0,
            void_axis=zero6,
            max_iter=30,
            tol_res=self._tol_res_default,
            tol_inc=self._tol_inc_default,
            line_iter_max=6,
            do_rate=1,
            local_temp_update=0,
            D_is_mech=1,
            isnuc=1,
            chi_n=CHI_UNSET,
            coalesced_strain=0.0,
        )

    @ti.func
    def _make_input_pf(self, D, stress, peeq, f, El_Temp, dt, d_s, d_t):
        """Dtype-generic GTNInput with phase-field damage variables."""
        zero6 = self.Voigt([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return self.GTNInput(
            D=D,
            stress=stress,
            peeq=peeq,
            f=f,
            El_Temp=El_Temp,
            dt=dt,
            theta=1.0,
            f_N_strain=0.0,
            f_N_stress=0.0,
            d_s=d_s,
            d_t=d_t,
            yield_scale=1.0,
            Jn=1.0,
            int_energy=0.0,
            dT=0.0,
            void_radius_b=0.0,
            void_b_dot=0.0,
            void_aspect_S=1.0,
            void_axis=zero6,
            max_iter=30,
            tol_res=self._tol_res_default,
            tol_inc=self._tol_inc_default,
            line_iter_max=6,
            do_rate=1,
            local_temp_update=0,
            D_is_mech=1,
            isnuc=1,
            chi_n=CHI_UNSET,
            coalesced_strain=0.0,
        )

    @ti.func
    def _make_output_default(self):
        """Dtype-generic GTNOutput with default values."""
        zero6 = self.Voigt([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        return self.GTNOutput(
            stress=zero6,
            peeq=0.0,
            f=0.0,
            edot=0.0,
            El_Temp=0.0,
            VM=0.0,
            p=0.0,
            sigbar=0.0,
            fstar=0.0,
            dEp=0.0,
            dEq=0.0,
            plastic_strain_inc=zero6,
            p_eos=0.0,
            Jnp1=1.0,
            int_energy_np1=0.0,
            stored=0.0,
            dissipated=0.0,
            void_aspect_S_np1=1.0,
            void_radius_b_np1=0.0,
            theta=1.0,
            chi=0.0,
            coalesced_strain=0.0,
            converged=0,
            failure=FAILURE_NONE,
            search=0,
        )

    def set_param_group_index(self, group_ids):
        """Size the per-element palette index to the real element count.

        The index is built before the mesh is known; reading it past its length segfaults.
        ``nelm`` (int) broadcasts a single-group palette; an array sets ids directly. No-op
        without a palette.
        """
        if not getattr(self, "_has_param_palette", False):
            return
        if isinstance(group_ids, (int, np.integer)):
            nelm = int(group_ids)
            if self._n_gtn_groups != 1:
                raise ValueError(
                    "set_param_group_index(nelm) broadcast requires a single-group "
                    f"palette; this model has {self._n_gtn_groups} groups. Pass a "
                    "per-element group_ids array of length NELM instead."
                )
            lone = int(self._gtn_builder_group_ids.reshape(-1)[0])
            ids = np.full(nelm, lone, dtype=np.int32)
        else:
            ids = np.ascontiguousarray(group_ids, dtype=np.int32).ravel()
            nelm = ids.size
            # Guard empty before ids.min()/.max() for a clear error.
            if nelm <= 0:
                raise ValueError(f"set_param_group_index needs nelm > 0 (got {nelm})")
            lo, hi = int(ids.min()), int(ids.max())
            if lo < 0 or hi >= self._n_gtn_groups:
                raise ValueError(
                    f"group_ids must be in [0, {self._n_gtn_groups}); got range [{lo}, {hi}]"
                )
        if nelm <= 0:
            raise ValueError(f"set_param_group_index needs nelm > 0 (got {nelm})")
        # Reallocate only on growth, before any kernel JIT (arm64 SNode placement).
        if nelm != self._n_gtn_elements:
            self._gtn_group_index = ti.field(ti.i32, shape=(nelm,))
            self._n_gtn_elements = nelm
        self._gtn_group_index.from_numpy(ids)

    def _material_scalars(self):
        """Host values of :data:`_GTN_MATERIAL_NAMES` from the stress model (0 where absent).

        ``lame_2mu`` is ``lame + 2 mu`` evaluated in Python double, as the baked
        ``ElasticIsotropic.get_Lmat`` evaluates it, so both paths see the same value.
        """
        elastic = self.StressModel.elastic
        thermal = getattr(self.StressModel, "thermal", None)
        lame = float(getattr(elastic, "Lame", 0.0))
        mu = float(getattr(elastic, "mu", 0.0))
        return {
            "K": float(getattr(elastic, "K", 0.0)),
            "mu": mu,
            "lame": lame,
            "lame_2mu": lame + 2 * mu,
            "QT": float(getattr(thermal, "QT", 0.0)),
            "Cp": float(getattr(thermal, "Cp", 0.0)),
            "rho": float(getattr(elastic, "rho", 0.0)),
        }

    @ti.func
    def _gtn_params_scalar(self):
        """Parameter struct from the construction-time values (the no-palette path)."""
        f_u = ti.cast(1.0, self.float_ti) / ti.cast(self.q1, self.float_ti)
        fc = ti.cast(self.fc, self.float_ti)
        ff = ti.cast(self.ff, self.float_ti)
        xk = (f_u - fc) / (ff - fc)
        gp = self.GTNParamType(
            q1=ti.cast(self.q1, self.float_ti),
            q2=ti.cast(self.q2, self.float_ti),
            q3=ti.cast(self.q3, self.float_ti),
            fc=fc,
            ff=ff,
            xk=xk,
            fstar_fail=ti.cast(self._fstar_fail_threshold, self.float_ti),
            f_N=ti.cast(self._nuc_f_N, self.float_ti),
            s_N=ti.cast(self._nuc_s_N, self.float_ti),
            eps_N=ti.cast(self._nuc_eps_N, self.float_ti),
            sig_N=ti.cast(self._nuc_sig_N, self.float_ti),
            f_N_stress=ti.cast(self._nuc_f_N_stress, self.float_ti),
            s_N_stress=ti.cast(self._nuc_s_N_stress, self.float_ti),
            K=ti.cast(self._material_values["K"], self.float_ti),
            mu=ti.cast(self._material_values["mu"], self.float_ti),
            lame=ti.cast(self._material_values["lame"], self.float_ti),
            lame_2mu=ti.cast(self._material_values["lame_2mu"], self.float_ti),
            QT=ti.cast(self._material_values["QT"], self.float_ti),
            Cp=ti.cast(self._material_values["Cp"], self.float_ti),
            rho=ti.cast(self._material_values["rho"], self.float_ti),
        )
        if ti.static(self._n_hardening > 0):
            gp.hard = self.StressModel.plastic.default_params
        if ti.static(self._limit_surface):
            gp.strength = ti.cast(1.0, self.float_ti)
        return gp

    @ti.func
    def _gtn_params_gather(self, elem):
        """Parameter struct gathered for ``elem`` from the palette row (branchless)."""
        gid = self._gtn_group_index[elem]
        row = ti.static(self._gtn_param_field)
        gp = self.GTNParamType(
            q1=row[gid, 0],
            q2=row[gid, 1],
            q3=row[gid, 2],
            fc=row[gid, 3],
            ff=row[gid, 4],
            xk=row[gid, 5],
            fstar_fail=row[gid, 6],
            f_N=row[gid, 7],
            s_N=row[gid, 8],
            eps_N=row[gid, 9],
            sig_N=row[gid, 10],
            f_N_stress=row[gid, 11],
            s_N_stress=row[gid, 12],
            K=row[gid, _GTN_MATERIAL_COL["K"]],
            mu=row[gid, _GTN_MATERIAL_COL["mu"]],
            lame=row[gid, _GTN_MATERIAL_COL["lame"]],
            lame_2mu=row[gid, _GTN_MATERIAL_COL["lame_2mu"]],
            QT=row[gid, _GTN_MATERIAL_COL["QT"]],
            Cp=row[gid, _GTN_MATERIAL_COL["Cp"]],
            rho=row[gid, _GTN_MATERIAL_COL["rho"]],
        )
        if ti.static(self._n_hardening > 0):
            for j in ti.static(range(self._n_hardening)):
                gp.hard[j] = row[gid, _GTN_HARDENING_COL0 + j]
        if ti.static(self._limit_surface):
            gp.strength = ti.cast(1.0, self.float_ti)
        return gp

    @ti.func
    def _gtn_params_elem(self, elem):
        """Parameter struct for ``elem``: the palette gather, or the construction-time values."""
        if ti.static(self._has_param_palette):
            return self._gtn_params_gather(elem)
        else:
            return self._gtn_params_scalar()

    @ti.func
    def _remaining_strength(self, coalesced_strain):
        """Share ``g`` of the matrix flow stress left after plastic strain ``coalesced_strain``."""
        drop = ti.cast(self.coalescence_drop_strain, self.float_ti)
        return ti.max(
            ti.cast(1.0, self.float_ti) - coalesced_strain / drop,
            ti.cast(self._min_strength, self.float_ti),
        )

    # Values that the palette path reads from the gathered struct ``gp`` and the scalar path
    # from the construction-time objects. Each is a static if/else, so the palette kernel
    # holds no material value as a constant (Taichi keys its offline cache on the frontend IR,
    # and a constant evaluated and then overwritten would still be part of that key; see
    # lesson L20261125-fred).

    @ti.func
    def _elastic_bulk_shear(self, gp: ti.template()):
        """Bulk and shear moduli ``(K, mu)`` (stress units)."""
        if ti.static(self._runtime_elastic):
            return gp.K, gp.mu
        else:
            return (
                ti.cast(self.StressModel.elastic.K, self.float_ti),
                ti.cast(self.StressModel.elastic.mu, self.float_ti),
            )

    @ti.func
    def _elastic_Lmat(self, gp: ti.template()):
        """Voigt elastic stiffness, as ``ElasticIsotropic.get_Lmat(is_eng)`` builds it."""
        if ti.static(self._runtime_elastic):
            lame = gp.lame
            l1l2 = gp.lame_2mu
            shear = self.is_eng * gp.mu
            return ti.Matrix(
                [
                    [l1l2, lame, lame, 0.0, 0.0, 0.0],
                    [lame, l1l2, lame, 0.0, 0.0, 0.0],
                    [lame, lame, l1l2, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, shear, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, shear, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, shear],
                ],
                self.float_ti,
            )
        else:
            return self.StressModel.elastic.get_Lmat(self.is_eng)

    @ti.func
    def _adiabatic_heating(self, Wp_inc, f0, gp: ti.template()):
        """Temperature rise ``QT Wp / ((1 - f0) Cp rho)`` of plastic work ``Wp_inc`` (K)."""
        one = ti.cast(1.0, self.float_ti)
        if ti.static(self._runtime_heating):
            return gp.QT * Wp_inc / ((one - f0) * gp.Cp * gp.rho)
        else:
            thermal = self.StressModel.thermal
            return thermal.QT * Wp_inc / ((one - f0) * thermal.Cp * self.StressModel.elastic.rho)

    @ti.func
    def _hardening_components(self, peeq, edot, T, yield_scale, gp: ti.template()):
        """``(R, H, Q, dR, dH, dQ)`` of the matrix hardening law at ``(peeq, edot, T)``."""
        if ti.static(self._runtime_hardening):
            return self.StressModel.plastic.eval_components_params(
                peeq, edot, T, yield_scale, gp.hard
            )
        else:
            return self.StressModel.eval_components(peeq, edot, T, yield_scale)

    # Param-routed hook calls: a model-level ti.static switch picks baked scalars or ``*_p`` overloads.

    @ti.func
    def _eval_fstar(self, f, gp: ti.template()):
        """Effective porosity f*(f), param-routed."""
        if ti.static(self._has_param_palette):
            return self.fstar.value_p(f, gp.fc, gp.xk)
        else:
            return self.fstar.value(f)

    @ti.func
    def _eval_dfstar(self, f, gp: ti.template()):
        """Slope ``d f*/d f``, param-routed."""
        if ti.static(self._has_param_palette):
            return self.fstar.deriv_p(f, gp.fc, gp.xk)
        else:
            return self.fstar.deriv(f)

    # Coalesced points of the implicit return. The update and its tangents all go through these
    # functions, so they agree on the branch, on the porosity of the yield surface and on its slope.

    @ti.func
    def _limit_porosity(self, gp: ti.template()):
        """Porosity at which ``f*`` reaches its failure value ``0.9/q1``."""
        return ti.select(
            gp.fstar_fail > gp.fc, gp.fc + (gp.fstar_fail - gp.fc) / gp.xk, gp.fstar_fail
        )

    @ti.func
    def _at_limit_porosity(self, f, gp: ti.template()):
        """Whether ``f`` is at or above the coalescence limit, up to the round-off of its storage.

        The allowance is one of porosity, bounded so that ``f*`` is at its failure value as well.
        """
        one = ti.cast(ti.f64(1.0), self.float_ti)
        limit = self._limit_porosity(gp)
        of_f = ti.cast(ti.f64(self._limit_porosity_rel), self.float_ti) * limit
        of_fstar = ti.cast(ti.f64(self._limit_fstar_rel), self.float_ti) * gp.fstar_fail
        return f >= limit - ti.min(of_f, of_fstar / ti.max(gp.xk, one))

    @ti.func
    def _starts_frozen(self, f0, gp: ti.template()):
        """Whether a point with start-of-step porosity ``f0`` takes no plastic step."""
        if ti.static(self._limit_surface):
            return False
        else:
            return self._eval_fstar(f0, gp) >= gp.fstar_fail

    @ti.func
    def _starts_on_limit_surface(self, f0, gp: ti.template()):
        """Whether a point with start-of-step porosity ``f0`` flows at the held limit porosity."""
        if ti.static(self._limit_surface):
            return self._at_limit_porosity(f0, gp)
        else:
            return False

    @ti.func
    def _surface_porosity(self, f, gp: ti.template()):
        """Porosity of the yield surface at ``f``: capped at the limit when coalesced points flow."""
        if ti.static(self._limit_surface):
            return ti.min(f, self._limit_porosity(gp))
        else:
            return f

    @ti.func
    def _surface_dfstar(self, f, gp: ti.template()):
        """Slope of ``f*`` along :meth:`_surface_porosity`: 0 where that is capped.

        The cap is that of the value, without the storage margin of :meth:`_at_limit_porosity`:
        a porosity just below the limit still moves the surface.
        """
        if ti.static(self._limit_surface):
            return ti.select(
                f >= self._limit_porosity(gp),
                ti.cast(0.0, self.float_ti),
                self._eval_dfstar(f, gp),
            )
        else:
            return self._eval_dfstar(f, gp)

    @ti.func
    def limit_surface_tangent_floor(self, inp: ti.template(), out: ti.template(), elem):
        """Stiffness a global tangent adds for the step ``inp -> out`` of element ``elem``.

        ``1e-6`` of the elastic stiffness (6x6 Voigt) for a plastic step that starts at the
        coalescence limit, so that the assembled tangent stays regular when the strength of the
        point is gone; 0 otherwise. ``get_Cep_implicit[_elem]`` contains it;
        ``implicit_update_jacobians[_elem]``, the exact derivatives, do not.
        """
        gp = self._gtn_params_elem(elem)
        zero = ti.cast(0.0, self.float_ti)
        flows = ti.abs(out.dEq) + ti.abs(out.dEp) > zero
        return ti.select(flows, ti.cast(1.0, self.float_ti), zero) * self._tangent_floor(inp.f, gp)

    @ti.func
    def _tangent_floor(self, f_n, gp: ti.template()):
        """The floor of a plastic step with start-of-step porosity ``f_n``."""
        share = ti.cast(0.0, self.float_ti)
        if self._starts_on_limit_surface(f_n, gp):
            share = ti.cast(_LIMIT_SURFACE_TANGENT_FLOOR, self.float_ti)
        return share * self._elastic_Lmat(gp)

    @ti.func
    def _limit_surface_increments(self, p_tr, q_tr, sb, gp: ti.template()):
        """``(dEp, dEq)`` of the return onto the limit surface at flow stress ``sb``, by bisection.

        With ``f*`` held, ``F = q1 f*`` and ``x = 3 q2 p / (2 sb)``, the surface is
        ``(q/sb)^2 = (1 - F)^2 - 4 F sinh^2(x/2)``. It is convex and closed, with ``|p|`` at most
        ``p_max`` where ``q = 0``. Along it ``R1`` falls monotonically in ``|p|``, from a positive
        value at ``p = 0`` to a negative one at ``min(|p_tr|, p_max)``, so the root is bracketed for
        an increment of any size. The Newton iteration started at the elastic predictor would
        need about one step per unit of ``x``, which grows with the increment.
        """
        zero = ti.cast(0.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        four = ti.cast(4.0, self.float_ti)
        K_bulk, mu = self._elastic_bulk_shear(gp)
        F = gp.q1 * gp.fstar_fail
        gap = one - F
        darg = three * half * gp.q2 / sb
        t = gap / (two * ti.sqrt(F))
        p_max = two * ti.log(t + ti.sqrt(t * t + one)) / darg
        p_abs = ti.abs(p_tr)
        lo = zero
        hi = ti.min(p_abs, p_max)
        p = hi
        q = zero
        for _it in range(_LIMIT_SURFACE_HALVINGS):
            p = half * (lo + hi)
            e_half = ti.exp(half * darg * p)
            sinh_half = half * (e_half - one / e_half)
            cosh_half = half * (e_half + one / e_half)
            q = sb * ti.sqrt(ti.max(gap * gap - four * F * sinh_half * sinh_half, zero))
            dPhi_dq = two * q / (sb * sb)
            dPhi_dp = four * F * sinh_half * cosh_half * darg
            R1 = (p_abs - p) / K_bulk * dPhi_dq - (q_tr - q) / (three * mu) * dPhi_dp
            if zero < R1:
                lo = p
            else:
                hi = p
        dEp = (p_abs - p) / K_bulk
        dEp = ti.select(p_tr >= zero, dEp, -dEp)
        dEq = ti.max(q_tr - q, zero) / (three * mu)
        return dEp, dEq

    @ti.func
    def fstar_fail_elem(self, elem):
        """Per-element f* failure band ``fstar_fail = 0.9/q1`` (palette-aware) for element deletion."""
        if ti.static(self._has_param_palette):
            return self._gtn_param_field[self._gtn_group_index[elem], 6]
        else:
            return ti.cast(self._fstar_fail_threshold, self.float_ti)

    @ti.func
    def ff_elem(self, elem):
        """Per-element coalescence cap ``ff`` (palette-aware): the porosity of a vanished point."""
        if ti.static(self._has_param_palette):
            return self._gtn_param_field[self._gtn_group_index[elem], 4]
        else:
            return ti.cast(self.ff, self.float_ti)

    @ti.func
    def _eval_phi(self, q, p, sigbar, f, gp: ti.template()):
        """GTN potential Φ, param-routed."""
        if ti.static(self._has_param_palette):
            return self.porous_potential.Phi_p(q, p, sigbar, f, gp.q1, gp.q2, gp.fc, gp.xk)
        else:
            return self.porous_potential.Phi(q, p, sigbar, f)

    @ti.func
    def _eval_dphi(self, q, p, sigbar, f, gp: ti.template()):
        """GTN potential partials (dq, dp, dsigbar, df), param-routed."""
        if ti.static(self._has_param_palette):
            return self.porous_potential.dPhi_p(q, p, sigbar, f, gp.q1, gp.q2, gp.fc, gp.xk)
        else:
            return self.porous_potential.dPhi(q, p, sigbar, f)

    @ti.func
    def _eval_nuc_strain(self, peeq, gp: ti.template(), f_N_gp):
        """Chu-Needleman strain nucleation ``(A, dA)``: scalar, palette or per-GP ``f_N`` route.

        With ``per_gp_f_N_strain`` the per-GP ``f_N_gp`` scales the rate (0 -> inert);
        ``s_N``/``eps_N`` still follow ``gp``.
        """
        if ti.static(self._per_gp_f_N_strain):
            return self.nucleation.strain_rate_p(peeq, f_N_gp, gp.s_N, gp.eps_N)
        elif ti.static(self._has_param_palette):
            return self.nucleation.strain_rate_p(peeq, gp.f_N, gp.s_N, gp.eps_N)
        else:
            return self.nucleation.strain_rate(peeq)

    @ti.func
    def _eval_nuc_stress(self, sigbar, p, isnuc, gp: ti.template(), f_N_gp):
        """Chu-Needleman stress nucleation ``(B, dB)``, routed as :meth:`_eval_nuc_strain`.

        Uses the stress-law fraction ``f_N_stress`` and width ``s_N_stress`` (stress units),
        never the strain-law values; ``isnuc`` gates loading.
        """
        if ti.static(self._per_gp_f_N_stress):
            return self.nucleation.stress_rate_p(sigbar, p, isnuc, f_N_gp, gp.s_N_stress, gp.sig_N)
        elif ti.static(self._has_param_palette):
            return self.nucleation.stress_rate_p(
                sigbar, p, isnuc, gp.f_N_stress, gp.s_N_stress, gp.sig_N
            )
        else:
            return self.nucleation.stress_rate(sigbar, p, isnuc)

    @ti.func
    def _stress_nuc_threshold(self, chi_n, sigbar_n, p_n):
        """Threshold of the stress-nucleation driver, ``chi_eff = max(chi_n, sigbar_n + p_n)``.

        ``chi_n`` is the carried running maximum of ``sigma_bar + p``; ``sigbar_n + p_n`` is
        the start-of-step value (``sigbar_n`` at zero rate). A running maximum is never below
        the current value, so a caller with no history (``CHI_UNSET``) or a zero-initialised
        one starts from the start-of-step state instead of from 0.
        """
        return ti.max(chi_n, sigbar_n + p_n)

    @ti.func
    def _stress_nuc_increment(self, sigbar, p, chi_eff, isnuc, gp: ti.template(), f_N_gp):
        """Stress-nucleated porosity over a step and its slope in the driver ``u = sigbar + p``.

        Chu-Needleman / Needleman-Tvergaard: ``df = B(u) max(u - chi_eff, 0)`` with ``B`` the
        stress-law Gaussian at the end-of-step ``u`` and ``chi_eff`` the running maximum
        before the step, so nucleated porosity never decreases and resumes only above the
        previous peak. Returns ``(df, bd)`` with ``bd = d df/du = dB/du (u - chi_eff) + B``
        on the active side and 0 where the increment is cut (the active set is the sign of
        ``u - chi_eff`` at the evaluated state).
        """
        zero = ti.cast(0.0, self.float_ti)
        B, dB = self._eval_nuc_stress(sigbar, p, isnuc, gp, f_N_gp)
        d_load = sigbar + p - chi_eff
        active = d_load > zero
        df = ti.select(active, B * d_load, zero)
        bd = ti.select(active, dB * d_load + B, zero)
        return df, bd

    @ti.func
    def _implicit_state(
        self,
        dEp,
        dEq,
        p_tr,
        q_tr,
        Sij_tr,
        normal,
        chi_eff,
        inp: ti.template(),
        gp: ti.template(),
    ):
        """End-of-step state ``(p, q, sigma_bar, d eps_M, f, solved)`` of the increments ``(dEp, dEq)``.

        ``p = p_tr - K dEp``, ``q = q_tr - 3 mu dEq``, ``(sigma_bar, d eps_M, solved)`` from
        :meth:`_work_closure`, and
        ``f`` from :meth:`_end_porosity`.
        """
        zero = ti.cast(ti.f64(0.0), self.float_ti)
        sb0, beta0 = self._flow_stress_slope(inp.peeq, zero, inp, gp)
        p, q, sb, deM, _beta, f, solved = self._implicit_state_near(
            dEp, dEq, p_tr, q_tr, Sij_tr, normal, chi_eff, sb0, beta0, zero, sb0, beta0, inp, gp
        )
        return p, q, sb, deM, f, solved

    @ti.func
    def _implicit_state_near(
        self,
        dEp,
        dEq,
        p_tr,
        q_tr,
        Sij_tr,
        normal,
        chi_eff,
        sb0,
        beta0,
        x_near,
        sb_near,
        beta_near,
        inp: ti.template(),
        gp: ti.template(),
    ):
        """:meth:`_implicit_state` with the slope ``beta`` of the flow stress after ``d eps_M``.

        Starts from the flow stress of a state nearby (:meth:`_work_closure`).
        """
        three = ti.cast(3.0, self.float_ti)
        K_bulk, mu = self._elastic_bulk_shear(gp)

        p = p_tr - K_bulk * dEp
        q = q_tr - three * mu * dEq
        sb, deM, beta, solved = self._work_closure(
            p * dEp + q * dEq, sb0, beta0, x_near, sb_near, beta_near, inp, gp
        )
        f = self._end_porosity(dEp, dEq, p, q, sb, deM, Sij_tr, normal, chi_eff, inp, gp)
        return p, q, sb, deM, beta, f, solved

    @ti.func
    def _end_porosity(
        self,
        dEp,
        dEq,
        p,
        q,
        sb,
        deM,
        Sij_tr,
        normal,
        chi_eff,
        inp: ti.template(),
        gp: ti.template(),
    ):
        """Porosity at the end of the step, of the increments ``dEp``, ``dEq`` and ``deM``.

        ``f = f0 + (1 - f0) dEp + A(eps_M0) d eps_M + B(u) max(u - chi_eff, 0)`` with the
        stress-nucleation driver ``u = sigma_bar + p`` of the same state. ``f`` is capped at the
        limit porosity where coalesced points flow on the limit surface.
        """
        # void_growth hook owns the growth term ((1-f0) dEp for Gurson).
        d_f = self.void_growth.void_growth(inp.f, dEp, Sij_tr, q, dEq * normal)
        # A at the start of the step: an explicit, first-order term of the porosity alone.
        A_val, _dA = self._eval_nuc_strain(inp.peeq, gp, inp.f_N_strain)
        d_f += A_val * deM
        if ti.static(self.stress_nucleation):
            df_nuc, _bd = self._stress_nuc_increment(sb, p, chi_eff, inp.isnuc, gp, inp.f_N_stress)
            d_f += df_nuc
        f = inp.f + d_f
        if ti.static(self._limit_surface):
            f = self._surface_porosity(f, gp)
            if self._starts_on_limit_surface(inp.f, gp):
                f = self._limit_porosity(gp)
        return f

    @ti.func
    def _rate_tangent_nuc_channel(
        self,
        B_val,
        Phi_tr,
        n_p,
        n_q,
        p_tr,
        q_tr,
        denom_w,
        deM_per_dlam,
        dsigbar0,
        one_m_f,
        A_val,
        dpdsb_tr,
        dPhi_dfst,
        dfst_df0,
        theta,
        chi_eff,
        peeq0,
        dt,
        El_Temp,
        yield_scale,
        gp: ti.template(),
    ):
        """Active set of the stress-nucleation channel in the rate-tangent denominator ``H``.

        Takes the one-shot step ``dlambda = Phi_tr / H`` with the channel
        ``B (dsigma_bar/deps_M d eps_M/dlambda - K n_p)`` on, forms its end state as the step
        does, and keeps the channel only if that state's ``sigma_bar + p`` exceeds
        ``chi_eff``; otherwise the increment is cut and ``df/dlambda`` has no stress term.
        Returns ``(B for the channel, active)``; the step and its tangents share this rule.
        """
        zero = ti.cast(0.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        tiny = ti.cast(1e-300, self.float_ti)
        K_bulk, mu = self._elastic_bulk_shear(gp)
        df_per = (
            one_m_f * n_p + A_val * deM_per_dlam + B_val * (dsigbar0 * deM_per_dlam - K_bulk * n_p)
        )
        H_on = (K_bulk * n_p * n_p + three * mu * n_q * n_q) + theta * (
            -dpdsb_tr * dsigbar0 * deM_per_dlam - dPhi_dfst * dfst_df0 * df_per
        )
        H_on = ti.select(tiny < H_on, H_on, tiny)
        d_lam = ti.max(zero, Phi_tr / H_on)
        dEp = d_lam * n_p
        dEq = d_lam * n_q
        p_end = p_tr - K_bulk * dEp
        q_end = q_tr - three * mu * dEq
        deM = (p_end * dEp + q_end * dEq) / denom_w
        sb_end, _dsb = self._matrix_flow_stress(peeq0 + deM, deM / dt, El_Temp, yield_scale, gp)
        active = sb_end + p_end > chi_eff
        return ti.select(active, B_val, zero), active

    @ti.func
    def _gtn_cosh_sinh_arg_gp(self, p, sigbar, gp: ti.template()):
        """``_gtn_cosh_sinh_arg`` with q2 from ``gp``."""
        q2 = gp.q2
        c3 = ti.cast(3.0, self.float_ti)
        c2 = ti.cast(2.0, self.float_ti)
        bound = ti.cast(self.porous_potential.cosh_arg_max, self.float_ti)
        arg_raw = c3 * q2 * p / (c2 * sigbar)
        arg = ti.max(-bound, ti.min(bound, arg_raw))
        e_pos = ti.exp(arg)
        e_neg = ti.exp(-arg)
        cosh_arg = (e_pos + e_neg) / c2
        sinh_arg = (e_pos - e_neg) / c2
        return arg, cosh_arg, sinh_arg

    @ti.func
    def Stress_Update(self, inp: ti.template()):
        """Unified GTN stress update with construction-time scalar parameters.

        Use :meth:`Stress_Update_elem` for a per-element parameter palette.
        """
        gp = self._gtn_params_scalar()
        if ti.static(self._limit_surface):
            gp.strength = self._remaining_strength(inp.coalesced_strain)
        return self._stress_update_dispatch(inp, gp)

    @ti.func
    def Stress_Update_elem(self, inp: ti.template(), elem):
        """Element-aware GTN stress update reading the per-element parameter palette.

        Falls back to the construction-time scalars when no palette was injected.
        """
        gp = self._gtn_params_elem(elem)
        if ti.static(self._limit_surface):
            gp.strength = self._remaining_strength(inp.coalesced_strain)
        return self._stress_update_dispatch(inp, gp)

    @ti.func
    def Stress_Update_substepped_elem(self, inp: ti.template(), elem, max_substeps, cut_factor):
        """Element-aware GTN stress update with rate-consistent local substepping.

        On non-convergence the step is split into ``n_sub`` sub-steps from the reverted
        state, ``n_sub *= cut_factor`` up to ``max_substeps``. The time ``dt/n`` is split
        and ``D`` kept, since the increment is ``D dt``; this keeps ``edot`` consistent for
        rate-dependent matrices. ``stress``, ``peeq``, ``f``, ``El_Temp`` are threaded;
        ``plastic_strain_inc``, ``dEp``, ``dEq`` are accumulated and ``edot`` is the
        whole-step rate. With stress nucleation on, the running maximum ``chi`` is threaded
        too, so ``out.chi`` is the maximum over the sub-steps' end states. The plastic strain
        since coalescence is threaded as well; the share of strength is that of the step start in
        every sub-step.

        Returns:
            ``(out, n_used)``; on exhaustion ``out`` is the start-of-step state with
            ``converged = 0``, ``failure`` the reason of the last attempt and ``n_used`` the
            finest count tried.
        """
        gp = self._gtn_params_elem(elem)
        if ti.static(self._limit_surface):
            gp.strength = self._remaining_strength(inp.coalesced_strain)

        stress_n = inp.stress
        peeq_n = inp.peeq
        f_n = inp.f
        temp_n = inp.El_Temp
        chi_n = inp.chi_n

        # cut_factor >= 2 terminates the loop; the upper cap keeps n_sub*cf inside i32.
        cf = ti.max(cut_factor, 2)
        ms = ti.min(ti.max(max_substeps, 1), 1 << 20)

        out = self._make_output_default()
        converged = False
        failure = FAILURE_NONE
        search = 0
        n_used = 1

        n_sub = 1
        while (n_sub <= ms) and (not converged):
            stress_cur = stress_n
            peeq_cur = peeq_n
            f_cur = f_n
            temp_cur = temp_n
            chi_cur = chi_n
            coalesced_cur = inp.coalesced_strain
            # Split the time, not D: each sub-step applies C:(D dt/n) = deps/n.
            inv_n = ti.cast(1.0, self.float_ti) / ti.cast(n_sub, self.float_ti)
            sub_D = inp.D
            sub_dt = inp.dt * inv_n
            all_ok = True
            search = 0
            last = self._make_output_default()
            acc_dEp = ti.cast(0.0, self.float_ti)
            acc_dEq = ti.cast(0.0, self.float_ti)
            acc_psi = ti.Vector.zero(self.float_ti, 6)

            for _isub in range(n_sub):
                if all_ok:
                    sub_inp = inp
                    sub_inp.D = sub_D
                    sub_inp.dt = sub_dt
                    sub_inp.stress = stress_cur
                    sub_inp.peeq = peeq_cur
                    sub_inp.f = f_cur
                    sub_inp.El_Temp = temp_cur
                    if ti.static(self.stress_nucleation):
                        sub_inp.chi_n = chi_cur
                    if ti.static(self._limit_surface):
                        sub_inp.coalesced_strain = coalesced_cur
                    o = self._stress_update_dispatch(sub_inp, gp)
                    ok = o.converged == 1
                    stress_cur = o.stress
                    peeq_cur = o.peeq
                    f_cur = o.f
                    temp_cur = o.El_Temp
                    if ti.static(self.stress_nucleation):
                        chi_cur = o.chi
                    if ti.static(self._limit_surface):
                        coalesced_cur = o.coalesced_strain
                    acc_dEp = acc_dEp + o.dEp
                    acc_dEq = acc_dEq + o.dEq
                    acc_psi = acc_psi + o.plastic_strain_inc
                    search = ti.max(search, o.search)
                    last = o
                    all_ok = all_ok and ok

            n_used = n_sub
            if all_ok:
                out = last
                out.dEp = acc_dEp
                out.dEq = acc_dEq
                out.plastic_strain_inc = acc_psi
                out.search = search
                out.edot = (peeq_cur - peeq_n) / inp.dt
                # Re-evaluate sigma_bar at the whole-step edot (last sub-step's rate differs when do_rate=1).
                sigbar_w, _ = self._matrix_flow_stress(
                    peeq_cur, out.edot, temp_n, inp.yield_scale, gp
                )
                out.sigbar = sigbar_w
                converged = True
            else:
                failure = last.failure
                # Grow n_sub by cf without overflowing i32.
                if n_sub <= ms // cf:
                    n_sub = n_sub * cf
                else:
                    n_sub = ms + 1

        if not converged:
            out = self._make_output_default()
            out.stress = stress_n
            out.peeq = peeq_n
            out.f = f_n
            out.El_Temp = temp_n
            # Reverted state still fills VM, p, sigma_bar, f*: the app's detectors read them.
            third = ti.cast(1.0, self.float_ti) / ti.cast(3.0, self.float_ti)
            Stiffness_rev = self._elastic_Lmat(gp)
            zero_D = inp.D * ti.cast(0.0, self.float_ti)
            _trial_rev, _sij_rev, vm_rev, _n_rev = self._elastic_predictor(
                Stiffness_rev, stress_n, zero_D, inp.dt
            )
            out.VM = vm_rev
            out.p = third * (stress_n[0] + stress_n[1] + stress_n[2])
            sigbar_rev, _ = self._matrix_flow_stress(
                peeq_n, ti.cast(0.0, self.float_ti), temp_n, inp.yield_scale, gp
            )
            out.sigbar = sigbar_rev
            out.fstar = self._eval_fstar(f_n, gp)
            out.edot = ti.cast(0.0, self.float_ti)
            out.converged = 0
            out.failure = failure
            if ti.static(self.stress_nucleation):
                out.chi = ti.max(chi_n, sigbar_rev + out.p)
            if ti.static(self._limit_surface):
                out.coalesced_strain = inp.coalesced_strain

        return out, n_used

    @ti.func
    def unchanged_state_elem(self, inp: ti.template(), elem):
        """Output struct that holds the start-of-step state, for a point the caller removed.

        ``converged = 1``, no plastic increment and no flow stress (``sigbar = 0``): nothing is
        evaluated that a point without strength could fail in.
        """
        third = ti.cast(ti.f64(1.0 / 3.0), self.float_ti)
        gp = self._gtn_params_elem(elem)
        out = self._make_output_default()
        out.stress = inp.stress
        out.peeq = inp.peeq
        out.f = inp.f
        out.El_Temp = inp.El_Temp
        out.p = third * (inp.stress[0] + inp.stress[1] + inp.stress[2])
        out.fstar = self._eval_fstar(inp.f, gp)
        out.chi = inp.chi_n
        out.coalesced_strain = inp.coalesced_strain
        out.converged = 1
        return out

    @ti.func
    def _stress_update_dispatch(self, inp: ti.template(), gp: ti.template()):
        """Dispatch to the selected integrator with a resolved parameter struct ``gp``."""
        out = self._make_output_default()

        if ti.static(self.GTN_Update_Flag == "Implicit"):
            out = self._Implicit_impl(inp, gp)
        else:
            out = self._Rate_Tangent_impl(inp, gp)

        return out

    @ti.func
    def _matrix_flow_stress(self, peeq, edot, T, yield_scale, gp: ti.template()):
        """Matrix flow stress sigma_bar and ``d sigma_bar / d eps_M`` via ``eval_components``.

        ``do_rate=0``: ``R(eps_M)``; ``do_rate=1``: ``R(eps_M) H(edot_M) Q(T)``, with the
        derivative carrying the same factors. ``edot`` is ignored when rate-independent.
        A typed hardening law on the palette path reads its row from ``gp``. Where coalesced
        points flow on the limit surface both values carry the share ``gp.strength`` left at the
        point, so the yield function, the work closure and the tangents see one flow stress.
        """
        R, rate, thermal, dR, _drate, _dthermal = self._hardening_components(
            peeq, edot, T, yield_scale, gp
        )
        sigbar = R
        dsigbar = dR
        if ti.static(self.do_rate == 1):
            sigbar = R * rate * thermal
            dsigbar = dR * rate * thermal
        if ti.static(self._limit_surface):
            sigbar = gp.strength * sigbar
            dsigbar = gp.strength * dsigbar
        return sigbar, dsigbar

    @ti.func
    def _matrix_rate_deriv(self, peeq, edot, T, yield_scale, gp: ti.template()):
        """``d sigma_bar / d edot_M = R H'(edot_M) Q`` (``eval_components`` slot 4); 0 if rate-independent.

        Carries ``gp.strength`` like :meth:`_matrix_flow_stress`.
        """
        R, _rate, thermal, _dR, drate, _dthermal = self._hardening_components(
            peeq, edot, T, yield_scale, gp
        )
        out = ti.cast(0.0, self.float_ti)
        if ti.static(self.do_rate == 1):
            out = R * drate * thermal
        if ti.static(self._limit_surface):
            out = gp.strength * out
        return out

    @ti.func
    def _flow_stress_slope(self, peeq0, x, inp: ti.template(), gp: ti.template()):
        """Flow stress after the matrix strain ``x`` of the step, and its total slope in ``x``.

        ``sigma_bar(eps_M0 + x, x / dt)`` and ``d sigma_bar/d eps_M + (d sigma_bar/d edot_M) / dt``,
        from one evaluation of the hardening law.
        """
        R, rate, thermal, dR, drate, _dthermal = self._hardening_components(
            peeq0 + x, x / inp.dt, inp.El_Temp, inp.yield_scale, gp
        )
        sb = R
        beta = dR
        if ti.static(self.do_rate == 1):
            sb = R * rate * thermal
            beta = (dR * rate + R * drate / inp.dt) * thermal
        if ti.static(self._limit_surface):
            sb = gp.strength * sb
            beta = gp.strength * beta
        return sb, beta

    @ti.func
    def _table_work_bracket(self, w, sb0, peeq0, yield_scale, gp: ti.template()):
        """Bracket ``(lo, hi, x, found)`` of the first rising root of ``x sigma_bar(x) = w``, ``w > 0``.

        For a tabulated law, whose strength is ``a + h x`` on each piece of the table, starting
        at ``sb0 > 0``. The pieces are walked in order from the start of the step. ``x`` is the
        root in closed form. ``found = 0`` where ``x sigma_bar(x)`` turns down before it reaches
        ``w``; it may reach ``w`` again further on, but that state is not connected to the start.
        """
        zero = ti.cast(ti.f64(0.0), self.float_ti)
        two = ti.cast(ti.f64(2.0), self.float_ti)
        scale = ti.cast(yield_scale, self.float_ti)
        if ti.static(self._limit_surface):
            scale = scale * gp.strength
        lo = zero
        s_lo = sb0
        hi = zero
        x = zero
        found = 0
        turned = 0
        for k in ti.static(range(len(self._table_pieces))):
            end = ti.cast(ti.f64(self._table_pieces[k][0]), self.float_ti) - peeq0
            if found == 0 and turned == 0 and end > lo:
                h = scale * ti.cast(ti.f64(self._table_pieces[k][1]), self.float_ti)
                a = s_lo - h * lo
                top = end
                turns = 0
                if h < zero:
                    x_turn = -a / (two * h)
                    if x_turn < end:
                        top = ti.max(x_turn, lo)
                        turns = 1
                # Read from the table: on a steep piece ``a`` is a difference of large numbers.
                s_end = scale * ti.cast(ti.f64(self._table_strengths[k]), self.float_ti)
                s_top = ti.select(turns == 1, a + h * top, s_end)
                if top * s_top >= w:
                    root = ti.sqrt(ti.max(a * a + two * two * h * w, zero))
                    if a > zero:
                        x = two * w / (a + root)
                    else:
                        x = (root - a) / (two * h)  # a <= 0 only on a rising piece
                    x = ti.min(ti.max(x, lo), top)
                    hi = top
                    found = 1
                elif turns == 1:
                    turned = 1
                else:
                    s_lo = s_end
                    lo = end
        if found == 0 and turned == 0:
            # Constant strength beyond the table.
            x = w / s_lo
            hi = two * x
            found = 1
        return lo, hi, x, found

    @ti.func
    def _work_closure(
        self,
        work,
        sb0,
        beta0,
        x_near,
        sb_near,
        beta_near,
        inp: ti.template(),
        gp: ti.template(),
    ):
        """End-of-step matrix state ``(sigma_bar, d eps_M, beta, solved)`` of the plastic work.

        Solves ``(1 - f0) d eps_M sigma_bar(eps_M0 + d eps_M, d eps_M / dt, T) = W`` for
        ``d eps_M`` at ``W = p dEp + q dEq``, so that the residual of the return is a function of
        ``(dEp, dEq)`` alone and its Jacobian (:meth:`_implicit_jacobian`) is exact. A lagged
        strain would lower the flow stress by an error proportional to the step; a rate lagged by
        one iterate would diverge at explicit steps. ``beta`` is the slope of sigma_bar in
        ``d eps_M``, strain and rate together (:meth:`_flow_stress_slope`).

        With ``x = d eps_M`` and ``w = W / (1 - f0)`` the equation is
        ``phi(x) = x sigma_bar(x) - w = 0``. ``sb0`` and ``beta0`` are the strength and slope at
        ``x = 0``, ``sb_near`` and ``beta_near`` those at ``x_near``, a state close to the one
        asked for. All values returned are those of one evaluation of the law at the returned
        ``d eps_M``, whose residual was judged.

        Where the matrix work rises for certain (:meth:`_classify_matrix_work`) there is one root,
        in ``[0, w / sigma_bar(0)]``, and Newton starts from the root on the tangent at ``x_near``.
        An explicit step takes two evaluations, on the tangent and at the root.

        Otherwise, and where these few steps do not end, the root is bracketed. Without that
        certainty the increments double from a small one while ``x sigma_bar(x)`` rises. Where it
        has turned down the largest work before is looked for, so the root is that of the
        first rising branch; a rise and a dip that both lie between two of these samples are not
        seen. A root behind a loss of more than half the strength is therefore not accepted
        (``_WORK_CLOSURE_LEAST_SHARE``): a step that crosses it is too large. A tabulated law can dip that steeply, so its pieces are walked instead
        (:meth:`_table_work_bracket`). In the bracket a Newton step that leaves it, or follows one
        that did not halve ``|phi|``, is replaced by bisection.

        The root is accepted at ``|phi| <= rel w``. The rounding of the law may not allow that: a
        strength that is a small difference of large terms ``Q`` is known to a few ``eps Q`` only,
        so ``|phi| / w`` stays near ``eps Q / sigma_bar``. The bracket then closes to a few units in
        the last place of ``x``, and ``phi`` must have been evaluated with different sign at its ends. For a continuous law
        what is left there is rounding, and the end with the smaller residual is returned. For a law
        of unknown type it must also be below ``_WORK_CLOSURE_ACCEPT rel w``.

        ``solved = 0`` where the strength is not positive (at melt), where ``x sigma_bar(x)``
        stops increasing before it reaches ``w`` (the strength falls faster than the strain
        grows), or where the iteration ends short of the root. The Newton iteration of the return
        ends there, and :meth:`_first_equilibrium`, which does not need this equation solved for
        ``x``, takes over. It then reports the strength at the start of the step. A negative ``w`` (an
        iterate with negative plastic work) keeps that strength, with slope 0.
        """
        zero = ti.cast(0.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        two = ti.cast(ti.f64(2.0), self.float_ti)
        peeq0 = inp.peeq
        w = work / (ti.cast(1.0, self.float_ti) - inp.f)
        sb = sb0
        beta = beta0
        deM = zero
        solved = 0
        if sb0 > zero:
            solved = 1
            deM = w / sb0
            if w < zero:
                beta = zero
            if w > zero:
                solved = 0
                tol = ti.cast(self._work_closure_rel, self.float_ti) * w
                x_max = w / sb0
                if ti.static(self._work_rises and len(self._table_pieces) == 0):
                    a = sb_near - beta_near * x_near
                    x = two * w / (a + ti.sqrt(ti.max(a * a + two * two * beta_near * w, zero)))
                    x = ti.min(x, x_max)
                    for _it in range(_WORK_CLOSURE_NEWTON):
                        sb_x, beta_x = self._flow_stress_slope(peeq0, x, inp, gp)
                        phi = x * sb_x - w
                        if ti.abs(phi) <= tol:
                            sb, deM, beta = sb_x, x, beta_x
                            solved = 1
                            break
                        x = ti.min(x - phi / (sb_x + x * beta_x), x_max)
                        if not x > zero:
                            break
                if solved == 0:
                    eps = ti.cast(ti.f64(2.0 * self._epsilon), self.float_ti)
                    lo = zero
                    phi_lo = -w
                    hi = x_max
                    x = hi
                    sb_most = sb0
                    bracketed = 0
                    # Whether the law was evaluated at the ends, with a residual of their sign.
                    below = 1
                    above = 0
                    if ti.static(len(self._table_pieces) > 0):
                        lo, hi, x, bracketed = self._table_work_bracket(
                            w, sb0, peeq0, inp.yield_scale, gp
                        )
                        # The knots are rounded: the root may lie just outside its piece.
                        margin = two * eps * (peeq0 + hi)
                        lo = ti.max(lo - margin, zero)
                        hi += margin
                        if lo > zero:
                            below = 0
                    else:
                        if ti.static(not self._work_rises):
                            hi = x_max * ti.cast(ti.f64(_WORK_CLOSURE_FIRST_SHARE), self.float_ti)
                            if beta0 > zero:
                                # A rate factor that rises fast may reach the work much earlier.
                                root = ti.sqrt(sb0 * sb0 + two * two * beta0 * w)
                                hi = ti.min(hi, two * w / (sb0 + root))
                        turned = 0
                        end = hi  # an increment behind the largest work of the branch
                        for _it in range(_WORK_CLOSURE_MAX_ITER):
                            sb_x, beta_x = self._flow_stress_slope(peeq0, hi, inp, gp)
                            phi = hi * sb_x - w
                            slope = sb_x + hi * beta_x
                            if phi > tol or (phi >= -tol and slope > zero):
                                bracketed = 1
                                break
                            if (phi > phi_lo) and (slope > zero):
                                lo = hi
                                phi_lo = phi
                                sb_most = ti.max(sb_most, sb_x)
                            else:
                                turned = 1
                                end = hi
                            if turned == 0:
                                hi = hi + hi
                            else:
                                hi = half * (lo + end)
                                if end - lo <= eps * end:
                                    break
                        x = hi
                    if bracketed == 1:
                        phi_prev = -w  # no previous step yet
                        phi_best = w
                        for _it in range(_WORK_CLOSURE_MAX_ITER):
                            sb_x, beta_x = self._flow_stress_slope(peeq0, x, inp, gp)
                            phi = x * sb_x - w
                            slope = sb_x + x * beta_x
                            if ti.abs(phi) <= phi_best and sb_x > zero and slope > zero:
                                phi_best = ti.abs(phi)
                                sb, deM, beta = sb_x, x, beta_x
                            # A work that falls through ``w`` has risen through it before.
                            if phi > zero or (phi >= -tol and slope <= zero):
                                hi = x
                                above = 1
                            else:
                                lo = x
                                below = 1
                            if phi_best <= tol or hi - lo <= eps * hi:
                                break
                            # Bisect when Newton leaves the bracket or the last step did not halve
                            # |phi| (a slope that does not match the law would otherwise creep).
                            x_new = lo
                            if slope > zero:
                                x_new = x - phi / slope
                            slow = (phi_prev > zero) and (ti.abs(phi) > half * phi_prev)
                            if (not ((x_new > lo) and (x_new < hi))) or slow:
                                x_new = half * (lo + hi)
                            phi_prev = ti.abs(phi)
                            x = x_new
                        limit = w
                        if ti.static(not self._law_is_continuous):
                            limit = ti.cast(ti.f64(_WORK_CLOSURE_ACCEPT), self.float_ti) * tol
                        closed = hi - lo <= eps * hi and below == 1 and above == 1
                        if phi_best <= tol or (closed and phi_best < w and phi_best <= limit):
                            solved = 1
                        if ti.static(not self._work_rises and len(self._table_pieces) == 0):
                            share = ti.cast(ti.f64(_WORK_CLOSURE_LEAST_SHARE), self.float_ti)
                            if sb < share * sb_most:
                                solved = 0
                    if solved == 0:
                        sb, deM, beta = sb0, x_max, beta0
        return sb, deM, beta, solved

    @ti.func
    def _gtn_cosh_sinh_arg(self, p, sigbar):
        """Clamped ``arg = 3 q2 p / (2 sigma_bar)`` with ``(arg, cosh, sinh)`` built from ``ti.exp``.

        Same clamp as the porous-potential hook (``cosh_arg_max``: 200 in f64, 39.9 in f32).
        """
        q2 = ti.cast(self.q2, self.float_ti)
        c3 = ti.cast(3.0, self.float_ti)
        c2 = ti.cast(2.0, self.float_ti)
        bound = ti.cast(self.porous_potential.cosh_arg_max, self.float_ti)
        arg_raw = c3 * q2 * p / (c2 * sigbar)
        arg = ti.max(-bound, ti.min(bound, arg_raw))
        e_pos = ti.exp(arg)
        e_neg = ti.exp(-arg)
        cosh_arg = (e_pos + e_neg) / c2
        sinh_arg = (e_pos - e_neg) / c2
        return arg, cosh_arg, sinh_arg

    @ti.func
    def _return_at_strength(
        self,
        x,
        sb,
        p_tr,
        q_tr,
        Sij_tr,
        normal,
        chi_eff,
        inp: ti.template(),
        gp: ti.template(),
    ):
        """Return of the trial stress at matrix strain increment ``x`` and flow stress ``sb``.

        Returns ``(p, q, dEp, dEq, f, solved)`` with ``R1 = 0`` and ``Phi = 0``, cosh potential. On
        the yield surface ``(q/sb)^2 = (1 - F)^2 - 4 F sinh^2(d p / 2)``, ``F = q1 f*`` and
        ``d = 3 q2 / (2 sb)``, only ``|p|`` is left to find. ``R1`` is negative at the trial mean
        stress, where the volumetric increment is 0, and also where the surface has no such ``p``;
        it is not negative at ``p = 0``. In tension the voids grow while ``|p|`` falls and may
        allow more than one root: ``|p|`` goes down in steps to the first one, which is then
        bisected to round-off. The trial stress is returned where it lies inside the surface.
        ``solved = 0`` where the bisection ends on a jump instead of a root. That happens when a
        large pressure closes all voids: ``Phi`` then varies between two neighbouring values of
        ``f``.
        """
        zero = ti.cast(ti.f64(0.0), self.float_ti)
        half = ti.cast(ti.f64(0.5), self.float_ti)
        one = ti.cast(ti.f64(1.0), self.float_ti)
        two = ti.cast(ti.f64(2.0), self.float_ti)
        three = ti.cast(ti.f64(3.0), self.float_ti)
        four = ti.cast(ti.f64(4.0), self.float_ti)
        eps = ti.cast(ti.f64(2.0 * self._epsilon), self.float_ti)
        steps = ti.cast(ti.f64(1.0 / _MEAN_STRESS_STEPS), self.float_ti)
        half_arg_max = ti.cast(ti.f64(0.5 * self.porous_potential.cosh_arg_max), self.float_ti)
        K_bulk, mu = self._elastic_bulk_shear(gp)

        rel_res = ti.cast(ti.f64(self._return_residual_rel), self.float_ti)
        flow_floor = ti.cast(ti.f64(self._return_flow_floor), self.float_ti)

        p, q, dEp, dEq = p_tr, q_tr, zero, zero
        solved = True
        f = self._end_porosity(zero, zero, p, q, sb, x, Sij_tr, normal, chi_eff, inp, gp)
        if self._eval_phi(q_tr, p_tr, sb, f, gp) > zero:
            p_abs = ti.abs(p_tr)
            sign = ti.select(p_tr >= zero, one, -one)
            darg = three * half * gp.q2 / sb
            lo = zero
            hi = p_abs
            # In tension the porosity is at least that of the start, whose surface bounds |p|.
            fbar = gp.q1 * self._eval_fstar(self._surface_porosity(inp.f, gp), gp)
            if p_tr > zero and fbar > zero and fbar < one:
                t = (one - fbar) / (two * ti.sqrt(fbar))
                hi = ti.min(p_abs, two * ti.log(t + ti.sqrt(t * t + one)) / darg)
            step = steps * hi
            stepping = p_tr > zero
            for _it in range(_MEAN_STRESS_STEPS + _LIMIT_SURFACE_HALVINGS):
                p_new = hi - step
                if (not stepping) or p_new <= zero:
                    stepping = False
                    p_new = half * (lo + hi)
                p = sign * p_new
                dEp = sign * (p_abs - p_new) / K_bulk
                f = self._end_porosity(dEp, zero, p, zero, sb, x, Sij_tr, normal, chi_eff, inp, gp)
                fbar = gp.q1 * self._eval_fstar(ti.max(f, zero), gp)
                e_half = ti.exp(ti.min(half * darg * p_new, half_arg_max))
                sinh_half = half * (e_half - one / e_half)
                cosh_half = half * (e_half + one / e_half)
                q_rel2 = (one - fbar) * (one - fbar) - four * fbar * sinh_half * sinh_half
                on_surface = fbar < one and q_rel2 >= zero
                q = zero
                if on_surface:
                    q = sb * ti.sqrt(q_rel2)
                dEq = ti.max(q_tr - q, zero) / (three * mu)
                dPhi_dq = two * q / (sb * sb)
                dPhi_dp = four * fbar * sinh_half * cosh_half * darg
                flow_p = (p_abs - p_new) / K_bulk
                r1_p = flow_p * dPhi_dq
                r1_q = (q_tr - q) / (three * mu) * dPhi_dp
                r1 = r1_p - r1_q
                floor = flow_floor * (flow_p + dEq) * (dPhi_dq + dPhi_dp)
                solved = on_surface and ti.abs(r1) <= rel_res * (r1_p + ti.abs(r1_q)) + floor
                solved = solved or ti.abs(q_rel2) <= rel_res
                if on_surface and r1 > zero:
                    lo = p_new
                    stepping = False
                else:
                    hi = p_new
                if hi - lo <= eps * hi:
                    break
        return p, q, dEp, dEq, f, solved

    @ti.func
    def _is_steep(self, slope, sb, p_tr, f0, gp: ti.template()):
        """Whether a flow stress ``sb`` that changes by ``slope`` may allow several states.

        At matrix strain ``x`` and a held porosity the return leaves the plastic work
        ``(1 - f0) sb X(sb)``, and ``X`` falls with ``sb`` at most at the rate
        ``((q/sb)^2 / (3 mu) + (p/sb)^2 / K) / (1 - f0)``. The balance ``x = X(sb(x))`` has one
        solution while ``-slope`` times this rate is below 1; without pressure that is
        ``-slope < 3 mu``.
        """
        one = ti.cast(ti.f64(1.0), self.float_ti)
        three = ti.cast(ti.f64(3.0), self.float_ti)
        K_bulk, mu = self._elastic_bulk_shear(gp)
        ratio = ti.min(ti.abs(p_tr) / sb, ti.cast(ti.f64(_STEEP_MEAN_STRESS), self.float_ti))
        rate = (one / (three * mu) + ratio * ratio / K_bulk) / (one - f0)
        return -slope * rate > ti.cast(ti.f64(_STEEP_SOFTENING), self.float_ti)

    @ti.func
    def _strain_reach(self, sb, p_tr, q_tr, f0, gp: ti.template()):
        """Upper bound of the matrix strain increment of a step that ends at flow stress ``sb``."""
        three = ti.cast(ti.f64(3.0), self.float_ti)
        K_bulk, mu = self._elastic_bulk_shear(gp)
        ratio = ti.min(ti.abs(p_tr) / sb, ti.cast(ti.f64(_STEEP_MEAN_STRESS), self.float_ti))
        one = ti.cast(ti.f64(1.0), self.float_ti)
        return (q_tr / (three * mu) + ratio * ti.abs(p_tr) / K_bulk) / (one - f0)

    @ti.func
    def _softens_steeply(self, sb0, p_tr, q_tr, inp: ti.template(), gp: ti.template()):
        """Whether the matrix softens so steeply within reach of the step that states can be missed.

        A Newton iteration that starts at the trial stress then ends on any of them. Only tables
        are examined, piece by piece.
        """
        zero = ti.cast(ti.f64(0.0), self.float_ti)
        # Pressure and reach are judged at a strength that is not above this share of the start.
        least = ti.cast(ti.f64(1e-3), self.float_ti) * sb0
        steep = False
        if ti.static(self._may_soften_steeply):
            scale = ti.cast(inp.yield_scale, self.float_ti)
            if ti.static(self._limit_surface):
                scale = scale * gp.strength
            lo = zero
            sb = sb0
            for k in ti.static(range(len(self._table_pieces))):
                end = ti.cast(ti.f64(self._table_pieces[k][0]), self.float_ti) - inp.peeq
                if end > lo:
                    h = scale * ti.cast(ti.f64(self._table_pieces[k][1]), self.float_ti)
                    sb += h * (end - lo)
                    level = ti.max(sb, least)
                    if self._is_steep(h, level, p_tr, inp.f, gp):
                        reach = self._strain_reach(level, p_tr, q_tr, inp.f, gp)
                        steep = steep or lo < reach
                    lo = end
        return steep

    @ti.func
    def _next_strain(self, x, gap, number, sb, p_tr, inp: ti.template(), gp: ti.template()):
        """Next matrix strain at which :meth:`_first_equilibrium` looks for a state, beyond ``x``.

        ``gap = X - x > 0`` at ``x``. The end of the piece
        of a table, or a part of that where it is steep; else ``x + gap``, which is on or beyond
        the state unless the matrix softens, and more in later steps.
        """
        two = ti.cast(ti.f64(2.0), self.float_ti)
        out = x + gap * two ** ti.min(number, 40)
        if ti.static(len(self._table_pieces) > 0):
            part = ti.cast(ti.f64(1.0 / _STEEP_PIECE_PARTS), self.float_ti)
            half = ti.cast(ti.f64(0.5), self.float_ti)
            scale = ti.cast(inp.yield_scale, self.float_ti)
            if ti.static(self._limit_surface):
                scale = scale * gp.strength
            start = ti.cast(ti.f64(0.0), self.float_ti)
            found = False
            for k in ti.static(range(len(self._table_pieces))):
                end = ti.cast(ti.f64(self._table_pieces[k][0]), self.float_ti) - inp.peeq
                if (not found) and end > x:
                    found = True
                    h = scale * ti.cast(ti.f64(self._table_pieces[k][1]), self.float_ti)
                    out = end
                    # Strength at the end of the piece, where the pressure counts most.
                    level = ti.max(sb + h * (end - x), part * part * sb)
                    dx = part * (end - start)
                    if self._is_steep(h, level, p_tr, inp.f, gp) and x + (dx + half * dx) < end:
                        out = x + dx
                start = ti.max(end, start)
        return out

    @ti.func
    def _first_equilibrium(
        self,
        p_tr,
        q_tr,
        Sij_tr,
        normal,
        chi_eff,
        inp: ti.template(),
        gp: ti.template(),
    ):
        """First state of the return on the way from the start of the step, by bracketing.

        The state is followed in the matrix strain increment ``x``. At a given ``x`` the flow
        stress ``sb(x)`` is known, :meth:`_return_at_strength` gives the stress and the plastic
        increments, and ``X = (p dEp + q dEq) / ((1 - f0) sb)`` is the matrix strain that their
        work supplies. ``x`` is a state where ``D = x - X`` vanishes. ``D`` is negative at
        ``x = 0`` and a larger trial stress lowers it, so the first root is the state that a
        growing load reaches. It is reached continuously while ``D`` rises with ``x``, that is while
        the matrix softens less steeply than the stress unloads elastically (:meth:`_is_steep`).
        Where ``D`` turns down before it reaches 0 the load has passed the largest one that branch
        carries; the first root is then the state behind the drop. ``x`` goes up through the pieces
        of a table or in growing steps until ``D >= 0``, and the root is bracketed there.

        Returns ``(p, q, dEp, dEq, x, f, sb, found)``: ``found = 1`` for a state, ``2`` for one
        behind such a drop, ``0`` where the
        matrix has no strength left before one is reached, ``-1`` where none was found.
        """
        zero = ti.cast(ti.f64(0.0), self.float_ti)
        half = ti.cast(ti.f64(0.5), self.float_ti)
        one = ti.cast(ti.f64(1.0), self.float_ti)
        rel = ti.cast(ti.f64(self._work_closure_rel), self.float_ti)
        eps = ti.cast(ti.f64(4.0 * self._epsilon), self.float_ti)
        p, q, dEp, dEq, f, sb = p_tr, q_tr, zero, zero, inp.f, zero
        x, lo, hi, rest_lo, rest_hi = zero, zero, zero, zero, zero
        found = -1
        number = 0
        jumped = 0
        refining = 0  # evaluations inside the bracket
        side = 0
        for it in range(_EQUILIBRIUM_MAX_ITER):
            sb_x, _h = self._matrix_flow_stress(
                inp.peeq + x, x / inp.dt, inp.El_Temp, inp.yield_scale, gp
            )
            sb = sb_x
            if not sb > zero:
                found = 0
                break
            p, q, dEp, dEq, f, solved = self._return_at_strength(
                x, sb, p_tr, q_tr, Sij_tr, normal, chi_eff, inp, gp
            )
            rest = x - (p * dEp + q * dEq) / ((one - inp.f) * sb)
            if refining == 0:
                if it > 0 and rest < rest_lo:
                    jumped = 1
                if rest < zero:
                    lo, rest_lo = x, rest
                else:
                    hi, rest_hi = x, rest
                    refining = 1
            elif rest < zero:
                lo, rest_lo = x, rest
                if side == -1:
                    rest_hi *= half
                side = -1
            else:
                hi, rest_hi = x, rest
                if side == 1:
                    rest_lo *= half
                side = 1
            if refining == 0:
                x = self._next_strain(x, -rest, number, sb, p_tr, inp, gp)
                number += 1
            else:
                if ti.abs(rest) <= rel * x or hi - lo <= eps * hi:
                    accept = ti.cast(ti.f64(self._equilibrium_accept), self.float_ti)
                    if solved and ti.abs(rest) <= accept * x:
                        found = 1 + jumped
                    break
                # Regula falsi (Illinois), and bisection at every third step.
                x = (lo * rest_hi - hi * rest_lo) / (rest_hi - rest_lo)
                if refining % 3 == 0 or not (x > lo and x < hi):
                    x = half * (lo + hi)
                refining += 1
        return p, q, dEp, dEq, x, f, sb, found

    @ti.func
    def _bounded_increment(self, x, x_new, end, margin):
        """``(x_new, 0)``, or ``(x_half, 1)`` where ``x_new`` leaves the range from 0 to ``end``.

        The range is widened by ``margin``; ``x_half`` lies midway between ``x`` and the bound
        that ``x_new`` passes.
        """
        half = ti.cast(ti.f64(0.5), self.float_ti)
        lo = ti.min(end, ti.cast(ti.f64(0.0), self.float_ti))
        hi = ti.max(end, ti.cast(ti.f64(0.0), self.float_ti))
        out = x_new
        leaves = 0
        if x_new > hi + margin:
            out = half * (x + hi)
            leaves = 1
        elif x_new < lo - margin:
            out = half * (x + lo)
            leaves = 1
        return out, leaves

    @ti.func
    def _is_inadmissible(self, p, q, sb, f, dEq, deM, tol_inc, gp: ti.template()):
        """Whether a root of ``(R1, R2)`` is not the state of a plastic step.

        The state of a step has ``dEq >= 0``, ``q = q_tr - 3 mu dEq >= 0``, ``f >= 0`` and
        ``d eps_M >= 0``. Phi is even in ``q`` and ``R1 = 0`` fixes ``(dEp, dEq)`` only up to the
        sign of the multiplier, so at high triaxiality Newton can converge onto a mirror root
        (``q < 0``, or ``dEq < 0``) where ``dEp`` has the opposite sign to ``p``: the void shrinks
        under tension, ``d eps_M < 0`` and ``f`` falls below 0. At a large mean stress an ``f`` of
        -1e-10 is enough to close Phi, so ``f`` alone does not show such a root; the falling matrix
        strain does. Values within ``tol_inc`` below 0 are 0 to the Newton increment tolerance
        (``f``: full compaction, ``dEp -> -f0``; ``dEq``: barely plastic).
        see lesson L20261103-gtnf
        """
        zero = ti.cast(ti.f64(0.0), self.float_ti)
        one = ti.cast(ti.f64(1.0), self.float_ti)
        wrong = (f < -tol_inc) or (dEq < -tol_inc) or (q < zero) or (deM < -tol_inc)
        if f < zero:
            # A porosity within tol_inc below 0 is returned as 0. Under a large pressure Phi is so
            # steep in f that it does not vanish there any more: judge it at the porosity that is
            # returned, against its terms (q/sigma_bar)^2 and 1.
            Phi_0 = self._eval_phi(q, p, sb, zero, gp)
            rel_res = ti.cast(ti.f64(self._return_residual_rel), self.float_ti)
            if ti.abs(Phi_0) > rel_res * ((q / sb) * (q / sb) + one):
                wrong = True
        return wrong

    @ti.func
    def _Implicit_impl(self, inp: ti.template(), gp: ti.template()):
        """Aravas two-scalar (dEp, dEq) backward-Euler return map with damped 2x2 Newton.

        Signs (pinned against the reference oracle):
        ``p = p_tr - K dEp``, ``q = q_tr - 3 mu dEq``,
        ``R1 = dEp dPhi/dq - dEq dPhi/dp``, ``R2 = Phi(q, p, sigma_bar, f*) = 0``.
        Per iterate the matrix flow stress is that of the end of the step: ``(sigma_bar, d eps_M)``
        solve ``(1 - f0) d eps_M sigma_bar(eps_M0 + d eps_M, d eps_M / dt) = p dEp + q dEq``
        (:meth:`_work_closure`), at the temperature of the step start, and
        ``df = (1 - f0) dEp + A(eps_M0) d eps_M`` (growth + strain nucleation). As ``f0 -> 0`` the
        step is the backward-Euler J2 return. The Newton matrix is the exact Jacobian of
        :meth:`_implicit_jacobian`, with the slopes of the flow stress in strain and rate. With
        stress nucleation on, ``df`` adds ``B(u) max(u - chi_eff, 0)`` with the end-of-step driver
        ``u = sigma_bar + p`` and ``chi_eff`` the running maximum before the step; ``out.chi``
        returns the updated maximum. The cut is handled as an active set on the sign of
        ``u - chi_eff`` at each iterate.

        Stop: ``|R2| < tol_res`` and ``|R1|`` small against its own two terms, or a Newton
        increment below ``tol_inc`` that is not larger than the previous increment (the first
        increment never stops the loop) and that led to a state with small relative residuals
        (``_RETURN_RESIDUAL_REL``). ``R1`` has the unit strain/stress: it is judged relative to
        its terms, and the line search weighs it with the flow stress, so the iterates do not
        depend on the unit of stress. An increment estimates the error only where Newton contracts.
        With a rate-dependent matrix the flow stress rises over a layer of width ``edot0 dt`` in
        ``d eps_M``; across it exact Newton advances from the convex side with increments that
        grow from one iterate to the next while the error is orders of magnitude larger, so an
        absolute ``tol_inc`` would stop it on its first, tiny step. A small increment is judged
        at the top of the next pass, at the state it led to. Every exit therefore returns ``p``,
        ``q``, ``f``, the matrix strain and its rate at the returned ``(dEp, dEq)``.

        A line search that finds no decrease takes the full step, unless that leaves the range
        ``0 <= dEq <= q_tr / (3 mu)`` and ``dEp`` between 0 and ``p_tr / K``, which holds every
        admissible root. The Jacobian is then nearly singular: at a trial stress far above the
        strength, a falling flow stress can cancel the elastic part of the slope of ``Phi`` in
        ``dEq``. The step is computed again at the same state with the slope of the flow stress
        left out, and one that still leaves the range goes half the way to the bound.

        :meth:`_first_equilibrium` solves the step by bracketing instead where the iteration ends
        without a solution or on a wrong root (:meth:`_is_inadmissible`), and from the start where the matrix may soften so steeply that the
        step has several states (:meth:`_softens_steeply`): the state is the first one that a
        growing load reaches. It needs the cosh potential and Gurson void growth. A matrix that
        does not soften keeps the iterates above wherever they converge. A negative
        ``inp.max_iter`` allows neither.

        Not converged, besides an exhausted search: a matrix without strength at the start of
        the step or before a state is reached, an inadmissible
        root, and a porosity above ``ff`` by any amount. ``out.failure`` tells which. The
        potential clamps its cosh argument; at the clamp
        the cosh exceeds 1e16 (f32) or 1e86 (f64), so ``Phi`` vanishes there only for ``f* = 0``,
        where the mean stress does not enter, and no accepted stress depends on the clamp.

        With ``coalesced_response="limit_surface"`` the porosity in Phi is capped where ``f*``
        reaches its failure value. A point that reaches the cap within the step solves the
        equations of that surface, and one that starts there does too: its porosity is held and
        Newton starts from :meth:`_limit_surface_increments`. The flow stress of the latter holds
        the share ``gp.strength`` of the step start, and its plastic strain
        ``sqrt(dEq^2 + 2/9 dEp^2)`` is added to ``out.coalesced_strain``; the step that reaches
        the cap adds nothing.
        """
        one = ti.cast(1.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        third = one / three
        zero = ti.cast(0.0, self.float_ti)
        tiny = ti.cast(1e-300, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        rel_res = ti.cast(self._return_residual_rel, self.float_ti)
        flow_floor = ti.cast(self._return_flow_floor, self.float_ti)
        round_off = ti.cast(self._return_stress_round_off, self.float_ti)
        # GTN scalars come from the resolved param struct ``gp``.
        ff_cap = gp.ff

        stress = inp.stress
        peeq0 = inp.peeq  # matrix equivalent plastic strain eps_M0 (start of step)
        f0 = inp.f
        El_Temp = inp.El_Temp
        dt = inp.dt
        d_s = inp.d_s
        d_t = inp.d_t
        isnuc = inp.isnuc
        max_iter = inp.max_iter
        tol_res = ti.cast(inp.tol_res, self.float_ti)
        tol_inc = ti.cast(inp.tol_inc, self.float_ti)
        # Relative R1 at the exit on the residuals.
        rel_flow = ti.min(rel_res, ti.cast(_FLOW_REL_PER_TOL_RES, self.float_ti) * tol_res)
        line_iter_max = inp.line_iter_max

        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        ws, wt = self._pf_degradation_pair(d_s, d_t)

        Stiffness = self._elastic_Lmat(gp)
        K_bulk, mu = self._elastic_bulk_shear(gp)

        Trial, Sij_tr, q_tr, normal = self._elastic_predictor(Stiffness, stress, inp.D, dt)
        p_tr = third * (Trial[0] + Trial[1] + Trial[2])
        p_n = third * (stress[0] + stress[1] + stress[2])

        # Predictor probe on the surface at the start of the step, at zero rate.
        sigbar_tr, beta_tr = self._flow_stress_slope(peeq0, zero, inp, gp)
        Phi_tr = self._eval_phi(q_tr, p_tr, sigbar_tr, self._surface_porosity(f0, gp), gp)
        chi_eff = zero
        if ti.static(self.stress_nucleation):
            chi_eff = self._stress_nuc_threshold(inp.chi_n, sigbar_tr, p_n)

        # Once f* reaches the failure band, the point is frozen and the flag raised, or it flows
        # on the limit surface (``coalesced_response``).
        failed_in = self._starts_frozen(f0, gp)
        on_limit = self._starts_on_limit_surface(f0, gp)

        dEp = zero
        dEq = zero
        edot_M = zero
        d_eps_M = zero
        p_cur = p_tr
        q_cur = q_tr
        f_cur = f0
        peeq_cur = peeq0
        sb_cur = sigbar_tr

        converged_flag = 1
        failure = FAILURE_NONE
        has_strength = sigbar_tr > zero
        do_plastic = has_strength and (Phi_tr > tol_res) and (not failed_in)
        converged = not do_plastic
        # Increments of zero stress: every admissible root lies between 0 and these.
        dEp_end = p_tr / K_bulk
        dEq_end = q_tr / (three * mu)

        if ti.static(self._limit_surface):
            if on_limit and do_plastic:
                sb_lim = sigbar_tr
                for _pass in range(_LIMIT_SURFACE_PASSES):
                    dEp, dEq = self._limit_surface_increments(p_tr, q_tr, sb_lim, gp)
                    work = (p_tr - K_bulk * dEp) * dEp + (q_tr - three * mu * dEq) * dEq
                    sb_next, _dm, _beta, _ok = self._work_closure(
                        work, sigbar_tr, beta_tr, zero, sigbar_tr, beta_tr, inp, gp
                    )
                    sb_lim = sb_next

        itr = 0
        inc_prev = zero
        small_inc = False
        slope_share = one  # 0 in a pass that leaves the slope of the flow stress out
        closure_failed = False
        # Up to max_iter + 1 Newton steps; the pass after the last one only judges its state.
        search = False
        if ti.static(self._may_soften_steeply):
            if do_plastic:
                search = self._softens_steeply(sigbar_tr, p_tr, q_tr, inp, gp)
        # State and residuals at (dEp, dEq). The line search leaves those of the step it accepts,
        # so an iterate is evaluated once.
        evaluated = False
        p, q, sb, deM, beta, f = p_tr, q_tr, sigbar_tr, zero, beta_tr, f0
        solved = 1
        dpdq, dpdp, R1, R2 = zero, zero, zero, zero
        while (not converged) and (not search) and (itr <= max_iter + 1):
            itr += 1

            if not evaluated:
                p, q, sb, deM, beta, f, solved = self._implicit_state_near(
                    dEp,
                    dEq,
                    p_tr,
                    q_tr,
                    Sij_tr,
                    normal,
                    chi_eff,
                    sigbar_tr,
                    beta_tr,
                    deM,
                    sb,
                    beta,
                    inp,
                    gp,
                )
                dpdq, dpdp, _dpdsb, _dpdf = self._eval_dphi(q, p, sb, f, gp)
                R1 = dEp * dpdq - dEq * dpdp
                R2 = self._eval_phi(q, p, sb, f, gp)
                evaluated = True
            edot_est = deM / dt

            # Commit output state every iterate so every loop exit carries correct values.
            p_cur = p
            q_cur = q
            f_cur = f
            peeq_cur = peeq0 + deM
            d_eps_M = deM
            edot_M = edot_est
            sb_cur = sb
            # No matrix strain balances the work of this state: end as not converged.
            if solved == 0:
                closure_failed = True
                break

            # R1 (strain/stress) times the flow stress has the dimension of Phi. The start-of-step
            # value is used, so that all states of the line search are measured alike.
            r1_norm = sigbar_tr * R1
            r_norm = ti.sqrt(r1_norm * r1_norm + R2 * R2)

            # Sizes of the terms of both residuals, and what round-off leaves of R1.
            F_star = gp.q1 * self._eval_fstar(f, gp)
            _arg, cosh_p, _sinh = self._gtn_cosh_sinh_arg_gp(p, sb, gp)
            cosh_term = two * ti.abs(F_star) * cosh_p
            darg = three * half * gp.q2 / sb
            size_R1 = ti.abs(dEp * dpdq) + ti.abs(dEq * dpdp)
            norm_R1 = (ti.abs(dEp) + ti.abs(dEq)) * (ti.abs(dpdq) + ti.abs(dpdp))
            slope_q = ti.abs(dEp) * (two / (sb * sb))  # |dR1/dq| and |dR1/dp|
            slope_p = ti.abs(dEq) * (cosh_term * darg * darg)
            floor_R1 = flow_floor * norm_R1 + round_off * (slope_q * q_tr + slope_p * ti.abs(p_tr))
            converged = (ti.abs(R2) < tol_res) and (ti.abs(R1) <= rel_flow * size_R1 + floor_R1)
            if small_inc and (not converged):
                # The last increment was below tol_inc: accept its state if the residuals are
                # small against their own terms, else go on.
                size_phi = (q / sb) * (q / sb) + cosh_term + one + F_star * F_star
                converged = (ti.abs(R2) <= rel_res * size_phi) and (
                    ti.abs(R1) <= rel_res * size_R1 + floor_R1
                )
            if (not converged) and (itr <= max_iter + 1):
                # Exact Jacobian of (R1, R2) in (dEp, dEq), the one the consistent tangent uses.
                (
                    dR1_dEp,
                    dR1_dEq,
                    dR2_dEp,
                    dR2_dEq,
                    _dR1_dptr,
                    _dR1_dqtr,
                    _dR2_dptr,
                    _dR2_dqtr,
                    _dR1_dchi,
                    _dR2_dchi,
                    _dchi_dpn,
                ) = self._implicit_jacobian_at(
                    dEp,
                    dEq,
                    f,
                    deM,
                    sb,
                    beta,
                    p_tr,
                    q_tr,
                    p_n,
                    sigbar_tr,
                    peeq0,
                    f0,
                    isnuc,
                    inp.chi_n,
                    gp,
                    inp.f_N_strain,
                    inp.f_N_stress,
                    slope_share,
                )

                # 2x2 solve  J . step = -R
                detJ = dR1_dEp * dR2_dEq - dR1_dEq * dR2_dEp
                detJ_safe = ti.select(ti.abs(detJ) > tiny, detJ, tiny)
                step_p = -(dR2_dEq * R1 - dR1_dEq * R2) / detJ_safe
                step_q = -(-dR2_dEp * R1 + dR1_dEp * R2) / detJ_safe

                # Line search: halve until |R| strictly decreases.
                alpha = one
                line_it = 0
                dEp_acc = dEp
                dEq_acc = dEq
                Stop_line = False
                while (line_it < line_iter_max) and (not Stop_line):
                    line_it += 1
                    cand_p = dEp + alpha * step_p
                    cand_q = dEq + alpha * step_q
                    pc, qc, sbc, deMc, betac, fc, solved_c = self._implicit_state_near(
                        cand_p,
                        cand_q,
                        p_tr,
                        q_tr,
                        Sij_tr,
                        normal,
                        chi_eff,
                        sigbar_tr,
                        beta_tr,
                        deM,
                        sb,
                        beta,
                        inp,
                        gp,
                    )
                    dpdqc, dpdpc, _a, _b = self._eval_dphi(qc, pc, sbc, fc, gp)
                    R1c = cand_p * dpdqc - cand_q * dpdpc
                    R2c = self._eval_phi(qc, pc, sbc, fc, gp)
                    r1c_norm = sigbar_tr * R1c
                    rnc = ti.sqrt(r1c_norm * r1c_norm + R2c * R2c)
                    cond = (rnc < r_norm) and (solved_c == 1)
                    if cond:
                        dEp_acc, dEq_acc = cand_p, cand_q
                        p, q, sb, deM, beta, f, solved = pc, qc, sbc, deMc, betac, fc, solved_c
                        dpdq, dpdp, R1, R2 = dpdqc, dpdpc, R1c, R2c
                    Stop_line = cond
                    alpha *= half

                # Take the full step if no decrease was found (keeps Newton progressing), but not
                # out of the range of the admissible roots (see docstring).
                full_p, out_p = self._bounded_increment(dEp, dEp + step_p, dEp_end, tol_inc)
                full_q, out_q = self._bounded_increment(dEq, dEq + step_q, dEq_end, tol_inc)
                leaves = (not Stop_line) and (out_p == 1 or out_q == 1)
                if leaves and slope_share > zero:
                    slope_share = zero
                    small_inc = False
                else:
                    slope_share = one
                    evaluated = Stop_line
                    new_p = ti.select(Stop_line, dEp_acc, full_p)
                    new_q = ti.select(Stop_line, dEq_acc, full_q)
                    inc_norm = ti.sqrt(
                        (new_p - dEp) * (new_p - dEp) + (new_q - dEq) * (new_q - dEq)
                    )
                    dEp = new_p
                    dEq = new_q

                    # Increment stop only on a step not larger than its predecessor (see docstring).
                    small_inc = (inc_norm < tol_inc) and (inc_norm <= inc_prev)
                    inc_prev = inc_norm

        searched = 0
        # An iteration that ends on a wrong root has not found the state of the step.
        wrong_root = False
        if converged and do_plastic:
            wrong_root = self._is_inadmissible(
                p_cur, q_cur, sb_cur, f_cur, dEq, d_eps_M, tol_inc, gp
            )
        if ti.static(self._has_equilibrium_search):
            if do_plastic and (wrong_root or not converged) and max_iter >= 0:
                p_s, q_s, dEp_s, dEq_s, x_s, f_s, sb_s, found = self._first_equilibrium(
                    p_tr, q_tr, Sij_tr, normal, chi_eff, inp, gp
                )
                if found > 0:
                    searched = found
                    converged = True
                    p_cur, q_cur, f_cur, sb_cur = p_s, q_s, f_s, sb_s
                    dEp, dEq, d_eps_M = dEp_s, dEq_s, x_s
                    peeq_cur = peeq0 + x_s
                    edot_M = x_s / dt
                    wrong_root = self._is_inadmissible(
                        p_cur, q_cur, sb_cur, f_cur, dEq, d_eps_M, tol_inc, gp
                    )
                elif not wrong_root:
                    closure_failed = found == 0

        if (not converged) and do_plastic:
            ti.atomic_max(self.simulation_failed_flag[None], 1)
            converged_flag = 0
            failure = FAILURE_ITERATIONS
            if closure_failed:
                failure = FAILURE_WORK_CLOSURE
            if ti.static(not self._has_equilibrium_search):
                if search:
                    failure = FAILURE_STEEP_SOFTENING

        if failed_in:
            # frozen point: raise the failure flag, keep state, no plastic flow.
            ti.atomic_max(self.simulation_failed_flag[None], 1)

        above_ff = do_plastic and (f_cur > ff_cap)
        if converged_flag == 1 and (wrong_root or above_ff):
            # Above ff, f* passes 1/q1, where the surface has shrunk to a point and grows again:
            # the stress is not that of the porosity ff that would be returned. No tolerance
            # applies: where ff is close to fc, f* is so steep that a round-off of f moves Phi.
            # Neither case raises the failure flag; the caller cuts the increment.
            converged_flag = 0
            failure = FAILURE_INADMISSIBLE
            if above_ff:
                failure = FAILURE_POROSITY_ABOVE_FF
        if (not has_strength) and (not failed_in):
            # A matrix without strength (at melt) has no yield surface: the trial is no solution.
            ti.atomic_max(self.simulation_failed_flag[None], 1)
            converged_flag = 0
            failure = FAILURE_NO_STRENGTH

        if ti.static(self._limit_surface):
            # The porosity of a coalesced point is held, also where it started above the limit.
            if on_limit:
                f_cur = f0
        # Admissible porosity band [0, ff]: an accepted step changes only a porosity within
        # tol_inc below 0; a point that started above ff is held to it.
        f_cur = ti.min(ti.max(f_cur, zero), ff_cap)

        # Radial return: rescale the trial deviator so VM(s) = q_cur exactly.
        dev_scale = ti.select(q_tr > tiny, q_cur / q_tr, one)
        # Spall closure on the same mean stress as the split below (p_cur = p_tr when elastic).
        ws = self._pf_deviatoric_weight(ws, wt, p_cur)
        Sij_phys = Sij_tr * dev_scale * ws

        # Hydrostatic tension/compression split for the PF tensile degradation.
        Ht_h = ti.select(p_cur >= zero, one, zero)
        Hp_h = one - Ht_h
        p_phys = (wt * Ht_h + Hp_h) * p_cur

        stress_final = Sij_phys + p_phys * eye
        # Own name: ``_`` holds a scalar here; a vector stored into a scalar local aborts
        # the Linux Taichi compile in isolation (see lesson L494).
        VM_final, _n_final = self._vm_and_normal(Sij_phys)

        # Elastic/frozen step without PF: return the trial verbatim; a deviator/hydrostatic
        # round-trip reassociates FP ops and perturbs it at ~1e-15.
        has_pf = ti.static(self.has_asb or self.has_spall)
        if not do_plastic:
            if ti.static(not has_pf):
                stress_final = Trial
                VM_final = q_tr
            else:
                stress_final = ws * Sij_tr + (wt * Ht_h + Hp_h) * p_tr * eye
                VM_final = q_tr * ws

        # Plastic strain increment: volumetric dEp/3 I + deviatoric dEq n.
        plastic_strain_inc = (third * dEp) * eye + dEq * normal

        # Adiabatic heating T += chi Wp / ((1 - f0) rho c_p), Wp = p dEp + q dEq: the macroscopic
        # work (1 - f0) sigma_bar d eps_M over the porous point's heat capacity (1 - f0) rho c_p,
        # i.e. the matrix work over the dense matrix's rho c_p. Compiled out without thermal.
        El_Temp_out = El_Temp
        if ti.static(self._has_thermal):
            Wp_inc = p_cur * dEp + q_cur * dEq
            El_Temp_out = El_Temp + self._adiabatic_heating(Wp_inc, f0, gp)

        out = self._make_output_default()
        out.stress = stress_final
        out.peeq = peeq_cur
        out.f = f_cur
        out.edot = edot_M
        out.El_Temp = El_Temp_out
        out.VM = VM_final
        out.p = p_cur
        # Flow stress of the returned state (input to the app's sigma_bar + p nucleation detector).
        out.sigbar = sb_cur
        out.fstar = self._eval_fstar(self._surface_porosity(f_cur, gp), gp)
        out.dEp = dEp
        out.dEq = dEq
        out.plastic_strain_inc = plastic_strain_inc
        out.converged = converged_flag
        out.failure = failure
        out.search = searched
        if ti.static(self.stress_nucleation):
            out.chi = ti.max(chi_eff, sb_cur + p_cur)
        if ti.static(self._limit_surface):
            # dEp = dEq = 0 in an elastic step.
            out.coalesced_strain = inp.coalesced_strain
            if on_limit:
                out.coalesced_strain += ti.sqrt(dEq * dEq + two * third * third * dEp * dEp)
        return out

    @ti.func
    def _Rate_Tangent_impl(self, inp: ti.template(), gp: ti.template()):
        r"""Peirce-Needleman theta-method rate-tangent integrator (single linear solve for dlambda).

        ``dEp = dlambda n_p``, ``dEq = dlambda n_q`` with ``n_p = dPhi/dp``, ``n_q = dPhi/dq``;
        ``p = p_tr - K dEp``, ``q = q_tr - 3 mu dEq``. Linearizing Phi = 0 about the trial
        state gives ``dlambda = Phi_tr / H``, ``H = K n_p^2 + 3 mu n_q^2 + theta (hardening +
        porosity-softening channels)``. theta = 0 is forward Euler, theta = 1 the
        implicit-rate limit. The matrix state then advances explicitly, ``d eps_M`` being the
        plastic work over ``(1 - f0) sigma_bar(eps_M0)``. For 0 < theta < 1 a Picard (or
        ``newton_sbar``) corrector follows.

        With stress nucleation on, the step adds ``B max(u_{n+1} - chi_eff, 0)`` with
        ``u_{n+1} = sigma_bar_{n+1} + p_{n+1}`` the end-of-step driver, ``chi_eff`` the running
        maximum before the step and ``B`` at the trial state ``(sigma_bar_n, p_tr)`` (at the
        iterate on the Picard path). The nucleation channel of ``H`` uses the same active set:
        it is on when the end state of the step taken with it on lies above ``chi_eff``.
        """
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        third = one / three
        zero = ti.cast(0.0, self.float_ti)
        q1 = gp.q1
        tiny = ti.cast(1e-300, self.float_ti)
        fstar_fail = gp.fstar_fail
        ff_cap = gp.ff

        stress = inp.stress
        peeq0 = inp.peeq  # matrix equivalent plastic strain eps_M0 (start of step)
        f0 = inp.f
        El_Temp = inp.El_Temp
        dt = inp.dt
        d_s = inp.d_s
        d_t = inp.d_t
        yield_scale = inp.yield_scale
        isnuc = inp.isnuc
        # Clamp theta to [0, 1] to keep the forward gradient a convex blend.
        theta = ti.max(zero, ti.min(one, ti.cast(inp.theta, self.float_ti)))
        tol_res = ti.cast(inp.tol_res, self.float_ti)

        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        ws, wt = self._pf_degradation_pair(d_s, d_t)

        Stiffness = self._elastic_Lmat(gp)
        K_bulk, mu = self._elastic_bulk_shear(gp)

        Trial, Sij_tr, q_tr, normal = self._elastic_predictor(Stiffness, stress, inp.D, dt)
        p_tr = third * (Trial[0] + Trial[1] + Trial[2])
        p_n = third * (stress[0] + stress[1] + stress[2])

        # sigma_bar lagged at eps_M0; rate factor unknown until d eps_M is.
        sigbar0, dsigbar0 = self._matrix_flow_stress(peeq0, zero, El_Temp, yield_scale, gp)
        chi_eff = zero
        if ti.static(self.stress_nucleation):
            chi_eff = self._stress_nuc_threshold(inp.chi_n, sigbar0, p_n)
        fst_tr = self._eval_fstar(f0, gp)
        Phi_tr = self._eval_phi(q_tr, p_tr, sigbar0, f0, gp)

        # Coalescence freeze: once f* reaches the failure band, rates are frozen and the flag raised.
        failed_in = fst_tr >= fstar_fail
        do_plastic = (Phi_tr > tol_res) and (not failed_in)

        one_m_f = one - f0
        denom_w = one_m_f * sigbar0 + tiny

        # Flow normal components in (p, q) space at the trial state.
        dpdq_tr, dpdp_tr, dpdsb_tr, _dpdf_tr = self._eval_dphi(q_tr, p_tr, sigbar0, f0, gp)
        n_p = dpdp_tr  # dPhi/dp (hydrostatic; sinh(arg) -> 0 in pure shear)
        n_q = dpdq_tr  # dPhi/dq (deviatoric, colinear with N)

        fst0 = self._eval_fstar(f0, gp)
        dfst_df0 = self._eval_dfstar(f0, gp)
        _aqf, cosh_arg0, _sinh_arg0 = self._gtn_cosh_sinh_arg_gp(p_tr, sigbar0, gp)
        dPhi_dfst = two * q1 * cosh_arg0 - two * q1 * q1 * fst0

        A_val, _dA = self._eval_nuc_strain(peeq0, gp, inp.f_N_strain)
        B_val, _dB = self._eval_nuc_stress(sigbar0, p_tr, isnuc, gp, inp.f_N_stress)

        # d eps_M per dlambda (work equivalence, first order): (p_tr n_p + q_tr n_q)/((1-f) sigma_bar).
        deM_per_dlam = (p_tr * n_p + q_tr * n_q) / denom_w

        B_tr = B_val
        if ti.static(self.stress_nucleation):
            B_val, _nuc_on = self._rate_tangent_nuc_channel(
                B_val,
                Phi_tr,
                n_p,
                n_q,
                p_tr,
                q_tr,
                denom_w,
                deM_per_dlam,
                dsigbar0,
                one_m_f,
                A_val,
                dpdsb_tr,
                dPhi_dfst,
                dfst_df0,
                theta,
                chi_eff,
                peeq0,
                dt,
                El_Temp,
                yield_scale,
                gp,
            )

        # df per dlambda; stress nucleation uses d(sigma_bar + p): B (dsigbar0 deM/dlam - K n_p).
        df_per_dlam = (
            one_m_f * n_p + A_val * deM_per_dlam + B_val * (dsigbar0 * deM_per_dlam - K_bulk * n_p)
        )

        # H = -dPhi/d dlambda. Elastic channel K n_p^2 + 3 mu n_q^2 always on; theta weights the
        # hardening (-dPhi/dsigma_bar h deM/dlam, stiffens) and porosity-softening channels.
        H_elastic = K_bulk * n_p * n_p + three * mu * n_q * n_q
        H_harden = -dpdsb_tr * dsigbar0 * deM_per_dlam
        H_soften = -dPhi_dfst * dfst_df0 * df_per_dlam
        H = H_elastic + theta * (H_harden + H_soften)
        # Guard degenerate H ~ 0; non-positive H signals an ill-posed post-coalescence state.
        H_safe = ti.select(tiny < H, H, tiny)

        d_lam = zero
        if do_plastic:
            d_lam = ti.max(zero, Phi_tr / H_safe)

        # Blended-theta Picard (0 < theta < 1): re-evaluate Phi and H at the state from the
        # current dlambda until |Phi| <= tol_res. Flow direction stays at the trial normals, so the
        # converged state is theta-independent; theta only affects convergence rate.
        # theta = 0 and theta = 1 keep the one-shot result.
        max_iter = inp.max_iter
        is_blended = (theta > zero) and (theta < one)
        # Declared at kernel-body scope: Taichi if-block locals are not visible below.
        deM_conv = zero
        peeq_conv = peeq0
        f_conv = f0
        edot_conv = zero
        phi_cur = Phi_tr
        it_count = 0
        # Set where a corrector ends above tol_res; the update then reports converged = 0.
        corrector_failed = False
        # Under newton_sbar the sigma_bar-Newton below is the corrector, so Picard is compiled out.
        if do_plastic and is_blended and ti.static(self.rate_tangent_corrector == "picard"):
            # Seed with the one-shot predictor; Phi and H are refreshed at each new dlambda.
            phi_cur = Phi_tr
            H_iter = H_safe  # theta-weighted denominator at the predictor
            # Iteration cap guarantees termination.
            while (ti.abs(phi_cur) > tol_res) and (it_count < max_iter):
                it_count += 1
                # dlambda stays non-negative.
                d_lam = ti.max(zero, d_lam + phi_cur / H_iter)
                dEp_i = d_lam * n_p
                dEq_i = d_lam * n_q
                p_i = p_tr - K_bulk * dEp_i
                q_i = q_tr - three * mu * dEq_i
                deM_i = (p_i * dEp_i + q_i * dEq_i) / denom_w
                peeq_i = peeq0 + deM_i
                # sigma_bar at the updated eps_M (rate factor from the current edot on do_rate=1).
                edot_i = deM_i / dt
                sigbar_i, dsigbar_i = self._matrix_flow_stress(
                    peeq_i, edot_i, El_Temp, yield_scale, gp
                )
                # Stress nucleation is driven by the total d(sigma_bar + p) over the step.
                dfg_i = self.void_growth.void_growth(f0, dEp_i, Sij_tr, q_i, dEq_i * normal)
                A_i, _dA_i = self._eval_nuc_strain(peeq_i, gp, inp.f_N_strain)
                B_i, _dB_i = self._eval_nuc_stress(sigbar_i, p_i, isnuc, gp, inp.f_N_stress)
                f_i = f0 + dfg_i + A_i * deM_i + B_i * ((sigbar_i - sigbar0) + (p_i - p_n))
                if ti.static(self.stress_nucleation):
                    d_load_i = sigbar_i + p_i - chi_eff
                    f_i = f0 + dfg_i + A_i * deM_i + B_i * ti.max(d_load_i, zero)
                    # The H channel follows the cut at the iterate.
                    B_i = ti.select(d_load_i > zero, B_i, zero)
                # Carry the converged matrix state so the output closure matches the Phi = 0 basis.
                deM_conv = deM_i
                peeq_conv = peeq_i
                f_conv = f_i
                edot_conv = edot_i
                phi_cur = self._eval_phi(q_i, p_i, sigbar_i, f_i, gp)
                dq_i2, dp_i2, dsb_i2, _df_i2 = self._eval_dphi(q_i, p_i, sigbar_i, f_i, gp)
                n_p_i = dp_i2
                n_q_i = dq_i2
                one_m_f_i = one - f_i
                denom_w_i = one_m_f_i * sigbar_i + tiny
                deM_per_i = (p_i * n_p_i + q_i * n_q_i) / denom_w_i
                df_per_i = (
                    one_m_f_i * n_p_i
                    + A_i * deM_per_i
                    + B_i * (dsigbar_i * deM_per_i - K_bulk * n_p_i)
                )
                fst_i = self._eval_fstar(f_i, gp)
                dfst_df_i = self._eval_dfstar(f_i, gp)
                _aqf_i, cosh_i, _sinh_i = self._gtn_cosh_sinh_arg_gp(p_i, sigbar_i, gp)
                dPhi_dfst_i = two * q1 * cosh_i - two * q1 * q1 * fst_i
                H_el_i = K_bulk * n_p_i * n_p_i + three * mu * n_q_i * n_q_i
                H_h_i = -dsb_i2 * dsigbar_i * deM_per_i
                H_s_i = -dPhi_dfst_i * dfst_df_i * df_per_i
                H_i = H_el_i + theta * (H_h_i + H_s_i)
                H_iter = ti.select(H_i > tiny, H_i, tiny)
            # Non-convergence is a numerical failure; worst_phi is an atomic max, other diagnostics last-writer.
            if ti.abs(phi_cur) > tol_res:
                corrector_failed = True
                ti.atomic_max(self.rate_tangent_nonconv_flag[None], 1)
                ti.atomic_max(
                    self.rate_tangent_worst_phi[None],
                    ti.cast(ti.abs(phi_cur), ti.f64),
                )
                self.rate_tangent_nonconv_theta[None] = ti.cast(theta, ti.f64)
                self.rate_tangent_nonconv_iters[None] = it_count
                # Record the tol actually checked (inp.tol_res may override the default).
                self.rate_tangent_nonconv_tol[None] = ti.cast(tol_res, ti.f64)

        dEp = d_lam * n_p
        dEq = d_lam * n_q
        p_cur = p_tr - K_bulk * dEp
        q_cur = q_tr - three * mu * dEq

        d_eps_M = (p_cur * dEp + q_cur * dEq) / denom_w
        edot_M = d_eps_M / dt
        peeq_cur = peeq0 + d_eps_M

        # df: void growth + strain nucleation (+ stress nucleation above the running maximum).
        sigbar_cur, _dsbc = self._matrix_flow_stress(peeq_cur, edot_M, El_Temp, yield_scale, gp)
        d_f_growth = self.void_growth.void_growth(f0, dEp, Sij_tr, q_cur, dEq * normal)
        d_f = d_f_growth + A_val * d_eps_M + B_val * ((sigbar_cur - sigbar0) + (p_cur - p_n))
        if ti.static(self.stress_nucleation):
            d_load = sigbar_cur + p_cur - chi_eff
            d_f = d_f_growth + A_val * d_eps_M + B_tr * ti.max(d_load, zero)
        f_cur = f0 + d_f

        # newton_sbar corrector (after the reference Fortran PHICHK): hold (q, p, f) at the predictor
        # and Newton-solve Phi = 0 for eps_M via dPhi/deps_M = dPhi/dsigma_bar dsigma_bar/deps_M, with
        # step cap |d sigma_bar| <= step_cap sigma_bar. theta-independent. On do_rate=1 the derivative
        # omits the rate coupling (approximate Jacobian, still converges).
        if ti.static(self.rate_tangent_corrector == "newton_sbar"):
            if do_plastic:
                sbar_cap = ti.cast(self._sbar_step_cap, self.float_ti)
                eps_M_it = peeq_cur  # seed at the predictor eps_M
                sb_it, dsb_it = self._matrix_flow_stress(eps_M_it, edot_M, El_Temp, yield_scale, gp)
                phi_sb = self._eval_phi(q_cur, p_cur, sb_it, f_cur, gp)
                it_sb = 0
                while (ti.abs(phi_sb) > tol_res) and (it_sb < max_iter):
                    it_sb += 1
                    _dq_s, _dp_s, dpdsb_s, _df_s = self._eval_dphi(q_cur, p_cur, sb_it, f_cur, gp)
                    # Guard a perfectly plastic matrix (dsigma_bar/deps_M = 0).
                    dphi_deps = dpdsb_s * dsb_it
                    dphi_safe = ti.select(ti.abs(dphi_deps) > tiny, dphi_deps, tiny)
                    d_eps = -phi_sb / dphi_safe
                    dsbar = dsb_it * d_eps
                    cap = sbar_cap * ti.abs(sb_it)
                    d_eps = ti.select(
                        ti.abs(dsbar) > cap,
                        d_eps * cap / (ti.abs(dsbar) + tiny),
                        d_eps,
                    )
                    # eps_M is non-decreasing; floor at the start-of-step value.
                    eps_M_it = ti.max(peeq0, eps_M_it + d_eps)
                    edot_it = (eps_M_it - peeq0) / dt
                    sb_it, dsb_it = self._matrix_flow_stress(
                        eps_M_it, edot_it, El_Temp, yield_scale, gp
                    )
                    phi_sb = self._eval_phi(q_cur, p_cur, sb_it, f_cur, gp)
                deM_conv = eps_M_it - peeq0
                peeq_conv = eps_M_it
                edot_conv = (eps_M_it - peeq0) / dt
                f_conv = f_cur
                phi_cur = phi_sb
                it_count = it_sb
                # Non-convergence: same numerical-failure contract as the Picard path.
                if ti.abs(phi_sb) > tol_res:
                    corrector_failed = True
                    ti.atomic_max(self.rate_tangent_nonconv_flag[None], 1)
                    ti.atomic_max(
                        self.rate_tangent_worst_phi[None],
                        ti.cast(ti.abs(phi_sb), ti.f64),
                    )
                    self.rate_tangent_nonconv_theta[None] = ti.cast(theta, ti.f64)
                    self.rate_tangent_nonconv_iters[None] = it_sb
                    self.rate_tangent_nonconv_tol[None] = ti.cast(tol_res, ti.f64)

        # Only when an inner corrector iterated (it_count > 0): commit its converged matrix state,
        # since the lagged sigma_bar(peeq0) closure would reopen a residual. One-shot paths unchanged.
        if do_plastic and (it_count > 0):
            d_eps_M = deM_conv
            peeq_cur = peeq_conv
            f_cur = f_conv
            edot_M = edot_conv

        # Elastic/frozen branch: hold the start state.
        if not do_plastic:
            p_cur = p_tr
            q_cur = q_tr
            f_cur = f0
            peeq_cur = peeq0
            edot_M = zero

        if failed_in:
            ti.atomic_max(self.simulation_failed_flag[None], 1)

        # The explicit porosity update overshoots below 0 when the compaction (1 - f0) dEp of one
        # increment exceeds f0; the increment is rejected below so the caller cuts it. f within
        # tol_inc below 0 is full compaction and is taken as 0, as on the Implicit map.
        f_floor = -ti.cast(inp.tol_inc, self.float_ti)
        f_inadmissible = do_plastic and (f_cur < f_floor)

        # Admissible porosity band [0, ff]: the coalescence cap, and f = 0 within tol_inc.
        f_cur = ti.min(ti.max(f_cur, zero), ff_cap)

        # Radial return: rescale the trial deviator so VM(s) = q_cur exactly.
        dev_scale = ti.select(q_tr > tiny, q_cur / q_tr, one)
        # Spall closure on the same mean stress as the split below (p_cur = p_tr when elastic).
        ws = self._pf_deviatoric_weight(ws, wt, p_cur)
        Sij_phys = Sij_tr * dev_scale * ws

        # Hydrostatic tension/compression split for PF tensile degradation.
        Ht_h = ti.select(p_cur >= zero, one, zero)
        Hp_h = one - Ht_h
        p_phys = (wt * Ht_h + Hp_h) * p_cur

        stress_final = Sij_phys + p_phys * eye
        VM_final, _n_final = self._vm_and_normal(Sij_phys)

        # Elastic/frozen step without PF: return the trial verbatim (bitwise passthrough).
        has_pf = ti.static(self.has_asb or self.has_spall)
        if not do_plastic:
            if ti.static(not has_pf):
                stress_final = Trial
                VM_final = q_tr
            else:
                stress_final = ws * Sij_tr + (wt * Ht_h + Hp_h) * p_tr * eye
                VM_final = q_tr * ws

        # Plastic strain increment: volumetric dEp/3 I + deviatoric dEq n.
        plastic_strain_inc = (third * dEp) * eye + dEq * normal

        # Defensive: H_elastic = K n_p^2 + 3 mu n_q^2 > 0 at any yielding state, so H <= tiny
        # needs a vanishing flow normal; flagged as failure rather than a wrong step.
        converged_flag = 1
        failure = FAILURE_NONE
        if do_plastic and (tiny >= H):
            ti.atomic_max(self.simulation_failed_flag[None], 1)
            converged_flag = 0
            failure = FAILURE_NO_MULTIPLIER
        # Negative-porosity overshoot: rejected without a failure flag (a smaller step is admissible).
        if f_inadmissible:
            converged_flag = 0
            failure = FAILURE_INADMISSIBLE
        # A corrector above tol_res is reported through rate_tangent_nonconv_flag only, so the
        # flag keeps meaning coalescence; converged = 0 lets the caller reject the step.
        if corrector_failed:
            converged_flag = 0
            failure = FAILURE_ITERATIONS

        # Adiabatic heating every step (non-EOS form): T += chi Wp / ((1 - f0) rho c_p), with
        # Wp = p dEp + q dEq the macroscopic work and (1 - f0) rho c_p the porous heat capacity;
        # its softening acts on the next step. Compiled out without a thermal model.
        El_Temp_out = El_Temp
        if ti.static(self._has_thermal):
            Wp_inc = p_cur * dEp + q_cur * dEq
            El_Temp_out = El_Temp + self._adiabatic_heating(Wp_inc, f0, gp)

        # sigma_bar at the committed state (input to the app's sigma_bar + p nucleation detector).
        sigbar_out, _ = self._matrix_flow_stress(peeq_cur, edot_M, El_Temp, yield_scale, gp)

        out = self._make_output_default()
        out.stress = stress_final
        out.peeq = peeq_cur
        out.f = f_cur
        out.edot = edot_M
        out.El_Temp = El_Temp_out
        out.VM = VM_final
        out.p = p_cur
        out.sigbar = sigbar_out
        out.fstar = self._eval_fstar(f_cur, gp)
        out.dEp = dEp
        out.dEq = dEq
        out.plastic_strain_inc = plastic_strain_inc
        out.theta = theta
        out.converged = converged_flag
        out.failure = failure
        if ti.static(self.stress_nucleation):
            out.chi = ti.max(chi_eff, sigbar_out + p_cur)
        return out

    # Deprecated tuple-returning wrappers; use ``Stress_Update`` with a GTNInput struct.

    # Each tangent has a param-routed ``_get_Cep_*_impl(..., gp, f_N_strain, f_N_stress)`` plus
    # ``get_Cep_*`` (scalar params) and ``get_Cep_*_elem`` (palette + per-GP f_N), so the tangent
    # differentiates the same per-element step the integrator ran.

    @ti.func
    def get_Cep_implicit(
        self,
        D,
        stress_n,
        peeq_n,
        f_n,
        T_n,
        dt,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
        symmetrize: ti.template() = True,
        isnuc: ti.i32 = 1,
        chi_n=CHI_UNSET,
        coalesced_strain=0.0,
    ):
        """Implicit algorithmic tangent with construction-time scalar parameters."""
        gp = self._gtn_params_scalar()
        if ti.static(self._limit_surface):
            gp.strength = self._remaining_strength(coalesced_strain)
        return self._get_Cep_implicit_impl(
            D,
            stress_n,
            peeq_n,
            f_n,
            T_n,
            dt,
            gp,
            ti.cast(0.0, self.float_ti),
            ti.cast(0.0, self.float_ti),
            d_s,
            d_t,
            yield_scale,
            symmetrize,
            isnuc,
            chi_n,
        )

    @ti.func
    def get_Cep_implicit_elem(
        self,
        D,
        stress_n,
        peeq_n,
        f_n,
        T_n,
        dt,
        elem,
        f_N_strain=0.0,
        f_N_stress=0.0,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
        symmetrize: ti.template() = True,
        isnuc: ti.i32 = 1,
        chi_n=CHI_UNSET,
        coalesced_strain=0.0,
    ):
        """Element-aware Implicit algorithmic tangent (palette gather + per-GP ``f_N``)."""
        gp = self._gtn_params_elem(elem)
        if ti.static(self._limit_surface):
            gp.strength = self._remaining_strength(coalesced_strain)
        return self._get_Cep_implicit_impl(
            D,
            stress_n,
            peeq_n,
            f_n,
            T_n,
            dt,
            gp,
            f_N_strain,
            f_N_stress,
            d_s,
            d_t,
            yield_scale,
            symmetrize,
            isnuc,
            chi_n,
        )

    @ti.func
    def _implicit_jacobian(
        self,
        dEp,
        dEq,
        f,
        edot_M,
        p_tr,
        q_tr,
        p_n,
        sigbar_tr,
        peeq_n,
        f_n,
        T_n,
        dt,
        yield_scale,
        isnuc,
        chi_n,
        gp: ti.template(),
        f_N_strain,
        f_N_stress,
        slope_share=1.0,
    ):
        """Exact derivatives of the Aravas residual ``(R1, R2)`` at ``(dEp, dEq)``.

        ``R1 = dEp dPhi/dq - dEq dPhi/dp``, ``R2 = Phi`` with ``p = p_tr - K dEp``,
        ``q = q_tr - 3 mu dEq``, porosity ``f`` and sigma_bar at the end of the step:
        ``sigma_bar(peeq_n + d eps_M, edot_M)`` with ``edot_M = d eps_M / dt``, where
        ``d eps_M`` solves ``(1 - f_n) d eps_M sigma_bar = p dEp + q dEq`` (see
        :meth:`_work_closure`); that third equation is eliminated into a rank-one term on the
        derivatives, which holds the slopes in strain and in rate. A state with negative plastic
        work has the strength of the step start and slope 0, as in the closure; at zero work the
        slope is that of the positive side. The local Newton and the consistent tangent both use
        these derivatives, so the tangent differentiates the system the return solves. The
        nucleation intensity ``A`` is constant in the step (taken at ``peeq_n``). ``p_n`` is the
        start-of-step mean stress; it acts only through the stress-nucleation threshold
        ``max(chi_n, sigbar_tr + p_n)`` (``sigbar_tr`` the zero-rate sigma_bar at ``peeq_n``)
        when the second argument is the larger, and only where the increment is not cut.
        Where coalesced points flow on the limit surface, ``f*`` has slope 0 at the limit porosity.
        ``slope_share`` multiplies the slope of sigma_bar: 1 for the exact derivatives, 0 for the
        safeguarded step of the local Newton.

        Returns ``(J11, J12, J21, J22, dR1/dp_tr, dR1/dq_tr, dR2/dp_tr, dR2/dq_tr,
        dR1/dchi, dR2/dchi, dchi/dp_n)`` with ``J = d(R1, R2)/d(dEp, dEq)``.
        """
        zero = ti.cast(0.0, self.float_ti)
        # End-of-step sigma_bar and beta = d sigma_bar/d(d eps_M), its slope in strain and rate.
        edot_c = ti.max(edot_M, zero)
        deM = edot_c * dt
        sb, h = self._matrix_flow_stress(peeq_n + deM, edot_c, T_n, yield_scale, gp)
        beta = h + self._matrix_rate_deriv(peeq_n + deM, edot_c, T_n, yield_scale, gp) / dt
        beta = ti.select(edot_M >= zero, beta, zero)
        return self._implicit_jacobian_at(
            dEp,
            dEq,
            f,
            deM,
            sb,
            beta,
            p_tr,
            q_tr,
            p_n,
            sigbar_tr,
            peeq_n,
            f_n,
            isnuc,
            chi_n,
            gp,
            f_N_strain,
            f_N_stress,
            slope_share,
        )

    @ti.func
    def _implicit_jacobian_at(
        self,
        dEp,
        dEq,
        f,
        deM_state,
        sb,
        slope,
        p_tr,
        q_tr,
        p_n,
        sigbar_tr,
        peeq_n,
        f_n,
        isnuc,
        chi_n,
        gp: ti.template(),
        f_N_strain,
        f_N_stress,
        slope_share=1.0,
    ):
        """:meth:`_implicit_jacobian` for a state whose matrix strain increment, flow stress and
        slope of the flow stress (:meth:`_work_closure`) are known."""
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        q1 = gp.q1
        c1p5 = three * half
        tiny = ti.cast(1e-300, self.float_ti)
        K_bulk, mu = self._elastic_bulk_shear(gp)

        # Undegraded invariants: the GTN surface lives in undegraded stress space.
        p = p_tr - K_bulk * dEp
        q = q_tr - three * mu * dEq

        deM = ti.max(deM_state, zero)
        beta = ti.cast(slope_share, self.float_ti) * slope
        sb2 = sb * sb

        f_y = self._surface_porosity(f, gp)
        dfst_df = self._surface_dfstar(f, gp)
        if ti.static(self._limit_surface):
            if self._starts_on_limit_surface(f_n, gp):
                # Held at the limit, as in _implicit_state; f is the stored value, which can lie
                # a round-off below it.
                f_y = self._limit_porosity(gp)
                dfst_df = zero
        fst = self._eval_fstar(f_y, gp)

        A_val, _dA = self._eval_nuc_strain(peeq_n, gp, f_N_strain)

        dpdq, dpdp, dpdsb, _dpdf = self._eval_dphi(q, p, sb, f_y, gp)
        arg, cosh_arg, sinh_arg = self._gtn_cosh_sinh_arg_gp(p, sb, gp)
        darg_dp = c1p5 * gp.q2 / sb
        a_qq = two / sb2
        a_pp = two * q1 * fst * cosh_arg * (darg_dp * darg_dp)
        a_pf = two * q1 * sinh_arg * darg_dp
        a_qf = zero
        dPhi_dfst = two * q1 * cosh_arg - two * q1 * q1 * fst

        one_m_f = one - f_n
        denom_w = one_m_f * sb + tiny
        dp_dEp = -K_bulk
        dq_dEq = -three * mu

        # First the derivatives at fixed sigma_bar; the rank-one term below adds its change.
        ddeM_dEp = (p + dEp * dp_dEp) / denom_w
        ddeM_dEq = (q + dEq * dq_dEq) / denom_w
        # Stress nucleation B(u) max(u - chi_eff, 0), u = sigma_bar + p, with slope bd in u.
        bd = zero
        chi_eff = zero
        if ti.static(self.stress_nucleation):
            chi_eff = self._stress_nuc_threshold(chi_n, sigbar_tr, p_n)
            _df_nuc, bd = self._stress_nuc_increment(sb, p, chi_eff, isnuc, gp, f_N_stress)
        df_dEp = one_m_f + A_val * ddeM_dEp + bd * dp_dEp
        df_dEq = A_val * ddeM_dEq
        dfst_dEp = dfst_df * df_dEp
        dfst_dEq = dfst_df * df_dEq

        d_dpdq_dEp = a_qf * dfst_dEp
        d_dpdp_dEp = a_pp * dp_dEp + a_pf * dfst_dEp
        J11 = dpdq + dEp * d_dpdq_dEp - dEq * d_dpdp_dEp
        d_dpdq_dEq = a_qq * dq_dEq + a_qf * dfst_dEq
        d_dpdp_dEq = a_pf * dfst_dEq
        J12 = -dpdp + dEp * d_dpdq_dEq - dEq * d_dpdp_dEq
        J21 = dpdp * dp_dEp + dPhi_dfst * dfst_dEp
        J22 = dpdq * dq_dEq + dPhi_dfst * dfst_dEq

        # dR/d(p_tr, q_tr) at fixed (dEp, dEq) and sigma_bar: via d eps_M and u.
        ddeM_dptr = dEp / denom_w
        ddeM_dqtr = dEq / denom_w
        df_dptr = A_val * ddeM_dptr + bd
        df_dqtr = A_val * ddeM_dqtr
        dfst_dptr = dfst_df * df_dptr
        dfst_dqtr = dfst_df * df_dqtr

        dR1_dptr = dEp * (a_qf * dfst_dptr) - dEq * (a_pp + a_pf * dfst_dptr)
        dR1_dqtr = dEp * (a_qq + a_qf * dfst_dqtr) - dEq * (a_pf * dfst_dqtr)
        dR2_dptr = dpdp + dPhi_dfst * dfst_dptr
        dR2_dqtr = dpdq + dPhi_dfst * dfst_dqtr

        # sigma_bar depends on the unknowns through d eps_M = W/((1 - f_n) sigma_bar). Eliminated:
        # dsigma_bar/dx = gamma d deM/dx at fixed sigma_bar, gamma = beta sb/(sb + beta deM);
        # a rank-1 term on J and the trial coupling. sb + beta deM is the slope of the matrix work
        # x sigma_bar(x): negative for a state behind the maximum of that work.
        gamma = beta * sb / (sb + beta * deM + tiny)
        # dR_i/dsigma_bar at fixed (dE, trial): via deM (-deM/sb), u and Phi's explicit sigma_bar.
        dfst_dsb = dfst_df * (-A_val * deM / sb + bd)
        ddpdq_dsb = -two * dpdq / sb
        ddpdp_dsb = -(two * q1 * fst * darg_dp / sb) * (arg * cosh_arg + sinh_arg) + a_pf * dfst_dsb
        dR1_dsb = dEp * ddpdq_dsb - dEq * ddpdp_dsb
        dR2_dsb = dpdsb + dPhi_dfst * dfst_dsb
        J11 = J11 + dR1_dsb * gamma * ddeM_dEp
        J12 = J12 + dR1_dsb * gamma * ddeM_dEq
        J21 = J21 + dR2_dsb * gamma * ddeM_dEp
        J22 = J22 + dR2_dsb * gamma * ddeM_dEq
        dR1_dptr = dR1_dptr + dR1_dsb * gamma * ddeM_dptr
        dR1_dqtr = dR1_dqtr + dR1_dsb * gamma * ddeM_dqtr
        dR2_dptr = dR2_dptr + dR2_dsb * gamma * ddeM_dptr
        dR2_dqtr = dR2_dqtr + dR2_dsb * gamma * ddeM_dqtr

        # Start-of-step mean stress: it enters only through the stress-nucleation threshold
        # chi_eff = max(chi_n, sigma_bar_n + p_n), with d f/d chi_eff = -B on the active side.
        dR1_dchi = zero
        dR2_dchi = zero
        dchi_dpn = zero
        if ti.static(self.stress_nucleation):
            B_end, _dB_end = self._eval_nuc_stress(sb, p, isnuc, gp, f_N_stress)
            dfst_dchi = -dfst_df * ti.select(sb + p - chi_eff > zero, B_end, zero)
            dR1_dchi = -dEq * (a_pf * dfst_dchi)
            dR2_dchi = dPhi_dfst * dfst_dchi
            dchi_dpn = ti.select(sigbar_tr + p_n > chi_n, one, zero)
        return (
            J11,
            J12,
            J21,
            J22,
            dR1_dptr,
            dR1_dqtr,
            dR2_dptr,
            dR2_dqtr,
            dR1_dchi,
            dR2_dchi,
            dchi_dpn,
        )

    @ti.func
    def _implicit_return_sensitivities(
        self,
        dEp,
        dEq,
        f,
        edot_M,
        p_tr,
        q_tr,
        p_n,
        sigbar_tr,
        peeq_n,
        f_n,
        T_n,
        dt,
        yield_scale,
        isnuc,
        chi_n,
        gp: ti.template(),
        f_N_strain,
        f_N_stress,
    ):
        """Sensitivities of the converged Aravas return ``(p, q)`` to ``(p_tr, q_tr, p_n)``.

        Implicit-function derivative of the system the return map converges to, at the
        solution ``(dEp, dEq)`` with porosity ``f`` and matrix rate ``edot_M``, through the
        exact derivatives of :meth:`_implicit_jacobian`.

        Returns ``(dp/dp_tr, dp/dq_tr, dq/dp_tr, dq/dq_tr, dp/dp_n, dq/dp_n)``.
        """
        one = ti.cast(1.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        tiny = ti.cast(1e-300, self.float_ti)
        K_bulk, mu = self._elastic_bulk_shear(gp)
        (
            J11,
            J12,
            J21,
            J22,
            dR1_dptr,
            dR1_dqtr,
            dR2_dptr,
            dR2_dqtr,
            dR1_dchi,
            dR2_dchi,
            dchi_dpn,
        ) = self._implicit_jacobian(
            dEp,
            dEq,
            f,
            edot_M,
            p_tr,
            q_tr,
            p_n,
            sigbar_tr,
            peeq_n,
            f_n,
            T_n,
            dt,
            yield_scale,
            isnuc,
            chi_n,
            gp,
            f_N_strain,
            f_N_stress,
        )

        # Solve J . d[dEp; dEq]/dtrial = -dR/dtrial (two RHS).
        detJ = J11 * J22 - J12 * J21
        detJ_safe = ti.select(ti.abs(detJ) > tiny, detJ, tiny)
        # column = d/dp_tr, second column = d/dq_tr
        rhs1_p = -dR1_dptr
        rhs2_p = -dR2_dptr
        rhs1_q = -dR1_dqtr
        rhs2_q = -dR2_dqtr
        dEp_dptr = (J22 * rhs1_p - J12 * rhs2_p) / detJ_safe
        dEq_dptr = (-J21 * rhs1_p + J11 * rhs2_p) / detJ_safe
        dEp_dqtr = (J22 * rhs1_q - J12 * rhs2_q) / detJ_safe
        dEq_dqtr = (-J21 * rhs1_q + J11 * rhs2_q) / detJ_safe

        dp_dptr = one - K_bulk * dEp_dptr
        dp_dqtr = -K_bulk * dEp_dqtr
        dq_dptr = -three * mu * dEq_dptr
        dq_dqtr = one - three * mu * dEq_dqtr
        dEp_dchi = (-J22 * dR1_dchi + J12 * dR2_dchi) / detJ_safe
        dEq_dchi = (J21 * dR1_dchi - J11 * dR2_dchi) / detJ_safe
        dp_dpn = -K_bulk * dEp_dchi * dchi_dpn
        dq_dpn = -three * mu * dEq_dchi * dchi_dpn
        return dp_dptr, dp_dqtr, dq_dptr, dq_dqtr, dp_dpn, dq_dpn

    @ti.func
    def _get_Cep_implicit_impl(
        self,
        D,
        stress_n,
        peeq_n,
        f_n,
        T_n,
        dt,
        gp: ti.template(),
        f_N_strain,
        f_N_stress,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
        symmetrize: ti.template() = True,
        isnuc: ti.i32 = 1,
        chi_n=CHI_UNSET,
    ):
        """Consistent tangent ``d sigma_{n+1} / d eps_trial`` of the converged Aravas map.

        IFT through the inner 2x2 Jacobian ``J = d(R1,R2)/d(dEp,dEq)``:
        ``d[dEp; dEq]/d(p_tr, q_tr) = -J^-1 dR/d(p_tr, q_tr)``, then
        ``dp = [1, 0] - K d dEp``, ``dq = [0, 1] - 3 mu d dEq``, chained through the trial
        gradients and ``sigma = (q/q_tr) S_tr + p I``. J holds a rank-1 term with the slopes of
        sigma_bar in matrix strain and rate. The map is non-associated, so ``symmetrize=True``
        (default) returns ``G^-1 sym(G Cep)`` for symmetric solvers; ``False`` returns the
        exact tangent. ``isnuc`` and ``chi_n`` are the step's stress-nucleation inputs; the
        history (``stress_n``, ``chi_n``) is held fixed. With stress nucleation on, the porosity
        row carries ``bd du`` with ``du = dsigma_bar + dp`` at the end-of-step matrix state, and
        ``bd = 0`` where the increment is cut. Elastic/frozen -> C. A plastic step on the limit
        surface gets the small elastic share of :meth:`limit_surface_tangent_floor` on top.
        """
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        third = one / three
        c1p5 = three * half
        tiny = ti.cast(1e-300, self.float_ti)
        tol_res = ti.cast(self._tol_res_default, self.float_ti)

        # On the f32 lane, yield_scale (f64 annotation) and the output struct narrow f64 -> f32 by design.

        C = self._elastic_Lmat(gp)
        K_bulk, mu = self._elastic_bulk_shear(gp)
        GM = self._voigt_metric()
        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        Trial, Sij_tr, q_tr, _normal = self._elastic_predictor(C, stress_n, D, dt)
        p_tr = third * (Trial[0] + Trial[1] + Trial[2])
        # Start-of-step mean stress for the stress-nucleation dp = p - p_n.
        p_n = third * (stress_n[0] + stress_n[1] + stress_n[2])

        # The return's predictor probe: strength at the start of the step, at zero rate.
        sigbar_tr, _ = self._matrix_flow_stress(peeq_n, zero, T_n, yield_scale, gp)
        Phi_tr = self._eval_phi(q_tr, p_tr, sigbar_tr, self._surface_porosity(f_n, gp), gp)

        # A frozen coalesced point -> elastic tangent; so for a matrix without strength, whose
        # return is not converged.
        has_strength = sigbar_tr > zero
        do_plastic = has_strength and (Phi_tr > tol_res) and (not self._starts_frozen(f_n, gp))

        Cep = C

        if do_plastic:
            # Re-solve the return map for the converged state (INV-IMP-4: no second solver here).
            inp = self._make_input_pf(D, stress_n, peeq_n, f_n, T_n, dt, d_s, d_t)
            inp.yield_scale = yield_scale
            # Re-solve with the same gp and per-GP f_N so the tangent differentiates the executed step.
            inp.f_N_strain = f_N_strain
            inp.f_N_stress = f_N_stress
            inp.isnuc = isnuc
            inp.chi_n = chi_n
            out = self._Implicit_impl(inp, gp)

            dEp = out.dEp
            dEq = out.dEq
            f = out.f
            edot_M = out.edot

            dp_dptr, dp_dqtr, dq_dptr, dq_dqtr, _dp_dpn, _dq_dpn = (
                self._implicit_return_sensitivities(
                    dEp,
                    dEq,
                    f,
                    edot_M,
                    p_tr,
                    q_tr,
                    p_n,
                    sigbar_tr,
                    peeq_n,
                    f_n,
                    T_n,
                    dt,
                    yield_scale,
                    inp.isnuc,
                    chi_n,
                    gp,
                    f_N_strain,
                    f_N_stress,
                )
            )
            if out.converged != 1:
                # No state to differentiate at: the elastic stiffness, as before yield.
                dp_dptr, dp_dqtr, dq_dptr, dq_dqtr = one, zero, zero, one
                dEp = zero
                dEq = zero
            # Undegraded invariants: the GTN surface lives in undegraded stress space; PF degradation is applied once below.
            p = p_tr - K_bulk * dEp
            q = q_tr - three * mu * dEq

            # dp_tr/deps = (1/3) C^T I; dS_tr/deps = C - I (x) dp_tr/deps;
            # dq_tr/deps = (3/(2 q_tr)) (G S_tr) . dS_tr/deps.
            g_ptr = (C.transpose() @ eye) * third
            dStr = C - eye.outer_product(g_ptr)
            q_tr_safe = ti.select(q_tr > tiny, q_tr, tiny)
            GS = GM @ Sij_tr
            g_qtr = (dStr.transpose() @ GS) * (c1p5 / q_tr_safe)

            dp_deps = dp_dptr * g_ptr + dp_dqtr * g_qtr
            dq_deps = dq_dptr * g_ptr + dq_dqtr * g_qtr

            # sigma = (q/q_tr) S_tr + p I
            scale = q / q_tr_safe
            dscale_deps = (dq_deps * q_tr - q * g_qtr) / (q_tr_safe * q_tr_safe)

            Cep_exact = (
                Sij_tr.outer_product(dscale_deps) + scale * dStr + eye.outer_product(dp_deps)
            )

            # Cep = G^-1 sym(G Cep_exact); for G = diag(w), w = (1,1,1,2,2,2):
            # Cep[i,j] = (w_i M_ij + w_j M_ji)/(2 w_i). Explicit float_ti weights keep f32 lanes f32.
            Cep = Cep_exact
            if ti.static(symmetrize):
                w_metric = self.Voigt([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
                for i in ti.static(range(6)):
                    wi = w_metric[i]
                    inv2wi = one / (two * wi)
                    for j in ti.static(range(6)):
                        wj = w_metric[j]
                        Cep[i, j] = (wi * Cep_exact[i, j] + wj * Cep_exact[j, i]) * inv2wi
            if ti.static(self._limit_surface):
                Cep += self._tangent_floor(f_n, gp)

            # PF degradation: deviatoric block by ws, tensile volumetric block by wt (Ht + Hp = 1).
            if ti.static(self.has_asb or self.has_spall):
                ws, wt = self._pf_degradation_pair(d_s, d_t)
                vv = eye.outer_product(eye)
                Cep_vol = (eye.dot(Cep @ eye) / (three * three)) * vv
                Cep_dev = Cep - Cep_vol
                Ht = ti.select(p >= zero, one, zero)
                Hp = one - Ht
                ws = self._pf_deviatoric_weight(ws, wt, p)
                Cep = ws * Cep_dev + (wt * Ht + Hp) * Cep_vol

        return Cep

    def implicit_update_jacobians_refusal(self) -> str:
        """Why :meth:`implicit_update_jacobians` is unavailable for this model ("" when it is available).

        Covered: the implicit (Aravas) return with the cosh potential, Gurson void growth,
        Chu-Needleman strain and stress nucleation, any ``f*`` hook that supplies its slope,
        a rate-dependent matrix, and a phase-field degradation at fixed damage. Not covered:
        the rate-tangent update (a different algorithm), other potential, growth or nucleation
        hooks (their derivatives in the return unknowns are not known here), and a deviatoric
        spall closure whose slope in the mean stress is not registered.
        """
        if self.GTN_Update_Flag != "Implicit":
            return f"stress update '{self.GTN_Update_Flag}' is not the implicit return map"
        if type(self.porous_potential) is not GursonTvergaardNeedleman:
            return (
                f"the porous potential {type(self.porous_potential).__name__} is not the "
                "Gurson-Tvergaard-Needleman cosh potential"
            )
        if type(self.void_growth) is not GursonGrowth:
            return f"the void-growth hook {type(self.void_growth).__name__} is not Gurson growth"
        nucleation = self.nucleation
        known = type(nucleation) is NucleationBundle and (
            type(nucleation._strain) in (StrainNucleationGaussian, ZeroNucleation)
            and type(nucleation._stress) in (StressNucleationGaussian, ZeroNucleation)
        )
        if not known:
            return (
                f"the nucleation hook {type(nucleation).__name__} is not a Chu-Needleman "
                "NucleationBundle"
            )
        if self._pf_closure_active() and self._dev_spall_closure_slope is None:
            return (
                f"the deviatoric spall closure {self.deviatoric_spall_closure!r} has no "
                "registered mean-stress slope (register_deviatoric_spall_closure_slope)"
            )
        return ""

    @ti.func
    def implicit_update_jacobians(self, inp: ti.template()):
        """:meth:`Stress_Update` and its Jacobians, construction-time scalar parameters.

        See :meth:`_implicit_update_jacobians_impl` for the contract.
        """
        gp = self._gtn_params_scalar()
        if ti.static(self._limit_surface):
            gp.strength = self._remaining_strength(inp.coalesced_strain)
        return self._implicit_update_jacobians_impl(inp, gp)

    @ti.func
    def implicit_update_jacobians_elem(self, inp: ti.template(), elem):
        """:meth:`Stress_Update_elem` and its Jacobians (palette gather for ``elem``).

        See :meth:`_implicit_update_jacobians_impl` for the contract.
        """
        gp = self._gtn_params_elem(elem)
        if ti.static(self._limit_surface):
            gp.strength = self._remaining_strength(inp.coalesced_strain)
        return self._implicit_update_jacobians_impl(inp, gp)

    @ti.func
    def _implicit_update_jacobians_impl(self, inp: ti.template(), gp: ti.template()):
        """Implicit GTN stress update and its Jacobians in the two mechanical inputs.

        Returns ``(out, dstress_dstress_n, dstress_dstrain_inc)``: the output of the update
        for ``inp`` (one return solve; ``out.converged`` is its status), the derivative of
        ``out.stress`` with respect to the carried stress ``inp.stress`` (6x6, dimensionless)
        and with respect to the strain increment ``inp.D inp.dt`` (6x6, stress units). Every
        other input is held fixed: the start-of-step porosity, matrix strain, temperature and
        running maximum ``chi_n``, ``dt``, and the damage ``d_s``, ``d_t``. Tensorial Voigt in
        the caller's frame; the matrices act on Voigt vectors of symmetric tensors.

        With ``S_tr``, ``p_tr``, ``q_tr`` the deviator, mean and von Mises norm of the trial
        stress and ``(p, q)`` the returned invariants,

            stress = ws (q / q_tr) S_tr + c p I,    c = wt [p >= 0] + [p < 0],

        ``ws`` being the deviatoric weight after the spall closure at ``p`` (``ws = c = 1``
        without a phase-field model). The plastic branch differentiates ``(p, q)`` through
        :meth:`_implicit_return_sensitivities`; the elastic and the frozen branch have
        ``p = p_tr``, ``q = q_tr``. A coalesced point that flows on the limit surface takes the
        plastic branch with ``f*`` and its share of strength constant; its strain since
        coalescence is one more input held fixed. The carried stress acts through the trial stress and,
        with stress nucleation, through its mean in the nucleation threshold, so
        ``dstress_dstress_n = d stress/d Trial + (d stress/d p_n) (x) I / 3`` and
        ``dstress_dstrain_inc = (d stress/d Trial) C``.

        The derivative is that of the branch the update takes and is one-sided where the
        branch changes: at yield, at ``p = 0``, at the ``f*`` kink ``f = fc`` and at the
        coalescence limit, where the
        stress-nucleation increment is cut, where the two arguments of the threshold are
        equal, at a closure's own switches, and at the von Mises floor (the norm does not
        vary there). It is exact up to the residual the return stops at (``inp.tol_res``,
        ``inp.tol_inc``). Not differentiated: the clamp of the cosh argument, which no converged
        porous state reaches, and the rounding of a porosity within ``tol_inc`` below 0 to 0.
        A table of the hardening is one-sided at its knots.
        """
        ti.static_assert(
            self.implicit_update_jacobians_refusal() == "",
            "implicit_update_jacobians: " + self.implicit_update_jacobians_refusal(),
        )
        one = ti.cast(1.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        third = one / three
        tiny = ti.cast(1e-300, self.float_ti)
        _K_bulk, mu = self._elastic_bulk_shear(gp)
        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        out = self._Implicit_impl(inp, gp)

        # Trial state and branch, as the update forms them.
        C = self._elastic_Lmat(gp)
        Trial, Sij_tr, q_tr, _normal = self._elastic_predictor(C, inp.stress, inp.D, inp.dt)
        p_tr = third * (Trial[0] + Trial[1] + Trial[2])
        p_n = third * (inp.stress[0] + inp.stress[1] + inp.stress[2])
        sigbar_tr, _ = self._matrix_flow_stress(inp.peeq, zero, inp.El_Temp, inp.yield_scale, gp)
        Phi_tr = self._eval_phi(q_tr, p_tr, sigbar_tr, self._surface_porosity(inp.f, gp), gp)
        failed_in = self._starts_frozen(inp.f, gp)
        has_strength = sigbar_tr > zero
        over_yield = Phi_tr > ti.cast(inp.tol_res, self.float_ti)
        do_plastic = has_strength and over_yield and (not failed_in)

        # Covectors d p_tr / d Trial and d q_tr / d Trial; the latter vanishes on the floor.
        g_p = third * eye
        GS = self._voigt_metric() @ Sij_tr
        off_floor = ti.select(Sij_tr.dot(GS) > 1e-20, one, zero)
        g_q = (off_floor * ti.cast(1.5, self.float_ti) / q_tr) * GS
        P_dev = ti.Matrix.identity(self.float_ti, 6) - eye.outer_product(g_p)

        scale = one
        dscale = zero * eye
        dp = g_p
        dscale_dpn = zero
        dp_dpn = zero
        if do_plastic:
            dp_dptr, dp_dqtr, dq_dptr, dq_dqtr, dp_dpn_ret, dq_dpn_ret = (
                self._implicit_return_sensitivities(
                    out.dEp,
                    out.dEq,
                    out.f,
                    out.edot,
                    p_tr,
                    q_tr,
                    p_n,
                    sigbar_tr,
                    inp.peeq,
                    inp.f,
                    inp.El_Temp,
                    inp.dt,
                    inp.yield_scale,
                    inp.isnuc,
                    inp.chi_n,
                    gp,
                    inp.f_N_strain,
                    inp.f_N_stress,
                )
            )
            q_tr_safe = ti.select(q_tr > tiny, q_tr, tiny)
            scale = (q_tr - three * mu * out.dEq) / q_tr_safe
            dp = dp_dptr * g_p + dp_dqtr * g_q
            dq = dq_dptr * g_p + dq_dqtr * g_q
            dscale = (dq - scale * g_q) / q_tr_safe
            dscale_dpn = dq_dpn_ret / q_tr_safe
            dp_dpn = dp_dpn_ret

        # Phase-field split on the returned mean stress, weights constant on a branch.
        ws_raw, wt = self._pf_degradation_pair(inp.d_s, inp.d_t)
        ws = self._pf_deviatoric_weight(ws_raw, wt, out.p)
        dws_dh = zero
        if ti.static(self._pf_closure_active()):
            dws_dh = self._dev_spall_closure_slope(ws_raw, wt, out.p)
        Ht = ti.select(out.p >= zero, one, zero)
        c = wt * Ht + (one - Ht)

        dstress_dtrial = (
            ws * (Sij_tr.outer_product(dscale) + scale * P_dev)
            + (dws_dh * scale) * Sij_tr.outer_product(dp)
            + c * eye.outer_product(dp)
        )
        dstress_dpn = (ws * dscale_dpn + dws_dh * scale * dp_dpn) * Sij_tr + (c * dp_dpn) * eye
        dstress_dstress_n = dstress_dtrial + dstress_dpn.outer_product(g_p)
        return out, dstress_dstress_n, dstress_dtrial @ C

    @ti.func
    def get_Cep_rate_tangent(
        self,
        D,
        stress_n,
        peeq_n,
        f_n,
        T_n,
        dt,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
        symmetrize: ti.template() = True,
        theta: ti.f64 = 1.0,
        isnuc: ti.i32 = 1,
        chi_n=CHI_UNSET,
    ):
        """Rate_Tangent algorithmic tangent with construction-time scalar parameters."""
        return self._get_Cep_rate_tangent_impl(
            D,
            stress_n,
            peeq_n,
            f_n,
            T_n,
            dt,
            self._gtn_params_scalar(),
            ti.cast(0.0, self.float_ti),
            ti.cast(0.0, self.float_ti),
            d_s,
            d_t,
            yield_scale,
            symmetrize,
            theta,
            isnuc,
            chi_n,
        )

    @ti.func
    def get_Cep_rate_tangent_elem(
        self,
        D,
        stress_n,
        peeq_n,
        f_n,
        T_n,
        dt,
        elem,
        f_N_strain=0.0,
        f_N_stress=0.0,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
        symmetrize: ti.template() = True,
        theta: ti.f64 = 1.0,
        isnuc: ti.i32 = 1,
        chi_n=CHI_UNSET,
    ):
        """Element-aware Rate_Tangent algorithmic tangent (palette gather + per-GP ``f_N``)."""
        gp = self._gtn_params_elem(elem)
        return self._get_Cep_rate_tangent_impl(
            D,
            stress_n,
            peeq_n,
            f_n,
            T_n,
            dt,
            gp,
            f_N_strain,
            f_N_stress,
            d_s,
            d_t,
            yield_scale,
            symmetrize,
            theta,
            isnuc,
            chi_n,
        )

    @ti.func
    def _get_Cep_rate_tangent_impl(
        self,
        D,
        stress_n,
        peeq_n,
        f_n,
        T_n,
        dt,
        gp: ti.template(),
        f_N_strain,
        f_N_stress,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
        symmetrize: ti.template() = True,
        theta: ti.f64 = 1.0,
        isnuc: ti.i32 = 1,
        chi_n=CHI_UNSET,
    ):
        r"""Consistent tangent of the one-shot theta-method step ``dlambda = Phi_tr / H``.

        Differentiates Phi_tr, the trial normals and H:
        ``d dlambda/dx = (dPhi_tr/dx H - Phi_tr dH/dx) / H^2``,
        ``dp/dx = delta_{x,p_tr} - K (d dlambda/dx n_p + dlambda dn_p/dx)`` (likewise q, 3 mu).
        Exact for theta = 0 and 1; only approximate for the Picard-converged 0 < theta < 1
        step. The explicit step's tangent is metric-asymmetric (~1-4% in the n_p channel);
        ``symmetrize=True`` returns ``G^-1 sym(G Cep)``. (p, q) are undegraded; PF applied
        once. Elastic/frozen -> C.
        """
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        third = one / three
        q1 = gp.q1
        c1p5 = three * half
        tiny = ti.cast(1e-300, self.float_ti)
        tol_res = ti.cast(self._tol_res_default, self.float_ti)

        # On the f32 lane, yield_scale (f64 annotation) and get_Lmat narrow f64 -> f32 by design.

        C = self._elastic_Lmat(gp)
        K_bulk, mu = self._elastic_bulk_shear(gp)
        GM = self._voigt_metric()
        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        Trial, Sij_tr, q_tr, _normal = self._elastic_predictor(C, stress_n, D, dt)
        p_tr = third * (Trial[0] + Trial[1] + Trial[2])

        # sigma_bar lagged at eps_M0, with dsigma_bar/deps_M for H's hardening channel.
        sigbar0, dsigbar0 = self._matrix_flow_stress(peeq_n, zero, T_n, yield_scale, gp)
        Phi_tr = self._eval_phi(q_tr, p_tr, sigbar0, f_n, gp)

        # f* coalescence freeze: frozen -> elastic tangent.
        fst_tr = self._eval_fstar(f_n, gp)
        fstar_fail = gp.fstar_fail
        do_plastic = (Phi_tr > tol_res) and (fst_tr < fstar_fail)

        Cep = C

        if do_plastic:
            # Trial normals and H assembled exactly as in _Rate_Tangent_impl.
            dpdq_tr, dpdp_tr, dpdsb_tr, _dpdf_tr = self._eval_dphi(q_tr, p_tr, sigbar0, f_n, gp)
            n_p = dpdp_tr  # dPhi/dp
            n_q = dpdq_tr  # dPhi/dq

            fst0 = self._eval_fstar(f_n, gp)
            dfst_df0 = self._eval_dfstar(f_n, gp)
            _arg0, cosh_arg0, sinh_arg0 = self._gtn_cosh_sinh_arg_gp(p_tr, sigbar0, gp)
            dPhi_dfst = two * q1 * cosh_arg0 - two * q1 * q1 * fst0

            A_val, _dA = self._eval_nuc_strain(peeq_n, gp, f_N_strain)
            _isnuc = ti.cast(isnuc, ti.i32)
            # dB_val = dB/dp, needed for d(df_per_dlam).
            B_val, dB_val = self._eval_nuc_stress(sigbar0, p_tr, _isnuc, gp, f_N_stress)

            one_m_f = one - f_n
            denom_w = one_m_f * sigbar0 + tiny
            inv_denom_w = one / denom_w

            deM_per_dlam = (p_tr * n_p + q_tr * n_q) * inv_denom_w
            if ti.static(self.stress_nucleation):
                # Same active set for the H channel as the step; history (stress_n, chi_n) fixed.
                p_n = third * (stress_n[0] + stress_n[1] + stress_n[2])
                chi_eff = self._stress_nuc_threshold(chi_n, sigbar0, p_n)
                B_val, nuc_on = self._rate_tangent_nuc_channel(
                    B_val,
                    Phi_tr,
                    n_p,
                    n_q,
                    p_tr,
                    q_tr,
                    denom_w,
                    deM_per_dlam,
                    dsigbar0,
                    one_m_f,
                    A_val,
                    dpdsb_tr,
                    dPhi_dfst,
                    dfst_df0,
                    ti.max(zero, ti.min(one, ti.cast(theta, self.float_ti))),
                    chi_eff,
                    peeq_n,
                    dt,
                    T_n,
                    yield_scale,
                    gp,
                )
                dB_val = ti.select(nuc_on, dB_val, zero)
            df_per_dlam = (
                one_m_f * n_p
                + A_val * deM_per_dlam
                + B_val * (dsigbar0 * deM_per_dlam - K_bulk * n_p)
            )

            # Clamp theta to [0, 1] as in _Rate_Tangent_impl.
            _theta = ti.max(zero, ti.min(one, ti.cast(theta, self.float_ti)))
            H_elastic = K_bulk * n_p * n_p + three * mu * n_q * n_q
            H_harden = -dpdsb_tr * dsigbar0 * deM_per_dlam
            H_soften = -dPhi_dfst * dfst_df0 * df_per_dlam
            H = H_elastic + _theta * (H_harden + H_soften)
            H_safe = ti.select(tiny < H, H, tiny)
            inv_H = one / H_safe

            d_lam = ti.max(zero, Phi_tr * inv_H)
            dEp = d_lam * n_p
            dEq = d_lam * n_q

            # Undegraded (p, q); PF degradation is applied once below.
            p = p_tr - K_bulk * dEp
            q = q_tr - three * mu * dEq

            # With sigma_bar0, f0 frozen the normals decouple: n_q depends only on q_tr, n_p only on p_tr.
            three_mu = three * mu
            inv_H2 = inv_H * inv_H

            # a_qq = d(2q/sb^2)/dq = 2/sb^2; a_pp = dn_p/dp = 2 q1 f* cosh(arg) darg_dp^2.
            darg_dp = c1p5 * gp.q2 / sigbar0
            a_qq = two / (sigbar0 * sigbar0)  # dn_q/dq_tr
            a_pp = two * q1 * fst0 * cosh_arg0 * (darg_dp * darg_dp)  # dn_p/dp_tr

            ddeM_dptr = (n_p + p_tr * a_pp) * inv_denom_w
            ddeM_dqtr = (n_q + q_tr * a_qq) * inv_denom_w

            # d(df_per_dlam)/dx with dB/dp_tr = dB_val, dB/dq_tr = 0.
            ddf_dptr = (
                one_m_f * a_pp
                + A_val * ddeM_dptr
                + dB_val * (dsigbar0 * deM_per_dlam - K_bulk * n_p)
                + B_val * (dsigbar0 * ddeM_dptr - K_bulk * a_pp)
            )
            ddf_dqtr = (A_val + B_val * dsigbar0) * ddeM_dqtr

            # dpdsb = -2q^2/sb^3 + 2 q1 f* sinh(arg) darg_dsb, darg_dsb = -3 q2 p/(2 sb^2).
            sb3 = sigbar0 * sigbar0 * sigbar0
            darg_dsb = -c1p5 * gp.q2 * p_tr / (sigbar0 * sigbar0)
            ddpdsb_dqtr = -two * two * q_tr / sb3  # d(-2q^2/sb^3)/dq = -4q/sb^3
            ddarg_dsb_dptr = -c1p5 * gp.q2 / (sigbar0 * sigbar0)
            ddpdsb_dptr = (
                two * q1 * fst0 * (cosh_arg0 * darg_dp * darg_dsb + sinh_arg0 * ddarg_dsb_dptr)
            )

            # dPhi_dfst = 2 q1 cosh(arg) - 2 q1^2 f*; depends only on p_tr.
            ddPhidfst_dptr = two * q1 * sinh_arg0 * darg_dp

            # dH/dx through all three channels (theta-weighted as in H).
            dHel_dptr = two * K_bulk * n_p * a_pp
            dHel_dqtr = two * three_mu * n_q * a_qq
            dHha_dptr = -dsigbar0 * (ddpdsb_dptr * deM_per_dlam + dpdsb_tr * ddeM_dptr)
            dHha_dqtr = -dsigbar0 * (ddpdsb_dqtr * deM_per_dlam + dpdsb_tr * ddeM_dqtr)
            dHso_dptr = -dfst_df0 * (ddPhidfst_dptr * df_per_dlam + dPhi_dfst * ddf_dptr)
            dHso_dqtr = -dfst_df0 * (dPhi_dfst * ddf_dqtr)
            dH_dptr = dHel_dptr + _theta * (dHha_dptr + dHso_dptr)
            dH_dqtr = dHel_dqtr + _theta * (dHha_dqtr + dHso_dqtr)

            dlam_dptr = (n_p * H_safe - Phi_tr * dH_dptr) * inv_H2
            dlam_dqtr = (n_q * H_safe - Phi_tr * dH_dqtr) * inv_H2

            ddEp_dptr = dlam_dptr * n_p + d_lam * a_pp
            ddEp_dqtr = dlam_dqtr * n_p  # dn_p/dq_tr = 0
            ddEq_dptr = dlam_dptr * n_q  # dn_q/dp_tr = 0
            ddEq_dqtr = dlam_dqtr * n_q + d_lam * a_qq

            dp_dptr = one - K_bulk * ddEp_dptr
            dp_dqtr = -K_bulk * ddEp_dqtr
            dq_dptr = -three_mu * ddEq_dptr
            dq_dqtr = one - three_mu * ddEq_dqtr

            # dp_tr/deps = (1/3) C^T I; dS_tr/deps = C - I (x) dp_tr/deps;
            # dq_tr/deps = (3/(2 q_tr)) (G S_tr) . dS_tr/deps.
            g_ptr = (C.transpose() @ eye) * third
            dStr = C - eye.outer_product(g_ptr)
            q_tr_safe = ti.select(q_tr > tiny, q_tr, tiny)
            GS = GM @ Sij_tr
            g_qtr = (dStr.transpose() @ GS) * (c1p5 / q_tr_safe)

            dp_deps = dp_dptr * g_ptr + dp_dqtr * g_qtr
            dq_deps = dq_dptr * g_ptr + dq_dqtr * g_qtr

            # sigma = (q/q_tr) S_tr + p I
            scale = q / q_tr_safe
            dscale_deps = (dq_deps * q_tr - q * g_qtr) / (q_tr_safe * q_tr_safe)

            Cep_exact = (
                Sij_tr.outer_product(dscale_deps) + scale * dStr + eye.outer_product(dp_deps)
            )

            # Cep = G^-1 sym(G Cep_exact), Cep[i,j] = (w_i M_ij + w_j M_ji)/(2 w_i), w = (1,1,1,2,2,2).
            Cep = Cep_exact
            if ti.static(symmetrize):
                w_metric = self.Voigt([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
                for i in ti.static(range(6)):
                    wi = w_metric[i]
                    inv2wi = one / (two * wi)
                    for j in ti.static(range(6)):
                        wj = w_metric[j]
                        Cep[i, j] = (wi * Cep_exact[i, j] + wj * Cep_exact[j, i]) * inv2wi

            # PF degradation: deviatoric block by ws, tensile volumetric block by wt (Ht + Hp = 1).
            if ti.static(self.has_asb or self.has_spall):
                ws, wt = self._pf_degradation_pair(d_s, d_t)
                vv = eye.outer_product(eye)
                Cep_vol = (eye.dot(Cep @ eye) / (three * three)) * vv
                Cep_dev = Cep - Cep_vol
                Ht = ti.select(p >= zero, one, zero)
                Hp = one - Ht
                ws = self._pf_deviatoric_weight(ws, wt, p)
                Cep = ws * Cep_dev + (wt * Ht + Hp) * Cep_vol

        return Cep

    @ti.func
    def get_Cep_rate_tangent_continuum(
        self,
        D,
        stress_n,
        peeq_n,
        f_n,
        T_n,
        dt,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
        symmetrize: ti.template() = True,
        theta: ti.f64 = 1.0,
        isnuc: ti.i32 = 1,
        chi_n=CHI_UNSET,
    ):
        """Continuum rate tangent with construction-time scalar parameters."""
        return self._get_Cep_rate_tangent_continuum_impl(
            D,
            stress_n,
            peeq_n,
            f_n,
            T_n,
            dt,
            self._gtn_params_scalar(),
            ti.cast(0.0, self.float_ti),
            ti.cast(0.0, self.float_ti),
            d_s,
            d_t,
            yield_scale,
            symmetrize,
            theta,
            isnuc,
            chi_n,
        )

    @ti.func
    def get_Cep_rate_tangent_continuum_elem(
        self,
        D,
        stress_n,
        peeq_n,
        f_n,
        T_n,
        dt,
        elem,
        f_N_strain=0.0,
        f_N_stress=0.0,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
        symmetrize: ti.template() = True,
        theta: ti.f64 = 1.0,
        isnuc: ti.i32 = 1,
        chi_n=CHI_UNSET,
    ):
        """Element-aware continuum rate tangent (palette gather + per-GP ``f_N``)."""
        gp = self._gtn_params_elem(elem)
        return self._get_Cep_rate_tangent_continuum_impl(
            D,
            stress_n,
            peeq_n,
            f_n,
            T_n,
            dt,
            gp,
            f_N_strain,
            f_N_stress,
            d_s,
            d_t,
            yield_scale,
            symmetrize,
            theta,
            isnuc,
            chi_n,
        )

    @ti.func
    def _get_Cep_rate_tangent_continuum_impl(
        self,
        D,
        stress_n,
        peeq_n,
        f_n,
        T_n,
        dt,
        gp: ti.template(),
        f_N_strain,
        f_N_stress,
        d_s=0.0,
        d_t=0.0,
        yield_scale: ti.f64 = 1.0,
        symmetrize: ti.template() = True,
        theta: ti.f64 = 1.0,
        isnuc: ti.i32 = 1,
        chi_n=CHI_UNSET,
    ):
        r"""Symmetric continuum moduli ``Cep = C - (C:m) (x) (C:m) / H`` (``tangent_kind: continuum``).

        ``m = dPhi/dsigma`` at the trial state, so ``C:m = K n_p I + 3 mu n_q S_tr/q_tr`` and
        ``m:C:m = H_elastic``; H is the same theta-method denominator as
        :meth:`get_Cep_rate_tangent`. ``G Cep`` is symmetric by construction, so
        ``symmetrize`` is a no-op. PF degradation applied once; elastic/frozen -> C.
        """
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        three = ti.cast(3.0, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        third = one / three
        q1 = gp.q1
        tiny = ti.cast(1e-300, self.float_ti)
        tol_res = ti.cast(self._tol_res_default, self.float_ti)

        C = self._elastic_Lmat(gp)
        K_bulk, mu = self._elastic_bulk_shear(gp)
        GM = self._voigt_metric()
        eye = self.Voigt([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

        Trial, Sij_tr, q_tr, _normal = self._elastic_predictor(C, stress_n, D, dt)
        p_tr = third * (Trial[0] + Trial[1] + Trial[2])

        # sigma_bar lagged at eps_M0 (same probe as the rate update).
        sigbar0, dsigbar0 = self._matrix_flow_stress(peeq_n, zero, T_n, yield_scale, gp)
        Phi_tr = self._eval_phi(q_tr, p_tr, sigbar0, f_n, gp)

        # f* coalescence freeze: frozen -> elastic tangent.
        fst_tr = self._eval_fstar(f_n, gp)
        fstar_fail = gp.fstar_fail
        do_plastic = (Phi_tr > tol_res) and (fst_tr < fstar_fail)

        Cep = C

        if do_plastic:
            dpdq_tr, dpdp_tr, dpdsb_tr, _dpdf_tr = self._eval_dphi(q_tr, p_tr, sigbar0, f_n, gp)
            n_p = dpdp_tr  # dPhi/dp
            n_q = dpdq_tr  # dPhi/dq

            # C:m = K n_p I + 3 mu n_q S_tr/q_tr
            q_tr_safe = ti.select(q_tr > tiny, q_tr, tiny)
            Cm = K_bulk * n_p * eye + (three * mu * n_q / q_tr_safe) * Sij_tr

            # H assembled as in _Rate_Tangent_impl.
            fst0 = self._eval_fstar(f_n, gp)
            dfst_df0 = self._eval_dfstar(f_n, gp)
            _arg0, cosh_arg0, _sinh_arg0 = self._gtn_cosh_sinh_arg_gp(p_tr, sigbar0, gp)
            dPhi_dfst = two * q1 * cosh_arg0 - two * q1 * q1 * fst0

            A_val, _dA = self._eval_nuc_strain(peeq_n, gp, f_N_strain)
            _isnuc = ti.cast(isnuc, ti.i32)
            B_val, _dB = self._eval_nuc_stress(sigbar0, p_tr, _isnuc, gp, f_N_stress)

            one_m_f = one - f_n
            denom_w = one_m_f * sigbar0 + tiny
            inv_denom_w = one / denom_w

            deM_per_dlam = (p_tr * n_p + q_tr * n_q) * inv_denom_w
            _theta = ti.max(zero, ti.min(one, ti.cast(theta, self.float_ti)))
            if ti.static(self.stress_nucleation):
                p_n = third * (stress_n[0] + stress_n[1] + stress_n[2])
                chi_eff = self._stress_nuc_threshold(chi_n, sigbar0, p_n)
                B_val, _nuc_on = self._rate_tangent_nuc_channel(
                    B_val,
                    Phi_tr,
                    n_p,
                    n_q,
                    p_tr,
                    q_tr,
                    denom_w,
                    deM_per_dlam,
                    dsigbar0,
                    one_m_f,
                    A_val,
                    dpdsb_tr,
                    dPhi_dfst,
                    dfst_df0,
                    _theta,
                    chi_eff,
                    peeq_n,
                    dt,
                    T_n,
                    yield_scale,
                    gp,
                )
            df_per_dlam = (
                one_m_f * n_p
                + A_val * deM_per_dlam
                + B_val * (dsigbar0 * deM_per_dlam - K_bulk * n_p)
            )

            H_elastic = K_bulk * n_p * n_p + three * mu * n_q * n_q  # = m:C:m
            H_harden = -dpdsb_tr * dsigbar0 * deM_per_dlam
            H_soften = -dPhi_dfst * dfst_df0 * df_per_dlam
            H = H_elastic + _theta * (H_harden + H_soften)
            H_safe = ti.select(tiny < H, H, tiny)
            inv_H = one / H_safe

            # Undegraded p; only its sign selects the tensile PF branch.
            d_lam = ti.max(zero, Phi_tr * inv_H)
            p = p_tr - K_bulk * d_lam * n_p

            # Cep[i,j] = C[i,j] - Cm[i] (G Cm)[j] / H: (C:m):deps = Cm . (G deps).
            GCm = GM @ Cm
            Cep = C - inv_H * Cm.outer_product(GCm)

            if ti.static(symmetrize):
                Cep_sym = Cep
                w_metric = self.Voigt([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
                for i in ti.static(range(6)):
                    wi = w_metric[i]
                    inv2wi = one / (two * wi)
                    for j in ti.static(range(6)):
                        wj = w_metric[j]
                        Cep_sym[i, j] = (wi * Cep[i, j] + wj * Cep[j, i]) * inv2wi
                Cep = Cep_sym

            # PF degradation applied once; skipped at JIT without a PF model.
            if ti.static(self.has_asb or self.has_spall):
                ws, wt = self._pf_degradation_pair(d_s, d_t)
                vv = eye.outer_product(eye)
                Cep_vol = (eye.dot(Cep @ eye) / (three * three)) * vv
                Cep_dev = Cep - Cep_vol
                Ht = ti.select(p >= zero, one, zero)
                Hp = one - Ht
                ws = self._pf_deviatoric_weight(ws, wt, p)
                Cep = ws * Cep_dev + (wt * Ht + Hp) * Cep_vol

        return Cep

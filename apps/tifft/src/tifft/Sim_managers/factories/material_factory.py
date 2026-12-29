"""Material factory: typed ``MaterialConfig`` list -> ``{material_id: constitutive_model}``.

Small strain goes through ``ticonstit.build_materials`` (``{K, G}`` blocks become ``{E, nu, rho}``);
finite strain builds one ticonstit law per id: stateless ``eval_pk1(F)`` or history
``eval_pk1(F, F_t, be_t, ep_t)``. Oriented laws stay in the material frame; SimData rotates per voxel.
Tangent layout ``dP_ij/dF_kl`` flat ``i*27+j*9+k*3+l``, consumed as-is.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import taichi as ti

from ticonstit.bricks.behaviour_factory import build_evp_behaviour
from ticonstit.bricks.hencky_anisotropic import isotropic_hencky_raw_voigt_matrix
from ticonstit.CompositeBoxel import (
    COMPOSITE_MIXTURE_FAMILY_FINITE,
    COMPOSITE_MIXTURE_FAMILY_LINEAR,
    COMPOSITE_PAIR_FAMILY_FINITE,
    COMPOSITE_PAIR_FAMILY_LINEAR,
    CompositeBoxelMixtureDescriptor,
    CompositeBoxelPairDescriptor,
    LocalSolverOptions,
)
from ticonstit.HyperElastic import HyperElasticHGO, StVenantKirchhoff
from ticonstit.HyperElasticNeoHookeanLogJ import HyperElasticNeoHookeanLogJ
from ticonstit.LogStrainAssociative import criterion_component
from ticonstit.LogStrainHill import LogStrainHill
from ticonstit.LogStrainJ2 import LogStrainJ2
from ticonstit.Mat_Obj_builder import build_material
from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    CompositeBoxelMixtureConfig,
    CompositeBoxelPairConfig,
    ElasticAnisotropicParams,
    MaterialConfig,
)
from tiprpo.pre.microstructure.composite_boxel_bundle import (
    MULTIPHASE_RUNTIME,
    PAIR_RUNTIME,
    UNORDERED_PAIRS,
)

CompositeRuntimeConfig = CompositeBoxelPairConfig | CompositeBoxelMixtureConfig


def resolve_composite_interface_law(interface_cfg):
    """Resolve the local CZM law independently of constituent elasticity."""
    from tifft.domains.local_czm_fields import resolve_interface_law

    return resolve_interface_law(interface_cfg)


def _bulk_shear_to_e_nu(K: float, G: float) -> tuple[float, float]:
    """Convert ``(K, G)`` bulk + shear moduli to ``(E, nu)``."""
    E = 9.0 * K * G / (3.0 * K + G)
    nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G))
    return E, nu


def _normalise_elastic(elastic: dict[str, Any] | None) -> dict[str, Any]:
    """Elastic block for ``build_materials``: ``{E, nu, rho}`` as is, ``{K, G}`` converted, anisotropic passed through."""
    if not elastic:
        return {"model": "isotropic"}
    if str(elastic.get("model", "")).lower() == "anisotropic":
        return dict(elastic)
    if "E" in elastic and "nu" in elastic:
        out = {**elastic}
    elif "K" in elastic and "G" in elastic:
        E, nu = _bulk_shear_to_e_nu(float(elastic["K"]), float(elastic["G"]))
        out = {"E": E, "nu": nu}
        if elastic.get("rho") is not None:
            out["rho"] = elastic["rho"]
    else:
        raise ValueError(
            "Elastic block must define either {E, nu, rho} or {K, G, rho?}; "
            f"got keys {sorted(elastic)}."
        )
    out.setdefault("model", "isotropic")
    return out


def _e_nu_to_bulk_shear(E: float, nu: float) -> tuple[float, float]:
    """Convert ``(E, nu)`` to ``(K, G)`` bulk + shear moduli (isotropic)."""
    K = E / (3.0 * (1.0 - 2.0 * nu))
    G = E / (2.0 * (1.0 + nu))
    return K, G


def _bulk_shear_for_stvk(cfg: MaterialConfig) -> tuple[float, float]:
    """``(K, mu)`` for StVK from an isotropic ``{K, G}`` or ``{E, nu}`` block; ``ValueError`` if absent."""
    elastic = cfg.Elastic
    if elastic is None:
        raise ValueError(
            f"Material id={cfg.id}: finite_strain St.-Venant–Kirchhoff requires "
            "an 'Elastic' block ({K, G} or {E, nu, rho}); none was provided."
        )
    if isinstance(elastic, BulkShearElasticParams):
        return float(elastic.K), float(elastic.G)
    K, G = _e_nu_to_bulk_shear(float(elastic.E), float(elastic.nu))
    return K, G


def _yarn_cohesive_block(cfg: MaterialConfig):
    """The material's ``PF_model.params.yarn_cohesive`` block, or ``None``."""
    from tifft.Sim_managers.config.schema import PFParams

    pf = cfg.PF_model
    params = getattr(pf, "params", None) if pf is not None else None
    if isinstance(params, PFParams):
        return params.yarn_cohesive
    return None


def _with_reference_modulus(elastic: dict[str, Any], E_ref: float | None) -> dict[str, Any]:
    """Add the calibration-only ``(E, nu)`` a yarn cohesive carrier needs.

    ``E_ref`` is the crack-plane reference modulus (None for an isotropic carrier); ``nu = 0`` is a
    placeholder the anisotropic law ignores. Existing values are kept.
    """
    if E_ref is None or "E" in elastic:
        # a deck-supplied E is authoritative; only complete the pair
        if "E" in elastic and "nu" not in elastic:
            return {**elastic, "nu": 0.0}
        return elastic
    if str(elastic.get("model", "")).lower() != "anisotropic":
        return elastic
    return {**elastic, "E": float(E_ref), "nu": 0.0}


def _to_builder_dict(cfg: MaterialConfig) -> dict[str, Any]:
    """Project a :class:`MaterialConfig` to a ``Mat_Obj_builder`` input dict."""
    elastic_obj = cfg.Elastic
    if elastic_obj is not None:
        elastic_dict = elastic_obj.model_dump(exclude_none=True)
    else:
        elastic_dict = {}

    out: dict[str, Any] = {
        "id": cfg.id,
        "type": cfg.type,
        "Elastic": _normalise_elastic(elastic_dict),
    }
    if cfg.phase is not None:
        out["phase"] = cfg.phase
    if cfg.PF_model is not None:
        out["PF_model"] = cfg.PF_model.model_dump(exclude_none=True)
        yarn = _yarn_cohesive_block(cfg)
        if yarn is not None:
            # yarn plane: the builder needs only the smeared_cohesive argpack; geometry is attached later
            from tifft.Sim_managers.config.schema import (
                pf_params_for_builder,
                yarn_reference_modulus,
            )

            out["PF_model"]["params"] = pf_params_for_builder(cfg.PF_model.params)
            out["Elastic"] = _with_reference_modulus(
                out["Elastic"], yarn_reference_modulus(cfg.Elastic, yarn.normal)
            )
    # forward Behaviour/Criterion so build_materials resolves and checks the pair instead of defaulting to J2
    if cfg.Behaviour is not None:
        out["Behaviour"] = cfg.Behaviour.model_dump(exclude_none=True)
    if cfg.Criterion is not None:
        out["Criterion"] = cfg.Criterion.model_dump(exclude_none=True)
    if cfg.Plastic is not None and cfg.type != "J2FiniteStrain":
        plastic = cfg.Plastic
        out["Plastic"] = (
            plastic.model_dump(exclude_none=True)
            if hasattr(plastic, "model_dump")
            else dict(plastic)
        )
        out["Thermal"] = {}
    return out


def _validate_spectral_mechanical_material(cfg: MaterialConfig, formulation: str) -> None:
    """Fail closed unless a full mechanical split has its supported carrier.

    ``spectral`` (Miehe) needs isotropic ``(K, mu)``; ``modal_amor`` accepts anisotropic SPD ``C`` but no
    runtime orientation palette. Both are small-strain and stateless only.
    """
    pf = cfg.PF_model
    split = "isotropic" if pf is None else pf.mechanical_degradation
    if split == "isotropic":
        return
    if formulation != "small_strain":
        raise ValueError(
            f"Material id={cfg.id}: mechanical_degradation={split!r} requires "
            "formulation='small_strain'."
        )
    if str(cfg.type).strip().lower() != "elastic" or cfg.Plastic is not None:
        carrier = "isotropic Elastic" if split == "spectral" else "Elastic"
        raise ValueError(
            f"Material id={cfg.id}: mechanical_degradation={split!r} requires a "
            f"stateless {carrier} material."
        )
    if split == "spectral" and isinstance(cfg.Elastic, ElasticAnisotropicParams):
        raise ValueError(
            f"Material id={cfg.id}: mechanical_degradation='spectral' does not "
            "support anisotropic elasticity; yarn and homogenized ComBo media "
            "must retain mechanical_degradation='isotropic'. Anisotropic pure "
            "phases can use mechanical_degradation='modal_amor' instead, which "
            "is a DIFFERENT (experimental, Amor-limit) model and never an "
            "Aranda/Miehe reference."
        )
    if split == "modal_amor" and cfg.orientation is not None:
        raise ValueError(
            f"Material id={cfg.id}: mechanical_degradation='modal_amor' does not "
            "support a runtime orientation palette; supply the stiffness in the "
            "global frame."
        )
    if (
        split == "modal_amor"
        and isinstance(cfg.Elastic, ElasticAnisotropicParams)
        and getattr(pf, "pf_type", None) != "modal_amor"
    ):
        raise ValueError(
            f"Material id={cfg.id}: mechanical_degradation='modal_amor' on an "
            "anisotropic stiffness requires pf_type='modal_amor'; got "
            f"pf_type={getattr(pf, 'pf_type', None)!r}. allow_split_mismatch "
            "does not lift this: it waives the drive/mechanics variational "
            "identity, not the drive's own carrier requirement. The scalar "
            "(K, mu) drives (spectral/asb/spall) have no definition for an "
            "anisotropic C and would silently consume an isotropic projection "
            "of it."
        )


def _build_registered_finite_strain_associative(cfg: MaterialConfig, ti_type: Any) -> object:
    """Project a plastic config onto ticonstit's ``log_strain_associative`` (Hencky) builder; no orientation."""
    if cfg.Elastic is None:  # pragma: no cover - schema guarantees it
        raise ValueError(
            f"Material id={cfg.id}: registered finite-strain plasticity requires "
            "an 'Elastic' block ({K, G} or {E, nu, rho})."
        )
    from ticonstit import registry
    from ticonstit.plasticity_cards import SEPARABLE_GENERATED_CONTRACTS

    known = cfg.type in registry.list_laws("plasticity")
    spec = registry.get("plasticity", cfg.type) if known else None
    if spec is not None and spec.generated and spec.contract not in SEPARABLE_GENERATED_CONTRACTS:
        # The Hencky brick reads separate get_R(p, yield_scale) and get_Q(T) factors.
        raise ValueError(
            f"Material id={cfg.id}: type={cfg.type!r} evaluates R(p, edot, T) as one "
            "non-separable function, and the finite-strain Hencky behaviour needs separate "
            "get_R(p, yield_scale) and get_Q(T) factors; use formulation='small_strain'."
        )
    if isinstance(cfg.Elastic, BulkShearElasticParams):
        K, mu = float(cfg.Elastic.K), float(cfg.Elastic.G)
    else:
        K, mu = _e_nu_to_bulk_shear(float(cfg.Elastic.E), float(cfg.Elastic.nu))

    plastic_obj = cfg.Plastic
    if plastic_obj is None:  # pragma: no cover - caller selects plastic configs
        raise ValueError(
            f"Material id={cfg.id}: registered finite-strain plasticity requires "
            "a 'Plastic' hardening block."
        )
    plastic = (
        plastic_obj.model_dump(exclude_none=True)
        if hasattr(plastic_obj, "model_dump")
        else dict(plastic_obj)
    )
    configured_hardening = plastic.get("type")
    if configured_hardening is not None and configured_hardening != cfg.type:
        raise ValueError(
            f"Material id={cfg.id}: Plastic.type={configured_hardening!r} "
            f"conflicts with material type={cfg.type!r}."
        )
    plastic["type"] = cfg.type

    hyperelastic: dict[str, Any] = {
        "model": "log_strain_associative",
        "K": K,
        "mu": mu,
        "Plastic": plastic,
    }
    if cfg.Criterion is not None:
        hyperelastic["Criterion"] = cfg.Criterion.model_dump(exclude_none=True)
    if cfg.Behaviour is not None:
        behaviour = cfg.Behaviour.model_dump(exclude_none=True)
        behaviour_name = behaviour["model"]
        finite_behaviour = "HenckyAssociativePlasticity"
        if behaviour_name != finite_behaviour:
            raise ValueError(
                f"Material id={cfg.id}: finite-strain registered plasticity "
                f"requires Behaviour.model={finite_behaviour!r}; got "
                f"{behaviour_name!r}. Small-strain EVP behaviour names are not "
                "finite-strain behaviour names."
            )
        options = behaviour.get("options") or {}
        supported_options = {
            "max_iter",
            "line_search_steps",
            "rel_tol",
            "abs_tol",
        }
        unsupported = sorted(set(options).difference(supported_options))
        if unsupported:
            raise ValueError(
                f"Material id={cfg.id}: unsupported finite-strain Behaviour "
                f"option(s) {unsupported}; supported={sorted(supported_options)}."
            )
        hyperelastic.update(options)

    return build_material(
        {"id": cfg.id, "HyperElastic": hyperelastic},
        family="hyperelastic",
        ti_type=ti_type,
    )


class _SmallStrainBehaviourContext:
    """Construction context required by the registered EVP behavior factory."""

    def __init__(self, ti_type: ti.DataType) -> None:
        self.ti_type = ti_type


class _RawVoigtElasticCarrier:
    """Expose ticonstit's canonical host raw-Voigt elastic operator seam."""

    def __init__(self, elastic: object) -> None:
        self.K = elastic.K
        self.mu = elastic.mu

    def raw_voigt_matrix(self):
        return isotropic_hencky_raw_voigt_matrix(self.K, self.mu)


class _SmallStrainStressCarrier:
    """Construction-only carrier for the registered anisotropic behavior."""

    def __init__(self, legacy_stress_model: object) -> None:
        self.elastic = _RawVoigtElasticCarrier(legacy_stress_model.elastic)
        self.plastic = legacy_stress_model.plastic


# Types that read the ``Elastic`` block at finite strain: isotropic StVK, or the anisotropic law.
_STVK_TYPES = frozenset({"elastic", "stvenantkirchhoff", "stvk"})

# Finite-strain stateless types (matched case-insensitively; unknown types raise).
_FINITE_STRAIN_ELASTIC_TYPES = _STVK_TYPES | frozenset(
    {
        "elasticanisotropic",
        "hyperelastichgo",
        "hgo",
        # log-J Neo-Hookean: a different energy from StVK and HyperElasticNeoHookean, not an alias
        "hyperelasticneohookeanlogj",
    }
)

# Finite-strain history types: ``eval_pk1(F, F_t, be_t, ep_t)``; SimData carries be/ep per voxel.
_FINITE_STRAIN_PLASTIC_TYPES = frozenset({"j2finitestrain", "logstrainhill"})


def _anisotropic_elastic_block(cfg: MaterialConfig) -> ElasticAnisotropicParams | None:
    """The block with ``C_voigt`` of a finite-strain elastic card, or ``None`` for another law.

    ``type: ElasticAnisotropic`` with an ``Anisotropic`` block and ``type: Elastic`` with an
    anisotropic ``Elastic`` block are two ways to write one law.
    """
    kind = str(cfg.type).strip().lower()
    if kind == "elasticanisotropic":
        if cfg.Anisotropic is None:
            raise ValueError(
                f"Material id={cfg.id}: type='ElasticAnisotropic' requires an "
                "'Anisotropic' block with a 6×6 material-frame 'C_voigt'."
            )
        return cfg.Anisotropic
    if kind in _STVK_TYPES and isinstance(cfg.Elastic, ElasticAnisotropicParams):
        return cfg.Elastic
    return None


def _build_elastic_anisotropic(block: ElasticAnisotropicParams, ti_type: Any) -> ElasticAnisotropic:
    """Material-frame ``ElasticAnisotropic``, ``S = C:E``, stateless ``eval_pk1(F)``.

    ``E`` and ``nu`` of the block are calibration values of the phase field; the law has only ``C_voigt``.
    """
    # no baked R: the kernel rotates per voxel via R_palette[orient_id]
    return ElasticAnisotropic(params={"C_voigt": block.C_voigt}, ti_type=ti_type)


def _build_hgo(cfg: MaterialConfig, ti_type: Any) -> HyperElasticHGO:
    """Material-frame ``HyperElasticHGO`` (fibres ``a0`` unrotated), stateless ``eval_pk1(F)``."""
    if cfg.HGO is None:  # pragma: no cover - validator-guaranteed
        raise ValueError(
            f"Material id={cfg.id}: type='HyperElasticHGO' requires an 'HGO' block "
            "with fields mu, kappa, fibers."
        )
    fibers = [
        {"a0": list(fam.a0), "k1": float(fam.k1), "k2": float(fam.k2)} for fam in cfg.HGO.fibers
    ]
    return HyperElasticHGO(
        mu=float(cfg.HGO.mu),
        kappa=float(cfg.HGO.kappa),
        fibers=fibers,
        ti_type=ti_type,
        stress_measure="pk1",
    )


def _build_neo_hookean_logj(cfg: MaterialConfig, ti_type: Any) -> HyperElasticNeoHookeanLogJ:
    """Log-J Neo-Hookean from a Lame or (E, nu) block; the conversion stays in ticonstit."""
    p = cfg.NeoHookeanLogJ
    if p is None:  # pragma: no cover - validator-guaranteed
        raise ValueError(
            f"Material id={cfg.id}: type='HyperElasticNeoHookeanLogJ' requires a "
            "'NeoHookeanLogJ' block with either (lam, mu) or (E, nu)."
        )
    if p.parameterization == "lame":
        return HyperElasticNeoHookeanLogJ(
            lam=float(p.lam),
            mu=float(p.mu),
            ti_type=ti_type,
            stress_measure="pk1",
        )
    return HyperElasticNeoHookeanLogJ.from_E_nu(
        E=float(p.E),
        nu=float(p.nu),
        ti_type=ti_type,
        stress_measure="pk1",
    )


def _build_log_strain_hill(cfg: MaterialConfig, ti_type: Any) -> LogStrainHill:
    """Material-frame ``LogStrainHill`` (history ``eval_pk1``); ``Hc`` carries the Hill coefficients."""
    if cfg.Hill is None:  # pragma: no cover - validator-guaranteed
        raise ValueError(
            f"Material id={cfg.id}: type='LogStrainHill' requires a 'Hill' block "
            "with fields K, mu, H, tauy0, F, G, Hc, L, M, N."
        )
    h = cfg.Hill
    coeffs = (
        float(h.F),
        float(h.G),
        float(h.Hc),
        float(h.L),
        float(h.M),
        float(h.N),
    )
    return LogStrainHill(
        K=float(h.K),
        mu=float(h.mu),
        H=float(h.H),
        tauy0=float(h.tauy0),
        coeffs=coeffs,
        R=None,
        ti_type=ti_type,
        stress_measure="pk1",
    )


def generate_composite_boxel_runtime_configs(
    pair_results: Sequence[Any] | None = None,
    *,
    finite: bool = False,
    local_solver: dict[str, Any] | None = None,
) -> list[CompositeRuntimeConfig]:
    """Emit the seven runtime composite materials (IDs 4-9 pairs, 10 Voigt mixture).

    Pairs in sorted unordered order; plus/minus from the pair manifest when supplied, else ``(min, max)``.
    ``finite=True`` emits the finite laminate/Taylor families with ``local_solver`` attached.
    """
    plus_minus: dict[tuple[int, int], tuple[int, int]] = {}
    if pair_results:
        for entry in pair_results:
            plus = int(entry.plus_phase)
            minus = int(entry.minus_phase)
            key = (plus, minus) if plus < minus else (minus, plus)
            plus_minus[key] = (plus, minus)

    if local_solver is not None and not finite:
        raise ValueError(
            "generate_composite_boxel_runtime_configs: local_solver is only "
            "meaningful for the finite families (finite=True); the linear "
            "condensation has no local Newton."
        )

    pair_family = COMPOSITE_PAIR_FAMILY_FINITE if finite else (COMPOSITE_PAIR_FAMILY_LINEAR)
    mixture_family = (
        COMPOSITE_MIXTURE_FAMILY_FINITE if finite else (COMPOSITE_MIXTURE_FAMILY_LINEAR)
    )
    pair_kwargs: dict[str, Any] = {}
    if finite and local_solver is not None:
        pair_kwargs["local_solver"] = local_solver

    configs: list[CompositeRuntimeConfig] = []
    for pair in UNORDERED_PAIRS:
        plus, minus = plus_minus.get(pair, pair)
        configs.append(
            CompositeBoxelPairConfig(
                id=PAIR_RUNTIME[pair],
                plus_phase=plus,
                minus_phase=minus,
                family=pair_family,
                **pair_kwargs,
            )
        )
    configs.append(
        CompositeBoxelMixtureConfig(
            id=MULTIPHASE_RUNTIME,
            phase_ids=(0, 1, 2, 3),
            family=mixture_family,
        )
    )
    return configs


def _combo_phase_rejection_reasons(cfg: MaterialConfig) -> list[str]:
    """Reasons a physical phase cannot be a small-strain ComBo constituent (isotropic elastic only).

    A ``PF_model`` is allowed; ``spectral`` is honoured on pure voxels only. ``modal_amor`` is rejected
    (no composite modal split) unless ``PF_model.combo_scalar_fallback`` opts in to ``g(phi) C_eff``.
    """
    reasons: list[str] = []
    if str(cfg.type).strip().lower() != "elastic":
        reasons.append(f"type={cfg.type!r}")
    if cfg.Elastic is None:
        reasons.append("missing Elastic block")
    if cfg.Plastic is not None:
        reasons.append("plasticity")
    if cfg.orientation is not None:
        reasons.append("orientation")
    if cfg.Anisotropic is not None:
        reasons.append("Anisotropic")
    if cfg.HGO is not None:
        reasons.append("HGO")
    if cfg.Hill is not None:
        reasons.append("Hill")
    pf = cfg.PF_model
    if (
        pf is not None
        and getattr(pf, "mechanical_degradation", "isotropic") == "modal_amor"
        and not getattr(pf, "combo_scalar_fallback", False)
    ):
        reasons.append(
            "mechanical_degradation='modal_amor' (composite C_eff modal split is "
            "not implemented; scalar fallback under a modal label is forbidden unless "
            "PF_model.combo_scalar_fallback=True discloses the opt-in)"
        )
    return reasons


def _require_combo_physical_phase(
    phase_id: int,
    models: dict[int, Any],
    cfg_by_id: dict[int, MaterialConfig],
) -> None:
    if phase_id not in models:
        raise ValueError(f"composite boxel references missing physical material id={phase_id}")
    cfg = cfg_by_id[phase_id]
    reasons = _combo_phase_rejection_reasons(cfg)
    if reasons:
        raise ValueError(
            "composite boxel MVP requires small-strain isotropic elastic "
            f"physical phases; material id={phase_id} has {', '.join(reasons)}"
        )


def _finite_combo_constituent_rejection_reasons(law: Any, cfg: MaterialConfig) -> list[str]:
    """Finite ComBo gate: stateless PK1 law with ``reference_stress_scale() > 0`` and no orientation."""
    reasons: list[str] = []
    if getattr(law, "requires_history", False):
        reasons.append("requires_history=True (stateless laws only)")
    if not callable(getattr(law, "eval_pk1", None)):
        reasons.append("no callable eval_pk1(F)")
    scale_getter = getattr(law, "reference_stress_scale", None)
    if not callable(scale_getter):
        reasons.append("no reference_stress_scale() (the reference stress σ₀ is required)")
    else:
        try:
            scale = float(scale_getter())
        except Exception as exc:
            reasons.append(f"reference_stress_scale() raised {exc!r}")
        else:
            if not (math.isfinite(scale) and scale > 0.0):
                reasons.append(f"reference_stress_scale() must be finite and > 0, got {scale!r}")
    if cfg.orientation is not None:
        reasons.append("per-voxel material orientation (not supported)")
    if cfg.PF_model is not None:
        # ComBo-PF is small-strain only: degrading the cached finite laminate solve is a different model
        reasons.append(
            "phase-field (homogenized-boxel PF is small-strain only; use "
            "physics.mechanics.formulation='small_strain')"
        )
    return reasons


def _require_finite_combo_physical_phase(
    phase_id: int,
    models: dict[int, Any],
    cfg_by_id: dict[int, MaterialConfig],
) -> None:
    if phase_id not in models:
        raise ValueError(f"composite boxel references missing physical material id={phase_id}")
    reasons = _finite_combo_constituent_rejection_reasons(models[phase_id], cfg_by_id[phase_id])
    if reasons:
        raise ValueError(
            "finite-strain composite boxel requires stateless PK1 constituent "
            f"laws; material id={phase_id} "
            f"({type(models[phase_id]).__name__}) has: {'; '.join(reasons)}"
        )


def _attach_composite_runtime_materials(
    models: dict[int, Any],
    physical_configs: list[MaterialConfig],
    composite_materials: Sequence[CompositeRuntimeConfig],
) -> None:
    """Pass 2: resolve generated pair/mixture configs to descriptors after gating each referenced phase."""
    cfg_by_id = {cfg.id: cfg for cfg in physical_configs}
    for syn in composite_materials:
        if syn.id in models:
            raise ValueError(f"synthetic runtime id {syn.id} collides with a physical material")
        if isinstance(syn, CompositeBoxelPairConfig):
            if syn.family == COMPOSITE_PAIR_FAMILY_FINITE:
                _require_finite_combo_physical_phase(syn.plus_phase, models, cfg_by_id)
                _require_finite_combo_physical_phase(syn.minus_phase, models, cfg_by_id)
                options = (
                    LocalSolverOptions.from_mapping(syn.local_solver.model_dump())
                    if syn.local_solver is not None
                    else None
                )
            else:
                _require_combo_physical_phase(syn.plus_phase, models, cfg_by_id)
                _require_combo_physical_phase(syn.minus_phase, models, cfg_by_id)
                options = None
            models[syn.id] = CompositeBoxelPairDescriptor(
                phase_plus_id=syn.plus_phase,
                phase_minus_id=syn.minus_phase,
                constitutive_family=syn.family,
                local_solver=options,
            )
        elif isinstance(syn, CompositeBoxelMixtureConfig):
            for phase_id in syn.phase_ids:
                if syn.family == COMPOSITE_MIXTURE_FAMILY_FINITE:
                    _require_finite_combo_physical_phase(phase_id, models, cfg_by_id)
                else:
                    _require_combo_physical_phase(phase_id, models, cfg_by_id)
            models[syn.id] = CompositeBoxelMixtureDescriptor(
                phase_ids=tuple(syn.phase_ids),
                constitutive_family=syn.family,
            )
        else:
            raise TypeError(
                "composite_materials entries must be CompositeBoxelPairConfig "
                f"or CompositeBoxelMixtureConfig; got {type(syn).__name__}"
            )


class MaterialFactory:
    """Convert a list of :class:`MaterialConfig` into ticonstit material objects."""

    @staticmethod
    def create(
        materials: list[MaterialConfig],
        ti_type: ti.DataType = ti.f64,
        is_eng: int = 2,
        Stress_Update_Flag: str = "Closest_Point_Projection",
        formulation: Literal["small_strain", "finite_strain"] = "small_strain",
        *,
        composite_materials: Sequence[CompositeRuntimeConfig] | None = None,
    ) -> dict[int, Any]:
        """Build ``{material_id: constitutive_model}`` from typed configs.

        ``formulation='finite_strain'`` builds one material-frame ticonstit law per id (StVK, anisotropic,
        HGO, log-J Neo-Hookean, LogStrainJ2, LogStrainHill). ``composite_materials`` (runtime-generated,
        not user YAML) adds a second pass attaching pair/mixture descriptors.
        """
        if formulation not in ("small_strain", "finite_strain"):
            raise ValueError(
                f"MaterialFactory.create: unknown formulation {formulation!r}; "
                "expected 'small_strain' or 'finite_strain'."
            )
        for material in materials:
            _validate_spectral_mechanical_material(material, formulation)
        if composite_materials:
            # family/formulation cross-check: a mismatch would run the wrong physics
            finite_families = {
                COMPOSITE_PAIR_FAMILY_FINITE,
                COMPOSITE_MIXTURE_FAMILY_FINITE,
            }
            families = {syn.family for syn in composite_materials}
            if formulation == "finite_strain":
                linear = sorted(families - finite_families)
                if linear:
                    raise ValueError(
                        "MaterialFactory.create: formulation='finite_strain' "
                        "requires the finite composite families "
                        f"{sorted(finite_families)}; got {linear}."
                    )
                if ti_type != ti.f64:
                    # f64-only finite composite contract (construction-time half)
                    raise ValueError(
                        "MaterialFactory.create: the finite-strain composite-"
                        "boxel path is f64-only in the first release (frozen "
                        f"F0 dtype contract); got ti_type={ti_type!r}."
                    )
            else:
                finite = sorted(families & finite_families)
                if finite:
                    raise ValueError(
                        "MaterialFactory.create: the finite composite families "
                        f"{finite} require formulation='finite_strain'; got "
                        f"{formulation!r}."
                    )

        # finite strain: fail closed on unknown types rather than running StVK
        if formulation == "finite_strain":
            models: dict[int, Any] = {}
            for m in materials:
                m_type = str(m.type).strip().lower()
                if m_type in _FINITE_STRAIN_PLASTIC_TYPES:
                    if m_type == "logstrainhill":
                        models[m.id] = _build_log_strain_hill(m, ti_type)
                        continue
                    p = m.Plastic
                    if p is None:  # pragma: no cover - validator-guaranteed
                        raise ValueError(
                            f"Material id={m.id}: type='J2FiniteStrain' requires a "
                            "'Plastic' block with fields K, mu, H, tauy0."
                        )
                    models[m.id] = LogStrainJ2(
                        K=float(p.K),
                        mu=float(p.mu),
                        H=float(p.H),
                        tauy0=float(p.tauy0),
                        ti_type=ti_type,
                        stress_measure="pk1",
                    )
                    continue
                if m.Plastic is not None:
                    models[m.id] = _build_registered_finite_strain_associative(m, ti_type)
                    continue
                if m_type not in _FINITE_STRAIN_ELASTIC_TYPES:
                    raise NotImplementedError(
                        f"Material id={m.id}: finite_strain supports elastic types "
                        f"{sorted(_FINITE_STRAIN_ELASTIC_TYPES)} and plastic types "
                        f"{sorted(_FINITE_STRAIN_PLASTIC_TYPES)}; "
                        f"got type={m.type!r}."
                    )
                anisotropic = _anisotropic_elastic_block(m)
                if anisotropic is not None:
                    models[m.id] = _build_elastic_anisotropic(anisotropic, ti_type)
                    continue
                if m_type in ("hyperelastichgo", "hgo"):
                    models[m.id] = _build_hgo(m, ti_type)
                    continue
                if m_type == "hyperelasticneohookeanlogj":
                    models[m.id] = _build_neo_hookean_logj(m, ti_type)
                    continue
                K, mu = _bulk_shear_for_stvk(m)
                models[m.id] = StVenantKirchhoff(K=K, mu=mu, ti_type=ti_type, stress_measure="pk1")
            if composite_materials:
                _attach_composite_runtime_materials(models, materials, composite_materials)
            return models

        # small strain: build_materials infers 'evp' (no Cohesive/HyperElastic/GTN blocks here)
        builder_inputs = [_to_builder_dict(m) for m in materials]
        from ticonstit.Mat_Obj_builder import build_materials

        models = build_materials(
            builder_inputs,
            is_eng=is_eng,
            Stress_Update_Flag=Stress_Update_Flag,
            ti_type=ti_type,
        )
        for cfg, material in zip(materials, builder_inputs, strict=True):
            if cfg.Plastic is None or cfg.type == "J2FiniteStrain":
                continue
            legacy_model = models[cfg.id]
            criterion = criterion_component(material.get("Criterion"), ti_type=ti_type)
            stress_model = legacy_model.StressModel
            if (cfg.Criterion is not None and cfg.Criterion.model != "j2") or (
                cfg.Behaviour is not None
                and cfg.Behaviour.model == "AssociativeAnisotropicPlasticity"
            ):
                stress_model = _SmallStrainStressCarrier(stress_model)
            behaviour = build_evp_behaviour(
                material,
                stress_model=stress_model,
                criterion=criterion,
                context=_SmallStrainBehaviourContext(ti_type),
            )
            # expose the composed elastic/thermal carriers under the established name
            behaviour.StressModel = legacy_model.StressModel
            behaviour.requires_history = True
            models[cfg.id] = behaviour
        if composite_materials:
            _attach_composite_runtime_materials(models, materials, composite_materials)
        return models

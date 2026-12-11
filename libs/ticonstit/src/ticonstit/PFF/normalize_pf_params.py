r"""Config-time mapping of user-facing phase-field parameters to the ``UniPF_Frac`` argpack.

``normalize_pf_params(raw, ...)`` dispatches on ``raw["model"]``: ``canonical`` (coefficient
pass-through; ``xi``, ``a1`` and ``a2`` must be given), ``at2_miehe``, ``wu_pfczm`` (``a1 = 4 E Gc/(pi ell ft^2)``), ``smeared_cohesive``
and ``zhang_spall_pfczm`` (``a1 = 4 l_ch/(pi b)``, ``l_ch = K_vol Gf/ft^2``). Pure Python, so
kernels never branch on the parameterisation. ``pf_onset_convexity`` gives the apps the
onset-convexity floor on ``a1`` of any block of the unified family (per crack function, presets
and ``canonical`` alike); ``pfczm_length_scale`` and ``pfczm_resolution_message`` add the
PF-CZM rules: the largest admissible ``b``, the advisory ``b <= l_ch/4`` and the resolution
``h <= b/5``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_MODEL_REGISTRY: dict[str, Any] = {}

# Exact quadratic AT1 in the rational degradation, since (1-d)^2 + 2d(1 - d/2) == 1. Consumers
# must opt into it; ``canonical`` does not infer a law from xi. see lesson L312
QUADRATIC_AT1_PROFILE: dict[str, float] = {
    "xi": 1.0,
    "m": 2.0,
    "a1": 2.0,
    "a2": -0.5,
    "a3": 0.0,
    "c_alpha": 8.0 / 3.0,
}


def normalize_pf_params(
    raw: dict[str, Any],
    *,
    elastic_E: float | None = None,
    elastic_K: float | None = None,
    eos_Kvol: float | None = None,
) -> dict[str, Any]:
    """Canonicalize user-facing PF parameters to the ``UniPF_Frac.fill_params`` dict.

    ``elastic_E`` calibrates Wu-type models; ``elastic_K`` (``E/(3(1-2nu))``) is the fallback
    volumetric tangent for Zhang spall, ``eos_Kvol`` (``-dp/d(V/V)``) takes precedence unless
    ``volumetric_tangent="elastic_bulk"``. Returns exactly the canonical keys, except that
    ``smeared_cohesive`` adds a nested ``"smeared_cohesive"`` block (strict schemas must drop it).

    Raises:
        ValueError: unknown model, missing required fields, or no volumetric tangent source.
    """
    model = raw.get("model", "canonical")
    normalizer = _MODEL_REGISTRY.get(model)
    if normalizer is None:
        raise ValueError(
            f"Unknown PF parameter model {model!r}. Supported models: {sorted(_MODEL_REGISTRY)}"
        )
    return normalizer(
        raw,
        elastic_E=elastic_E,
        elastic_K=elastic_K,
        eos_Kvol=eos_Kvol,
    )


def _resolve_volumetric_tangent(
    raw: dict[str, Any],
    *,
    elastic_K: float | None,
    eos_Kvol: float | None,
) -> float:
    """Resolve the Zhang spall volumetric tangent source."""
    choice = raw.get("volumetric_tangent")
    if choice not in (None, "eos", "elastic_bulk"):
        raise ValueError("volumetric_tangent must be one of: 'eos', 'elastic_bulk'")

    if choice == "eos":
        if eos_Kvol is not None:
            logger.debug(
                "Zhang spall: using user-selected EOS volumetric tangent Kvol=%.6e",
                eos_Kvol,
            )
            return eos_Kvol
        if elastic_K is not None:
            logger.warning(
                "Zhang spall: volumetric_tangent='eos' was requested, but no "
                "EOS volumetric tangent is available; falling back to elastic "
                "bulk modulus K=%.6e as approximation for -dp/d(V/V).",
                elastic_K,
            )
            return elastic_K
        raise ValueError(
            "model='zhang_spall_pfczm' requested volumetric_tangent='eos', "
            "but eos_Kvol is unavailable and no elastic_K fallback was provided."
        )

    if choice == "elastic_bulk":
        if elastic_K is None:
            raise ValueError(
                "model='zhang_spall_pfczm' requested "
                "volumetric_tangent='elastic_bulk', but elastic_K was not provided."
            )
        if eos_Kvol is not None:
            logger.warning(
                "Zhang spall: volumetric_tangent='elastic_bulk' was requested "
                "even though an EOS volumetric tangent is available; using the "
                "elastic bulk modulus K=%.6e per user choice. The EOS tangent "
                "should be used for EOS-based spall calibration.",
                elastic_K,
            )
        else:
            logger.warning(
                "Zhang spall: no EOS available; using elastic bulk modulus "
                "K=%.6e as approximation for -dp/d(V/V). This is an "
                "approximation, not the same as the EOS-based spall calibration "
                "in Zhang 2023.",
                elastic_K,
            )
        return elastic_K

    if eos_Kvol is not None:
        logger.debug("Zhang spall: using EOS volumetric tangent Kvol=%.6e", eos_Kvol)
        return eos_Kvol
    if elastic_K is not None:
        logger.warning(
            "Zhang spall: no EOS available; falling back to elastic bulk "
            "modulus K=%.6e as approximation for -dp/d(V/V). This is an "
            "approximation, not the same as the EOS-based spall calibration "
            "in Zhang 2023.",
            elastic_K,
        )
        return elastic_K
    raise ValueError(
        "model='zhang_spall_pfczm' requires a volumetric tangent source: "
        "provide either eos_Kvol (from EOS) or elastic_K (bulk modulus). "
        "Set volumetric_tangent='elastic_bulk' or 'eos' in the YAML config."
    )


#: Coefficients a ``canonical`` card must state. ``canonical`` selects no law, and a missing
#: ``xi``, ``a1`` or ``a2`` would silently select one: the former defaults (xi, a1, a2) =
#: (1, 1, 0) are not the quadratic degradation and match no published law. ``m = 2`` and
#: ``a3 = 0`` stay defaulted: with ``a1`` and ``a2`` stated they complete the quadratic
#: degradation and Wu's linear softening, and a card meaning another law has to state its
#: ``a1`` and ``a2`` anyway.
CANONICAL_REQUIRED_COEFFICIENTS: tuple[str, ...] = ("xi", "a1", "a2")

# Order of the canonical argpack keys after Gc and ell.
_CANONICAL_KEYS: tuple[str, ...] = (
    "kappa",
    "xi",
    "m",
    "a1",
    "a2",
    "a3",
    "eta_d",
    "c_alpha",
    "dev_degradation_beta",
)

# The optional keys default to the UniPF_Frac.fill_params values, so a canonical card reaches
# the kernels unchanged. fill_params keeps numeric defaults for xi, a1 and a2 as well: it builds
# the argpack of a UniPF_Frac constructed directly, not a material card.
_CANONICAL_DEFAULTS: dict[str, float] = {
    "kappa": 1e-6,
    "m": 2.0,
    "a3": 0.0,
    "eta_d": 0.0,
    "c_alpha": 0.0,  # 0: UniPF_Frac computes it
    "dev_degradation_beta": 1.0,
}

#: The presets that select a published law, as named in the canonical error message.
PF_PRESET_LAWS: dict[str, str] = {
    "at2_miehe": "AT2 (xi = 0, omega = (1-d)^2, c_alpha = 2) from Gc, ell",
    "wu_pfczm": (
        "Wu's PF-CZM (xi = 2, a1 = 4 E Gc/(pi ell ft^2), m, a2, a3 from softening) "
        "from Gc, ell, ft, softening"
    ),
    "zhang_spall_pfczm": (
        "Zhang 2023 spall PF-CZM (xi = 2, m = 2.5, a2 = 0.1748, a1 = 4 l_ch/(pi b)) from Gf, ft, b"
    ),
    "smeared_cohesive": "the mixed-mode cohesive interface (xi = 2, linear softening)",
}


def canonical_missing_coefficients(raw: dict[str, Any]) -> list[str]:
    """The coefficients of :data:`CANONICAL_REQUIRED_COEFFICIENTS` a canonical card leaves unset."""
    return [key for key in CANONICAL_REQUIRED_COEFFICIENTS if raw.get(key) is None]


def canonical_coefficients_message(
    missing: list[str] | tuple[str, ...],
    *,
    subject: str = "model='canonical'",
    presets: tuple[str, ...] | None = None,
) -> str:
    """Explain why a canonical card must state ``xi``, ``a1`` and ``a2``.

    ``presets`` names the presets the caller accepts (default: all of :data:`PF_PRESET_LAWS`).
    """
    names = tuple(PF_PRESET_LAWS) if presets is None else presets
    preset_text = "; ".join(f"model: {name} is {PF_PRESET_LAWS[name]}" for name in names)
    return (
        f"{subject} does not state {', '.join(missing)}. model: canonical is a coefficient "
        "pass-through and does not select a law, so a card must state xi, a1 and a2 (m = 2 and "
        "a3 = 0 are defaulted). The quadratic degradation omega = (1-d)^2 is m = 2, a1 = 2, "
        "a2 = -0.5, a3 = 0: with xi = 1 it is AT1, with xi = 0 AT2. Presets that select a "
        f"published law: {preset_text}."
    )


def _normalize_canonical(
    raw: dict[str, Any],
    *,
    elastic_E: float | None = None,
    elastic_K: float | None = None,
    eos_Kvol: float | None = None,
) -> dict[str, Any]:
    """Pass-through: ``Gc``, ``ell``, ``xi``, ``a1`` and ``a2`` are required, the other
    canonical keys take the ``UniPF_Frac.fill_params`` defaults."""
    if "Gc" not in raw:
        raise ValueError("model='canonical' requires 'Gc'")
    if "ell" not in raw:
        raise ValueError("model='canonical' requires 'ell'")
    missing = canonical_missing_coefficients(raw)
    if missing:
        raise ValueError(canonical_coefficients_message(missing))

    result: dict[str, Any] = {}
    result["Gc"] = float(raw["Gc"])
    result["ell"] = float(raw["ell"])
    for key in _CANONICAL_KEYS:
        if key in CANONICAL_REQUIRED_COEFFICIENTS:
            result[key] = float(raw[key])
        else:
            result[key] = float(raw.get(key, _CANONICAL_DEFAULTS[key]))
    return result


_MODEL_REGISTRY["canonical"] = _normalize_canonical


def _normalize_at2_miehe(
    raw: dict[str, Any],
    *,
    elastic_E: float | None = None,
    elastic_K: float | None = None,
    eos_Kvol: float | None = None,
) -> dict[str, Any]:
    r"""AT2/Miehe: ``xi = 0`` and ``(m, a1, a2, a3) = (2, 2, -1/2, 0)`` give ``alpha = d^2``,
    ``omega = (1-d)^2``; ``c_alpha = 2``."""
    del elastic_E, elastic_K, eos_Kvol
    missing = [key for key in ("Gc", "ell") if raw.get(key) is None]
    if missing:
        raise ValueError(f"model='at2_miehe' requires: {', '.join(missing)}")

    return {
        "Gc": float(raw["Gc"]),
        "ell": float(raw["ell"]),
        "kappa": float(raw.get("kappa", 1e-8)),
        "xi": 0.0,
        "m": 2.0,
        "a1": 2.0,
        "a2": -0.5,
        "a3": 0.0,
        "eta_d": float(raw.get("eta_d", 0.0)),
        "c_alpha": 2.0,
        "dev_degradation_beta": float(raw.get("dev_degradation_beta", 1.0)),
    }


_MODEL_REGISTRY["at2_miehe"] = _normalize_at2_miehe


_WU_SOFTENING_COEFFICIENTS: dict[str, tuple[float, float, float]] = {
    # (m, a2, a3) with P(d) = 1 + a2 d + a3 d^2.
    "linear": (2.0, -0.5, 0.0),
    "exponential": (2.5, 2.0 ** (5.0 / 3.0) - 3.0, 0.0),
    "cornelissen": (2.0, 1.3868, 0.6567),
}


def _normalize_wu_pfczm(
    raw: dict[str, Any],
    *,
    elastic_E: float | None = None,
    elastic_K: float | None = None,
    eos_Kvol: float | None = None,
) -> dict[str, Any]:
    r"""Wu PF-CZM: ``xi = 2``, ``a1 = 4 E Gc/(pi ell ft^2)``, ``(m, a2, a3)`` from ``softening``."""
    missing = [key for key in ("Gc", "ell", "ft") if raw.get(key) is None]
    if missing:
        raise ValueError(f"model='wu_pfczm' requires: {', '.join(missing)}")
    if elastic_E is None:
        raise ValueError(
            "model='wu_pfczm' requires elastic_E (Young's modulus) from the material Elastic block"
        )

    Gc = float(raw["Gc"])
    ell = float(raw["ell"])
    ft = float(raw["ft"])
    E = float(elastic_E)
    values = {"Gc": Gc, "ell": ell, "ft": ft, "elastic_E": E}
    for name, value in values.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"model='wu_pfczm' requires finite {name} > 0; got {value!r}")

    xi = float(raw.get("xi", 2.0))
    if xi != 2.0:
        raise ValueError(f"model='wu_pfczm' requires xi=2.0; got {xi!r}")

    softening = str(raw.get("softening", "linear")).strip().lower()
    try:
        m, a2, a3 = _WU_SOFTENING_COEFFICIENTS[softening]
    except KeyError as exc:
        raise ValueError(
            "model='wu_pfczm' softening must be one of: "
            f"{', '.join(sorted(_WU_SOFTENING_COEFFICIENTS))}; got {softening!r}"
        ) from exc

    a1 = 4.0 * E * Gc / (math.pi * ell * ft * ft)
    logger.info(
        "Wu PF-CZM normalization: Gc=%.4e, ell=%.4e, ft=%.4e, E=%.4e, "
        "softening=%s -> a1=%.6e, a2=%.6e, a3=%.6e",
        Gc,
        ell,
        ft,
        E,
        softening,
        a1,
        a2,
        a3,
    )
    return {
        "Gc": Gc,
        "ell": ell,
        "kappa": float(raw.get("kappa", 1e-8)),
        "xi": 2.0,
        "m": m,
        "a1": a1,
        "a2": a2,
        "a3": a3,
        "eta_d": float(raw.get("eta_d", 0.0)),
        "c_alpha": math.pi,
        "dev_degradation_beta": float(raw.get("dev_degradation_beta", 1.0)),
    }


_MODEL_REGISTRY["wu_pfczm"] = _normalize_wu_pfczm

# (m, a2, a3) of the Zhang 2023 spall law; a2 = 2^(5/3) - 3 to four digits, as Wu's exponential.
_ZHANG_SPALL_COEFFICIENTS: tuple[float, float, float] = (2.5, 0.1748, 0.0)


# Neutral defaults: sigma_s = sigma_n and G_IIc = G_Ic make the mode-mix blends inert.
SMEARED_COHESIVE_DEFAULT_BETA: float = 100.0
SMEARED_COHESIVE_DEFAULT_BK_ETA: float = 1.0


def _normalize_smeared_cohesive(
    raw: dict[str, Any],
    *,
    elastic_E: float | None = None,
    elastic_K: float | None = None,
    eos_Kvol: float | None = None,
) -> dict[str, Any]:
    r"""Smeared mixed-mode (bilinear / Benzeggagh-Kenane) cohesive interface for composite boxels.

    Returns the Wu linear-softening argpack at ``ft = sigma_n`` (``a1_ref = 4 E Gc/(pi ell
    sigma_n^2)``, used only where a boxel has no interface normal; pair boxels compute their own
    ``a1(x)``) plus a ``"smeared_cohesive"`` block with ``kappa_Gamma = kappa/beta``. Optional:
    ``sigma_s`` (= sigma_n), ``G_IIc`` (= Gc), ``bk_eta`` (1), ``beta`` (100).
    """
    missing = [key for key in ("Gc", "ell", "sigma_n") if raw.get(key) is None]
    if missing:
        raise ValueError(f"model='smeared_cohesive' requires: {', '.join(missing)}")
    if elastic_E is None:
        raise ValueError(
            "model='smeared_cohesive' requires elastic_E (the reference "
            "calibration modulus for a1_ref) from the composite PF block"
        )
    Gc = float(raw["Gc"])
    ell = float(raw["ell"])
    sigma_n = float(raw["sigma_n"])
    sigma_s = float(raw["sigma_s"]) if raw.get("sigma_s") is not None else sigma_n
    G_IIc = float(raw["G_IIc"]) if raw.get("G_IIc") is not None else Gc
    bk_eta = (
        float(raw["bk_eta"]) if raw.get("bk_eta") is not None else SMEARED_COHESIVE_DEFAULT_BK_ETA
    )
    beta = float(raw["beta"]) if raw.get("beta") is not None else SMEARED_COHESIVE_DEFAULT_BETA
    E = float(elastic_E)
    kappa = float(raw.get("kappa", 1e-8))
    values = {
        "Gc": Gc,
        "ell": ell,
        "sigma_n": sigma_n,
        "sigma_s": sigma_s,
        "G_IIc": G_IIc,
        "bk_eta": bk_eta,
        "beta": beta,
        "elastic_E": E,
    }
    for name, value in values.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"model='smeared_cohesive' requires finite {name} > 0; got {value!r}")
    if not (0.0 <= kappa < 1.0):
        raise ValueError(f"model='smeared_cohesive' requires 0 <= kappa < 1; got {kappa!r}")

    xi = float(raw.get("xi", 2.0))
    if xi != 2.0:
        raise ValueError(f"model='smeared_cohesive' requires xi=2.0; got {xi!r}")
    softening = str(raw.get("softening", "linear")).strip().lower()
    if softening != "linear":
        raise ValueError(
            "model='smeared_cohesive' is the bilinear cohesive envelope, i.e. "
            f"softening='linear'; got {softening!r}"
        )
    m, a2, a3 = _WU_SOFTENING_COEFFICIENTS["linear"]

    a1_ref = 4.0 * E * Gc / (math.pi * ell * sigma_n * sigma_n)
    logger.info(
        "smeared-cohesive normalization: Gc=%.4e, ell=%.4e, sigma_n=%.4e, "
        "sigma_s=%.4e, G_IIc=%.4e, bk_eta=%.3f, beta=%.1f, E=%.4e -> a1_ref=%.6e",
        Gc,
        ell,
        sigma_n,
        sigma_s,
        G_IIc,
        bk_eta,
        beta,
        E,
        a1_ref,
    )
    return {
        "Gc": Gc,
        "ell": ell,
        "kappa": kappa,
        "xi": 2.0,
        "m": m,
        "a1": a1_ref,
        "a2": a2,
        "a3": a3,
        "eta_d": float(raw.get("eta_d", 0.0)),
        "c_alpha": math.pi,
        "dev_degradation_beta": float(raw.get("dev_degradation_beta", 1.0)),
        "smeared_cohesive": {
            "sigma_n": sigma_n,
            "sigma_s": sigma_s,
            "G_Ic": Gc,
            "G_IIc": G_IIc,
            "bk_eta": bk_eta,
            "beta": beta,
            "kappa_Gamma": kappa / beta,
            "E_ref": E,
        },
    }


_MODEL_REGISTRY["smeared_cohesive"] = _normalize_smeared_cohesive


def _normalize_zhang_spall(
    raw: dict[str, Any],
    *,
    elastic_E: float | None = None,
    elastic_K: float | None = None,
    eos_Kvol: float | None = None,
) -> dict[str, Any]:
    r"""Zhang 2023 spall PF-CZM: ``Gc = Gf``, ``ell = b``, ``xi = 2``, ``m = 2.5``, ``a2 = 0.1748``,
    ``a1 = a_t = 4 l_ch/(pi b)`` with ``l_ch = K_vol Gf/ft^2`` (Zhang Eq. 17, Wu 2017 Eq. 3.19a).

    With this ``a_t`` damage nucleates when the tensile mean stress reaches ``ft``
    (``a_t ft^2/(2 K_vol) = 2 Gf/(pi b)`` at ``d = 0``)."""
    missing = []
    for key in ("Gf", "ft", "b"):
        if key not in raw:
            missing.append(key)
    if missing:
        raise ValueError(f"model='zhang_spall_pfczm' requires: {', '.join(missing)}")

    Gf = float(raw["Gf"])
    ft = float(raw["ft"])
    b = float(raw["b"])

    Kvol = _resolve_volumetric_tangent(raw, elastic_K=elastic_K, eos_Kvol=eos_Kvol)

    lch = Kvol * Gf / (ft * ft)
    a_t = 4.0 * lch / (math.pi * b)

    logger.info(
        "Zhang spall normalization: Gf=%.4e, ft=%.4e, b=%.4e, Kvol=%.4e → lch=%.4e, a_t=%.6e",
        Gf,
        ft,
        b,
        Kvol,
        lch,
        a_t,
    )

    m, a2, a3 = _ZHANG_SPALL_COEFFICIENTS
    return {
        "Gc": Gf,
        "ell": b,
        "kappa": float(raw.get("kappa", 1e-8)),
        "xi": 2.0,
        "m": m,
        "a1": a_t,
        "a2": a2,
        "a3": a3,
        "eta_d": float(raw.get("eta_d", 0.0)),
        "c_alpha": math.pi,
        "dev_degradation_beta": float(raw.get("dev_degradation_beta", 1.0)),
    }


_MODEL_REGISTRY["zhang_spall_pfczm"] = _normalize_zhang_spall


# ---------------------------------------------------------------------------
# Length-scale rules of the PF-CZM presets
# ---------------------------------------------------------------------------

#: Advisory upper bound ``b <= l_ch/4`` (``a1 >= 16/pi``). Published PF-CZM results use
#: ``b`` between about 0.1 and 0.38 of ``l_ch``; length-scale insensitivity is not
#: established for a larger ``b``.
PFCZM_ADVISORY_B_OVER_LCH: float = 0.25

#: Resolution rule ``h <= b/5``; the PF-CZM papers use ``h`` between ``b/5`` and ``b/10``.
PFCZM_RESOLUTION_B_OVER_H: float = 5.0


class PFCZMLengthScaleWarning(UserWarning):
    """A phase-field law runs although its local energy is non-convex at damage onset (with
    ``allow_pfczm_nonconvex_onset``), its ``xi = 0`` path jumps, a PF-CZM length scale ``b`` is
    large for its ``l_ch``, or the mesh does not resolve ``b``. Despite the name it covers every
    law of the unified family, ``canonical`` cards included."""


def onset_convexity_a1_min(xi: float, m: float, a2: float) -> float | None:
    r"""Smallest ``a1`` for which the local energy of the unified family is convex at onset.

    ``f(d; H) = c alpha(d) + H omega(d)`` with ``alpha = xi d + (1 - xi) d^2`` and
    ``omega = (1-d)^m/((1-d)^m + a1 d (1 + a2 d + a3 d^2))`` has ``omega'(0) = -a1`` and
    ``omega''(0) = 2 a1 (a1 - m - a2)``. Damage starts where ``f'(0; H) = 0``, at
    ``H_c = xi c/a1``, and ``f''(0; H_c) = 2c (1 - xi + xi (a1 - m - a2))``, which is
    non-negative for ``a1 >= m + a2 + 1 - 1/xi``: ``m + a2`` for ``xi = 1`` (AT1) and
    ``m + a2 + 1/2`` for ``xi = 2`` (PF-CZM); ``a3`` does not enter. ``xi = 0`` (AT2) has no
    threshold (``H_c = 0``, ``f''(0; 0) = 2c > 0``), so no floor applies and None is returned;
    see :func:`homogeneous_path_jump` for that case. Below the floor the local damage jumps
    from 0 to a finite value instead of growing continuously. The schemas admit only
    ``xi`` in {0, 1, 2}; the formula holds for any ``xi`` in (0, 2].
    """
    xi = float(xi)
    if xi == 0.0:
        return None
    if xi == 1.0:
        return float(m) + float(a2)
    if xi == 2.0:
        return float(m) + float(a2) + 0.5
    return float(m) + float(a2) + 1.0 - 1.0 / xi


def pfczm_onset_convexity_a1_min(m: float, a2: float) -> float:
    r"""The onset-convexity floor of the PF-CZM crack function ``alpha = 2d - d^2``.

    ``H_c = 2c/a1`` and ``f''(0; H_c) = 2c (2 (a1 - m - a2) - 1)``, so ``a1 >= m + a2 + 1/2``
    (:func:`onset_convexity_a1_min` with ``xi = 2``).
    """
    return float(m) + float(a2) + 0.5


def homogeneous_path_jump(
    xi: float, m: float, a1: float, a2: float, a3: float, *, samples: int = 4000
) -> tuple[float, float] | None:
    r"""First damage at which the homogeneous local response jumps, as ``(d, H/c)``, or None.

    Minimising ``f(d; H) = c alpha(d) + H omega(d)`` at a fixed drive gives the path
    ``H(d)/c = -alpha'(d)/omega'(d)``; ``f''(d; H(d)) >= 0`` on the path exactly where ``H(d)``
    does not decrease. Where ``H(d)`` turns down (or ``omega'`` stops being negative) the local
    damage jumps to the other branch. The path is sampled on ``0 < d <= 0.99``; the returned
    ``d`` is the sample where ``H`` peaks. Used for ``xi = 0``, which has no onset floor: there
    the path starts stable for any ``a1 > 0`` (``dH/dd(0) = 2c/a1``), and the loss of
    convexity at ``d = 0`` (at ``H = c/(a1 (m + a2 - a1))`` when ``a1 < m + a2``) is not a jump,
    because damage is already positive by then.
    """
    import numpy as np

    xi, m, a1, a2, a3 = (float(v) for v in (xi, m, a1, a2, a3))
    d = np.linspace(0.99 / samples, 0.99, samples)
    one_minus_d = 1.0 - d
    num = one_minus_d**m
    dnum = -m * one_minus_d ** (m - 1.0)
    poly = 1.0 + a2 * d + a3 * d * d
    den = num + a1 * d * poly
    dden = dnum + a1 * (poly + d * (a2 + 2.0 * a3 * d))
    domega = (dnum * den - num * dden) / (den * den)
    dalpha = xi + 2.0 * (1.0 - xi) * d
    with np.errstate(divide="ignore", invalid="ignore"):
        drive = -dalpha / domega
    bad = ~(domega < 0.0)
    bad[:-1] |= drive[1:] < drive[:-1] * (1.0 - 1e-9)
    if not bad.any():
        return None
    i = int(np.argmax(bad))
    if not domega[i] < 0.0:
        return (float(d[i]), float(drive[i - 1]) if i > 0 else 0.0)
    return (float(d[i]), float(drive[i]))


def pfczm_law_coefficients(model: str, softening: str | None = None) -> tuple[float, float, float]:
    """``(m, a2, a3)`` of a PF-CZM preset: ``wu_pfczm`` by ``softening``, or ``zhang_spall_pfczm``."""
    if model == "zhang_spall_pfczm":
        return _ZHANG_SPALL_COEFFICIENTS
    if model == "wu_pfczm":
        return _WU_SOFTENING_COEFFICIENTS[str(softening or "linear").strip().lower()]
    raise ValueError(f"pfczm_law_coefficients: {model!r} is not a PF-CZM preset")


@dataclass(frozen=True)
class PFCZMLengthScale:
    """``a1 = 4 l_ch/(pi b)`` of one PF-CZM block and the length-scale rules it is held to.

    ``b_key`` is the user-facing name of ``b`` (``ell`` for ``wu_pfczm``, ``b`` for
    ``zhang_spall_pfczm``); ``a1_min = m + a2 + 1/2`` is the onset-convexity floor.
    """

    model: str
    softening: str | None
    b_key: str
    b: float
    l_ch: float
    l_ch_text: str
    a1: float
    a1_min: float

    @property
    def b_max(self) -> float:
        """Largest ``b`` that meets the floor, ``4 l_ch/(pi a1_min)``."""
        return 4.0 * self.l_ch / (math.pi * self.a1_min)

    @property
    def floor_satisfied(self) -> bool:
        """``a1 >= m + a2 + 1/2``: the local energy is convex at damage onset."""
        return self.a1 >= self.a1_min

    @property
    def advisory_satisfied(self) -> bool:
        """``b <= l_ch/4``, inside the range the published PF-CZM results cover."""
        return self.b <= PFCZM_ADVISORY_B_OVER_LCH * self.l_ch

    def _describe(self, subject: str) -> str:
        law = f", softening={self.softening or 'linear'}" if self.model == "wu_pfczm" else ""
        return (
            f"{subject} (model={self.model}{law}): a1 = 4 l_ch/(pi {self.b_key}) = {self.a1:.4g} "
            f"with l_ch = {self.l_ch_text} = {self.l_ch:.4g} and {self.b_key} = {self.b:.4g}."
        )

    def floor_message(self, subject: str) -> str:
        """Explain a violated floor; ``subject`` names the block, e.g. ``material id=2 PF_model.params``."""
        return (
            f"{self._describe(subject)} It is below m + a2 + 1/2 = {self.a1_min:.4g}, so the "
            "local damage energy is concave at damage onset and damage jumps from 0 instead of "
            "growing continuously: the result is not the cohesive law the preset names. "
            f"{self.b_key} <= {self.b_max:.4g} meets the floor; a smaller {self.b_key} needs a "
            "mesh fine enough to resolve it."
        )

    def advisory_message(self, subject: str) -> str:
        """Explain a ``b`` above ``l_ch/4`` that still meets the floor."""
        return (
            f"{self._describe(subject)} {self.b_key} is above l_ch/4 = "
            f"{PFCZM_ADVISORY_B_OVER_LCH * self.l_ch:.4g} (a1 < 16/pi = {16.0 / math.pi:.4g}). "
            f"Published PF-CZM results use {self.b_key} between about 0.1 and 0.38 of l_ch; "
            f"length-scale insensitivity is not established for a larger {self.b_key}."
        )


def pfczm_length_scale(
    raw: dict[str, Any],
    *,
    elastic_E: float | None = None,
    elastic_K: float | None = None,
    eos_Kvol: float | None = None,
) -> PFCZMLengthScale | None:
    """Return the length-scale data of a ``wu_pfczm`` or ``zhang_spall_pfczm`` block.

    ``raw`` holds the user-facing keys; the moduli are those ``normalize_pf_params`` receives,
    and the Zhang volumetric tangent is chosen the same way. Returns None for other models and
    for incomplete inputs (validation reports those).
    """
    model = raw.get("model")
    try:
        if model == "wu_pfczm":
            if elastic_E is None:
                return None
            ft = float(raw["ft"])
            l_ch = float(elastic_E) * float(raw["Gc"]) / (ft * ft)
            b_key, l_ch_text = "ell", "E Gc/ft^2"
        elif model == "zhang_spall_pfczm":
            if raw.get("volumetric_tangent") == "elastic_bulk":
                K = elastic_K
            else:
                K = eos_Kvol if eos_Kvol is not None else elastic_K
            if K is None:
                return None
            ft = float(raw["ft"])
            l_ch = float(K) * float(raw["Gf"]) / (ft * ft)
            b_key, l_ch_text = "b", "K_vol Gf/ft^2"
        else:
            return None
        b = float(raw[b_key])
        softening = raw.get("softening") if model == "wu_pfczm" else None
        m, a2, _a3 = pfczm_law_coefficients(model, softening)
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(l_ch) and l_ch > 0.0 and math.isfinite(b) and b > 0.0):
        return None
    return PFCZMLengthScale(
        model=model,
        softening=softening,
        b_key=b_key,
        b=b,
        l_ch=l_ch,
        l_ch_text=l_ch_text,
        a1=4.0 * l_ch / (math.pi * b),
        a1_min=pfczm_onset_convexity_a1_min(m, a2),
    )


#: ``(m, a1, a2, a3)`` of the quadratic degradation ``omega = (1-d)^2``, admissible for every
#: ``xi`` (``f''(0; H_c)`` is ``2c``, ``c`` and ``0`` for ``xi`` = 0, 1, 2).
QUADRATIC_DEGRADATION: tuple[float, float, float, float] = (2.0, 2.0, -0.5, 0.0)

_DEFAULT_C_ALPHA = {0.0: 2.0, 1.0: 8.0 / 3.0, 2.0: math.pi}


def _crack_function_text(xi: float) -> str:
    return {0.0: "alpha = d^2", 1.0: "alpha = d", 2.0: "alpha = 2d - d^2"}.get(
        xi, f"alpha = {xi:g} d + {1.0 - xi:g} d^2"
    )


def _floor_text(xi: float) -> str:
    return {1.0: "m + a2", 2.0: "m + a2 + 1/2"}.get(xi, f"m + a2 + 1 - 1/{xi:g}")


@dataclass(frozen=True)
class PFOnsetConvexity:
    """The unified-family law ``(xi, m, a1, a2, a3)`` of one phase-field block and its
    onset-convexity floor.

    ``a1_min`` is :func:`onset_convexity_a1_min` (None for ``xi = 0``); ``path_jump`` is
    :func:`homogeneous_path_jump` for ``xi = 0`` (``(d, H)`` with ``H`` in drive units), else
    None. ``defaulted`` lists the coefficients a ``canonical`` card left to the defaults.
    ``length_scale`` is set for the PF-CZM presets, whose floor and messages it supplies.
    """

    model: str
    xi: float
    m: float
    a1: float
    a2: float
    a3: float
    c: float
    a1_min: float | None
    path_jump: tuple[float, float] | None = None
    defaulted: tuple[str, ...] = ()
    length_scale: PFCZMLengthScale | None = None

    @property
    def onset_drive(self) -> float | None:
        """``H_c = xi c/a1``, the drive at which damage starts (None when ``a1 <= 0``)."""
        return self.xi * self.c / self.a1 if self.a1 > 0.0 else None

    @property
    def floor_satisfied(self) -> bool:
        """The local energy is convex at damage onset (always true for ``xi = 0``)."""
        if self.length_scale is not None:
            return self.length_scale.floor_satisfied
        return self.a1_min is None or self.a1 >= self.a1_min

    def _law(self, subject: str) -> str:
        coefficients = (
            f"m = {self.m:.4g}, a1 = {self.a1:.4g}, a2 = {self.a2:.4g}, a3 = {self.a3:.4g}"
        )
        if self.defaulted:
            coefficients += f"; {', '.join(self.defaulted)} not set on the card: canonical defaults"
        return (
            f"{subject} (model={self.model}, xi={self.xi:g}: {_crack_function_text(self.xi)}, "
            f"omega = (1-d)^m/((1-d)^m + a1 d (1 + a2 d + a3 d^2)) with {coefficients})"
        )

    def floor_message(self, subject: str) -> str:
        """Explain a violated floor; ``subject`` names the block, e.g. ``material id=2 PF_model.params``."""
        if self.length_scale is not None:
            return self.length_scale.floor_message(subject)
        onset = self.onset_drive
        onset_text = (
            f"damage starts at H_c = xi Gc/(c_alpha ell a1) = {onset:.4g}"
            if onset is not None
            else "a1 <= 0 gives no finite onset drive"
        )
        return (
            f"{self._law(subject)}: a1 = {self.a1:.4g} is below {_floor_text(self.xi)} = "
            f"{self.a1_min:.4g}, the smallest a1 for which the local damage energy is convex at "
            f"damage onset ({onset_text}). Below it damage jumps from 0 to a finite value "
            "instead of growing continuously. Coefficients that meet the floor include the "
            "quadratic degradation omega = (1-d)^2: m = 2, a1 = 2, a2 = -0.5, a3 = 0."
        )

    def advisory_message(self, subject: str) -> str | None:
        """A warning for a law that meets the floor, or None: the PF-CZM ``b <= l_ch/4``
        advisory, or the jump of an ``xi = 0`` path."""
        if self.length_scale is not None:
            if self.length_scale.floor_satisfied and not self.length_scale.advisory_satisfied:
                return self.length_scale.advisory_message(subject)
            return None
        if self.path_jump is None:
            return None
        d_jump, drive = self.path_jump
        return (
            f"{self._law(subject)}: xi = 0 has no onset floor (damage starts at H = 0+, where "
            "the local energy is convex for any a1 > 0), but on the homogeneous path "
            "H(d) = -Gc/(c_alpha ell) alpha'(d)/omega'(d) the drive stops increasing at "
            f"d = {d_jump:.3g} (H = {drive:.4g}), so the local damage jumps there instead of "
            "growing continuously. The quadratic degradation (m = 2, a1 = 2, a2 = -0.5, a3 = 0) "
            "has no jump."
        )


def pf_onset_convexity(
    raw: dict[str, Any],
    *,
    elastic_E: float | None = None,
    elastic_K: float | None = None,
    eos_Kvol: float | None = None,
) -> PFOnsetConvexity | None:
    """The unified-family law of a phase-field block and its onset-convexity floor.

    ``raw`` holds the user-facing keys of any model; the moduli are those
    ``normalize_pf_params`` receives. ``wu_pfczm`` and ``zhang_spall_pfczm`` carry their
    :class:`PFCZMLengthScale`; ``canonical`` and ``at2_miehe`` are read from the normalised
    coefficients. Returns None for ``smeared_cohesive`` (pair boxels compute their own
    ``a1(x)``) and for inputs that cannot be normalised (validation reports those).
    """
    model = raw.get("model", "canonical")
    if model in ("wu_pfczm", "zhang_spall_pfczm"):
        scale = pfczm_length_scale(raw, elastic_E=elastic_E, elastic_K=elastic_K, eos_Kvol=eos_Kvol)
        if scale is None:
            return None
        m, a2, a3 = pfczm_law_coefficients(model, scale.softening)
        return PFOnsetConvexity(
            model=model,
            xi=2.0,
            m=m,
            a1=scale.a1,
            a2=a2,
            a3=a3,
            c=float(raw["Gc" if model == "wu_pfczm" else "Gf"]) / (math.pi * scale.b),
            a1_min=scale.a1_min,
            length_scale=scale,
        )
    if model not in ("canonical", "at2_miehe"):
        return None
    try:
        params = normalize_pf_params(raw)
    except (KeyError, TypeError, ValueError):
        return None
    xi, m, a1, a2, a3 = (float(params[k]) for k in ("xi", "m", "a1", "a2", "a3"))
    if not all(math.isfinite(v) for v in (xi, m, a1, a2, a3)):
        return None
    # tifft accepts xi within 1e-12 of a family value; read it as that family
    xi = next((v for v in (0.0, 1.0, 2.0) if abs(xi - v) <= 1e-12), xi)
    c_alpha = float(params["c_alpha"]) or _DEFAULT_C_ALPHA.get(xi, 0.0)
    c = float(params["Gc"]) / (c_alpha * float(params["ell"])) if c_alpha > 0.0 else math.nan
    path_jump = None
    if xi == 0.0:
        jump = homogeneous_path_jump(xi, m, a1, a2, a3)
        if jump is not None:
            path_jump = (jump[0], jump[1] * c)
    defaulted = ()
    if model == "canonical":
        defaulted = tuple(k for k in ("m", "a3") if raw.get(k) is None)
    return PFOnsetConvexity(
        model=model,
        xi=xi,
        m=m,
        a1=a1,
        a2=a2,
        a3=a3,
        c=c,
        a1_min=onset_convexity_a1_min(xi, m, a2),
        path_jump=path_jump,
        defaulted=defaulted,
    )


def pfczm_resolution_message(
    subject: str, *, b_key: str, b: float, h: float, h_text: str
) -> str | None:
    """Explain an element size ``h`` above ``b/5``, or return None when ``h <= b/5``.

    ``h_text`` says what ``h`` measures (e.g. ``"the voxel spacing"``) and any caveat the
    caller needs the user to read.
    """
    limit = float(b) / PFCZM_RESOLUTION_B_OVER_H
    if not (math.isfinite(h) and h > limit):
        return None
    return (
        f"{subject}: h = {h:.4g}, {h_text}, is above {b_key}/5 = {limit:.4g} "
        f"({b_key} = {float(b):.4g}). The PF-CZM papers resolve {b_key} with h between "
        f"{b_key}/5 and {b_key}/10; a coarser mesh smears the damage band and over-estimates "
        "the dissipated energy."
    )

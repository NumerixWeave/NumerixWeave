r"""Config-time mapping of user-facing phase-field parameters to the ``UniPF_Frac`` argpack.

``normalize_pf_params(raw, ...)`` dispatches on ``raw["model"]``: ``canonical`` (pass-through
with defaults), ``at2_miehe``, ``wu_pfczm`` (``a1 = 4 E Gc/(pi ell ft^2)``), ``smeared_cohesive``
and ``zhang_spall_pfczm`` (``a1 = 4 l_ch/(pi b)``, ``l_ch = K_vol Gf/ft^2``). Pure Python, so
kernels never branch on the parameterisation.
"""

from __future__ import annotations

import logging
import math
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


# Defaults identical to UniPF_Frac.fill_params, so ``canonical`` is a true identity.
_CANONICAL_DEFAULTS: dict[str, float] = {
    "kappa": 1e-6,
    "xi": 1.0,
    "m": 2.0,
    "a1": 1.0,
    "a2": 0.0,
    "a3": 0.0,
    "eta_d": 0.0,
    "c_alpha": 0.0,  # 0: UniPF_Frac computes it
    "dev_degradation_beta": 1.0,
}


def _normalize_canonical(
    raw: dict[str, Any],
    *,
    elastic_E: float | None = None,
    elastic_K: float | None = None,
    eos_Kvol: float | None = None,
) -> dict[str, Any]:
    """Pass-through: fill defaults for missing optional canonical keys (Gc, ell required)."""
    if "Gc" not in raw:
        raise ValueError("model='canonical' requires 'Gc'")
    if "ell" not in raw:
        raise ValueError("model='canonical' requires 'ell'")

    result: dict[str, Any] = {}
    result["Gc"] = float(raw["Gc"])
    result["ell"] = float(raw["ell"])
    for key, default in _CANONICAL_DEFAULTS.items():
        result[key] = float(raw.get(key, default))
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

    return {
        "Gc": Gf,
        "ell": b,
        "kappa": float(raw.get("kappa", 1e-8)),
        "xi": 2.0,
        "m": 2.5,
        "a1": a_t,
        "a2": 0.1748,
        "a3": 0.0,
        "eta_d": float(raw.get("eta_d", 0.0)),
        "c_alpha": math.pi,
        "dev_degradation_beta": float(raw.get("dev_degradation_beta", 1.0)),
    }


_MODEL_REGISTRY["zhang_spall_pfczm"] = _normalize_zhang_spall

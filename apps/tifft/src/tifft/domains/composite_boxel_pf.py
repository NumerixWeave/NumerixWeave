"""Homogenized-boxel phase-field fracture for composite (ComBo) boxels.

Each composite boxel carries one damage dof: ``sigma = g(phi) C_eff : eps``,
driven by ``psi = 1/2 K_eff <tr eps>_+^2`` with ``K_eff = 1/9 I : C_eff : I``
(ticonstit ``psi_drive_instant``; INV-IMP-4). Entry points:
``build_composite_pf_model``, ``composite_pf_params_dict``,
``composite_pf_canonical_params``. Not constituent bulk damage (``composite_bulk_pf``).
"""

# No ``from __future__ import annotations``: it breaks Taichi template specialisation.

import math
from typing import Any

import taichi as ti

from ticonstit.PFF.decomposition_adapter import SPALL
from ticonstit.PFF.normalize_pf_params import normalize_pf_params
from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
from ticonstit.PFF.UniPF_Frac import UniPF_Frac

__all__ = [
    "COMPOSITE_PF_FAMILIES",
    "CompositeBoxelPFModel",
    "build_composite_pf_model",
    "composite_pf_canonical_params",
    "composite_pf_params_dict",
    "wu_nucleation_threshold",
]

#: Composite-boxel PF families (pure voxels choose theirs independently):
#: canonical = AT1 (xi=1, c_alpha=8/3); wu_pfczm = xi=2, c_alpha=pi, gated at
#: ``psi = ft^2/(2E)``; smeared_cohesive = per-pair-boxel mixed-mode cohesive
#: law (xi=2); at2_miehe = threshold-free AT2 (xi=0, c_alpha=2).
COMPOSITE_PF_FAMILIES = ("canonical", "wu_pfczm", "smeared_cohesive", "at2_miehe")

_CANONICAL_KEYS = (
    "model",
    "Gc",
    "ell",
    "kappa",
    "xi",
    "m",
    "a1",
    "a2",
    "a3",
    "eta_d",
    "c_alpha",
)
_WU_ONLY_KEYS = ("ft", "softening", "E")
_SMEARED_ONLY_KEYS = ("sigma_n", "sigma_s", "G_IIc", "bk_eta", "beta")
#: Optional smeared knobs default to sigma_s=sigma_n, G_IIc=Gc, bk_eta=1, beta=100.
_SMEARED_REQUIRED_KEYS = ("sigma_n", "E")


def wu_nucleation_threshold(ft: float, E: float) -> float:
    """Wu PF-CZM nucleation threshold ``psi_th = ft^2 / (2 E)``.

    Growth starts at ``H = Gc xi / (c_alpha ell a1)``; with ``xi = 2``,
    ``c_alpha = pi`` and ``a1 = 4 E Gc / (pi ell ft^2)`` this is ``ft^2/(2E)``,
    i.e. ``<tr eps>_+ = ft / sqrt(K_eff E)`` for the composite drive.
    """
    ft = float(ft)
    E = float(E)
    if not math.isfinite(ft) or ft <= 0.0:
        raise ValueError(f"wu_nucleation_threshold requires finite ft > 0; got {ft!r}")
    if not math.isfinite(E) or E <= 0.0:
        raise ValueError(f"wu_nucleation_threshold requires finite E > 0; got {E!r}")
    return ft * ft / (2.0 * E)


class CompositeBoxelPFModel:
    """PF carrier for composite boxels, duck-typing ticonstit's ``constitutive_model``.

    Exposes ``has_spall`` / ``has_asb`` and a real ``UniPF_Frac`` as ``PF_Spall``,
    whose ``psi_drive_instant`` is called with ``K_eff``. ``has_asb`` is False
    (no per-constituent deviatoric stress). Hangs off ``VoxelDomain.composite_pf``.
    """

    def __init__(self, pf: UniPF_Frac, params: dict, cohesive: dict | None = None) -> None:
        self.PF_Spall = pf
        self.PF_ASB = None
        self.has_spall = True
        self.has_asb = False
        self.params = dict(params)
        # Validated interface block for smeared_cohesive; None for other families.
        self.cohesive = dict(cohesive) if cohesive is not None else None

    @property
    def family(self) -> str:
        return str(self.params.get("model", "canonical"))

    @property
    def Gc(self) -> float:
        return float(self.params["Gc"])

    @property
    def ell(self) -> float:
        return float(self.params["ell"])

    def __repr__(self) -> str:  # pragma: no cover — diagnostics only
        return (
            f"CompositeBoxelPFModel(Gc={self.params.get('Gc')!r}, ell={self.params.get('ell')!r})"
        )


def composite_pf_params_dict(pf_cfg: Any) -> dict:
    """Validate a ``CompositeBoxelPFParams`` or mapping into a user-facing param dict.

    ``canonical`` requires xi=1; ``wu_pfczm`` requires xi=2, ``ft`` and ``E``;
    ``smeared_cohesive`` requires ``sigma_n`` and ``E``. ``E`` is a scalar
    calibration modulus for the strength gate only; the elastic response stays ``C_eff``.
    """
    if pf_cfg is None:
        raise ValueError("composite_pf_params_dict: pf config is None")
    if isinstance(pf_cfg, dict):
        raw = dict(pf_cfg)
    else:
        raw = {
            key: getattr(pf_cfg, key)
            for key in _CANONICAL_KEYS + _WU_ONLY_KEYS + _SMEARED_ONLY_KEYS
            if hasattr(pf_cfg, key)
        }
    raw = {key: value for key, value in raw.items() if value is not None}

    model = str(raw.get("model", "canonical"))
    if model not in COMPOSITE_PF_FAMILIES:
        raise NotImplementedError(
            "composite boxel PF: implemented families are "
            f"{sorted(COMPOSITE_PF_FAMILIES)}; got model={model!r}."
        )
    raw["model"] = model

    for key in ("Gc", "ell"):
        if key not in raw:
            raise ValueError(f"composite boxel PF config requires {key!r}; got keys {sorted(raw)}")
        value = float(raw[key])
        if not (value == value and value not in (float("inf"), float("-inf"))):
            raise ValueError(f"composite boxel PF {key} must be finite; got {value!r}")
        if value <= 0.0:
            raise ValueError(f"composite boxel PF {key} must be > 0; got {value!r}")
        raw[key] = value

    if model != "smeared_cohesive":
        offenders = sorted(key for key in _SMEARED_ONLY_KEYS if key in raw)
        if offenders:
            raise ValueError(
                "composite boxel PF: "
                + ", ".join(repr(key) for key in offenders)
                + " are the smeared-cohesive interface knobs and require "
                f"model='smeared_cohesive'; got model={model!r}."
            )

    if model == "at2_miehe":
        offenders = sorted(key for key in ("ft", "E") if key in raw)
        if offenders:
            raise ValueError("AT2 has no strength calibration; remove " + ", ".join(offenders))
        return {key: raw[key] for key in ("model", "Gc", "ell", "kappa") if key in raw}

    if model == "canonical":
        # PFParams always has ``softening`` (dropped); ``ft``/``E`` here mean a typo'd family.
        offenders = sorted(key for key in ("ft", "E") if key in raw)
        if offenders:
            raise ValueError(
                "composite boxel PF: "
                + ", ".join(repr(key) for key in offenders)
                + " is only meaningful for model='wu_pfczm'; got "
                f"model={model!r}."
            )
        raw.pop("softening", None)
        xi = float(raw.get("xi", 1.0))
        if abs(xi - 1.0) > 1e-12:
            raise NotImplementedError(
                "composite boxel PF: model='canonical' is the xi=1 family "
                f"(c_alpha=8/3); got xi={xi!r}. For the strength-gated "
                "xi=2 cohesive family use model='wu_pfczm', which also "
                "requires ft and the calibration modulus E."
            )
        raw["xi"] = 1.0
        return raw

    if model == "smeared_cohesive":
        xi = float(raw.get("xi", 2.0))
        if abs(xi - 2.0) > 1e-12:
            raise NotImplementedError(
                f"composite boxel PF: model='smeared_cohesive' is the xi=2 family; got xi={xi!r}."
            )
        raw["xi"] = 2.0
        if "ft" in raw:
            raise ValueError(
                "composite boxel PF: model='smeared_cohesive' takes the interface "
                "strength as 'sigma_n', not 'ft'."
            )
        softening = str(raw.get("softening", "linear")).strip().lower()
        if softening != "linear":
            raise ValueError(
                "composite boxel PF: model='smeared_cohesive' is the bilinear "
                f"cohesive envelope (softening='linear'); got {softening!r}."
            )
        raw.pop("softening", None)
        for key in _SMEARED_REQUIRED_KEYS:
            if key not in raw:
                raise ValueError(
                    "composite boxel PF model='smeared_cohesive' requires "
                    f"{key!r}; got keys {sorted(raw)}. 'sigma_n' is the interface "
                    "mode-I strength (the traction at which a pair boxel's "
                    "interface initiates) and 'E' the reference modulus for "
                    "a1_ref (calibration ONLY -- the elastic response stays "
                    "C_eff / C_box)."
                )
        for key in (*_SMEARED_ONLY_KEYS, "E"):
            if key not in raw:
                continue
            value = float(raw[key])
            if not (value == value and value not in (float("inf"), float("-inf"))):
                raise ValueError(f"composite boxel PF {key} must be finite; got {value!r}")
            if value <= 0.0:
                raise ValueError(f"composite boxel PF {key} must be > 0; got {value!r}")
            raw[key] = value
        return raw

    xi = float(raw.get("xi", 2.0))
    if abs(xi - 2.0) > 1e-12:
        raise NotImplementedError(
            f"composite boxel PF: model='wu_pfczm' is the xi=2 family; got xi={xi!r}."
        )
    raw["xi"] = 2.0
    for key in ("ft", "E"):
        if key not in raw:
            raise ValueError(
                "composite boxel PF model='wu_pfczm' requires "
                f"{key!r}; got keys {sorted(raw)}. 'ft' is the interface "
                "tensile strength and 'E' is the scalar calibration Young's "
                "modulus (PF-CZM strength calibration ONLY -- the elastic "
                "response stays C_eff). Together they fix the nucleation "
                "threshold psi = ft^2/(2E)."
            )
        value = float(raw[key])
        if not (value == value and value not in (float("inf"), float("-inf"))):
            raise ValueError(f"composite boxel PF {key} must be finite; got {value!r}")
        if value <= 0.0:
            raise ValueError(f"composite boxel PF {key} must be > 0; got {value!r}")
        raw[key] = value
    raw["softening"] = str(raw.get("softening", "linear")).strip().lower()
    return raw


def composite_pf_canonical_params(raw: dict) -> dict:
    """Turn a validated composite PF dict into ``UniPF_Frac`` coefficients.

    The single normalization point: the carrier's ``UniPF_Frac`` and the padded
    MDM slots both use it, so mass and gradient ``c_alpha`` agree bit-for-bit.
    ``elastic_E`` is the deck's explicit ``E``, never derived from ``C_eff``.
    """
    model = str(raw.get("model", "canonical"))
    if model in ("wu_pfczm", "smeared_cohesive"):
        # Smeared: E is the a1_ref modulus; the result also carries the interface block.
        family_raw = {key: value for key, value in raw.items() if key != "E"}
        return normalize_pf_params(family_raw, elastic_E=float(raw["E"]))
    return normalize_pf_params(raw)


def build_composite_pf_model(pf_cfg: Any, ti_type=ti.f64) -> CompositeBoxelPFModel:
    """Build ONE :class:`CompositeBoxelPFModel` shared by all composite boxels.

    One shared instance means one Taichi specialisation for the composite set.
    """
    raw = composite_pf_params_dict(pf_cfg)
    params = composite_pf_canonical_params(raw)
    decomp = SPALL(StrainEnergyDecomposition(ti_type=ti_type), use_EOS=False)
    pf = UniPF_Frac(
        params,
        decomp_adapter=decomp,
        drive_mode="vol+",
        ti_type=ti_type,
    )
    return CompositeBoxelPFModel(pf, raw, cohesive=params.get("smeared_cohesive"))
